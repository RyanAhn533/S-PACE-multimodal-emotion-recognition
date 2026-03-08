# dataset_mm_v4.py
"""
VisionMER V4 — Enhanced Multimodal Dataset
============================================
Changes from V3 dataset:
  - speaker_id / partner_id 지원 (dyadic modeling)
  - conversation_id 지원
  - audio quality proxy (logmel energy stats)
  - bio quality proxy (signal variance)
  - face quality (face_mask mean)
  → 이 quality 신호들은 gate에 직접 주입됨

K-EmoCon 데이터 구조:
  - pid: participant id (1~32)
  - 대화는 2인 1조, 각 대화는 conversation_id로 묶임
  - segments_index.csv에 conversation_id가 없으면 pid 쌍으로 추론
"""

import numpy as np
import pandas as pd
from pathlib import Path
import torch
from torch.utils.data import Dataset
import torch.nn.functional as F


def _npz_to_dict(path: Path):
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


def _infer_conversation_structure(df: pd.DataFrame) -> pd.DataFrame:
    """
    K-EmoCon 대화 구조 추론.

    전략 (우선순위):
      1) conversation_id 컬럼이 이미 있으면 그대로 사용
      2) seg_idx 시간 겹침으로 pid 쌍 매칭 (같은 시간대 segment = 같은 대화)
      3) Fallback: pid 정렬 후 연속 쌍 (1-2, 3-4, ...) — K-EmoCon 공식 구조

    speaker_id: 각 대화 내에서 pid 작은 쪽 = 0, 큰 쪽 = 1
    partner_pid: 대화 상대의 pid
    """
    df = df.copy()

    if "conversation_id" in df.columns and df["conversation_id"].nunique() > 1:
        # 이미 있으면 speaker_id만 추론
        df["speaker_id"] = 0
        df["partner_pid"] = -1
        for conv_id in df["conversation_id"].unique():
            mask = df["conversation_id"] == conv_id
            pids_sorted = sorted(df.loc[mask, "pid"].unique())
            if len(pids_sorted) >= 2:
                df.loc[mask & (df["pid"] == pids_sorted[0]), "speaker_id"] = 0
                df.loc[mask & (df["pid"] == pids_sorted[1]), "speaker_id"] = 1
                df.loc[mask & (df["pid"] == pids_sorted[0]), "partner_pid"] = pids_sorted[1]
                df.loc[mask & (df["pid"] == pids_sorted[1]), "partner_pid"] = pids_sorted[0]
        return df

    # --- 시간 겹침 기반 쌍 매칭 ---
    all_pids = sorted(df["pid"].unique())
    pid_pairs = {}  # pid → partner_pid
    paired = set()

    if "seg_idx" in df.columns and len(all_pids) > 1:
        # 각 pid의 seg_idx 집합 구해서, 겹침이 가장 큰 pid 쌍 매칭
        pid_segs = {}
        for pid in all_pids:
            pid_segs[pid] = set(df[df["pid"] == pid]["seg_idx"].tolist())

        for i, p1 in enumerate(all_pids):
            if p1 in paired:
                continue
            best_partner, best_overlap = None, 0
            for p2 in all_pids[i + 1:]:
                if p2 in paired:
                    continue
                overlap = len(pid_segs[p1] & pid_segs[p2])
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_partner = p2
            # 겹침이 segment 수의 30% 이상이면 유효한 쌍
            if best_partner is not None and best_overlap > 0.3 * min(len(pid_segs[p1]), len(pid_segs.get(best_partner, set()))):
                pid_pairs[p1] = best_partner
                pid_pairs[best_partner] = p1
                paired.add(p1)
                paired.add(best_partner)

    # Fallback: 연속 쌍 매칭 (K-EmoCon 기본 구조)
    unpaired = [p for p in all_pids if p not in paired]
    for i in range(0, len(unpaired) - 1, 2):
        p1, p2 = unpaired[i], unpaired[i + 1]
        pid_pairs[p1] = p2
        pid_pairs[p2] = p1

    # 남은 단독 pid
    for p in all_pids:
        if p not in pid_pairs:
            pid_pairs[p] = p  # self-pair (단독)

    # conversation_id 할당: 쌍의 작은 pid를 conversation_id로
    df["conversation_id"] = df["pid"].apply(lambda p: min(p, pid_pairs.get(p, p)))
    df["partner_pid"] = df["pid"].apply(lambda p: pid_pairs.get(p, -1))

    # speaker_id: 대화 내 pid 작은 쪽 = 0, 큰 쪽 = 1
    df["speaker_id"] = 0
    for conv_id in df["conversation_id"].unique():
        mask = df["conversation_id"] == conv_id
        pids_sorted = sorted(df.loc[mask, "pid"].unique())
        if len(pids_sorted) >= 2:
            df.loc[mask & (df["pid"] == pids_sorted[1]), "speaker_id"] = 1

    n_convs = df["conversation_id"].nunique()
    n_paired = sum(1 for p in all_pids if pid_pairs.get(p, p) != p)
    print(f"[ConvStructure] {len(all_pids)} PIDs → {n_convs} conversations, "
          f"{n_paired} paired, {len(all_pids) - n_paired} solo")

    return df


class KEmoconMultiModalDatasetV4(Dataset):
    """
    V4 Dataset — quality-aware, speaker-aware, binary classification.

    Returns:
      bio_img      : (4, 160, 160)
      logmel       : (1, 64, target_time_bins)
      faces        : (num_frames, 3, 224, 224)
      face_mask    : (num_frames,)
      label        : (2,)  [A_norm, V_norm]
      label_bin    : (2,)  [A_binary, V_binary]  — Low=0, High=1
      pid          : int
      seg_idx      : int
      pair_id      : int  (conversation pair ID)
      speaker_id   : int  (0 or 1 within conversation)
      quality      : (3,)  [face_q, audio_q, bio_q] — normalized quality proxies
    """

    def __init__(
        self,
        df: pd.DataFrame,
        base_dir: str,
        num_frames: int = 16,
        target_time_bins: int = 128,
        require_cols=("has_bio_img", "has_audio_mel", "has_video_face"),
    ):
        self.base_dir = Path(base_dir)
        self.df = df.copy()

        for col in require_cols:
            if col in self.df.columns:
                self.df = self.df[self.df[col] == 1]

        self.df = self.df.dropna(subset=["label_ext_A_norm", "label_ext_V_norm"]).reset_index(drop=True)

        # pair_id가 CSV에 있으면 사용, 없으면 conversation 구조 추론
        if "pair_id" in self.df.columns:
            # Binary labels: CSV에 있으면 사용, 없으면 raw에서 생성
            if "label_A_binary" not in self.df.columns:
                self.df["label_A_binary"] = (self.df["label_ext_A"] >= 3).astype(int)
            if "label_V_binary" not in self.df.columns:
                self.df["label_V_binary"] = (self.df["label_ext_V"] >= 3).astype(int)
            # speaker_id: pair 내 pid 작은 쪽 = 0, 큰 쪽 = 1
            if "speaker_id" not in self.df.columns:
                self.df["speaker_id"] = 0
                for pid_val in self.df["pair_id"].unique():
                    mask = self.df["pair_id"] == pid_val
                    pids_sorted = sorted(self.df.loc[mask, "pid"].unique())
                    if len(pids_sorted) >= 2:
                        self.df.loc[mask & (self.df["pid"] == pids_sorted[1]), "speaker_id"] = 1
        else:
            self.df = _infer_conversation_structure(self.df)
            self.df["label_A_binary"] = (self.df["label_ext_A"] >= 3).astype(int)
            self.df["label_V_binary"] = (self.df["label_ext_V"] >= 3).astype(int)

        self.num_frames = int(num_frames)
        self.target_time_bins = int(target_time_bins)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]

        # --- Bio (4ch) ---
        bio_path = self.base_dir / row["bio_img_path"]
        bio_npz = _npz_to_dict(bio_path)
        bio_img = bio_npz["img"].astype(np.float32)
        bio_img = torch.from_numpy(bio_img).float()

        # Bio quality: 채널별 동적 범위의 평균
        # 논거: 생체 신호 이미지가 flat(상수)이면 센서 미작동/노이즈
        #        동적 범위가 클수록 유효 신호가 포함됨
        # 각 채널의 (max - min)을 구해서 평균 → 센서 유효성 proxy
        bio_ranges = []
        for ch in range(bio_img.shape[0]):
            ch_data = bio_img[ch]
            bio_ranges.append(float((ch_data.max() - ch_data.min()).item()))
        bio_quality = float(np.mean(bio_ranges))

        # --- Audio logmel ---
        audio_path = self.base_dir / row["audio_mel_path"]
        aud_npz = _npz_to_dict(audio_path)
        logmel = aud_npz["logmel"].astype(np.float32)
        logmel = torch.from_numpy(logmel).unsqueeze(0).float()

        # Audio quality: SNR proxy
        # 논거: log-mel에서 에너지가 높은 bin 비율 = 유효 음성 비율
        #        전체가 낮으면 무음/노이즈, 전체가 높으면 클리핑
        # spectral flatness의 간이 버전: mean / max (0~1, 낮을수록 peaky=음성 있음)
        # → 1 - flatness로 변환하면 "음성 유효도"
        mel_data = logmel.squeeze(0)  # (64, T)
        mel_max = mel_data.max()
        mel_mean = mel_data.mean()
        if mel_max.abs() > 1e-6:
            spectral_flatness = float((mel_mean / mel_max).item())
            audio_quality = float(1.0 - spectral_flatness)  # 높을수록 음성이 있는 것
        else:
            audio_quality = 0.0  # 무음

        # Resize time bins
        logmel = F.interpolate(
            logmel.unsqueeze(0),
            size=(64, self.target_time_bins),
            mode="bilinear",
            align_corners=False,
        ).squeeze(0)

        # --- Video faces ---
        v_path = self.base_dir / row["video_face_path"]
        vid_npz = _npz_to_dict(v_path)

        if "faces" not in vid_npz:
            faces_np = np.zeros((self.num_frames, 3, 224, 224), dtype=np.float32)
            face_mask_np = np.zeros((self.num_frames,), dtype=np.float32)
        else:
            faces_np = vid_npz["faces"].astype(np.float32)
            if faces_np.ndim != 4 or faces_np.shape[1] != 3:
                faces_np = np.zeros((self.num_frames, 3, 224, 224), dtype=np.float32)
                face_mask_np = np.zeros((self.num_frames,), dtype=np.float32)
            else:
                T = faces_np.shape[0]
                face_mask_np = np.ones((self.num_frames,), dtype=np.float32)
                if T == 0:
                    faces_np = np.zeros((self.num_frames, 3, 224, 224), dtype=np.float32)
                    face_mask_np[:] = 0.0
                else:
                    if T > self.num_frames:
                        faces_np = faces_np[:self.num_frames]
                    elif T < self.num_frames:
                        pad_count = self.num_frames - T
                        face_mask_np[T:] = 0.0
                        pad = np.repeat(faces_np[-1:], pad_count, axis=0)
                        faces_np = np.concatenate([faces_np, pad], axis=0)

        faces = torch.from_numpy(faces_np).float()
        face_mask = torch.from_numpy(face_mask_np).float()

        # Face quality: mask 비율
        face_quality = float(face_mask.mean().item())

        # --- Quality vector ---
        quality = torch.tensor([face_quality, audio_quality, bio_quality], dtype=torch.float32)

        # --- Label ---
        a = float(row["label_ext_A_norm"])
        v = float(row["label_ext_V_norm"])
        label = torch.tensor([a, v], dtype=torch.float32)

        # Binary label
        a_bin = int(row.get("label_A_binary", int(row["label_ext_A"] >= 3)))
        v_bin = int(row.get("label_V_binary", int(row["label_ext_V"] >= 3)))
        label_bin = torch.tensor([a_bin, v_bin], dtype=torch.long)

        return {
            "bio_img": bio_img,
            "logmel": logmel,
            "faces": faces,
            "face_mask": face_mask,
            "label": label,
            "label_bin": label_bin,
            "pid": int(row["pid"]),
            "seg_idx": int(row.get("seg_idx", 0)),
            "pair_id": int(row.get("pair_id", -1)),
            "speaker_id": int(row.get("speaker_id", 0)),
            "quality": quality,
        }


def collate_mm_v4(batch):
    """
    V4 collate: 9개 리턴
    bio, logmel, faces, face_mask, labels, labels_bin, pids, speaker_ids, quality
    """
    bio_imgs = torch.stack([b["bio_img"] for b in batch], dim=0)
    logmels = torch.stack([b["logmel"] for b in batch], dim=0)
    faces = torch.stack([b["faces"] for b in batch], dim=0)
    labels = torch.stack([b["label"] for b in batch], dim=0)
    labels_bin = torch.stack([b["label_bin"] for b in batch], dim=0)

    # face_mask
    if all("face_mask" in b for b in batch):
        fmask = torch.stack([b["face_mask"] for b in batch], dim=0)
    else:
        T = faces.size(1)
        fmask = torch.ones((faces.size(0), T), dtype=torch.float32)

    # pids
    pids = torch.tensor([b.get("pid", -1) for b in batch], dtype=torch.long)

    # speaker_ids
    speaker_ids = torch.tensor([b.get("speaker_id", 0) for b in batch], dtype=torch.long)

    # quality
    if all("quality" in b for b in batch):
        quality = torch.stack([b["quality"] for b in batch], dim=0)
    else:
        quality = torch.ones((len(batch), 3), dtype=torch.float32)

    return bio_imgs, logmels, faces, fmask, labels, labels_bin, pids, speaker_ids, quality
