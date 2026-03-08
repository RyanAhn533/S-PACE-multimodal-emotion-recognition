# preprocess_bio_gafmtf.py
"""
VisionMER V4 — Bio 시계열 → GASF/GADF/MTF 이미지 변환
=======================================================
Yang et al. 방식의 시계열 이미지 인코딩.

1차원 생체신호(EDA, BVP, Temp, HR 등)를
Gramian Angular Summation Field (GASF),
Gramian Angular Difference Field (GADF),
Markov Transition Field (MTF)
로 변환하여 (3, H, H) 이미지로 저장.

Usage:
  python preprocess_bio_gafmtf.py \
      --raw_dir /path/to/raw_bio \
      --index_csv /path/to/segments_index.csv \
      --out_dir /path/to/processed/bio_gafmtf \
      --target_size 64

생성 결과:
  - {out_dir}/pid_{pid:02d}/seg_{seg_idx:04d}.npz
      key "img": np.float32, shape (3, target_size, target_size)
      channels: [GASF, GADF, MTF]
  - segments_index.csv에 "bio_gafmtf_path" 열 추가
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional


# ═══════════════════════════════════════════
# Core transforms
# ═══════════════════════════════════════════

def minmax_scale(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    [-1, 1] 범위로 정규화.
    GASF/GADF의 arccos 입력 조건: x ∈ [-1, 1]
    """
    x = x.astype(np.float64)
    x_min, x_max = x.min(), x.max()
    if x_max - x_min < eps:
        return np.zeros_like(x, dtype=np.float32)
    scaled = 2.0 * (x - x_min) / (x_max - x_min) - 1.0
    return np.clip(scaled, -1.0, 1.0).astype(np.float32)


def resample_linear(x: np.ndarray, target_len: int) -> np.ndarray:
    """선형 보간으로 시계열 길이 맞춤."""
    if len(x) == target_len:
        return x
    t_old = np.linspace(0, 1, len(x))
    t_new = np.linspace(0, 1, target_len)
    return np.interp(t_new, t_old, x).astype(np.float32)


def gramian_angular_fields(x: np.ndarray):
    """
    GASF, GADF 생성.
    x: (T,) ∈ [-1, 1]
    return: GASF (T,T), GADF (T,T)

    GASF_{i,j} = cos(φ_i + φ_j) — 시간 상관관계의 코사인 합
    GADF_{i,j} = sin(φ_i − φ_j) — 시간 상관관계의 사인 차
    여기서 φ = arccos(x)
    """
    phi = np.arccos(np.clip(x, -1.0, 1.0))  # (T,)

    # Vectorized outer operations (for loop 없이)
    phi_i = phi[:, None]  # (T, 1)
    phi_j = phi[None, :]  # (1, T)

    gasf = np.cos(phi_i + phi_j).astype(np.float32)
    gadf = np.sin(phi_i - phi_j).astype(np.float32)
    return gasf, gadf


def markov_transition_field(x: np.ndarray, n_bins: int = 8) -> np.ndarray:
    """
    MTF 생성 (vectorized — O(T) 전이행렬 + O(T²) 매핑).
    x: (T,) ∈ [-1, 1]
    return: MTF (T, T)

    MTF_{i,j} = P(q_j | q_i) — 시점 i의 양자화 상태에서
                                시점 j의 상태로의 전이 확률
    """
    x_clip = np.clip(x, -1.0, 1.0)
    T = len(x_clip)

    # 1) Quantize: 연속값 → n_bins개 이산 상태
    bins = np.linspace(-1.0, 1.0, n_bins + 1)
    q = np.digitize(x_clip, bins) - 1
    q = np.clip(q, 0, n_bins - 1)  # (T,)

    # 2) Markov 전이행렬 P (vectorized)
    # q[:-1] → q[1:] 전이 쌍을 한번에 카운트
    P = np.zeros((n_bins, n_bins), dtype=np.float64)
    if T > 1:
        np.add.at(P, (q[:-1], q[1:]), 1.0)

    # 행 정규화 → 확률
    row_sum = P.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0  # 방문하지 않은 상태는 uniform
    P = (P / row_sum).astype(np.float32)

    # 3) MTF: fancy indexing으로 O(T²) 매핑 (for loop 없이)
    mtf = P[q[:, None], q[None, :]]  # (T, T)
    return mtf


def timeseries_to_gafmtf(
    x: np.ndarray,
    target_size: int = 64,
    n_bins: int = 8,
) -> np.ndarray:
    """
    1D 시계열 → (3, H, H) 이미지.
    채널: [GASF, GADF, MTF]
    """
    # 1. [-1, 1] 정규화
    x_scaled = minmax_scale(x)

    # 2. 길이 조정
    x_scaled = resample_linear(x_scaled, target_size)

    # 3. 변환
    gasf, gadf = gramian_angular_fields(x_scaled)
    mtf = markov_transition_field(x_scaled, n_bins=n_bins)

    return np.stack([gasf, gadf, mtf], axis=0)  # (3, H, H)


# ═══════════════════════════════════════════
# Multi-signal fusion: 여러 센서 → 하나의 GAFMTF
# ═══════════════════════════════════════════

def multi_signal_gafmtf(
    signals: dict,
    target_size: int = 64,
    n_bins: int = 8,
    strategy: str = "concat_channels",
) -> np.ndarray:
    """
    여러 생체 신호를 GAFMTF로 변환.

    Args:
        signals: {"eda": (T,), "bvp": (T,), ...}
        strategy:
            "concat_channels" — 각 신호별 GAFMTF → 채널 concat → (3*N, H, H)
            "mean_signal"     — 신호들 평균 후 단일 GAFMTF → (3, H, H)
            "primary"         — 첫 번째 신호만 사용 → (3, H, H)

    Returns:
        img: (C, H, H) where C depends on strategy
    """
    signal_list = list(signals.values())

    if strategy == "primary" or len(signal_list) == 1:
        return timeseries_to_gafmtf(signal_list[0], target_size, n_bins)

    elif strategy == "mean_signal":
        # 모든 신호를 같은 길이로 맞추고 평균
        resampled = [resample_linear(minmax_scale(s), target_size) for s in signal_list]
        mean_sig = np.mean(resampled, axis=0)
        return timeseries_to_gafmtf(mean_sig, target_size, n_bins)

    elif strategy == "concat_channels":
        # 각 신호별로 GAFMTF 생성 후 채널 concat
        imgs = [timeseries_to_gafmtf(s, target_size, n_bins) for s in signal_list]
        return np.concatenate(imgs, axis=0)  # (3*N, H, H)

    else:
        raise ValueError(f"Unknown strategy: {strategy}")


# ═══════════════════════════════════════════
# Segment 단위 처리
# ═══════════════════════════════════════════

def process_one_segment(
    raw_bio: np.ndarray,
    out_path: Path,
    target_size: int = 64,
    n_bins: int = 8,
) -> bool:
    """
    단일 segment의 raw bio → GAFMTF npz 저장.

    raw_bio: (T,) 1D 시계열 또는 (T, C) 다채널
             다채널인 경우 첫 번째 채널(보통 EDA) 사용
    """
    if raw_bio is None or len(raw_bio) == 0:
        return False

    # 다채널이면 primary(첫 채널) 사용
    if raw_bio.ndim == 2:
        x = raw_bio[:, 0]
    else:
        x = raw_bio

    # 너무 짧은 시계열은 스킵
    if len(x) < 4:
        return False

    img = timeseries_to_gafmtf(x, target_size=target_size, n_bins=n_bins)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(str(out_path), img=img)
    return True


# ═══════════════════════════════════════════
# Batch 처리 (segments_index.csv 기반)
# ═══════════════════════════════════════════

def batch_process(
    index_csv: str,
    raw_dir: str,
    out_dir: str,
    target_size: int = 64,
    n_bins: int = 8,
    raw_bio_key: str = "bio_raw_path",
):
    """
    segments_index.csv를 읽고, 각 segment의 raw bio를
    GAFMTF로 변환하여 저장.

    segments_index.csv에 bio_gafmtf_path 열을 추가하여 업데이트.
    """
    df = pd.read_csv(index_csv)
    out_dir = Path(out_dir)
    raw_dir = Path(raw_dir)

    gafmtf_paths = []
    success_count = 0

    for idx, row in df.iterrows():
        pid = int(row["pid"])
        seg_idx = int(row.get("seg_idx", idx))

        # 출력 경로
        rel_path = f"bio_gafmtf/pid_{pid:02d}/seg_{seg_idx:04d}.npz"
        abs_out = out_dir / rel_path

        if abs_out.exists():
            gafmtf_paths.append(rel_path)
            success_count += 1
            continue

        # Raw bio 로드 (프로젝트 구조에 맞게 수정 필요)
        raw_path = None
        if raw_bio_key in row and pd.notna(row[raw_bio_key]):
            raw_path = raw_dir / row[raw_bio_key]

        if raw_path is not None and raw_path.exists():
            try:
                data = np.load(str(raw_path))
                if isinstance(data, np.lib.npyio.NpzFile):
                    # npz인 경우 첫 번째 키 사용
                    raw_bio = data[data.files[0]]
                else:
                    raw_bio = data
            except Exception as e:
                print(f"  [WARN] pid={pid} seg={seg_idx}: load error: {e}")
                gafmtf_paths.append("")
                continue

            ok = process_one_segment(raw_bio, abs_out, target_size, n_bins)
            if ok:
                gafmtf_paths.append(rel_path)
                success_count += 1
            else:
                gafmtf_paths.append("")
        else:
            gafmtf_paths.append("")

        if (idx + 1) % 100 == 0:
            print(f"  [{idx+1}/{len(df)}] processed, {success_count} success")

    # CSV 업데이트
    df["bio_gafmtf_path"] = gafmtf_paths
    df["has_bio_gafmtf"] = (df["bio_gafmtf_path"] != "").astype(int)
    df.to_csv(index_csv, index=False)

    print(f"\n완료: {success_count}/{len(df)} segments 변환 성공")
    print(f"segments_index.csv에 bio_gafmtf_path 열 추가됨")


def main():
    parser = argparse.ArgumentParser(description="Bio → GASF/GADF/MTF 전처리")
    parser.add_argument("--index_csv", type=str, required=True)
    parser.add_argument("--raw_dir", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--target_size", type=int, default=64,
                        help="GAFMTF 이미지 크기 (H=W)")
    parser.add_argument("--n_bins", type=int, default=8,
                        help="MTF quantization bins")
    parser.add_argument("--raw_bio_key", type=str, default="bio_raw_path",
                        help="CSV에서 raw bio 경로 컬럼명")
    args = parser.parse_args()

    print(f"{'='*60}")
    print(f"Bio → GASF/GADF/MTF Preprocessing")
    print(f"{'='*60}")
    print(f"Target size: {args.target_size}x{args.target_size}")
    print(f"MTF bins: {args.n_bins}")

    batch_process(
        index_csv=args.index_csv,
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        target_size=args.target_size,
        n_bins=args.n_bins,
        raw_bio_key=args.raw_bio_key,
    )


if __name__ == "__main__":
    main()
