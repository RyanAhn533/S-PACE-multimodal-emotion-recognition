"""
VisionMER V5 — Participant-level Normalization Stats 계산
==========================================================
MT-DFAN 방식: 각 pid의 전체 세션 신호를 모아 mean/std 계산.
학습 시 로딩 단계에서 (x - pid_mean) / pid_std 적용.

V4 문제: batch z-score → 개인 간 baseline 차이 흡수 못함
V5 해결: participant-level z-score → 개인차 제거 후 감정 변화만 학습

신호별 처리:
  bvp  → col0 (signal)
  eda  → col0 (signal)
  temp → col0 (signal)
  acc  → col3 (magnitude, 방향 무관한 전체 활동량)
  hr   → col0 (signal)

저장: pid_norm_stats.json
  {
    "pid_9": {
      "bvp":  {"mean": -1.23, "std": 45.6},
      "eda":  {"mean": 0.12,  "std": 0.03},
      "temp": {"mean": 29.3,  "std": 0.5},
      "acc":  {"mean": 8.2,   "std": 4.1},
      "hr":   {"mean": 76.0,  "std": 5.2}
    },
    ...
  }

Usage:
    python compute_pid_norm_stats.py \\
        --index_csv /path/to/segments_index_v5.csv \\
        --data_root /path/to/precessed_data \\
        --out_json  /path/to/pid_norm_stats.json
"""

import argparse
import json
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict


# 신호별 컬럼 인덱스
SIG_COL = {
    'bvp':  0,   # signal
    'eda':  0,   # signal
    'temp': 0,   # signal
    'acc':  3,   # magnitude (col3)
    'hr':   0,   # signal
}


def compute_stats(data_root: Path, index_csv: str, out_json: str):
    df = pd.read_csv(index_csv)
    data_root = Path(data_root)

    print(f"로드: {len(df)} segments, {df['pid'].nunique()} subjects")
    print(f"데이터 루트: {data_root}")

    all_stats = {}
    signals = list(SIG_COL.keys())

    for pid, grp in df.groupby('pid'):
        pid_data = defaultdict(list)
        loaded = 0
        failed = 0

        for _, row in grp.iterrows():
            seg_path = data_root / row['path']
            if not seg_path.exists():
                failed += 1
                continue

            try:
                d = np.load(str(seg_path))
                for sig in signals:
                    if sig not in d:
                        continue
                    arr = d[sig]
                    col_idx = SIG_COL[sig]
                    if arr.ndim == 2 and arr.shape[1] > col_idx:
                        vals = arr[:, col_idx].astype(np.float32)
                    elif arr.ndim == 1:
                        vals = arr.astype(np.float32)
                    else:
                        continue

                    # nan/inf 제거
                    vals = vals[np.isfinite(vals)]
                    if len(vals) > 0:
                        pid_data[sig].append(vals)
                loaded += 1

            except Exception as e:
                failed += 1
                continue

        # pid 단위 통계 계산
        pid_stats = {}
        for sig in signals:
            if pid_data[sig]:
                combined = np.concatenate(pid_data[sig])
                combined = combined[np.isfinite(combined)]
                if len(combined) > 0:
                    mean = float(np.mean(combined))
                    std  = float(np.std(combined))
                    std  = max(std, 1e-6)  # zero-std 방지
                    pid_stats[sig] = {'mean': mean, 'std': std}
                else:
                    pid_stats[sig] = {'mean': 0.0, 'std': 1.0}
            else:
                pid_stats[sig] = {'mean': 0.0, 'std': 1.0}

        all_stats[f'pid_{pid}'] = pid_stats

        print(f"  pid={pid:2d}: {loaded}/{len(grp)} segments "
              f"(failed={failed}) | "
              f"bvp_mean={pid_stats['bvp']['mean']:7.2f} "
              f"eda_mean={pid_stats['eda']['mean']:.4f} "
              f"temp_mean={pid_stats['temp']['mean']:.2f} "
              f"hr_mean={pid_stats['hr']['mean']:.1f}")

    # 저장
    out_path = Path(out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(all_stats, f, indent=2)

    print(f"\n저장 완료: {out_json}")
    print(f"포함된 pid 수: {len(all_stats)}")

    # 요약 통계 (pid 간 variability 확인)
    print("\n=== pid 간 신호 baseline 편차 (normalization 필요성 확인) ===")
    for sig in signals:
        means = [all_stats[f'pid_{pid}'][sig]['mean']
                 for pid in df['pid'].unique()
                 if f'pid_{pid}' in all_stats]
        stds  = [all_stats[f'pid_{pid}'][sig]['std']
                 for pid in df['pid'].unique()
                 if f'pid_{pid}' in all_stats]
        print(f"  {sig:4s}: mean 범위 [{min(means):8.3f} ~ {max(means):8.3f}]"
              f"  std 범위 [{min(stds):.3f} ~ {max(stds):.3f}]")

    return all_stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--index_csv', type=str, required=True)
    parser.add_argument('--data_root', type=str, required=True,
                        help='precessed_data 루트 (segments/ 폴더가 있는 곳)')
    parser.add_argument('--out_json', type=str, required=True,
                        help='출력 json 경로')
    args = parser.parse_args()

    compute_stats(
        data_root=args.data_root,
        index_csv=args.index_csv,
        out_json=args.out_json,
    )


if __name__ == '__main__':
    main()
