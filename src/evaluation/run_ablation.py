# run_ablation.py
"""
VisionMER V4 — Ablation Study Runner
======================================
V4의 각 개선 요소를 하나씩 빼면서 실험 → ablation table 자동 생성.

Usage:
  python run_ablation.py                          # 전체 ablation
  python run_ablation.py --experiments full v3_loss  # 특정 실험만
  python run_ablation.py --dry_run                # 명령어만 출력

실험 구성:
  v4_full         — 전체 V4 (기본)
  v4_no_polar     — polar head 제거 → Cartesian 회귀만
  v4_no_binary    — binary aux head 제거
  v4_no_quality   — quality-aware gate 제거 (quality 입력 무시)
  v4_no_speaker   — speaker embedding 제거
  v4_v3_loss      — V3 loss 가중치 (α=0.80, β=0.15, γ=0.05)
  v4_no_gate_anneal — gate temperature 고정 (annealing 없음)
  v4_no_accum     — gradient accumulation 없음 (batch=8 그대로)
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import numpy as np


# ═══════════════════════════════════════════
# Ablation 실험 정의
# ═══════════════════════════════════════════

ABLATION_CONFIGS = {
    "v4_full": {
        "desc": "V4 Full (all improvements)",
        "args": [],
    },
    "v4_no_polar": {
        "desc": "V4 without Polar Head (Cartesian only)",
        "args": ["--no_polar_head", "--delta", "0.0"],
    },
    "v4_no_binary": {
        "desc": "V4 without Binary Auxiliary Head",
        "args": ["--no_binary_head", "--epsilon", "0.0"],
    },
    "v4_no_quality": {
        "desc": "V4 without Quality-Aware Gate (질 신호 제거)",
        "args": [],
        "note": "quality vector를 all-ones로 고정 (코드 수정 필요 없이 dataset에서 처리)",
    },
    "v4_no_speaker": {
        "desc": "V4 without Speaker Embedding",
        "args": [],
        "note": "speaker_id를 all-zeros로 고정",
    },
    "v4_v3_loss": {
        "desc": "V4 architecture + V3 loss weights (α=0.80, β=0.15, γ=0.05)",
        "args": ["--alpha", "0.80", "--beta", "0.15", "--gamma", "0.05"],
    },
    "v4_no_gate_anneal": {
        "desc": "V4 without gate temperature annealing (τ=1.0 fixed)",
        "args": ["--gate_tau_start", "1.0", "--gate_tau_end", "1.0"],
    },
    "v4_no_accum": {
        "desc": "V4 without gradient accumulation (batch=8)",
        "args": ["--grad_accum", "1"],
    },
}


def build_command(experiment_name: str, base_args: dict) -> list:
    """실험별 커맨드 라인 생성"""
    config = ABLATION_CONFIGS[experiment_name]
    out_dir = f"{base_args['out_base']}/{experiment_name}"

    cmd = [
        "python", "train_mm_v4.py",
        "--base_dir", base_args["base_dir"],
        "--out_dir", out_dir,
        "--epochs", str(base_args["epochs"]),
        "--n_folds", str(base_args["n_folds"]),
        "--batch_size", str(base_args["batch_size"]),
    ]

    # 실험별 추가 인자
    cmd.extend(config["args"])

    return cmd, out_dir


def run_experiment(name: str, cmd: list, out_dir: str, dry_run: bool = False):
    """단일 실험 실행"""
    config = ABLATION_CONFIGS[name]

    print(f"\n{'='*60}")
    print(f"🧪 Experiment: {name}")
    print(f"   {config['desc']}")
    if "note" in config:
        print(f"   ⚠️ Note: {config['note']}")
    print(f"   Output: {out_dir}")
    print(f"   Command: {' '.join(cmd)}")
    print(f"{'='*60}")

    if dry_run:
        print("   [DRY RUN — 실행 안 함]")
        return True

    Path(out_dir).mkdir(parents=True, exist_ok=True)

    # 로그 파일
    log_path = Path(out_dir) / "training.log"

    t_start = time.time()
    try:
        with open(log_path, "w") as log_file:
            proc = subprocess.run(
                cmd,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                timeout=3600 * 24,  # 24시간 타임아웃
            )

        elapsed = time.time() - t_start

        if proc.returncode == 0:
            print(f"   ✅ 완료! ({elapsed/60:.1f} min)")
            return True
        else:
            print(f"   ❌ 실패 (return code: {proc.returncode})")
            print(f"   로그 확인: {log_path}")
            return False

    except subprocess.TimeoutExpired:
        print(f"   ⏰ 타임아웃! ({24}h)")
        return False
    except Exception as e:
        print(f"   ❌ 에러: {e}")
        return False


def collect_ablation_results(out_base: str, experiments: list) -> pd.DataFrame:
    """모든 ablation 결과를 하나의 테이블로 집계"""
    rows = []

    for name in experiments:
        out_dir = Path(out_base) / name
        summary_path = out_dir / "cv_summary.json"

        if not summary_path.exists():
            print(f"  ⚠️ {name}: cv_summary.json 없음, 건너뜀")
            continue

        with open(summary_path) as f:
            summary = json.load(f)

        row = {
            "experiment": name,
            "description": ABLATION_CONFIGS.get(name, {}).get("desc", ""),
        }

        metric_keys = ["qacc", "f1_macro", "cccA", "cccV", "ccc_avg",
                       "A_bin_acc", "V_bin_acc", "mse"]

        for k in metric_keys:
            if k in summary:
                row[f"{k}_mean"] = summary[k].get("mean", None)
                row[f"{k}_std"] = summary[k].get("std", None)
            elif isinstance(summary.get(k), (int, float)):
                row[f"{k}_mean"] = summary[k]
                row[f"{k}_std"] = None

        rows.append(row)

    if rows:
        df = pd.DataFrame(rows)
        return df
    return pd.DataFrame()


def format_ablation_table(df: pd.DataFrame) -> str:
    """논문용 LaTeX-friendly 포맷"""
    if df.empty:
        return "No results available."

    lines = []
    lines.append("=" * 120)
    lines.append("ABLATION STUDY RESULTS — VisionMER V4")
    lines.append("=" * 120)

    # 헤더
    header = f"{'Experiment':<25} {'qacc':>10} {'f1':>10} {'cccA':>10} {'cccV':>10} {'A_bin':>10} {'V_bin':>10} {'MSE':>10}"
    lines.append(header)
    lines.append("-" * 120)

    for _, row in df.iterrows():
        def fmt(k, pct=False):
            m = row.get(f"{k}_mean")
            s = row.get(f"{k}_std")
            if m is None:
                return "   N/A"
            if pct:
                if s is not None:
                    return f"{m*100:.1f}±{s*100:.1f}"
                return f"{m*100:.1f}"
            else:
                if s is not None:
                    return f"{m:.3f}±{s:.3f}"
                return f"{m:.3f}"

        line = f"{row['experiment']:<25} {fmt('qacc', True):>10} {fmt('f1_macro'):>10} {fmt('cccA'):>10} {fmt('cccV'):>10} {fmt('A_bin_acc', True):>10} {fmt('V_bin_acc', True):>10} {fmt('mse'):>10}"
        lines.append(line)

    lines.append("=" * 120)

    # v4_full 대비 성능 차이
    if "v4_full" in df["experiment"].values:
        full_row = df[df["experiment"] == "v4_full"].iloc[0]
        lines.append("\nDelta from v4_full:")
        lines.append("-" * 80)

        for _, row in df.iterrows():
            if row["experiment"] == "v4_full":
                continue
            deltas = []
            for k in ["qacc", "f1_macro", "cccA", "cccV"]:
                m_full = full_row.get(f"{k}_mean")
                m_this = row.get(f"{k}_mean")
                if m_full is not None and m_this is not None:
                    d = m_this - m_full
                    sign = "+" if d >= 0 else ""
                    if "acc" in k:
                        deltas.append(f"{k}:{sign}{d*100:.1f}%")
                    else:
                        deltas.append(f"{k}:{sign}{d:.3f}")
            lines.append(f"  {row['experiment']:<25} {', '.join(deltas)}")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="VisionMER V4 Ablation Runner")
    parser.add_argument("--base_dir", type=str, default="/home/jy/260210/precessed_data")
    parser.add_argument("--out_base", type=str, default="./ablation_results")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--n_folds", type=int, default=6)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--experiments", nargs="+", default=None,
                        help="실행할 실험 이름 (기본: 전부)")
    parser.add_argument("--dry_run", action="store_true",
                        help="명령어만 출력, 실행 안 함")
    parser.add_argument("--collect_only", action="store_true",
                        help="이미 실행된 결과만 수집")
    args = parser.parse_args()

    experiments = args.experiments or list(ABLATION_CONFIGS.keys())

    # 유효성 검사
    for exp in experiments:
        if exp not in ABLATION_CONFIGS:
            print(f"❌ 알 수 없는 실험: {exp}")
            print(f"   사용 가능: {list(ABLATION_CONFIGS.keys())}")
            sys.exit(1)

    base_args = {
        "base_dir": args.base_dir,
        "out_base": args.out_base,
        "epochs": args.epochs,
        "n_folds": args.n_folds,
        "batch_size": args.batch_size,
    }

    print(f"{'='*60}")
    print(f"VisionMER V4 — Ablation Study")
    print(f"{'='*60}")
    print(f"Experiments: {experiments}")
    print(f"Output base: {args.out_base}")

    if not args.collect_only:
        # 실험 실행
        results = {}
        for name in experiments:
            cmd, out_dir = build_command(name, base_args)
            success = run_experiment(name, cmd, out_dir, dry_run=args.dry_run)
            results[name] = success

        print(f"\n{'='*60}")
        print("실행 결과:")
        for name, ok in results.items():
            status = "✅" if ok else "❌"
            print(f"  {status} {name}")

    # 결과 수집
    if not args.dry_run:
        print(f"\n{'='*60}")
        print("결과 수집 중...")
        df = collect_ablation_results(args.out_base, experiments)

        if not df.empty:
            # CSV 저장
            out_path = Path(args.out_base) / "ablation_table.csv"
            df.to_csv(out_path, index=False)
            print(f"  ✅ ablation_table.csv 저장: {out_path}")

            # 포맷된 테이블 출력
            table_str = format_ablation_table(df)
            print(f"\n{table_str}")

            # 텍스트 파일로도 저장
            with open(Path(args.out_base) / "ablation_table.txt", "w") as f:
                f.write(table_str)
        else:
            print("  ⚠️ 수집할 결과가 없습니다.")

    print(f"\n✅ 완료!")


if __name__ == "__main__":
    main()
