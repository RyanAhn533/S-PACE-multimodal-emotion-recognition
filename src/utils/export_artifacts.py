# export_artifacts.py
"""
VisionMER V4 — Paper Artifact Exporter
========================================
학습 완료 후 실행하면 논문에 필요한 모든 아티팩트를 자동 생성.

Usage:
  python export_artifacts.py --ckpt_dir ./checkpoints_mm_v4
  python export_artifacts.py --ckpt_dir ./checkpoints_mm_v4 --output_dir ./paper_artifacts

생성되는 파일:
  1. comparison_table.csv      — MLBispec Table 4 호환 비교표
  2. cv_metrics_table.csv      — 폴드별 전체 메트릭 테이블
  3. confusion_matrix.csv      — 4-quadrant confusion matrix (합산)
  4. gate_analysis.csv         — 게이트 가중치 분석 (전체/정답/오답/사분면별)
  5. per_subject_summary.csv   — 참가자별 성능 요약
  6. bootstrap_ci_summary.csv  — 부트스트랩 신뢰구간 요약
  7. ablation_table.csv        — (ablation 결과가 있을 경우)
  8. paper_ready_summary.json  — 논문 삽입용 최종 요약 (한 파일에 전부)
"""

import argparse
import json
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd


def load_fold_data(fold_dir: Path) -> dict:
    """폴드 하나의 모든 결과 로드"""
    data = {}

    # metrics.json
    mpath = fold_dir / "metrics.json"
    if mpath.exists():
        with open(mpath) as f:
            data["metrics"] = json.load(f)

    # predictions.csv
    ppath = fold_dir / "predictions.csv"
    if ppath.exists():
        data["predictions"] = pd.read_csv(ppath)

    # gate_stats.json
    gpath = fold_dir / "gate_stats.json"
    if gpath.exists():
        with open(gpath) as f:
            data["gate_stats"] = json.load(f)

    # per_subject_metrics.json
    spath = fold_dir / "per_subject_metrics.json"
    if spath.exists():
        with open(spath) as f:
            data["per_subject"] = json.load(f)

    # bootstrap_ci.json
    cpath = fold_dir / "bootstrap_ci.json"
    if cpath.exists():
        with open(cpath) as f:
            data["bootstrap_ci"] = json.load(f)

    # comparison_row.json
    rpath = fold_dir / "comparison_row.json"
    if rpath.exists():
        with open(rpath) as f:
            data["comparison_row"] = json.load(f)

    # training_history.csv
    hpath = fold_dir / "training_history.csv"
    if hpath.exists():
        data["history"] = pd.read_csv(hpath)

    return data


def generate_comparison_table(fold_data_list: list, output_dir: Path):
    """
    MLBispec Table 4 호환 비교표 생성.
    우리 결과 + MLBispec 기준값을 함께 표시.
    """
    # 우리 결과 집계
    metric_keys = ["A_Acc", "V_Acc", "A_F1", "V_F1", "A_Sens", "V_Sens",
                   "A_Spec", "V_Spec", "qacc", "f1_macro", "cccA", "cccV"]

    our_rows = []
    for i, fd in enumerate(fold_data_list, 1):
        if "comparison_row" in fd:
            row = fd["comparison_row"].copy()
            row["Study"] = f"VisionMER_V4_Fold{i}"
            our_rows.append(row)

    if our_rows:
        df_ours = pd.DataFrame(our_rows)

        # 평균 행 추가
        avg_row = {"Study": "VisionMER_V4 (Mean)"}
        for k in metric_keys:
            if k in df_ours.columns:
                vals = df_ours[k].dropna()
                if len(vals) > 0:
                    avg_row[k] = float(vals.mean())
                    avg_row[f"{k}_std"] = float(vals.std())
        our_rows.append(avg_row)

    # MLBispec 기준값 (논문 Table 4)
    mlbispec_row = {
        "Study": "MLBispec (Alhussein et al., 2025)",
        "A_Acc": 0.819, "V_Acc": 0.726,
        "A_F1": None, "V_F1": None,
        "A_Sens": None, "V_Sens": None,
        "A_Spec": None, "V_Spec": None,
        "qacc": None, "f1_macro": None,
        "cccA": None, "cccV": None,
        "note": "Speech-only, binary classification, LOSO"
    }
    our_rows.append(mlbispec_row)

    df = pd.DataFrame(our_rows)
    df.to_csv(output_dir / "comparison_table.csv", index=False)
    print(f"  ✅ comparison_table.csv ({len(df)} rows)")
    return df


def generate_cv_metrics_table(fold_data_list: list, output_dir: Path):
    """폴드별 전체 메트릭 테이블"""
    rows = []
    metric_keys = ["qacc", "f1_macro", "mse", "mseA", "mseV",
                   "pearA", "pearV", "cccA", "cccV", "ccc_avg",
                   "A_bin_acc", "V_bin_acc", "A_bin_f1", "V_bin_f1",
                   "A_bin_sens", "V_bin_sens", "A_bin_spec", "V_bin_spec"]

    for i, fd in enumerate(fold_data_list, 1):
        if "metrics" not in fd:
            continue
        val = fd["metrics"].get("val", {})
        row = {"fold": i, "best_epoch": fd["metrics"].get("best_epoch", -1)}
        for k in metric_keys:
            row[k] = val.get(k, None)
        rows.append(row)

    if rows:
        df = pd.DataFrame(rows)

        # 평균/표준편차 행
        avg = {"fold": "Mean", "best_epoch": "-"}
        std = {"fold": "Std", "best_epoch": "-"}
        for k in metric_keys:
            vals = df[k].dropna()
            if len(vals) > 0:
                avg[k] = float(vals.mean())
                std[k] = float(vals.std())
        df = pd.concat([df, pd.DataFrame([avg, std])], ignore_index=True)

        df.to_csv(output_dir / "cv_metrics_table.csv", index=False)
        print(f"  ✅ cv_metrics_table.csv ({len(df)} rows)")
        return df
    return None


def generate_confusion_matrix(fold_data_list: list, output_dir: Path):
    """전체 폴드 합산 confusion matrix (4-quadrant)"""
    from sklearn.metrics import confusion_matrix as cm_func

    all_true, all_pred = [], []
    for fd in fold_data_list:
        if "predictions" in fd:
            df = fd["predictions"]
            all_true.extend(df["true_q"].tolist())
            all_pred.extend(df["pred_q"].tolist())

    if all_true:
        cm = cm_func(all_true, all_pred, labels=[0, 1, 2, 3])
        labels = ["Q0(LA-LV)", "Q1(LA-HV)", "Q2(HA-LV)", "Q3(HA-HV)"]
        df_cm = pd.DataFrame(cm, index=[f"True_{l}" for l in labels],
                             columns=[f"Pred_{l}" for l in labels])
        df_cm.to_csv(output_dir / "confusion_matrix.csv")
        print(f"  ✅ confusion_matrix.csv (4x4)")

        # 정규화 버전
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(1)
        df_norm = pd.DataFrame(np.round(cm_norm, 3),
                               index=[f"True_{l}" for l in labels],
                               columns=[f"Pred_{l}" for l in labels])
        df_norm.to_csv(output_dir / "confusion_matrix_normalized.csv")
        return cm
    return None


def generate_gate_analysis(fold_data_list: list, output_dir: Path):
    """게이트 가중치 분석 테이블"""
    rows = []
    for i, fd in enumerate(fold_data_list, 1):
        if "gate_stats" not in fd:
            continue
        gs = fd["gate_stats"]
        for group, stats in gs.items():
            if isinstance(stats, dict) and "vid" in stats:
                rows.append({
                    "fold": i, "group": group,
                    "gate_vid": stats["vid"],
                    "gate_aud": stats["aud"],
                    "gate_bio": stats["bio"],
                    "n": stats.get("n", None),
                })

    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(output_dir / "gate_analysis.csv", index=False)
        print(f"  ✅ gate_analysis.csv ({len(df)} rows)")

        # 그룹별 평균
        summary = df.groupby("group")[["gate_vid", "gate_aud", "gate_bio"]].agg(["mean", "std"])
        summary.to_csv(output_dir / "gate_analysis_summary.csv")
        return df
    return None


def generate_per_subject_summary(fold_data_list: list, output_dir: Path):
    """참가자별 성능 요약"""
    all_subjects = {}
    for i, fd in enumerate(fold_data_list, 1):
        if "per_subject" not in fd:
            continue
        for pid, stats in fd["per_subject"].items():
            stats_with_fold = stats.copy()
            stats_with_fold["fold"] = i
            stats_with_fold["pid"] = int(pid)
            all_subjects[f"fold{i}_pid{pid}"] = stats_with_fold

    if all_subjects:
        df = pd.DataFrame(all_subjects.values())
        df = df.sort_values(["fold", "pid"]).reset_index(drop=True)
        df.to_csv(output_dir / "per_subject_summary.csv", index=False)
        print(f"  ✅ per_subject_summary.csv ({len(df)} rows)")
        return df
    return None


def generate_bootstrap_summary(fold_data_list: list, output_dir: Path):
    """부트스트랩 CI 요약"""
    rows = []
    for i, fd in enumerate(fold_data_list, 1):
        if "bootstrap_ci" not in fd:
            continue
        for metric, ci in fd["bootstrap_ci"].items():
            rows.append({
                "fold": i, "metric": metric,
                "mean": ci["mean"],
                "ci_low": ci["ci_low"],
                "ci_high": ci["ci_high"],
            })

    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(output_dir / "bootstrap_ci_summary.csv", index=False)
        print(f"  ✅ bootstrap_ci_summary.csv ({len(df)} rows)")

        # 메트릭별 평균 CI
        pivot = df.groupby("metric").agg({
            "mean": ["mean", "std"],
            "ci_low": "mean",
            "ci_high": "mean",
        })
        pivot.to_csv(output_dir / "bootstrap_ci_aggregated.csv")
        return df
    return None


def generate_paper_summary(fold_data_list: list, output_dir: Path):
    """논문 삽입용 최종 요약 JSON"""
    metric_keys = ["qacc", "f1_macro", "cccA", "cccV", "ccc_avg",
                   "A_bin_acc", "V_bin_acc", "A_bin_f1", "V_bin_f1",
                   "mse", "pearA", "pearV"]

    arrays = defaultdict(list)
    for fd in fold_data_list:
        if "metrics" not in fd:
            continue
        val = fd["metrics"].get("val", {})
        for k in metric_keys:
            if k in val and val[k] is not None:
                arrays[k].append(val[k])

    summary = {
        "model": "VisionMER_V4",
        "n_folds": len(fold_data_list),
        "results": {},
    }

    for k, vals in arrays.items():
        arr = np.array(vals)
        summary["results"][k] = {
            "mean": round(float(arr.mean()), 4),
            "std": round(float(arr.std()), 4),
            "per_fold": [round(float(v), 4) for v in arr],
        }

    # Gate 요약
    gate_summaries = []
    for fd in fold_data_list:
        if "gate_stats" in fd and "overall" in fd["gate_stats"]:
            gate_summaries.append(fd["gate_stats"]["overall"])

    if gate_summaries:
        summary["gate_weights"] = {
            "vid_mean": round(float(np.mean([g["vid"] for g in gate_summaries])), 4),
            "aud_mean": round(float(np.mean([g["aud"] for g in gate_summaries])), 4),
            "bio_mean": round(float(np.mean([g["bio"] for g in gate_summaries])), 4),
        }

    # MLBispec 비교
    if "A_bin_acc" in summary["results"]:
        summary["mlbispec_comparison"] = {
            "ours_A_bin_acc": summary["results"]["A_bin_acc"]["mean"],
            "ours_V_bin_acc": summary["results"]["V_bin_acc"]["mean"],
            "mlbispec_A_acc": 0.819,
            "mlbispec_V_acc": 0.726,
            "note": "Direct comparison with MLBispec Table 4 (binary High/Low)"
        }

    # 논문용 한줄 요약
    r = summary["results"]
    if "qacc" in r and "cccA" in r:
        summary["one_liner"] = (
            f"VisionMER_V4 achieved {r['qacc']['mean']*100:.1f}±{r['qacc']['std']*100:.1f}% "
            f"quadrant accuracy, CCC(A,V) = ({r['cccA']['mean']:.3f}, {r['cccV']['mean']:.3f}), "
            f"and binary accuracy A={r.get('A_bin_acc',{}).get('mean',0)*100:.1f}% / "
            f"V={r.get('V_bin_acc',{}).get('mean',0)*100:.1f}% across {len(fold_data_list)}-fold CV."
        )

    with open(output_dir / "paper_ready_summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"  ✅ paper_ready_summary.json")

    if "one_liner" in summary:
        print(f"\n  📝 One-liner: {summary['one_liner']}")

    return summary


def main():
    parser = argparse.ArgumentParser(description="VisionMER V4 — Paper Artifact Exporter")
    parser.add_argument("--ckpt_dir", type=str, default="./checkpoints_mm_v4")
    parser.add_argument("--output_dir", type=str, default=None)
    args = parser.parse_args()

    ckpt_dir = Path(args.ckpt_dir)
    output_dir = Path(args.output_dir) if args.output_dir else ckpt_dir / "paper_artifacts"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"{'='*60}")
    print(f"VisionMER V4 — Paper Artifact Exporter")
    print(f"{'='*60}")
    print(f"Input:  {ckpt_dir}")
    print(f"Output: {output_dir}")

    # 폴드 디렉토리 검색
    fold_dirs = sorted(ckpt_dir.glob("fold_*"))
    if not fold_dirs:
        print("❌ 폴드 디렉토리를 찾을 수 없습니다.")
        sys.exit(1)

    print(f"\n{len(fold_dirs)} folds found: {[d.name for d in fold_dirs]}")

    # 데이터 로드
    fold_data_list = []
    for fd in fold_dirs:
        data = load_fold_data(fd)
        fold_data_list.append(data)
        print(f"  {fd.name}: {list(data.keys())}")

    print(f"\n--- Generating artifacts ---")

    # 생성
    generate_comparison_table(fold_data_list, output_dir)
    generate_cv_metrics_table(fold_data_list, output_dir)
    generate_confusion_matrix(fold_data_list, output_dir)
    generate_gate_analysis(fold_data_list, output_dir)
    generate_per_subject_summary(fold_data_list, output_dir)
    generate_bootstrap_summary(fold_data_list, output_dir)
    generate_paper_summary(fold_data_list, output_dir)

    print(f"\n{'='*60}")
    print(f"✅ 완료! 모든 아티팩트: {output_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
