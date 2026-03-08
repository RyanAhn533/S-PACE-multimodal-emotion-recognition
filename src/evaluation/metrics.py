# metrics.py
"""
VisionMER V4 — Unified Metrics Module
======================================
All metrics in one place for reproducibility.

Includes:
  - Regression: MSE, Pearson, CCC (per dimension + avg)
  - Classification: 4-quadrant accuracy, macro-F1, per-class F1
  - Binary: A_bin / V_bin accuracy & F1 (threshold switchable)
  - Bootstrap CI for all metrics
  - MLBispec-comparable table generation
"""

import numpy as np
import torch
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    f1_score,
    accuracy_score,
)


# ═══════════════════════════════════════════
# Core metrics (torch-based)
# ═══════════════════════════════════════════

def pearsonr_torch(x, y, eps=1e-8):
    x, y = x.detach().cpu().float(), y.detach().cpu().float()
    vx, vy = x - x.mean(), y - y.mean()
    return float((vx * vy).mean() / (vx.std(unbiased=False) * vy.std(unbiased=False) + eps))


def ccc_torch(x, y, eps=1e-8):
    x, y = x.detach().cpu().float(), y.detach().cpu().float()
    mx, my = x.mean(), y.mean()
    vx, vy = x.var(unbiased=False), y.var(unbiased=False)
    cov = ((x - mx) * (y - my)).mean()
    return float((2 * cov) / (vx + vy + (mx - my) ** 2 + eps))


def ccc_loss(pred, true, eps=1e-8):
    """Differentiable CCC loss: 1 - CCC"""
    mx, my = pred.mean(), true.mean()
    vx, vy = pred.var(unbiased=False), true.var(unbiased=False)
    cov = ((pred - mx) * (true - my)).mean()
    return 1.0 - (2 * cov) / (vx + vy + (mx - my) ** 2 + eps)


def quadrant_from_av(av: torch.Tensor) -> torch.Tensor:
    """(A>=0)*2 + (V>=0) → Q0..Q3"""
    return (av[:, 0] >= 0).long() * 2 + (av[:, 1] >= 0).long()


# ═══════════════════════════════════════════
# Binary metrics (for MLBispec-comparable table)
# ═══════════════════════════════════════════

def binary_from_continuous(values: np.ndarray, threshold: float = 0.0) -> np.ndarray:
    """
    values >= threshold → 1 (High), else → 0 (Low)
    threshold=0.0 → normalized labels (yours)
    threshold=2.5 → raw 1-5 scale (MLBispec)
    """
    return (values >= threshold).astype(int)


def compute_binary_metrics(true_A, true_V, pred_A, pred_V, threshold=0.0):
    """
    Compute binary (High/Low) metrics for both A and V.
    Returns dict with acc, f1, sens, spec for each.
    """
    results = {}
    for name, true, pred in [("A", true_A, pred_A), ("V", true_V, pred_V)]:
        t_bin = binary_from_continuous(true, threshold)
        p_bin = binary_from_continuous(pred, threshold)

        acc = accuracy_score(t_bin, p_bin)
        f1 = f1_score(t_bin, p_bin, average="binary", zero_division=0)

        # sensitivity (recall of class 1) and specificity (recall of class 0)
        cm = confusion_matrix(t_bin, p_bin, labels=[0, 1])
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            sens = tp / max(tp + fn, 1)
            spec = tn / max(tn + fp, 1)
        else:
            sens, spec = 0.0, 0.0

        results[f"{name}_bin_acc"] = float(acc)
        results[f"{name}_bin_f1"] = float(f1)
        results[f"{name}_bin_sens"] = float(sens)
        results[f"{name}_bin_spec"] = float(spec)

    return results


# ═══════════════════════════════════════════
# Full evaluation (all metrics at once)
# ═══════════════════════════════════════════

def compute_all_metrics(
    pred: torch.Tensor,      # (N, 2) — continuous A, V
    true: torch.Tensor,      # (N, 2)
    q_logits: torch.Tensor,  # (N, 4) — quadrant logits
    bin_threshold: float = 0.0,
) -> dict:
    """
    One-stop shop for ALL metrics.
    Returns a flat dict.
    """
    q_true = quadrant_from_av(true)
    q_pred = q_logits.argmax(dim=1)

    # --- Regression ---
    mseA = float(((pred[:, 0] - true[:, 0]) ** 2).mean())
    mseV = float(((pred[:, 1] - true[:, 1]) ** 2).mean())

    result = {
        "mse": 0.5 * (mseA + mseV),
        "mseA": mseA,
        "mseV": mseV,
        "pearA": pearsonr_torch(pred[:, 0], true[:, 0]),
        "pearV": pearsonr_torch(pred[:, 1], true[:, 1]),
        "cccA": ccc_torch(pred[:, 0], true[:, 0]),
        "cccV": ccc_torch(pred[:, 1], true[:, 1]),
    }
    result["ccc_avg"] = 0.5 * (result["cccA"] + result["cccV"])

    # --- Quadrant classification ---
    q_true_np = q_true.numpy()
    q_pred_np = q_pred.numpy()
    result["qacc"] = float((q_pred == q_true).float().mean())
    result["f1_macro"] = float(f1_score(q_true_np, q_pred_np, average="macro", zero_division=0))
    result["f1_per_class"] = f1_score(q_true_np, q_pred_np, average=None, zero_division=0).tolist()

    # --- Binary (MLBispec-comparable) ---
    true_np = true.numpy()
    pred_np = pred.numpy()
    bin_metrics = compute_binary_metrics(
        true_np[:, 0], true_np[:, 1],
        pred_np[:, 0], pred_np[:, 1],
        threshold=bin_threshold,
    )
    result.update(bin_metrics)

    return result


# ═══════════════════════════════════════════
# Bootstrap CI
# ═══════════════════════════════════════════

def bootstrap_ci(
    pred: np.ndarray,
    true: np.ndarray,
    q_logits: np.ndarray,
    n_bootstrap: int = 1000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> dict:
    """
    Bootstrap confidence intervals for key metrics.
    Returns dict of {metric: {"mean": ..., "ci_low": ..., "ci_high": ...}}
    """
    rng = np.random.RandomState(seed)
    N = len(pred)
    alpha = 1 - ci_level

    metric_samples = {
        "cccA": [], "cccV": [], "qacc": [], "f1_macro": [],
        "A_bin_acc": [], "V_bin_acc": [],
    }

    pred_t = torch.from_numpy(pred).float()
    true_t = torch.from_numpy(true).float()
    q_logits_t = torch.from_numpy(q_logits).float()

    for _ in range(n_bootstrap):
        idx = rng.choice(N, N, replace=True)
        p, t, q = pred_t[idx], true_t[idx], q_logits_t[idx]
        m = compute_all_metrics(p, t, q)
        for k in metric_samples:
            metric_samples[k].append(m[k])

    result = {}
    for k, samples in metric_samples.items():
        arr = np.array(samples)
        result[k] = {
            "mean": float(arr.mean()),
            "ci_low": float(np.percentile(arr, 100 * alpha / 2)),
            "ci_high": float(np.percentile(arr, 100 * (1 - alpha / 2))),
        }

    return result


# ═══════════════════════════════════════════
# Comparison table generator
# ═══════════════════════════════════════════

def generate_comparison_row(metrics: dict, model_name: str = "VisionMER_V4") -> dict:
    """
    Generate a row compatible with MLBispec Table 4 format.
    """
    return {
        "Study": model_name,
        "A_Acc": metrics.get("A_bin_acc", None),
        "V_Acc": metrics.get("V_bin_acc", None),
        "A_F1": metrics.get("A_bin_f1", None),
        "V_F1": metrics.get("V_bin_f1", None),
        "A_Sens": metrics.get("A_bin_sens", None),
        "V_Sens": metrics.get("V_bin_sens", None),
        "A_Spec": metrics.get("A_bin_spec", None),
        "V_Spec": metrics.get("V_bin_spec", None),
        # Additional (ours)
        "qacc": metrics.get("qacc", None),
        "f1_macro": metrics.get("f1_macro", None),
        "cccA": metrics.get("cccA", None),
        "cccV": metrics.get("cccV", None),
        "pearA": metrics.get("pearA", None),
        "pearV": metrics.get("pearV", None),
    }


# ═══════════════════════════════════════════
# Utility for label stats
# ═══════════════════════════════════════════

def label_stats(df, name):
    import pandas as pd
    A = df["label_ext_A_norm"].astype(float).to_numpy()
    V = df["label_ext_V_norm"].astype(float).to_numpy()
    q = (A >= 0).astype(int) * 2 + (V >= 0).astype(int)
    q_hist = np.bincount(q, minlength=4) / max(len(q), 1)
    print(f"[{name}] n={len(df)} | A={A.mean():.3f}±{A.std():.3f} | V={V.mean():.3f}±{V.std():.3f} | q={q_hist}")


def quadrant_from_df(df):
    A = df["label_ext_A_norm"].astype(float).to_numpy()
    V = df["label_ext_V_norm"].astype(float).to_numpy()
    return (A >= 0).astype(int) * 2 + (V >= 0).astype(int)


def baseline_majority(train_df, val_df):
    q_tr = quadrant_from_df(train_df)
    q_va = quadrant_from_df(val_df)
    maj = int(np.bincount(q_tr, minlength=4).argmax())
    return maj, float((q_va == maj).mean())


def baseline_mean_pred(train_df, val_df):
    muA = float(train_df["label_ext_A_norm"].mean())
    muV = float(train_df["label_ext_V_norm"].mean())
    trueA = torch.tensor(val_df["label_ext_A_norm"].astype(float).to_numpy())
    trueV = torch.tensor(val_df["label_ext_V_norm"].astype(float).to_numpy())
    return {
        "mse": float(0.5 * (((torch.full_like(trueA, muA) - trueA) ** 2).mean() +
                             ((torch.full_like(trueV, muV) - trueV) ** 2).mean())),
        "cccA": ccc_torch(torch.full_like(trueA, muA), trueA),
        "cccV": ccc_torch(torch.full_like(trueV, muV), trueV),
    }
