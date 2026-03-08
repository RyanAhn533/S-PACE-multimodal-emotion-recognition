# train_mm_v4.py
"""
VisionMER V4 — Binary Classification Training Script
=====================================================
선행연구 기반 결정:
  - K-EmoCon 사용 논문 전부 binary classification 사용
  - Binary: Low(1,2)=0, High(3,4,5)=1
  - Primary metric: Binary Accuracy, F1, UAR
  - Quadrant은 binary A×V 조합으로 자연스럽게 도출

Loss 구성:
  - Primary: Binary CE (class-weighted) for Arousal + Valence
  - Auxiliary: Quadrant CE (4-class, class-weighted)
  - Optional: MSE + CCC (regression, downweighted)

Usage:
  python train_mm_v4.py
  python train_mm_v4.py --no_regression  # regression loss 제거
"""

import argparse
import json
import random
import time
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.data.sampler import WeightedRandomSampler

from sklearn.model_selection import GroupKFold

from dataset_mm_v4 import KEmoconMultiModalDatasetV4, collate_mm_v4
from model_mm_v4 import VisionMER_V4
from metrics import (
    ccc_loss, ccc_torch, pearsonr_torch,
    compute_all_metrics, bootstrap_ci, generate_comparison_row,
    label_stats, baseline_majority, baseline_mean_pred,
)


# ═══════════════════════════════════════════
# Reproducibility
# ═══════════════════════════════════════════
def seed_all(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def set_module_trainable(m, trainable):
    for p in m.parameters():
        p.requires_grad = trainable


# ═══════════════════════════════════════════
# Evaluation — binary classification 중심
# ═══════════════════════════════════════════
@torch.no_grad()
def eval_epoch(model, loader, device):
    model.eval()
    all_pred, all_true = [], []
    all_bin_logits, all_bin_true = [], []
    all_qlogits = []

    for bio, aud, vid, fmask, y, y_bin, _pids, spk_ids, quality in loader:
        bio, aud, vid = bio.to(device), aud.to(device), vid.to(device)
        fmask, y = fmask.to(device), y.to(device)
        y_bin = y_bin.to(device)
        spk_ids = spk_ids.to(device)
        quality = quality.to(device)

        pred, qlogits, bin_logits = model(bio, aud, vid, face_mask=fmask,
                                           speaker_ids=spk_ids, quality=quality)
        all_pred.append(pred.cpu())
        all_true.append(y.cpu())
        all_qlogits.append(qlogits.cpu())
        if bin_logits is not None:
            all_bin_logits.append(bin_logits.cpu())
        all_bin_true.append(y_bin.cpu())

    pred = torch.cat(all_pred)
    true = torch.cat(all_true)
    qlogits = torch.cat(all_qlogits)
    bin_true = torch.cat(all_bin_true)

    # Compute metrics
    metrics = compute_all_metrics(pred, true, qlogits)

    # Binary metrics from direct binary head (not thresholded regression)
    if all_bin_logits:
        bin_logits = torch.cat(all_bin_logits)
        bin_pred_A = (bin_logits[:, 0] >= 0).long()
        bin_pred_V = (bin_logits[:, 1] >= 0).long()

        from sklearn.metrics import accuracy_score, f1_score
        metrics["A_bin_acc_direct"] = float(accuracy_score(bin_true[:, 0].numpy(), bin_pred_A.numpy()))
        metrics["V_bin_acc_direct"] = float(accuracy_score(bin_true[:, 1].numpy(), bin_pred_V.numpy()))
        metrics["A_bin_f1_direct"] = float(f1_score(bin_true[:, 0].numpy(), bin_pred_A.numpy(), average="binary", zero_division=0))
        metrics["V_bin_f1_direct"] = float(f1_score(bin_true[:, 1].numpy(), bin_pred_V.numpy(), average="binary", zero_division=0))

        # UAR (Unweighted Average Recall)
        from sklearn.metrics import recall_score
        metrics["A_uar"] = float(recall_score(bin_true[:, 0].numpy(), bin_pred_A.numpy(), average="macro", zero_division=0))
        metrics["V_uar"] = float(recall_score(bin_true[:, 1].numpy(), bin_pred_V.numpy(), average="macro", zero_division=0))

    return metrics


# ═══════════════════════════════════════════
# Full artifact collection
# ═══════════════════════════════════════════
@torch.no_grad()
def collect_full_artifacts(model, loader, device):
    model.eval()
    rows = []
    pooled_list, gate_list = [], []
    all_pred, all_true, all_qlogits = [], [], []
    all_bin_logits, all_bin_true = [], []

    for bio, aud, vid, fmask, y, y_bin, pids, spk_ids, quality in tqdm(loader, desc="Artifacts"):
        bio, aud, vid = bio.to(device), aud.to(device), vid.to(device)
        fmask, y = fmask.to(device), y.to(device)
        y_bin = y_bin.to(device)
        spk_ids = spk_ids.to(device)
        quality = quality.to(device)

        av_pred, q_logits, art = model(bio, aud, vid, face_mask=fmask,
                                        speaker_ids=spk_ids, quality=quality,
                                        return_artifacts=True)

        all_pred.append(av_pred.cpu())
        all_true.append(y.cpu())
        all_qlogits.append(q_logits.cpu())
        all_bin_true.append(y_bin.cpu())
        if art.get("bin_logits") is not None:
            all_bin_logits.append(art["bin_logits"].cpu())

        true_np = y.cpu().numpy()
        pred_np = av_pred.cpu().numpy()
        y_bin_np = y_bin.cpu().numpy()
        qp = q_logits.argmax(dim=1).cpu().numpy()
        gw = art["gate_weights"].cpu().numpy()

        pooled_list.append(art["pooled_feat"].cpu().numpy())
        gate_list.append(gw)

        bin_logit_np = art["bin_logits"].cpu().numpy() if art.get("bin_logits") is not None else None

        pids_np = pids.numpy()
        for i in range(len(pids_np)):
            row = {
                "pid": int(pids_np[i]),
                "true_A": float(true_np[i, 0]),
                "true_V": float(true_np[i, 1]),
                "pred_A": float(pred_np[i, 0]),
                "pred_V": float(pred_np[i, 1]),
                "true_A_bin": int(y_bin_np[i, 0]),
                "true_V_bin": int(y_bin_np[i, 1]),
                "pred_A_bin": int(bin_logit_np[i, 0] >= 0) if bin_logit_np is not None else 0,
                "pred_V_bin": int(bin_logit_np[i, 1] >= 0) if bin_logit_np is not None else 0,
                "true_q": int(y_bin_np[i, 0] * 2 + y_bin_np[i, 1]),
                "pred_q": int(qp[i]),
                "gate_vid_mean": float(gw[i, :, 0].mean()),
                "gate_aud_mean": float(gw[i, :, 1].mean()),
                "gate_bio_mean": float(gw[i, :, 2].mean()),
            }
            rows.append(row)

    pred_all = torch.cat(all_pred)
    true_all = torch.cat(all_true)
    qlogits_all = torch.cat(all_qlogits)
    bin_true_all = torch.cat(all_bin_true)

    full_metrics = compute_all_metrics(pred_all, true_all, qlogits_all)

    # Direct binary metrics
    if all_bin_logits:
        bin_logits_all = torch.cat(all_bin_logits)
        from sklearn.metrics import accuracy_score, f1_score, recall_score
        for dim, name in [(0, "A"), (1, "V")]:
            bp = (bin_logits_all[:, dim] >= 0).long().numpy()
            bt = bin_true_all[:, dim].numpy()
            full_metrics[f"{name}_bin_acc_direct"] = float(accuracy_score(bt, bp))
            full_metrics[f"{name}_bin_f1_direct"] = float(f1_score(bt, bp, average="binary", zero_division=0))
            full_metrics[f"{name}_uar"] = float(recall_score(bt, bp, average="macro", zero_division=0))

    # Gate stats
    gate_all = np.concatenate(gate_list, axis=0)
    gate_stats = {
        "overall": {
            "vid": float(gate_all[:, :, 0].mean()),
            "aud": float(gate_all[:, :, 1].mean()),
            "bio": float(gate_all[:, :, 2].mean()),
        },
    }

    # Bootstrap CI
    ci = bootstrap_ci(
        pred_all.numpy(), true_all.numpy(), qlogits_all.numpy(),
        n_bootstrap=500, seed=42,
    )

    # Per-subject
    df_pred = pd.DataFrame(rows)
    per_subject = {}
    for pid in sorted(df_pred["pid"].unique()):
        sub = df_pred[df_pred["pid"] == pid]
        per_subject[str(pid)] = {
            "n": len(sub),
            "A_bin_acc": float((sub["true_A_bin"] == sub["pred_A_bin"]).mean()),
            "V_bin_acc": float((sub["true_V_bin"] == sub["pred_V_bin"]).mean()),
            "qacc": float((sub["true_q"] == sub["pred_q"]).mean()),
            "gate_vid": float(sub["gate_vid_mean"].mean()),
            "gate_aud": float(sub["gate_aud_mean"].mean()),
            "gate_bio": float(sub["gate_bio_mean"].mean()),
        }

    return {
        "df_pred": df_pred,
        "metrics": full_metrics,
        "gate_weights": gate_all,
        "gate_stats": gate_stats,
        "pooled_feat": np.concatenate(pooled_list, axis=0),
        "per_subject": per_subject,
        "bootstrap_ci": ci,
        "comparison_row": generate_comparison_row(full_metrics, "VisionMER_V4"),
    }


# ═══════════════════════════════════════════
# Train one fold
# ═══════════════════════════════════════════
def train_one_fold(fold_idx, train_df, val_df, base_dir, out_dir, device, args):
    fold_dir = out_dir / f"fold_{fold_idx:02d}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    label_stats(train_df, f"Fold{fold_idx} TRAIN")
    label_stats(val_df, f"Fold{fold_idx} VAL")

    # ── Datasets ──
    train_ds = KEmoconMultiModalDatasetV4(train_df, base_dir=base_dir, num_frames=args.num_frames)
    val_ds = KEmoconMultiModalDatasetV4(val_df, base_dir=base_dir, num_frames=args.num_frames)

    # ── Class weights for binary labels ──
    # Arousal binary distribution
    a_counts = np.bincount(train_df["label_A_binary"].astype(int).values, minlength=2).astype(float)
    a_counts = np.maximum(a_counts, 1.0)
    a_pos_weight = torch.tensor([a_counts[0] / a_counts[1]], device=device)

    # Valence binary distribution (very imbalanced: 5% vs 95%)
    v_counts = np.bincount(train_df["label_V_binary"].astype(int).values, minlength=2).astype(float)
    v_counts = np.maximum(v_counts, 1.0)
    v_pos_weight = torch.tensor([v_counts[0] / v_counts[1]], device=device)

    print(f"[Fold{fold_idx}] A pos_weight={a_pos_weight.item():.2f}, V pos_weight={v_pos_weight.item():.2f}")

    # ── Weighted sampler (Arousal binary 기준) ──
    a_train = train_df["label_A_binary"].astype(int).values
    inv_a = 1.0 / np.maximum(np.bincount(a_train, minlength=2).astype(float), 1.0)
    sample_w = inv_a[a_train]
    sampler = WeightedRandomSampler(torch.tensor(sample_w, dtype=torch.double), len(sample_w), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler,
                              num_workers=2, pin_memory=True, persistent_workers=True,
                              collate_fn=collate_mm_v4)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=2, pin_memory=True, persistent_workers=True,
                            collate_fn=collate_mm_v4)

    # ── Model ──
    model = VisionMER_V4(
        d_model=args.d_model, nhead=args.nhead, num_frames=args.num_frames,
        window_size=args.window_size, enc_depth=tuple(args.enc_depth),
        num_latents=args.num_latents, fusion_depth=args.fusion_depth,
        dropout=args.dropout, ast_model_name=args.ast_model_name,
        freeze_ast=args.freeze_ast, gate_temperature=args.gate_tau_start,
        use_polar_head=args.use_polar_head,
        use_binary_head=True,  # 항상 binary head 사용
    ).to(device)

    # Freeze backbones initially
    set_module_trainable(model.bio_enc.backbone, False)
    set_module_trainable(model.vid_enc.backbone, False)

    # ── Quadrant CE (4-class, class-weighted) ──
    q_labels = train_df["label_A_binary"].astype(int).values * 2 + train_df["label_V_binary"].astype(int).values
    q_counts = np.maximum(np.bincount(q_labels, minlength=4).astype(float), 1.0)
    q_weights = torch.tensor(1.0 / q_counts, dtype=torch.float32, device=device)
    q_weights = q_weights / q_weights.sum() * 4  # normalize
    crit_q = nn.CrossEntropyLoss(weight=q_weights, label_smoothing=args.label_smoothing)

    # ── Optimizer ──
    opt = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.01)

    accum_steps = args.grad_accum
    history = []
    best = {"score": -1e9, "epoch": -1, "val": None}

    for ep in range(1, args.epochs + 1):
        # ── Gate temperature annealing ──
        if args.gate_tau_start != args.gate_tau_end:
            frac = (ep - 1) / max(args.epochs - 1, 1)
            tau = args.gate_tau_start + (args.gate_tau_end - args.gate_tau_start) * frac
            model.set_gate_temperature(tau)
        else:
            tau = args.gate_tau_start

        # ── Unfreeze AST ──
        if args.freeze_ast and ep == args.unfreeze_ast_epoch:
            print(f"[Fold{fold_idx}] Unfreezing AST at epoch {ep}")
            model.aud_enc.set_finetune(True)
            opt = torch.optim.AdamW(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=args.lr * 0.1, weight_decay=args.weight_decay,
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=args.epochs - ep + 1, eta_min=args.lr * 0.001)

        # ── Unfreeze vid/bio backbones ──
        if ep == args.unfreeze_backbone_epoch:
            print(f"[Fold{fold_idx}] Unfreezing vid/bio backbones at epoch {ep}")
            set_module_trainable(model.bio_enc.backbone, True)
            set_module_trainable(model.vid_enc.backbone, True)
            opt = torch.optim.AdamW(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=args.lr * 0.5, weight_decay=args.weight_decay,
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=args.epochs - ep + 1, eta_min=args.lr * 0.01)

        # ── Train ──
        model.train()
        loss_sum, n = 0.0, 0
        opt.zero_grad(set_to_none=True)

        for step, (bio, aud, vid, fmask, y, y_bin, _pids, spk_ids, quality) in enumerate(
            tqdm(train_loader, desc=f"Fold{fold_idx} Ep{ep}")
        ):
            bio = bio.to(device, non_blocking=True)
            aud = aud.to(device, non_blocking=True)
            vid = vid.to(device, non_blocking=True)
            fmask = fmask.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            y_bin = y_bin.to(device, non_blocking=True)
            spk_ids = spk_ids.to(device, non_blocking=True)
            quality = quality.to(device, non_blocking=True)

            av_pred, q_logits, bin_logits = model(
                bio, aud, vid, face_mask=fmask,
                speaker_ids=spk_ids, quality=quality,
            )

            # ── Primary: Binary CE (class-weighted, label smoothing) ──
            ls = args.label_smoothing
            target_a = y_bin[:, 0].float() * (1 - ls) + ls * 0.5
            target_v = y_bin[:, 1].float() * (1 - ls) + ls * 0.5
            l_bin_A = F.binary_cross_entropy_with_logits(
                bin_logits[:, 0], target_a, pos_weight=a_pos_weight)
            l_bin_V = F.binary_cross_entropy_with_logits(
                bin_logits[:, 1], target_v, pos_weight=v_pos_weight)
            l_bin = 0.5 * (l_bin_A + l_bin_V)

            # ── Auxiliary: Quadrant CE ──
            q_true = y_bin[:, 0] * 2 + y_bin[:, 1]  # binary 기반 quadrant
            l_quad = crit_q(q_logits, q_true)

            # ── Total loss ──
            loss = args.alpha * l_bin + args.beta * l_quad

            # Optional regression loss
            if args.use_regression:
                l_reg = F.mse_loss(av_pred, y)
                l_ccc = 0.5 * (ccc_loss(av_pred[:, 0], y[:, 0]) + ccc_loss(av_pred[:, 1], y[:, 1]))
                loss = loss + args.gamma * l_reg + args.delta * l_ccc

            # Gradient accumulation
            loss = loss / accum_steps
            loss.backward()

            if (step + 1) % accum_steps == 0 or (step + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)

            bs = y.size(0)
            loss_sum += loss.item() * accum_steps * bs
            n += bs

        scheduler.step()
        train_loss = loss_sum / max(n, 1)

        # ── Validate ──
        val = eval_epoch(model, val_loader, device)

        # Composite score: Binary 중심
        a_acc = val.get("A_bin_acc_direct", val.get("A_bin_acc", 0))
        v_acc = val.get("V_bin_acc_direct", val.get("V_bin_acc", 0))
        a_f1 = val.get("A_bin_f1_direct", val.get("A_bin_f1", 0))
        v_f1 = val.get("V_bin_f1_direct", val.get("V_bin_f1", 0))
        a_uar = val.get("A_uar", a_acc)
        v_uar = val.get("V_uar", v_acc)

        # Score: UAR 중심 (class imbalance에 강건)
        score = 0.4 * a_uar + 0.2 * v_uar + 0.2 * a_f1 + 0.1 * v_f1 + 0.1 * val.get("qacc", 0)

        ep_record = {
            "epoch": ep, "gate_tau": tau,
            "lr": scheduler.get_last_lr()[0],
            "train_loss": train_loss,
            **{f"val_{k}": v for k, v in val.items() if isinstance(v, (int, float))},
            "score": score,
        }
        history.append(ep_record)

        print(
            f"[Fold{fold_idx}][Ep{ep:02d}] loss={train_loss:.4f} | "
            f"A_acc={a_acc*100:.1f}% A_f1={a_f1:.3f} A_uar={a_uar:.3f} | "
            f"V_acc={v_acc*100:.1f}% V_f1={v_f1:.3f} V_uar={v_uar:.3f} | "
            f"qacc={val.get('qacc', 0)*100:.1f}% | score={score:.4f}"
        )

        # ── Best model ──
        if score > best["score"]:
            best = {"score": score, "epoch": ep, "val": val}

            torch.save({
                "fold": fold_idx, "epoch": ep, "score": score,
                "model_state": model.state_dict(),
                "val": val, "args": vars(args),
            }, fold_dir / "best_model.pt")

            # Full artifacts
            arts = collect_full_artifacts(model, val_loader, device)
            arts["df_pred"].to_csv(fold_dir / "predictions.csv", index=False)
            np.save(fold_dir / "gate_weights.npy", arts["gate_weights"])
            np.save(fold_dir / "pooled_feat.npy", arts["pooled_feat"])

            for fname, data in [
                ("gate_stats.json", arts["gate_stats"]),
                ("per_subject_metrics.json", arts["per_subject"]),
                ("bootstrap_ci.json", arts["bootstrap_ci"]),
                ("comparison_row.json", arts["comparison_row"]),
            ]:
                with open(fold_dir / fname, "w") as f:
                    json.dump(data, f, indent=2, ensure_ascii=False)

            metrics_out = {
                "fold": fold_idx, "best_epoch": ep,
                "val": val,
                "gate_summary": arts["gate_stats"],
                "bootstrap_ci": arts["bootstrap_ci"],
                "comparison_row": arts["comparison_row"],
            }
            with open(fold_dir / "metrics.json", "w") as f:
                json.dump(metrics_out, f, indent=2, ensure_ascii=False)

            print(f"  -> best score={score:.4f} (ep={ep})")

    pd.DataFrame(history).to_csv(fold_dir / "training_history.csv", index=False)
    return best


# ═══════════════════════════════════════════
# Main
# ═══════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="VisionMER V4 Training — Binary Classification")

    parser.add_argument("--base_dir", type=str, default="/home/jy/260210/precessed_data")
    parser.add_argument("--index_csv", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default="./checkpoints_mm_v4")

    # Training
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--n_folds", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--grad_accum", type=int, default=4)

    # Architecture
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--num_frames", type=int, default=16)
    parser.add_argument("--window_size", type=int, default=4)
    parser.add_argument("--enc_depth", type=int, nargs=3, default=[2, 2, 2])
    parser.add_argument("--num_latents", type=int, default=32)
    parser.add_argument("--fusion_depth", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)

    # AST
    parser.add_argument("--ast_model_name", type=str, default="MIT/ast-finetuned-audioset-10-10-0.4593")
    parser.add_argument("--freeze_ast", action="store_true", default=True)
    parser.add_argument("--no_freeze_ast", action="store_true")
    parser.add_argument("--unfreeze_ast_epoch", type=int, default=6)
    parser.add_argument("--unfreeze_backbone_epoch", type=int, default=8)

    # Gate
    parser.add_argument("--gate_tau_start", type=float, default=2.0)
    parser.add_argument("--gate_tau_end", type=float, default=1.0)

    # Loss weights (binary classification 중심)
    parser.add_argument("--alpha", type=float, default=0.70, help="Binary CE weight (primary)")
    parser.add_argument("--beta", type=float, default=0.30, help="Quadrant CE weight (auxiliary)")
    parser.add_argument("--gamma", type=float, default=0.05, help="MSE weight (optional regression)")
    parser.add_argument("--delta", type=float, default=0.05, help="CCC weight (optional regression)")
    parser.add_argument("--label_smoothing", type=float, default=0.0, help="Label smoothing for CE/BCE")

    # Heads
    parser.add_argument("--use_polar_head", action="store_true", default=False)
    parser.add_argument("--use_regression", action="store_true", default=False,
                        help="Include MSE+CCC regression loss")

    args = parser.parse_args()

    if args.no_freeze_ast:
        args.freeze_ast = False
    if args.index_csv is None:
        args.index_csv = f"{args.base_dir}/segments_index.csv"

    seed_all(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"{'=' * 60}")
    print(f"VisionMER V4 — Binary Classification Training")
    print(f"{'=' * 60}")
    print(f"DEVICE: {device}")
    print(f"Loss: α={args.alpha}(BinCE) + β={args.beta}(QuadCE)", end="")
    if args.use_regression:
        print(f" + γ={args.gamma}(MSE) + δ={args.delta}(CCC)")
    else:
        print()
    print(f"Grad accum: {args.grad_accum} → effective batch={args.batch_size * args.grad_accum}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "experiment_config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    df = pd.read_csv(args.index_csv)
    for col in ["has_bio_img", "has_audio_mel", "has_video_face"]:
        if col in df.columns:
            df = df[df[col] == 1]
    df = df.dropna(subset=["label_ext_A_norm", "label_ext_V_norm"]).reset_index(drop=True)

    # Binary labels 확인/생성
    if "label_A_binary" not in df.columns:
        df["label_A_binary"] = (df["label_ext_A"] >= 3).astype(int)
    if "label_V_binary" not in df.columns:
        df["label_V_binary"] = (df["label_ext_V"] >= 3).astype(int)

    print(f"Total samples: {len(df)}")
    print(f"A binary: {dict(df['label_A_binary'].value_counts().sort_index())}")
    print(f"V binary: {dict(df['label_V_binary'].value_counts().sort_index())}")

    # ── GroupKFold: pair_id 기반 (대화 쌍 단위 분리) ──
    if "pair_id" in df.columns:
        groups = df["pair_id"].astype(int).to_numpy()
        print(f"GroupKFold by pair_id ({df['pair_id'].nunique()} groups)")
    else:
        groups = df["pid"].astype(int).to_numpy()
        print(f"GroupKFold by pid ({df['pid'].nunique()} groups)")

    gkf = GroupKFold(n_splits=args.n_folds)

    all_results = []
    t_start = time.time()

    for fold_idx, (tr_idx, va_idx) in enumerate(gkf.split(df, groups=groups), start=1):
        train_df = df.iloc[tr_idx].reset_index(drop=True)
        val_df = df.iloc[va_idx].reset_index(drop=True)

        print(f"\n{'=' * 20} Fold {fold_idx}/{args.n_folds} {'=' * 20}")
        print(f"train_pids: {sorted(train_df['pid'].unique().tolist())} ({len(train_df)} samples)")
        print(f"val_pids:   {sorted(val_df['pid'].unique().tolist())} ({len(val_df)} samples)")

        # 대화 쌍 분리 확인
        if "pair_id" in train_df.columns:
            tr_pairs = set(train_df["pair_id"].unique())
            va_pairs = set(val_df["pair_id"].unique())
            pair_overlap = tr_pairs & va_pairs
            if pair_overlap:
                print(f"  WARNING: pair overlap: {pair_overlap}")
            else:
                print(f"  pair separation OK")

        best = train_one_fold(fold_idx, train_df, val_df, args.base_dir, out_dir, device, args)
        all_results.append(best)

    elapsed = time.time() - t_start

    # ═══════════════════════════════════════
    # CV Summary
    # ═══════════════════════════════════════
    print(f"\n{'=' * 60}")
    print(f"CV SUMMARY — VisionMER V4 (Binary Classification)")
    print(f"{'=' * 60}")

    metrics_arrays = defaultdict(list)
    metric_keys = [
        "A_bin_acc_direct", "V_bin_acc_direct",
        "A_bin_f1_direct", "V_bin_f1_direct",
        "A_uar", "V_uar",
        "qacc", "f1_macro",
        "cccA", "cccV",
    ]

    for i, r in enumerate(all_results, 1):
        v = r["val"]
        for k in metric_keys:
            if k in v:
                metrics_arrays[k].append(v[k])
        a_acc = v.get("A_bin_acc_direct", v.get("A_bin_acc", 0))
        v_acc = v.get("V_bin_acc_direct", v.get("V_bin_acc", 0))
        a_uar = v.get("A_uar", 0)
        v_uar = v.get("V_uar", 0)
        print(
            f"Fold{i}: ep={r['epoch']:02d} | "
            f"A_acc={a_acc*100:.1f}% A_uar={a_uar:.3f} | "
            f"V_acc={v_acc*100:.1f}% V_uar={v_uar:.3f} | "
            f"qacc={v.get('qacc', 0)*100:.1f}%"
        )

    summary = {"model": "VisionMER_V4_binary", "n_folds": args.n_folds, "elapsed_sec": elapsed}
    for k, arr in metrics_arrays.items():
        arr = np.array(arr)
        summary[k] = {"mean": float(arr.mean()), "std": float(arr.std()),
                       "per_fold": [float(x) for x in arr]}
    summary["config"] = vars(args)

    with open(out_dir / "cv_summary.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\nMean±Std:")
    for k in metric_keys:
        if k in metrics_arrays:
            arr = np.array(metrics_arrays[k])
            if "acc" in k or "uar" in k:
                print(f"  {k}: {arr.mean()*100:.2f}±{arr.std()*100:.2f}%")
            else:
                print(f"  {k}: {arr.mean():.4f}±{arr.std():.4f}")

    print(f"\nTotal time: {elapsed / 60:.1f} min")
    print(f"Results saved to: {out_dir}")


if __name__ == "__main__":
    import torch.multiprocessing as mp
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    main()
