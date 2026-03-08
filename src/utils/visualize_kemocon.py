"""
Paper-ready visualizations for SGMT K-EmoCon experiments.
- t-SNE of learned representations
- Training curves comparison
- Gate weight distributions
- Confusion matrices
"""

import argparse
import numpy as np
import pandas as pd
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GroupKFold

from dataset_mm_v4 import KEmoconMultiModalDatasetV4, collate_mm_v4
from model_mm_v4 import VisionMER_V4


def load_model_from_checkpoint(ckpt_path, device):
    """Load model from checkpoint."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    a = ckpt.get('args', {})
    model = VisionMER_V4(
        d_model=a.get('d_model', 128),
        nhead=a.get('nhead', 4),
        num_frames=a.get('num_frames', 16),
        window_size=a.get('window_size', 4),
        enc_depth=tuple(a.get('enc_depth', [2, 2, 2])),
        num_latents=a.get('num_latents', 32),
        fusion_depth=a.get('fusion_depth', 2),
        dropout=a.get('dropout', 0.2),
        ast_model_name=a.get('ast_model_name', 'MIT/ast-finetuned-audioset-10-10-0.4593'),
        freeze_ast=False,
        use_polar_head=False,
        use_binary_head=True,
    ).to(device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    return model


def extract_and_predict(model, loader, device):
    """Extract predictions, features, and gate weights."""
    model.eval()
    feats, gates = [], []
    all_pred_a, all_pred_v, all_true_a, all_true_v = [], [], [], []

    with torch.no_grad():
        for batch in loader:
            bio, aud, vid, fmask, y, y_bin, pid, spk_ids, quality = batch
            bio, aud, vid = bio.to(device), aud.to(device), vid.to(device)
            fmask = fmask.to(device)
            spk_ids = spk_ids.to(device)
            quality = quality.to(device)

            _, _, artifacts = model(
                bio, aud, vid, face_mask=fmask,
                speaker_ids=spk_ids, quality=quality,
                return_artifacts=True,
            )
            feats.append(artifacts['pooled_feat'].cpu().numpy())
            gates.append(artifacts['gate_weights'].mean(dim=1).cpu().numpy())

            _, q_logits, bin_logits = model(
                bio, aud, vid, face_mask=fmask,
                speaker_ids=spk_ids, quality=quality,
            )
            all_pred_a.append((bin_logits[:, 0] > 0).long().cpu())
            all_pred_v.append((bin_logits[:, 1] > 0).long().cpu())
            all_true_a.append(y_bin[:, 0])
            all_true_v.append(y_bin[:, 1])

    return {
        'feats': np.concatenate(feats),
        'gates': np.concatenate(gates),
        'pred_a': torch.cat(all_pred_a).numpy(),
        'pred_v': torch.cat(all_pred_v).numpy(),
        'true_a': torch.cat(all_true_a).numpy(),
        'true_v': torch.cat(all_true_v).numpy(),
    }


def plot_tsne(feats, labels_a, labels_v, save_path, title='t-SNE'):
    """t-SNE with quadrant coloring."""
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, max_iter=1000)
    emb = tsne.fit_transform(feats)

    quadrants = labels_a * 2 + labels_v
    q_names = ['LA-LV', 'LA-HV', 'HA-LV', 'HA-HV']
    colors = ['#2196F3', '#4CAF50', '#FF9800', '#F44336']

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for q in range(4):
        mask = quadrants == q
        axes[0].scatter(emb[mask, 0], emb[mask, 1], c=colors[q], label=q_names[q],
                       alpha=0.6, s=15, edgecolors='none')
    axes[0].legend(fontsize=9, loc='best')
    axes[0].set_title(f'{title} — Quadrant', fontsize=12)
    axes[0].set_xticks([]); axes[0].set_yticks([])

    for a, name, col in [(0, 'Low-A', '#2196F3'), (1, 'High-A', '#F44336')]:
        mask = labels_a == a
        axes[1].scatter(emb[mask, 0], emb[mask, 1], c=col, label=name,
                       alpha=0.6, s=15, edgecolors='none')
    axes[1].legend(fontsize=9, loc='best')
    axes[1].set_title(f'{title} — Arousal', fontsize=12)
    axes[1].set_xticks([]); axes[1].set_yticks([])

    for v, name, col in [(0, 'Low-V', '#FF9800'), (1, 'High-V', '#4CAF50')]:
        mask = labels_v == v
        axes[2].scatter(emb[mask, 0], emb[mask, 1], c=col, label=name,
                       alpha=0.6, s=15, edgecolors='none')
    axes[2].legend(fontsize=9, loc='best')
    axes[2].set_title(f'{title} — Valence', fontsize=12)
    axes[2].set_xticks([]); axes[2].set_yticks([])

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f'  t-SNE saved: {save_path}')


def plot_gate_weights(gates, labels_a, labels_v, save_path, title='Gate Weights'):
    """Gate weight distribution by quadrant."""
    quadrants = labels_a * 2 + labels_v
    q_names = ['LA-LV', 'LA-HV', 'HA-LV', 'HA-HV']
    mod_names = ['Video', 'Audio', 'Bio']

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for m in range(3):
        data = []
        for q in range(4):
            mask = quadrants == q
            if mask.sum() > 0:
                data.append(gates[mask, m])
            else:
                data.append(np.array([0]))
        axes[m].boxplot(data, tick_labels=q_names, showfliers=False)
        axes[m].set_title(f'{mod_names[m]} Gate', fontsize=11)
        axes[m].set_ylabel('Weight')
    plt.suptitle(title, fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f'  Gate weights saved: {save_path}')


def plot_confusion_matrices(pred_a, pred_v, true_a, true_v, save_path, title=''):
    """Confusion matrices for A, V, and Quadrant."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    cm_a = confusion_matrix(true_a, pred_a, labels=[0, 1])
    sns.heatmap(cm_a, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                xticklabels=['Low', 'High'], yticklabels=['Low', 'High'], annot_kws={'size': 14})
    axes[0].set_title('Arousal'); axes[0].set_xlabel('Predicted'); axes[0].set_ylabel('True')

    cm_v = confusion_matrix(true_v, pred_v, labels=[0, 1])
    sns.heatmap(cm_v, annot=True, fmt='d', cmap='Oranges', ax=axes[1],
                xticklabels=['Low', 'High'], yticklabels=['Low', 'High'], annot_kws={'size': 14})
    axes[1].set_title('Valence'); axes[1].set_xlabel('Predicted'); axes[1].set_ylabel('True')

    pred_q = pred_a * 2 + pred_v
    true_q = true_a * 2 + true_v
    q_names = ['LA-LV', 'LA-HV', 'HA-LV', 'HA-HV']
    cm_q = confusion_matrix(true_q, pred_q, labels=[0, 1, 2, 3])
    sns.heatmap(cm_q, annot=True, fmt='d', cmap='Greens', ax=axes[2],
                xticklabels=q_names, yticklabels=q_names, annot_kws={'size': 12})
    axes[2].set_title('Quadrant'); axes[2].set_xlabel('Predicted'); axes[2].set_ylabel('True')

    plt.suptitle(title, fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f'  Confusion matrices saved: {save_path}')


def plot_training_curves(history_paths, labels, save_path):
    """Compare training curves across folds."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    metrics = ['train_loss', 'val_A_uar', 'val_V_uar', 'val_A_bin_f1', 'val_V_bin_f1', 'val_qacc']
    titles  = ['Train Loss', 'A UAR', 'V UAR', 'A F1', 'V F1', 'Quadrant Acc']
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']

    for i, (metric, title) in enumerate(zip(metrics, titles)):
        ax = axes[i // 3][i % 3]
        for j, (path, label) in enumerate(zip(history_paths, labels)):
            df = pd.read_csv(path)
            if metric in df.columns:
                ax.plot(df['epoch'], df[metric], label=label, color=colors[j % len(colors)], linewidth=1.5)
        ax.set_xlabel('Epoch')
        ax.set_title(title, fontsize=11)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f'  Training curves saved: {save_path}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ckpt_dir', type=str, required=True, help='Checkpoint directory')
    parser.add_argument('--base_dir', default='/home/jy/260210/precessed_data')
    parser.add_argument('--index_csv', default=None)
    parser.add_argument('--n_folds', type=int, default=6)
    parser.add_argument('--out_dir', default='./figures_kemocon')
    parser.add_argument('--title', default='SGMT-KEmoCon')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.ckpt_dir)

    base_dir = Path(args.base_dir)
    csv_path = args.index_csv or str(base_dir / 'segments_index.csv')
    df = pd.read_csv(csv_path)

    gkf = GroupKFold(n_splits=args.n_folds)
    groups = df['pair_id'].values

    all_pred_a, all_pred_v, all_true_a, all_true_v = [], [], [], []
    all_feats, all_gates, all_labels_a, all_labels_v = [], [], [], []
    history_paths, fold_labels = [], []

    for fold_idx, (train_idx, val_idx) in enumerate(gkf.split(df, groups=groups)):
        fold_num = fold_idx + 1
        fold_dir = ckpt_dir / f'fold_{fold_num:02d}'
        ckpt_path = fold_dir / 'best_model.pt'
        hist_path = fold_dir / 'training_history.csv'

        if not ckpt_path.exists():
            print(f'  Fold {fold_num}: no checkpoint, skipping')
            continue

        print(f'Processing Fold {fold_num}...')
        model = load_model_from_checkpoint(str(ckpt_path), device)

        val_df = df.iloc[val_idx].reset_index(drop=True)
        val_ds = KEmoconMultiModalDatasetV4(val_df, base_dir=base_dir)
        val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=2,
                               pin_memory=True, collate_fn=collate_mm_v4)

        data = extract_and_predict(model, val_loader, device)

        all_pred_a.append(data['pred_a'])
        all_pred_v.append(data['pred_v'])
        all_true_a.append(data['true_a'])
        all_true_v.append(data['true_v'])
        all_feats.append(data['feats'])
        all_gates.append(data['gates'])
        all_labels_a.append(data['true_a'])
        all_labels_v.append(data['true_v'])

        if hist_path.exists():
            history_paths.append(str(hist_path))
            fold_labels.append(f'Fold {fold_num}')

    if len(all_pred_a) == 0:
        print('No folds found!')
        return

    # Aggregated confusion matrix
    pred_a = np.concatenate(all_pred_a)
    pred_v = np.concatenate(all_pred_v)
    true_a = np.concatenate(all_true_a)
    true_v = np.concatenate(all_true_v)
    plot_confusion_matrices(pred_a, pred_v, true_a, true_v,
                          out_dir / f'confusion_{args.title}_aggregated.png',
                          title=f'{args.title} — Aggregated {len(all_pred_a)}-Fold')

    # Aggregated t-SNE (sample if too many)
    feats = np.concatenate(all_feats)
    labels_a = np.concatenate(all_labels_a)
    labels_v = np.concatenate(all_labels_v)
    gates = np.concatenate(all_gates)

    if len(feats) > 2000:
        idx = np.random.RandomState(42).choice(len(feats), 2000, replace=False)
        feats_s, la_s, lv_s = feats[idx], labels_a[idx], labels_v[idx]
    else:
        feats_s, la_s, lv_s = feats, labels_a, labels_v

    plot_tsne(feats_s, la_s, lv_s,
             out_dir / f'tsne_{args.title}_aggregated.png', title=args.title)

    # Aggregated gate weights
    plot_gate_weights(gates, labels_a, labels_v,
                    out_dir / f'gates_{args.title}_aggregated.png', title=args.title)

    # Training curves
    if history_paths:
        plot_training_curves(history_paths, fold_labels,
                           out_dir / f'curves_{args.title}.png')

    print(f'\nTotal samples: {len(pred_a)}')
    print(f'All figures saved to: {out_dir}')
    print('Done!')


if __name__ == '__main__':
    main()
