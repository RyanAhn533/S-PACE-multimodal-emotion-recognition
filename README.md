# S-PACE: Sync Physiological Alignment Conditioning Embedding for Robust Multimodal Emotion Recognition

> **SGMT (S-PACE Gated Multimodal Transformer)** — End-to-end multimodal emotion recognition system that synchronizes behavioral (facial, vocal) and physiological (EDA, BVP, TEMP) responses through cross-modal alignment and quality-aware fusion.

**Authors:** Jun-Young Ahn, Sathiyamoorthi Arthanari, Sathishkumar Moorthy, Yeon-Kug Moon
**Affiliation:** Department of AI Data Science, Sejong University, Seoul, South Korea

---

## Project Overview

Multimodal emotion recognition systems face two fundamental challenges:

1. **Temporal Misalignment** — Behavioral responses (facial expression, voice) occur within milliseconds, while physiological responses (heart rate, skin conductance) lag by 1-5 seconds
2. **Modality Reliability** — Real-world signals are frequently noisy, occluded, or missing entirely

**S-PACE** addresses both problems through:
- **Cross-modal alignment** that synchronizes fast behavioral and slow physiological signals
- **Quality-aware gating** that dynamically adjusts modality contributions based on signal reliability

### Key Results

| Dataset | Arousal UAR | Arousal F1 | Valence Acc | Quadrant Acc |
|---------|-------------|------------|-------------|--------------|
| **K-EmoCon** (6-fold CV) | 62.93% | 73.24% | 93.32% | 62.54% |
| **KEMDy20** (3-fold LOPPO) | 68.4% | — | — | 44.7% |

> **Note on Valence Acc (93.32%):** internal validation run, not reported in the published paper. The paper (Table 5, K-EmoCon 6-fold GroupKFold) reports Valence **F1 = 86.1 ± 8.5** instead; per-fold values in the detailed table below are also from that internal run and differ slightly from the paper's. Valence labels in K-EmoCon are heavily imbalanced, so Valence Acc alone should not be read as a headline metric.

---

## System Architecture

![SGMT Architecture](docs/architecture.png)

<details>
<summary>Architecture Text Diagram (click to expand)</summary>

```
                        ┌──────────────────────────────────────────────────┐
                        │              VisionMER V4 (SGMT)                │
                        │                                                  │
  Face Frames ─────────►│  VideoEncoder (ResNet18)  ──┐                   │
  (B,16,3,224,224)      │                             │                   │
                        │                             ▼                   │
  Log-Mel Spectrogram ─►│  AudioEncoder (AST-lite) ──►  TemporalSwin     │
  (B,1,64,T)            │                             │  Encoder          │
                        │                             │  (3 stages)       │
  Bio Signal Images ───►│  BioEncoder (ResNet18×4) ──►│                   │
  (B,4,160,160)         │         │                   │                   │
                        │         ▼                   ▼                   │
                        │   BioTimeConditioner    QualityAwareGate        │
                        │   (S-PACE Alignment)    (Temperature-annealed)  │
                        │         │                   │                   │
                        │         └───────┬───────────┘                   │
                        │                 ▼                               │
                        │         PerceiverFusion                         │
                        │         (32 latent tokens)                      │
                        │                 │                               │
                        │     ┌───────────┼───────────┐                   │
                        │     ▼           ▼           ▼                   │
                        │  Quadrant    Cartesian    Binary                │
                        │  Head(4cls)  Head(A,V)    Head(A/V)             │
                        └──────────────────────────────────────────────────┘
```
</details>

---

## End-to-End Pipeline

```
Raw Signals ──► Preprocessing ──► Feature Encoding ──► Temporal Modeling ──► Fusion ──► Prediction
                                                                              │
                                                                    S-PACE Alignment
                                                                    + Quality Gate
```

| Stage | Module | Input | Output |
|-------|--------|-------|--------|
| 1. Preprocessing | `src/preprocessing/` | Raw EDA/BVP/TEMP/Audio/Video | GASF/GADF/MTF images, Log-mel, Face crops |
| 2. Encoding | `src/models/` | Preprocessed features | Per-modality embeddings (d=128) |
| 3. Temporal Modeling | TemporalSwinEncoder | Embeddings (B,T,d) | Hierarchical temporal features |
| 4. Alignment | BioTimeConditioner | Behavioral queries + Bio keys | Aligned bio-behavioral representation |
| 5. Fusion | QualityAwareGate + Perceiver | Multi-modal tokens + Quality | Fused latent (B,32,d) |
| 6. Prediction | Multi-head | Fused features | Quadrant / Continuous A,V / Binary |

---

## Core Method

### S-PACE: Cross-Modal Temporal Alignment

Behavioral signals (face, voice) → **Query**
Physiological signals (EDA, BVP) → **Key, Value**

Cross-attention mechanism learns which physiological responses correspond to current behavioral state, resolving the inherent temporal lag.

### Quality-Aware Gate

```
Input:  [video_feat, audio_feat, bio_feat, quality_proxy]
        quality = [face_detection_rate, spectral_flatness, bio_dynamic_range]

Output: Softmax weights (B, T, 3) with temperature annealing τ: 2.0 → 1.0
```

The gate learns to **suppress noisy modalities** and **amplify reliable ones** without explicit supervision.

### Multi-Task Learning

| Head | Loss | Weight | Purpose |
|------|------|--------|---------|
| Binary A/V | BCE (class-weighted) | 0.70 | Primary classification |
| Quadrant | CE (4-class) | 0.30 | Spatial emotion discrimination |
| Regression | MSE + CCC | 0.05 each | Continuous A/V prediction |

---

## Results

### K-EmoCon 6-Fold Cross-Validation

| Fold | A Acc | A F1 | A UAR | V Acc | CCC_A | Q Acc |
|------|-------|------|-------|-------|-------|-------|
| 1 | 70.3% | 77.7% | 66.7% | 96.3% | 0.439 | 68.8% |
| 2 | 79.1% | 87.1% | 69.7% | 90.3% | 0.273 | 74.0% |
| 3 | 75.1% | 85.4% | 53.1% | 86.6% | 0.145 | 61.7% |
| 4 | 43.0% | 55.2% | 45.1% | 87.7% | 0.034 | 38.0% |
| 5 | 59.2% | 55.9% | 66.3% | 99.7% | 0.168 | 59.2% |
| 6 | 73.9% | 78.1% | 76.7% | 99.2% | 0.535 | 73.7% |
| **Mean** | **66.8%** | **73.2%** | **62.9%** | **93.3%** | **0.266** | **62.5%** |

### Ablation Study

| Variant | A UAR | Delta |
|---------|-------|-------|
| V4 Full (baseline) | 62.9% | — |
| w/o Quality Gate | — | Modality weighting disabled |
| w/o Speaker Embedding | — | Dyadic modeling removed |
| w/o Polar Head | — | Cartesian only |
| w/o Gate Annealing | — | Fixed τ=1.0 |

---

## Repository Structure

```
S-PACE-multimodal-emotion-recognition/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── configs/                          # Training configurations
│
├── scripts/                          # Execution scripts
│
├── src/                              # Source code (pipeline order)
│   ├── preprocessing/                # Signal → image encoding
│   │   ├── preprocess_bio_gafmtf.py  #   GASF/GADF/MTF transformation
│   │   └── compute_pid_norm_stats.py #   Participant-level normalization
│   ├── datasets/                     # Data loading
│   │   └── dataset_mm_v4.py          #   K-EmoCon multimodal dataset
│   ├── models/                       # Model architecture
│   │   └── model_mm_v4.py            #   VisionMER V4 (SGMT)
│   ├── training/                     # Training pipeline
│   │   └── train_mm_v4.py            #   Multi-task training loop
│   ├── evaluation/                   # Metrics & ablation
│   │   ├── metrics.py                #   CCC, UAR, F1, Bootstrap CI
│   │   └── run_ablation.py           #   Systematic ablation framework
│   └── utils/                        # Utilities
│       ├── export_artifacts.py
│       ├── extract_teacher_artifacts.py
│       └── visualize_kemocon.py
│
├── docs/                             # Documentation
│   ├── architecture.md               # Detailed architecture description
│   └── experiments.md                # Experiment history & progression
│
├── results/                          # Performance summaries
│
└── experiment_history/               # Full experiment archive (not in git)
    ├── 260115_initial_experiments/    # Initial fusion head comparisons
    ├── 260204_bio_to_image/          # Bio signal encoding development
    ├── 260209_kemocon_initial/       # K-EmoCon first experiments
    ├── 260210_swin_ast/              # SWIN + AST integration
    ├── 260217_audio_experiments/     # Audio encoder experiments
    ├── 260218_ablation/              # V4 ablation studies
    ├── 260301_gaf_mtf/               # GAF/MTF encoding + KD
    └── 260305_consolidated/          # Final paper experiments
```

---

## How to Run

### Prerequisites

```bash
pip install -r requirements.txt
```

### Training

```bash
python src/training/train_mm_v4.py \
    --data_root /path/to/kemocon \
    --epochs 25 \
    --batch_size 8 \
    --lr 1e-4 \
    --d_model 128
```

### Evaluation

```bash
python src/evaluation/run_ablation.py \
    --experiment v4_full \
    --n_folds 6
```

### Preprocessing (Bio Signals)

```bash
python src/preprocessing/preprocess_bio_gafmtf.py \
    --input_dir /path/to/raw_signals \
    --output_dir /path/to/encoded \
    --target_size 64
```

---

## Technical Specifications

| Component | Details |
|-----------|---------|
| Embedding Dimension | 128 |
| Attention Heads | 4 |
| Temporal Frames | 16 |
| Swin Window Size | 4 |
| Perceiver Latents | 32 tokens |
| Optimizer | AdamW (lr=1e-4, wd=1e-4) |
| Scheduler | CosineAnnealing (η_min=1e-5) |
| Backbone Freeze | Epochs 1-7, unfreeze at 6 (AST) / 8 (ResNet) |
| Training Time | ~5.5h per 6-fold CV |
| GPU Memory | ~8GB (batch=8, grad_accum=4) |

---

## Citation

```bibtex
@article{ahn2026sgmt,
  title={SGMT with S-PACE: A Framework for Temporal Alignment and Quality-Aware Multimodal Fusion in Emotion Recognition},
  author={Ahn, Jun-Young and Arthanari, Sathiyamoorthi and Moorthy, Sathishkumar and Moon, Yeon-Kug},
  journal={Mathematics},
  volume={14},
  number={10},
  pages={1743},
  year={2026},
  publisher={MDPI},
  doi={10.3390/math14101743}
}
```
