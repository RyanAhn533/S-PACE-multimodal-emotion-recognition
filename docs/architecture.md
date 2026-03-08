# S-PACE Architecture Details

## SGMT (S-PACE Gated Multimodal Transformer)

### Overview

VisionMER V4는 세 가지 모달리티(영상, 음성, 생체신호)를 temporal alignment과 quality-aware fusion으로 통합하는 end-to-end 멀티모달 감정 인식 모델입니다.

### Component Breakdown

```
┌────────────────────────────────────────────────────────────────────┐
│                        VisionMER V4                                │
│                                                                    │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────────┐ │
│  │ VideoEncoder  │  │ AudioEncoder │  │ BioSensorEncoder         │ │
│  │ (ResNet18)    │  │ (AST-lite)   │  │ (ResNet18 x4 channels)   │ │
│  │ → (B,T,d)     │  │ → (B,T,d)    │  │ → (B,d)                  │ │
│  └──────┬───────┘  └──────┬───────┘  └──────────┬───────────────┘ │
│         │                 │                      │                 │
│         ▼                 ▼                      ▼                 │
│  ┌──────────────────────────────────┐   ┌──────────────────────┐  │
│  │     TemporalSwinEncoder          │   │  BioTimeConditioner   │  │
│  │     (3 stages, window=4)         │   │  (S-PACE Alignment)   │  │
│  │     T → T/2 → T/4               │   │  Cross-Attention:     │  │
│  │     Each: 2 blocks               │   │  Q=behavioral         │  │
│  └──────────────┬───────────────────┘   │  K,V=physiological    │  │
│                 │                       └──────────┬───────────┘  │
│                 │                                  │              │
│                 ▼                                  ▼              │
│  ┌────────────────────────────────────────────────────────────┐   │
│  │              QualityAwareGate                               │   │
│  │  Input: [vid, aud, bio_t, quality_norm]                     │   │
│  │  Output: softmax weights (B, T, 3)                          │   │
│  │  Temperature: τ 2.0 → 1.0 (annealing)                      │   │
│  └──────────────────────────┬─────────────────────────────────┘   │
│                             ▼                                     │
│  ┌────────────────────────────────────────────────────────────┐   │
│  │              PerceiverFusion                                │   │
│  │  32 learnable latent tokens                                 │   │
│  │  2 layers: cross-attention + self-attention                 │   │
│  │  Input: weighted multi-modal tokens                         │   │
│  │  Output: (B, 32, d) compressed representation               │   │
│  └──────────────────────────┬─────────────────────────────────┘   │
│                             ▼                                     │
│         ┌───────────────────┼───────────────────┐                │
│         ▼                   ▼                   ▼                │
│  ┌────────────┐   ┌──────────────┐   ┌──────────────┐           │
│  │ QuadrantHead│   │ CartesianHead│   │  BinaryHead  │           │
│  │ (4-class)   │   │ (A,V cont.) │   │ (A/V binary) │           │
│  │ + PolarHead │   │              │   │              │           │
│  └────────────┘   └──────────────┘   └──────────────┘           │
└────────────────────────────────────────────────────────────────────┘
```

### Dimensions

| Layer | Shape | Notes |
|-------|-------|-------|
| Input: faces | (B, 16, 3, 224, 224) | 16 temporal frames |
| Input: logmels | (B, 1, 64, T) | Log-mel spectrogram |
| Input: bio_imgs | (B, 4, 160, 160) | 4-channel GASF/GADF/MTF |
| VideoEncoder out | (B, 16, 128) | Per-frame embeddings |
| AudioEncoder out | (B, 16, 128) | Temporal audio features |
| BioEncoder out | (B, 128) | Global bio embedding |
| BioTimeConditioner out | (B, 16, 128) | Time-expanded + aligned bio |
| QualityAwareGate out | (B, 16, 3) | Per-frame modality weights |
| PerceiverFusion out | (B, 32, 128) | Compressed representation |
| Final prediction | (B, 2) A,V + (B, 4) Quadrant + (B, 2) Binary | Multi-task output |

### Key Design Decisions

1. **Bio as Anchor** — Physiological signals are involuntary and always available, making them a stable reference
2. **Behavioral → Bio attention direction** — Temporal causality: behavior precedes physiological response
3. **Temperature annealing** — Early training: uniform weights (explore); Late training: sharp weights (exploit)
4. **Swin windowed attention** — O(T log T) vs O(T²) for temporal modeling
