# Experiment History & Progression

## Development Timeline

### Phase 1: Initial Exploration (Jan 2026)
**Folder:** `experiment_history/260115_initial_experiments/`

- K-EmoCon 데이터셋에서 다양한 fusion head 비교 실험
- 테스트한 아키텍처: MMGreat, MMToken, MMEvent, MLP baseline
- 결과: Quadrant accuracy 67-75% (Head 구조에 따라)
- HeadCompare 실험: 8가지 fusion head 변형 비교
- **핵심 발견:** Token-based fusion이 MLP보다 일관되게 우수

### Phase 2: Bio Signal Encoding (Feb 4, 2026)
**Folder:** `experiment_history/260204_bio_to_image/`

- BVP, EDA, Temperature 시계열 → 2D 이미지 변환 개발
- GASF (Gramian Angular Summation Field) 적용
- GADF (Gramian Angular Difference Field) 적용
- MTF (Markov Transition Field) 적용
- **핵심 발견:** 3채널 이미지 인코딩으로 CNN 기반 처리 가능

### Phase 3: K-EmoCon Initial Model (Feb 9, 2026)
**Folder:** `experiment_history/260209_kemocon_initial/`

- K-EmoCon 데이터 전처리 파이프라인 구축
- 초기 멀티모달 모델 프로토타입
- 데이터 세그먼트 분할 및 인덱싱

### Phase 4: SWIN + AST Integration (Feb 10-16, 2026)
**Folder:** `experiment_history/260210_swin_ast/`

- Temporal Swin Transformer 적용 (계층적 temporal modeling)
- Audio Spectrogram Transformer (AST) 통합
- 다양한 실험: exp_mer_obj, exp_step2_objgraph, exp_step3_swin_AST
- **핵심 발견:** SWIN의 windowed attention이 full attention보다 효율적

### Phase 5: Audio Processing (Feb 17, 2026)
**Folder:** `experiment_history/260217_audio_experiments/`

- Audio ResNet 실험
- 오디오 feature extraction 최적화
- 다양한 음성 인코더 비교

### Phase 6: V4 Ablation Studies (Feb 18, 2026)
**Folder:** `experiment_history/260218_ablation/`

- VisionMER V4 모델 확정
- 체계적 ablation study:
  - v4_no_speaker: Speaker embedding 제거
  - v4_no_polar: Polar head 제거
  - v4_no_quality: Quality gate 제거
  - v4_no_accum: Gradient accumulation 제거
- **핵심 발견:** Quality-aware gate와 speaker embedding이 성능에 기여

### Phase 7: GAF/MTF + Knowledge Distillation (Mar 1, 2026)
**Folder:** `experiment_history/260301_gaf_mtf/`

- GASF/MTF 인코딩 개선
- Teacher-student knowledge distillation 설정
- Teacher artifact 추출 파이프라인

### Phase 8: Final Consolidated Results (Mar 5-7, 2026)
**Folder:** `experiment_history/260305_consolidated/`

- **최종 논문 실험**
- K-EmoCon 6-fold CV: A UAR 62.93%, A F1 73.24%
- KEMDy20 3-fold LOPPO: A UAR 68.4%
- 논문 LaTeX 작성 (MDPI Sensors)
- 결과 비교 PDF 생성

## Key Metrics Progression

| Phase | Architecture | A UAR | A F1 | Q Acc |
|-------|-------------|-------|------|-------|
| 1 | MMToken (baseline) | — | — | 74.5% |
| 4 | SWIN + AST | — | — | ~65% |
| 6 | V4 Full | 62.9% | 73.2% | 62.5% |
| 8 | V4 + KEMDy20 | 68.4% | — | 44.7% |

## Ablation Results Summary

| Component | Effect on Performance |
|-----------|----------------------|
| Quality-Aware Gate | Enables adaptive modality weighting |
| Speaker Embedding | Dyadic conversation modeling |
| Polar Head | Better angular emotion space coverage |
| Gate Temperature Annealing | Curriculum learning for gating |
| Gradient Accumulation (4x) | Effective batch 32, stabilizes training |
