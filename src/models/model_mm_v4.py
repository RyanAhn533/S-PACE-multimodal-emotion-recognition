# model_mm_v4.py
"""
VisionMER V4 — Paper-Ready Multimodal Emotion Recognition
==========================================================
V3 → V4 개선 사항:

1. Polar Coordinate Head: (sin θ, cos θ, R) 예측 → 감정 공간의 원형 기하학 반영
2. Quality-Aware Gate: face_q, audio_q, bio_q를 gate 입력에 추가
3. Speaker Type Embedding: dyadic 대화 구조 명시적 모델링
4. Binary Auxiliary Head: A/V 각각 High/Low 이진 분류 (MLBispec 호환)
5. Gate temperature annealing + exportable artifacts (V3 유지)

Architecture:
  [Encoders]  bio(ResNet18×4) + vid(ResNet18×T) + aud(AST→16step)
  [Embed]     time_pos + type_embed + speaker_embed
  [Condition] BioTimeConditioner: (vid,aud) → attend to bio4 → bio_t
  [Gate]      QualityAwareGate: concat(vid,aud,bio_t,quality) → softmax → z
  [Temporal]  PostGate SwinTemporal + IntraModal SwinTemporal
  [Fusion]    Perceiver: [gate_tok, vid_tok, aud_tok, bio_tok] → latents
  [Heads]     PolarHead(R,θ) + QuadrantHead(4cls) + BinaryHead(A_bin,V_bin)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


# ─────────────────────────────────────────────
# Backbone helpers (unchanged from V3)
# ─────────────────────────────────────────────
def _make_resnet18(in_channels: int):
    net = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    if in_channels != 3:
        old = net.conv1
        net.conv1 = nn.Conv2d(
            in_channels, old.out_channels,
            kernel_size=old.kernel_size, stride=old.stride,
            padding=old.padding, bias=False,
        )
        if in_channels == 1:
            with torch.no_grad():
                net.conv1.weight.copy_(old.weight.mean(dim=1, keepdim=True))
    feat_dim = net.fc.in_features
    net.fc = nn.Identity()
    return net, feat_dim


# ─────────────────────────────────────────────
# Encoders (unchanged from V3)
# ─────────────────────────────────────────────
class BioSensorEncoder(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.backbone, feat_dim = _make_resnet18(in_channels=1)
        self.proj = nn.Linear(feat_dim, d_model)

    def forward(self, bio_imgs_4ch: torch.Tensor) -> torch.Tensor:
        B, C, H, W = bio_imgs_4ch.shape
        assert C == 4
        toks = []
        for i in range(4):
            x = bio_imgs_4ch[:, i:i + 1, :, :]
            feat = self.backbone(x)
            toks.append(self.proj(feat).unsqueeze(1))
        return torch.cat(toks, dim=1)


class VideoEncoder(nn.Module):
    def __init__(self, d_model: int, num_frames: int):
        super().__init__()
        self.backbone, feat_dim = _make_resnet18(in_channels=3)
        self.proj = nn.Linear(feat_dim, d_model)
        self.num_frames = num_frames

    def forward(self, faces: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = faces.shape
        x = faces.view(B * T, C, H, W)
        feat = self.backbone(x)
        return self.proj(feat).view(B, T, -1)


class AudioTimeEncoder_AST(nn.Module):
    """AST backbone + 16-step adapter (unchanged from V3)"""
    def __init__(self, d_model: int, num_steps: int = 16,
                 ast_model_name: str = "MIT/ast-finetuned-audioset-10-10-0.4593",
                 freeze_backbone: bool = True):
        super().__init__()
        self.num_steps = num_steps
        self.freeze_backbone = freeze_backbone

        from transformers import ASTModel
        self.ast = ASTModel.from_pretrained(ast_model_name)
        D_ast = self.ast.config.hidden_size

        if freeze_backbone:
            for p in self.ast.parameters():
                p.requires_grad = False

        self.pool = nn.AdaptiveAvgPool1d(num_steps)
        self.proj = nn.Sequential(
            nn.Linear(D_ast, d_model), nn.GELU(), nn.LayerNorm(d_model),
        )

    def set_finetune(self, on: bool = True):
        for p in self.ast.parameters():
            p.requires_grad = on

    def forward(self, logmel: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(logmel, size=(128, 1024), mode="bilinear", align_corners=False)
        x = x.squeeze(1).transpose(1, 2)
        out = self.ast(input_values=x)
        h = out.last_hidden_state[:, 2:, :]
        h = h.transpose(1, 2)
        h = self.pool(h).transpose(1, 2)
        return self.proj(h)


# ─────────────────────────────────────────────
# Bio -> time-aware conditioning (unchanged)
# ─────────────────────────────────────────────
class BioTimeConditioner(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.q_proj = nn.Linear(d_model * 2, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout),
        )

    def forward(self, vid, aud, bio4, return_attn=False):
        B, T, d = vid.shape
        q = self.q_proj(torch.cat([vid, aud], dim=-1))
        k = self.k_proj(bio4)
        v = self.v_proj(bio4)
        att = torch.matmul(q, k.transpose(1, 2)) / math.sqrt(d)
        w = F.softmax(att, dim=-1)
        bio_t = self.out(torch.matmul(w, v))
        return (bio_t, w) if return_attn else (bio_t, None)


# ─────────────────────────────────────────────
# Swin-style 1D temporal (unchanged from V3)
# ─────────────────────────────────────────────
def _window_partition_1d(x, window_size):
    B, T, C = x.shape
    nW = T // window_size
    return x.view(B, nW, window_size, C).contiguous().view(B * nW, window_size, C), nW

def _window_reverse_1d(xw, B, T, window_size):
    C = xw.size(-1)
    nW = T // window_size
    return xw.view(B, nW, window_size, C).contiguous().view(B, T, C)


class WindowShiftTemporalBlock(nn.Module):
    def __init__(self, d_model, nhead, window_size, shift_size, dropout):
        super().__init__()
        self.window_size = window_size
        self.shift_size = shift_size
        self.norm1 = nn.LayerNorm(d_model)
        self.mha = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_model * 4, d_model),
        )

    def forward(self, x, mask_valid=None):
        B, T, C = x.shape
        x0 = self.norm1(x)
        if self.shift_size > 0:
            x0 = torch.roll(x0, shifts=-self.shift_size, dims=1)
            mask0 = torch.roll(mask_valid, shifts=-self.shift_size, dims=1) if mask_valid is not None else None
        else:
            mask0 = mask_valid
        xw, _ = _window_partition_1d(x0, self.window_size)
        if mask0 is not None:
            mw, _ = _window_partition_1d(mask0.unsqueeze(-1), self.window_size)
            key_padding = (mw.squeeze(-1) <= 0.0)
        else:
            key_padding = None
        y, _ = self.mha(xw, xw, xw, need_weights=False, key_padding_mask=key_padding)
        xw = xw + self.drop(y)
        x1 = _window_reverse_1d(xw, B, T, self.window_size)
        if self.shift_size > 0:
            x1 = torch.roll(x1, shifts=self.shift_size, dims=1)
        x = x + self.drop(x1)
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


class TemporalMerge(nn.Module):
    def __init__(self, d_model, dropout=0.0):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.GELU(), nn.Dropout(dropout))

    def forward(self, x, mask_valid=None):
        B, T, C = x.shape
        x2 = x.view(B, T // 2, 2, C).contiguous().view(B, T // 2, 2 * C)
        x2 = self.proj(x2)
        if mask_valid is None:
            return x2, None
        m2 = mask_valid.view(B, T // 2, 2).contiguous()
        return x2, (m2.sum(dim=-1) > 0).float()


class TemporalSwinEncoder(nn.Module):
    def __init__(self, d_model, nhead, T, window_size=4, depth_per_stage=(2, 2, 2), dropout=0.1):
        super().__init__()

        def make_stage(depth):
            blocks = []
            for i in range(depth):
                shift = (window_size // 2) if (i % 2 == 1) else 0
                blocks.append(WindowShiftTemporalBlock(d_model, nhead, window_size, shift, dropout))
            return nn.ModuleList(blocks)

        self.stage0 = make_stage(depth_per_stage[0])
        self.merge0 = TemporalMerge(d_model, dropout)
        self.stage1 = make_stage(depth_per_stage[1])
        self.merge1 = TemporalMerge(d_model, dropout)
        self.stage2 = make_stage(depth_per_stage[2])
        self.out_norm = nn.LayerNorm(d_model)

    def forward(self, x, mask_valid=None):
        for blk in self.stage0:
            x = blk(x, mask_valid)
        x, mask_valid = self.merge0(x, mask_valid)
        for blk in self.stage1:
            x = blk(x, mask_valid)
        x, mask_valid = self.merge1(x, mask_valid)
        for blk in self.stage2:
            x = blk(x, mask_valid)
        return self.out_norm(x), mask_valid


# ─────────────────────────────────────────────
# Perceiver fusion (unchanged from V3)
# ─────────────────────────────────────────────
class CrossAttention(nn.Module):
    def __init__(self, d_model, nhead, dropout):
        super().__init__()
        self.mha = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, q, kv, kv_key_padding=None, return_attn=False):
        q0, kv0 = self.norm_q(q), self.norm_kv(kv)
        if return_attn:
            y, w = self.mha(q0, kv0, kv0, need_weights=True, key_padding_mask=kv_key_padding, average_attn_weights=True)
            return q + self.drop(y), w
        y, _ = self.mha(q0, kv0, kv0, need_weights=False, key_padding_mask=kv_key_padding)
        return q + self.drop(y), None


class SelfAttentionBlock(nn.Module):
    def __init__(self, d_model, nhead, dropout):
        super().__init__()
        self.mha = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_model * 4, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, key_padding_mask=None):
        y, _ = self.mha(self.norm1(x), self.norm1(x), self.norm1(x),
                        need_weights=False, key_padding_mask=key_padding_mask)
        x = x + self.drop(y)
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


class PerceiverFusion(nn.Module):
    def __init__(self, d_model, nhead, num_latents=32, depth=2, dropout=0.1):
        super().__init__()
        self.latents = nn.Parameter(torch.randn(1, num_latents, d_model) * 0.02)
        self.cross = CrossAttention(d_model, nhead, dropout)
        self.self_blocks = nn.ModuleList([SelfAttentionBlock(d_model, nhead, dropout) for _ in range(depth)])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, tokens, token_key_padding=None, return_attn=False):
        B = tokens.size(0)
        L = self.latents.expand(B, -1, -1)
        L, w = self.cross(L, tokens, kv_key_padding=token_key_padding, return_attn=return_attn)
        for blk in self.self_blocks:
            L = blk(L)
        return self.norm(L), w


# ─────────────────────────────────────────────
# ★ NEW: Quality-Aware Gate
# ─────────────────────────────────────────────
class QualityAwareGate(nn.Module):
    """
    Quality-aware gated fusion.

    Input: vid(B,T,d), aud(B,T,d), bio(B,T,d), quality(B,3)
    Output: z(B,T,d), gate_weights(B,T,3)

    quality = [face_q, audio_q, bio_q]

    개선점 (V4.1):
      - 배치 내 z-score 정규화: quality proxy의 스케일이 전처리에 따라 달라져도
        gate가 상대적 순위만 보도록 함. 즉 "이 배치에서 이 샘플의 오디오가
        상대적으로 좋은가/나쁜가"만 학습.
      - 논문 방어: "We normalize quality proxies within each mini-batch to
        ensure scale-invariant reliability estimation."
    """

    def __init__(self, d_model: int, dropout: float = 0.2):
        super().__init__()
        # d_model*3 (modalities) + 3 (quality) → 3 (gate weights)
        self.gate = nn.Sequential(
            nn.Linear(d_model * 3 + 3, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 3),
        )
        self.temperature = 1.0

    def set_temperature(self, tau: float):
        self.temperature = tau

    def _batch_normalize_quality(self, quality: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """
        배치 내 z-score 정규화.
        quality: (B, 3) → (B, 3) normalized
        B=1일 때는 그냥 0 반환 (비교 대상 없음).
        """
        if quality.size(0) <= 1:
            return torch.zeros_like(quality)
        mu = quality.mean(dim=0, keepdim=True)
        sigma = quality.std(dim=0, keepdim=True) + eps
        return (quality - mu) / sigma

    def forward(self, vid, aud, bio_t, quality):
        """
        vid, aud, bio_t: (B, T, d)
        quality: (B, 3) — raw quality proxies
        """
        B, T, d = vid.shape

        # 배치 내 정규화
        q_norm = self._batch_normalize_quality(quality)

        # T에 확장
        q_expanded = q_norm.unsqueeze(1).expand(-1, T, -1)  # (B, T, 3)

        cat = torch.cat([vid, aud, bio_t, q_expanded], dim=-1)  # (B, T, 3d+3)
        gate_logits = self.gate(cat)                              # (B, T, 3)
        gate_w = F.softmax(gate_logits / self.temperature, dim=-1)

        z = gate_w[..., 0:1] * vid + gate_w[..., 1:2] * aud + gate_w[..., 2:3] * bio_t
        return z, gate_w


# ─────────────────────────────────────────────
# ★ NEW: Polar Coordinate Head
# ─────────────────────────────────────────────
class PolarHead(nn.Module):
    """
    Polar coordinate prediction head for emotion space.

    출력:
      R (intensity) ∈ [0, R_max]
      θ as (sin θ, cos θ) — avoids 0°/360° discontinuity

    Convert to Cartesian: A = R * sin_theta, V = R * cos_theta

    ★ V4.1 수정:
      K-EmoCon 정규화 라벨 A,V ∈ [-1, 1]이므로
      max R = √(1² + 1²) = √2 ≈ 1.414
      기존 Sigmoid(0~1)은 코너 라벨을 표현 불가 → R_max = √2로 확장.

      논문 방어: "We set R_max = √2 to match the theoretical maximum
      radius of the normalized A-V space, ensuring the polar representation
      fully covers the label domain."
    """

    def __init__(self, d_model: int, dropout: float = 0.2, r_max: float = 1.4142):
        super().__init__()
        self.r_max = r_max  # √2

        self.shared = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout),
        )
        # R: intensity → Sigmoid * R_max
        self.radius_head = nn.Sequential(nn.Linear(d_model, 1), nn.Sigmoid())
        # (sin θ, cos θ): unit circle 방향
        self.angle_head = nn.Linear(d_model, 2)

    def forward(self, pooled):
        """
        pooled: (B, d)
        Returns: av_pred (B, 2), polar_raw (B, 3) = [R, sin_θ, cos_θ]
        """
        h = self.shared(pooled)

        # R ∈ [0, √2]
        R = self.radius_head(h).squeeze(-1) * self.r_max  # (B,)

        # Direction (sin θ, cos θ)
        angle = self.angle_head(h)                          # (B, 2)
        angle_norm = F.normalize(angle, p=2, dim=-1)        # (B, 2)

        sin_theta = angle_norm[:, 0]
        cos_theta = angle_norm[:, 1]

        # Convert to Cartesian
        # A = R * sin(θ), V = R * cos(θ)
        A = R * sin_theta
        V = R * cos_theta

        av_pred = torch.stack([A, V], dim=-1)       # (B, 2)
        polar_raw = torch.stack([R, sin_theta, cos_theta], dim=-1)  # (B, 3)

        return av_pred, polar_raw


# ─────────────────────────────────────────────
# ★ Full Model V4
# ─────────────────────────────────────────────
class VisionMER_V4(nn.Module):
    """
    Paper-ready multimodal emotion recognition.

    New features vs V3:
      - speaker_embed: dyadic 대화 구조 모델링
      - QualityAwareGate: 모달 신뢰도 기반 fusion
      - PolarHead: 원형 감정 공간 예측
      - BinaryHead: A/V 이진 분류 (MLBispec 비교용)
      - Cartesian head도 유지 (backward compatible)
    """

    def __init__(
        self,
        d_model: int = 128,
        nhead: int = 4,
        num_frames: int = 16,
        window_size: int = 4,
        enc_depth: tuple = (2, 2, 2),
        num_latents: int = 32,
        fusion_depth: int = 2,
        dropout: float = 0.2,
        ast_model_name: str = "MIT/ast-finetuned-audioset-10-10-0.4593",
        freeze_ast: bool = True,
        gate_temperature: float = 1.0,
        use_polar_head: bool = True,
        use_binary_head: bool = True,
    ):
        super().__init__()
        self.num_frames = num_frames
        self.use_polar_head = use_polar_head
        self.use_binary_head = use_binary_head

        # ── Encoders ──
        self.bio_enc = BioSensorEncoder(d_model)
        self.vid_enc = VideoEncoder(d_model, num_frames=num_frames)
        self.aud_enc = AudioTimeEncoder_AST(
            d_model=d_model, num_steps=num_frames,
            ast_model_name=ast_model_name, freeze_backbone=freeze_ast,
        )

        # ── Positional / Type / Speaker embeddings ──
        self.time_pos = nn.Embedding(num_frames, d_model)
        self.type_embed = nn.Embedding(3, d_model)    # 0=bio, 1=audio, 2=video
        self.speaker_embed = nn.Embedding(2, d_model)  # ★ NEW: 0=speaker_A, 1=speaker_B

        # ── Bio time-conditioning ──
        self.bio_cond = BioTimeConditioner(d_model, dropout=dropout)

        # ── Intra-modal temporal Swin encoders ──
        self.enc_vid = TemporalSwinEncoder(d_model, nhead, T=num_frames, window_size=window_size,
                                            depth_per_stage=enc_depth, dropout=dropout)
        self.enc_aud = TemporalSwinEncoder(d_model, nhead, T=num_frames, window_size=window_size,
                                            depth_per_stage=enc_depth, dropout=dropout)
        self.enc_bio = TemporalSwinEncoder(d_model, nhead, T=num_frames, window_size=window_size,
                                            depth_per_stage=enc_depth, dropout=dropout)

        # ── ★ Quality-Aware Gated fusion ──
        self.gate = QualityAwareGate(d_model, dropout=dropout)

        # ── Post-gate temporal ──
        self.post_gate_temporal = TemporalSwinEncoder(
            d_model, nhead, T=num_frames, window_size=window_size,
            depth_per_stage=(1, 1, 1), dropout=dropout,
        )

        # ── Perceiver fusion ──
        self.fusion = PerceiverFusion(d_model, nhead, num_latents=num_latents,
                                       depth=fusion_depth, dropout=dropout)

        # ── Heads ──
        # Quadrant classification (4-class)
        self.head_q = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model, 4),
        )

        # Cartesian A,V regression (backward compatible)
        self.head_av = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_model, 2),
        )

        # ★ Polar coordinate head
        if use_polar_head:
            self.head_polar = PolarHead(d_model, dropout=dropout)

        # ★ Binary auxiliary head (A_high/low, V_high/low)
        if use_binary_head:
            self.head_bin = nn.Sequential(
                nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(d_model, 2),  # [logit_A_high, logit_V_high]
            )

    def set_gate_temperature(self, tau: float):
        self.gate.set_temperature(tau)

    def forward(
        self,
        bio_imgs: torch.Tensor,
        logmels: torch.Tensor,
        faces: torch.Tensor,
        face_mask: torch.Tensor | None = None,
        speaker_ids: torch.Tensor | None = None,
        quality: torch.Tensor | None = None,
        return_artifacts: bool = False,
    ):
        B = bio_imgs.size(0)
        device = bio_imgs.device
        t = torch.arange(self.num_frames, device=device).unsqueeze(0).expand(B, -1)

        # Default speaker/quality
        if speaker_ids is None:
            speaker_ids = torch.zeros(B, dtype=torch.long, device=device)
        if quality is None:
            quality = torch.ones(B, 3, device=device)

        # Speaker embedding (broadcast to all time steps)
        spk = self.speaker_embed(speaker_ids).unsqueeze(1)  # (B, 1, d)

        # ── Encode ──
        vid = self.vid_enc(faces)
        vid = vid + self.time_pos(t) + self.type_embed(torch.full_like(t, 2)) + spk

        aud = self.aud_enc(logmels)
        aud = aud + self.time_pos(t) + self.type_embed(torch.full_like(t, 1)) + spk

        bio4 = self.bio_enc(bio_imgs)
        bio_t, bio_attn = self.bio_cond(vid, aud, bio4, return_attn=return_artifacts)
        bio_t = bio_t + self.time_pos(t) + self.type_embed(torch.full_like(t, 0)) + spk

        # ── Quality-Aware Gated fusion ──
        z, gate_w = self.gate(vid, aud, bio_t, quality)

        # ── Post-gate temporal ──
        mv = face_mask.float() if face_mask is not None else None
        z, mv_post = self.post_gate_temporal(z, mv)

        # ── Intra-modal swin ──
        vid2, mv2 = self.enc_vid(vid, mv)
        aud2, _ = self.enc_aud(aud, mv)
        bio2, _ = self.enc_bio(bio_t, mv)

        # ── Perceiver ──
        tokens = torch.cat([z, vid2, aud2, bio2], dim=1)

        if mv2 is None:
            key_pad = None
        else:
            mv_post_safe = mv_post if mv_post is not None else mv2
            mcat = torch.cat([mv_post_safe, mv2, mv2, mv2], dim=1)
            key_pad = (mcat <= 0.0)

        lat, fusion_attn = self.fusion(tokens, token_key_padding=key_pad, return_attn=return_artifacts)
        pooled = lat.mean(dim=1)

        # ── Heads ──
        q_logits = self.head_q(pooled)
        av_cart = self.head_av(pooled)  # Cartesian fallback

        # Polar head
        if self.use_polar_head:
            av_polar, polar_raw = self.head_polar(pooled)
            av_pred = av_polar  # 기본 출력은 polar
        else:
            av_pred = av_cart
            polar_raw = None

        # Binary head
        bin_logits = self.head_bin(pooled) if self.use_binary_head else None

        if return_artifacts:
            return av_pred, q_logits, {
                "pooled_feat": pooled,
                "gate_weights": gate_w,
                "bio_attn": bio_attn,
                "fusion_attn": fusion_attn,
                "vid_tokens": vid.detach(),
                "aud_tokens": aud.detach(),
                "bio_tokens": bio_t.detach(),
                "av_cartesian": av_cart.detach(),
                "polar_raw": polar_raw.detach() if polar_raw is not None else None,
                "bin_logits": bin_logits.detach() if bin_logits is not None else None,
            }

        return av_pred, q_logits, bin_logits
