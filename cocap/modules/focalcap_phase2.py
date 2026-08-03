# -*- coding: utf-8 -*-

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2LMHeadModel

logger = logging.getLogger(__name__)

try:
    from peft import LoraConfig, get_peft_model
    _HAS_PEFT = True
except Exception:
    LoraConfig = None
    get_peft_model = None
    _HAS_PEFT = False

from cocap.modules.clip.model import build_model as build_clip
from cocap.modules.compressed_video.motion_encoder import _build_2d_sincos_pos_embed
from cocap.modules.siglip.siglip_backbone import SigLIP2Backbone


class CrossAttentionBlock(nn.Module):
    def __init__(self, d_model: int = 768, nhead: int = 8, dim_feedforward: int = 3072, dropout: float = 0.1):
        super().__init__()
        self.ln_q = nn.LayerNorm(d_model)
        self.ln_k = nn.LayerNorm(d_model)
        self.ln_v = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True,
        )
        self.ln_ffn = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, q: torch.Tensor, kv: torch.Tensor, need_weights: bool = False):
        attn_out, attn_w = self.attn(
            query=self.ln_q(q),
            key=self.ln_k(kv),
            value=self.ln_v(kv),
            need_weights=need_weights,
            average_attn_weights=False,
        )
        q = q + attn_out
        q = q + self.ffn(self.ln_ffn(q))
        return q, attn_w


class ActionEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.motion_proj = nn.Linear(384, 768)
        self.residual_proj = nn.Linear(384, 768)
        self.proj_ln = nn.LayerNorm(768)

        self.seq_embed = nn.Parameter(torch.randn(1, 12, 768) * 0.02)
        self.mod_motion = nn.Parameter(torch.randn(1, 1, 768) * 0.02)
        self.mod_residual = nn.Parameter(torch.randn(1, 1, 768) * 0.02)

        self.register_buffer(
            "patch_pos_embed",
            _build_2d_sincos_pos_embed(768, 14, 14),
            persistent=True,
        )

        self.layers = nn.ModuleList([
            CrossAttentionBlock(d_model=768, nhead=8, dim_feedforward=3072, dropout=0.1),
            CrossAttentionBlock(d_model=768, nhead=8, dim_feedforward=3072, dropout=0.1),
        ])
        self.final_ln = nn.LayerNorm(768)
        self.attn_probe = {}

    def forward(
        self,
        motion_tokens_384: torch.Tensor,
        residual_tokens_384: torch.Tensor,
        clip_patches_768: torch.Tensor,
    ) -> torch.Tensor:
        motion = self.proj_ln(self.motion_proj(motion_tokens_384))
        residual = self.proj_ln(self.residual_proj(residual_tokens_384))

        q = torch.cat([motion, residual], dim=1)
        q[:, :8, :] = q[:, :8, :] + self.mod_motion
        q[:, 8:, :] = q[:, 8:, :] + self.mod_residual
        q = q + self.seq_embed

        kv = clip_patches_768 + self.patch_pos_embed.to(device=clip_patches_768.device, dtype=clip_patches_768.dtype)

        patch_w_last = None
        n_layers = len(self.layers)
        for i, layer in enumerate(self.layers):
            want = (i == n_layers - 1)
            q, w = layer(q, kv, need_weights=want)
            if want:
                patch_w_last = w

        # Internal-attention probe (never affects q). How concentrated the action
        # queries' attention is over the 196 patches. (This ActionEncoder feeds
        # motion/residual as queries, not keys, so motion/residual attention split
        # is n/a here — left NaN.)
        _nan = torch.tensor(float("nan"), device=q.device)
        self.attn_probe = {"ae_attn_motion": _nan, "ae_attn_residual": _nan, "ae_patch_top10": _nan}
        try:
            pw = patch_w_last.float().mean(dim=1).mean(dim=1)   # [B, npatch]
            k = min(10, int(pw.shape[-1]))
            self.attn_probe["ae_patch_top10"] = pw.topk(k, dim=-1).values.sum(dim=-1).mean().detach()
        except Exception:
            pass

        q = self.final_ln(q)
        return q[:, :8, :]


class BudgetAllocator(nn.Module):
    def __init__(self):
        super().__init__()
        self.budget_token = nn.Parameter(torch.randn(1, 1, 768) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=768,
            nhead=8,
            dim_feedforward=3072,
            dropout=0.1,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=1)
        self.score_head = nn.Linear(768, 1)

    def forward(
        self,
        cls_tokens: torch.Tensor,
        action_tokens: torch.Tensor,
        valid_gop_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, gops, _ = cls_tokens.shape
        x = torch.cat([
            cls_tokens.reshape(bsz * gops, 1, 768),
            action_tokens.reshape(bsz * gops, 8, 768),
            self.budget_token.expand(bsz * gops, -1, -1),
        ], dim=1)

        x = self.encoder(x)
        budget_repr = x[:, 9, :]
        scores = self.score_head(budget_repr).view(bsz, gops)

        valid = valid_gop_mask.bool()
        valid_count = valid.long().sum(dim=1)
        base = 4 * valid.long()
        dynamic_total = (64 - base.sum(dim=1)).clamp(min=0)

        masked_scores = scores.masked_fill(~valid, -1e9)
        probs = F.softmax(masked_scores, dim=1)
        probs = probs * valid.float()
        probs = probs / probs.sum(dim=1, keepdim=True).clamp_min(1e-6)

        dynamic = torch.round(probs * dynamic_total.unsqueeze(1).float()).long()
        dynamic = dynamic * valid.long()

        diff = dynamic_total - dynamic.sum(dim=1)
        valid_scores = dynamic.float().masked_fill(~valid, -1e9)
        argmax_idx = valid_scores.argmax(dim=1)
        for b in range(bsz):
            if valid_count[b] > 0 and int(diff[b].item()) != 0:
                dynamic[b, argmax_idx[b]] += int(diff[b].item())

        budgets = (base + dynamic) * valid.long()
        return budgets


class PatchRouter(nn.Module):
    def __init__(self):
        super().__init__()
        self.scorer = CrossAttentionBlock(d_model=768, nhead=8, dim_feedforward=3072, dropout=0.1)
        self.attn_probe = {}

    def _pack_fixed(
        self,
        toks: torch.Tensor,
        idxs: torch.Tensor,
        gops: torch.Tensor,
        mask: torch.Tensor,
        total: int = 64,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = toks.shape[0]
        packed_t, packed_i, packed_g = [], [], []
        for b in range(bsz):
            vb = mask[b]
            t = toks[b][vb]
            i = idxs[b][vb]
            g = gops[b][vb]
            n = int(t.shape[0])
            if n >= total:
                packed_t.append(t[:total])
                packed_i.append(i[:total])
                packed_g.append(g[:total])
            else:
                pad_t = torch.zeros((total - n, toks.shape[-1]), device=t.device, dtype=t.dtype)
                pad_i = torch.zeros((total - n,), device=i.device, dtype=i.dtype)
                pad_g = torch.zeros((total - n,), device=g.device, dtype=g.dtype)
                packed_t.append(torch.cat([t, pad_t], dim=0))
                packed_i.append(torch.cat([i, pad_i], dim=0))
                packed_g.append(torch.cat([g, pad_g], dim=0))
        return torch.stack(packed_t, dim=0), torch.stack(packed_i, dim=0), torch.stack(packed_g, dim=0)

    def forward(
        self,
        cls_tokens: torch.Tensor,
        action_tokens: torch.Tensor,
        clip_patches: torch.Tensor,
        gop_budgets: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        bsz, gops, npatch, _ = clip_patches.shape

        q = torch.cat([cls_tokens.unsqueeze(2), action_tokens], dim=2).reshape(bsz * gops, 9, 768)
        kv = clip_patches.reshape(bsz * gops, npatch, 768)

        _, attn_w = self.scorer(q, kv, need_weights=True)
        raw = attn_w.mean(dim=1).mean(dim=1).reshape(bsz, gops, npatch)

        # AGDTR internal-attention probe (never affects routing). q row 0 = CLS
        # query, rows 1..8 = action queries. agree = cosine between where CLS vs
        # action look over patches; top10 = patch-score concentration.
        _rnan = torch.tensor(float("nan"), device=raw.device)
        self.attn_probe = {"router_cls_act_agree": _rnan, "router_patch_top10": _rnan}
        try:
            aw = attn_w.float().mean(dim=1)                 # [bg, 9, npatch]
            self.attn_probe["router_cls_act_agree"] = F.cosine_similarity(
                aw[:, 0, :], aw[:, 1:, :].mean(dim=1), dim=-1).mean().detach()
            pooled = aw.mean(dim=1)
            k = min(10, int(pooled.shape[-1]))
            self.attn_probe["router_patch_top10"] = pooled.topk(k, dim=-1).values.sum(dim=-1).mean().detach()
        except Exception:
            pass

        penalty_mask = torch.zeros((bsz, npatch), device=raw.device, dtype=raw.dtype)
        weighted_chunks: List[torch.Tensor] = []
        index_chunks: List[torch.Tensor] = []
        gop_chunks: List[torch.Tensor] = []
        mask_chunks: List[torch.Tensor] = []
        gate_chunks: List[torch.Tensor] = []

        for t in range(gops):
            cur_scores = raw[:, t, :] + penalty_mask
            kmax = int(gop_budgets[:, t].max().item())
            if kmax <= 0:
                continue

            top_idx = torch.topk(cur_scores, k=kmax, dim=-1).indices
            rank = torch.arange(kmax, device=raw.device).unsqueeze(0)
            valid_k = rank < gop_budgets[:, t].unsqueeze(1)

            patches_t = torch.gather(
                clip_patches[:, t, :, :],
                dim=1,
                index=top_idx.unsqueeze(-1).expand(-1, -1, 768),
            )
            raw_t = torch.gather(raw[:, t, :], dim=1, index=top_idx)
            gates_t = torch.sigmoid(raw_t)
            weighted_t = patches_t * gates_t.unsqueeze(-1)

            weighted_chunks.append(weighted_t)
            index_chunks.append(top_idx)
            gop_chunks.append(torch.full_like(top_idx, t, dtype=torch.long))
            mask_chunks.append(valid_k)
            gate_chunks.append(gates_t)

            penalty_mask = penalty_mask.scatter_add(1, top_idx, valid_k.float() * -10000.0)

        if not weighted_chunks:
            zeros_t = torch.zeros((bsz, 64, 768), device=clip_patches.device, dtype=clip_patches.dtype)
            zeros_i = torch.zeros((bsz, 64), device=clip_patches.device, dtype=torch.long)
            zeros_g = torch.zeros((bsz, 64), device=clip_patches.device, dtype=torch.long)
            return {
                "weighted_patches": zeros_t,
                "patch_indices": zeros_i,
                "patch_gop_ids": zeros_g,
                "raw_scores": raw,
                "gate_mean": torch.tensor(0.0, device=clip_patches.device),
            }

        cat_t = torch.cat(weighted_chunks, dim=1)
        cat_i = torch.cat(index_chunks, dim=1)
        cat_g = torch.cat(gop_chunks, dim=1)
        cat_m = torch.cat(mask_chunks, dim=1)

        weighted, indices, gop_ids = self._pack_fixed(cat_t, cat_i, cat_g, cat_m, total=64)

        gate_vals = []
        for gates_t, mk in zip(gate_chunks, mask_chunks):
            gate_vals.append(gates_t[mk])
        if gate_vals:
            gate_mean = torch.cat(gate_vals).mean()
        else:
            gate_mean = torch.tensor(0.0, device=clip_patches.device)

        return {
            "weighted_patches": weighted,
            "patch_indices": indices,
            "patch_gop_ids": gop_ids,
            "raw_scores": raw,
            "gate_mean": gate_mean,
        }


class ModalityProjector(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(768, 4096),
            nn.GELU(),
            nn.Linear(4096, 768),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FocalCapPhase2(nn.Module):
    def __init__(
        self,
        gpt2_model_path: str,
        motion_encoder: nn.Module,
        clip_state_dict: Optional[Any] = None,
        use_lora: bool = True,
        cls_only: bool = False,
        block_dropout_p: float = 0.0,
        attn_probe_every: int = 200,
        vision_backbone: str = "clip",
        siglip2_model_path: Optional[str] = None,
    ):
        super().__init__()

        # Which frozen vision tower feeds the per-GOP visual tokens. "clip" uses
        # the CLIP ViT-B/16 (native CLS token); "siglip2" uses the local SigLIP2
        # timm checkpoint, whose MAP-pool summary token is the CLS-equivalent.
        # Either way it's a straight swap: the per-GOP summary token goes into
        # the same modality projector and GPT-2 (LoRA) prefix.
        self.vision_backbone = str(vision_backbone).lower()

        # CLS-only baseline: feed GPT-2 just the per-GOP CLIP CLS tokens (no
        # motion vectors, no Action Encoder / Budget Allocator / Patch Router).
        # The full pipeline stays intact and is simply bypassed when this is on.
        self.cls_only = bool(cls_only)

        # Probabilistic block dropout (CLS / Action / Patch). 0.0 = disabled.
        # Set to e.g. 0.15 if attribution metrics show GPT-2 is reading mostly
        # one block; this forces it to use all three.
        self.block_dropout_p = float(block_dropout_p)
        if self.cls_only and self.block_dropout_p > 0.0:
            logger.warning("cls_only=True -> disabling block_dropout_p (was %.3f).", self.block_dropout_p)
            self.block_dropout_p = 0.0
        # Compute caption→visual attention attribution every N forward passes.
        # 0 disables. 200 is roughly once every ~7s on this hardware, negligible.
        self.attn_probe_every = int(attn_probe_every)
        self._fwd_step = 0
        # Set True for one forward to force the GPT-2 attention probe (used on
        # the first validation batch so the probe report has eval numbers too).
        self.force_probe = False

        self.motion_encoder = motion_encoder
        # Phase-2 must discard Phase-1 teacher heads.
        if hasattr(self.motion_encoder, "decoder"):
            self.motion_encoder.decoder = None
        if hasattr(self.motion_encoder, "proj_residual_semantic"):
            self.motion_encoder.proj_residual_semantic = None
        self._freeze_module(self.motion_encoder)

        self.clip = None
        self.siglip = None
        if self.vision_backbone == "siglip2":
            if not siglip2_model_path:
                raise ValueError("vision_backbone='siglip2' requires siglip2_model_path.")
            # Frozen SigLIP2 tower (its MAP-pool summary token is the CLS). No
            # CLIP is built; same downstream path (projector + GPT-2 LoRA).
            self.siglip = SigLIP2Backbone(model_path=siglip2_model_path)
            self._freeze_module(self.siglip)
        else:
            if clip_state_dict is not None:
                if isinstance(clip_state_dict, str):
                    if os.path.isfile(clip_state_dict):
                        try:
                            clip_state_dict = torch.jit.load(clip_state_dict, map_location="cpu").state_dict()
                        except RuntimeError:
                            clip_state_dict = torch.load(clip_state_dict, map_location="cpu", weights_only=False)
                if isinstance(clip_state_dict, dict):
                    self.clip = build_clip(clip_state_dict)
                    self._freeze_module(self.clip)

        self.action_encoder = ActionEncoder()
        self.budget_allocator = BudgetAllocator()
        self.patch_router = PatchRouter()
        self.modality_projector = ModalityProjector()

        # Per-block magnitude equalizers, applied AFTER the modality projector
        # so each stream enters GPT-2 with O(1) std. Action Encoder output was
        # ~6x louder than CLS pre-norm; GPT-2 attention then dampened it,
        # causing CLS to absorb most attention mass.
        self.cls_block_ln = nn.LayerNorm(768)
        self.act_block_ln = nn.LayerNorm(768)
        self.patch_block_ln = nn.LayerNorm(768)

        self.temporal_embed = nn.Parameter(torch.randn(1, 8, 768) * 0.02)
        self.type_embed = nn.Parameter(torch.randn(1, 3, 768) * 0.02)
        self.patch_spatial_embed = nn.Parameter(torch.randn(1, 196, 768) * 0.02)
        self.vis_end = nn.Parameter(torch.randn(1, 1, 768) * 0.02)

        # `attn_implementation="eager"` is required so output_attentions=True
        # actually populates per-layer attention weights. SDPA / FlashAttention
        # silently drop them. Forward speed is ~5% slower with eager but the
        # diagnostic is worth it; flip back to "sdpa" if you don't need probes.
        base_gpt2 = GPT2LMHeadModel.from_pretrained(gpt2_model_path, attn_implementation="eager")
        if getattr(base_gpt2.config, "loss_type", None) is None:
            base_gpt2.config.loss_type = "ForCausalLMLoss"

        self.using_lora = False
        if use_lora and _HAS_PEFT:
            lora_cfg = LoraConfig(
                r=16,
                lora_alpha=32,
                target_modules=["c_attn", "c_proj"],
                lora_dropout=0.1,
                bias="none",
                task_type="CAUSAL_LM",
                fan_in_fan_out=True,
            )
            base_gpt2 = get_peft_model(base_gpt2, lora_cfg)
            self.using_lora = True

        self.gpt2 = base_gpt2
        self._freeze_module(self.gpt2)
        if self.using_lora:
            for n, p in self.gpt2.named_parameters():
                if "lora_" in n:
                    p.requires_grad = True

        self._set_frozen_eval()

    def _freeze_module(self, module: Optional[nn.Module]) -> None:
        if module is None:
            return
        for p in module.parameters():
            p.requires_grad = False

    def _set_frozen_eval(self) -> None:
        if self.clip is not None:
            self.clip.eval()
        if self.motion_encoder is not None:
            self.motion_encoder.eval()
        self.gpt2.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self._set_frozen_eval()
        return self

    def _has_vision_tower(self) -> bool:
        return self.clip is not None or self.siglip is not None

    def _encode_iframe(self, iframe: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode raw I-frames -> (clip_i_cls[b,g,768], clip_i_spatial[b,g,196,768]).

        Online feature extraction (no pre-extraction). The frozen tower runs
        under no_grad; for SigLIP2 the trainable learnable-token pool runs with
        grad to synthesize the CLS-equivalent.
        """
        bsz, gops = iframe.shape[:2]
        flat = iframe.reshape(bsz * gops, 3, 224, 224)
        if self.siglip is not None:
            cls, spatial = self.siglip(flat)
            clip_i_cls = cls.view(bsz, gops, 768)
            clip_i_spatial = spatial.view(bsz, gops, 196, 768)
        else:
            with torch.no_grad():
                out = self.clip.encode_image(flat, output_all_features=True)[1]
            clip_i_cls = out[:, 0, :].view(bsz, gops, 768)
            clip_i_spatial = out[:, 1:, :].view(bsz, gops, 196, 768)
        return clip_i_cls, clip_i_spatial

    def _text_embedding_layer(self):
        if hasattr(self.gpt2, "base_model") and hasattr(self.gpt2.base_model, "model"):
            return self.gpt2.base_model.model.transformer.wte
        return self.gpt2.transformer.wte

    def _extract_motion_residual_tokens(
        self,
        motion_vectors: torch.Tensor,
        input_mask_mv: torch.Tensor,
        residual: Optional[torch.Tensor],
        input_mask_res: Optional[torch.Tensor],
        clip_i_cls: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, gops, num_mv = motion_vectors.shape[:3]
        bg = bsz * gops

        bg_mvs = motion_vectors.reshape(bg, num_mv, 2, 56, 56)
        flat_mask_mv = input_mask_mv.view(bg, num_mv)
        flat_cls = clip_i_cls.view(bg, 768)

        residual_tokens = None
        if residual is not None and getattr(self.motion_encoder, "residual_student", None) is not None:
            num_res = residual.shape[2]
            bg_res = residual.reshape(bg, num_res, residual.shape[-3], residual.shape[-2], residual.shape[-1])
            flat_mask_res = None
            if input_mask_res is not None:
                flat_mask_res = input_mask_res.view(bg, num_res)
            residual_tokens, _ = self.motion_encoder.residual_student(bg_res, flat_mask_res, iframe_cls=flat_cls)

        if residual_tokens is None:
            residual_tokens = torch.zeros((bg, 4, 384), device=bg_mvs.device, dtype=bg_mvs.dtype)

        motion_tokens, _ = self.motion_encoder.student(
            bg_mvs,
            flat_mask_mv,
            residual_tokens=residual_tokens,
            iframe_cls=flat_cls,
        )

        return motion_tokens, residual_tokens

    def _build_visual_payload(
        self,
        clip_i_cls: torch.Tensor,
        action_tokens: torch.Tensor,
        weighted_patches: torch.Tensor,
        patch_indices: torch.Tensor,
        patch_gop_ids: torch.Tensor,
    ) -> torch.Tensor:
        bsz, gops, _ = clip_i_cls.shape

        cls_proj = self.modality_projector(clip_i_cls)
        act_proj = self.modality_projector(action_tokens.reshape(bsz, gops * 8, 768)).reshape(bsz, gops, 8, 768)
        patch_proj = self.modality_projector(weighted_patches)

        # Per-block LayerNorm so all three visual streams reach GPT-2 with
        # comparable magnitudes. Without this, the Action Encoder's output
        # (norm ~89) dwarfs CLS (~14) and patches (~11); GPT-2 then dampens
        # the loud rows and reads almost everything from CLS.
        cls_proj = self.cls_block_ln(cls_proj)
        act_proj = self.act_block_ln(act_proj)
        patch_proj = self.patch_block_ln(patch_proj)

        t_embed = self.temporal_embed[:, :gops, :]

        cls = cls_proj + t_embed + self.type_embed[:, 0:1, :]

        act = act_proj + t_embed.unsqueeze(2) + self.type_embed[:, 1:2, :].unsqueeze(2)
        act = act.view(bsz, gops * 8, 768)

        patch_temporal = torch.gather(
            t_embed.expand(bsz, -1, -1),
            dim=1,
            index=patch_gop_ids.unsqueeze(-1).expand(-1, -1, 768),
        )
        patch_spatial = torch.gather(
            self.patch_spatial_embed.expand(bsz, -1, -1),
            dim=1,
            index=patch_indices.unsqueeze(-1).expand(-1, -1, 768),
        )
        patch = patch_proj + patch_temporal + self.type_embed[:, 2:3, :] + patch_spatial

        return torch.cat([cls, act, patch], dim=1)

    def _build_cls_only_visual(self, clip_i_cls: torch.Tensor) -> torch.Tensor:
        # Only the `gops` real CLS tokens enter GPT-2 (one per GOP). No zero
        # ACTION/PATCH padding: GPT-2 adds positional embeddings to zeros,
        # turning them into content-free distractor tokens that bleed attention
        # away from CLS. Downstream prefix lengths derive from visual.shape[1],
        # so returning only CLS is self-consistent.
        bsz, gops, _ = clip_i_cls.shape
        cls_proj = self.modality_projector(clip_i_cls)
        cls_proj = self.cls_block_ln(cls_proj)
        t_embed = self.temporal_embed[:, :gops, :]
        return cls_proj + t_embed + self.type_embed[:, 0:1, :]

    @staticmethod
    def _within_pairc(tokens: Optional[torch.Tensor], device: torch.device) -> torch.Tensor:
        # Mean within-sample pairwise cosine across a token axis. Lower = more
        # diverse tokens. For CLS [B, gops, D] this measures whether the per-GOP
        # summary tokens are near-duplicates (high => GPT-2 can't tell frames
        # apart). Returns NaN when there are <2 tokens to compare.
        if tokens is None or not isinstance(tokens, torch.Tensor) or tokens.ndim != 3 or tokens.shape[1] < 2:
            return torch.tensor(float("nan"), device=device)
        try:
            q = int(tokens.shape[1])
            t = F.normalize(tokens.float(), dim=-1, eps=1e-8)
            sim = torch.einsum("bqd,bkd->bqk", t, t)
            eye = torch.eye(q, dtype=torch.bool, device=tokens.device).unsqueeze(0)
            off = sim.masked_fill(eye, 0.0)
            return (off.sum(dim=(1, 2)) / float(q * (q - 1))).mean().detach()
        except Exception:
            return torch.tensor(float("nan"), device=device)

    def forward(
        self,
        clip_i_cls: Optional[torch.Tensor],
        clip_i_spatial: Optional[torch.Tensor],
        motion_vectors: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
        input_mask_mv: torch.Tensor,
        input_mask_gop: Optional[torch.Tensor] = None,
        residual: Optional[torch.Tensor] = None,
        input_mask_res: Optional[torch.Tensor] = None,
        iframe: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if (clip_i_cls is None or clip_i_spatial is None) and (iframe is None or not self._has_vision_tower()):
            raise RuntimeError("Need clip_i_cls/clip_i_spatial or raw iframe with a vision tower loaded.")

        if clip_i_cls is None or clip_i_spatial is None:
            clip_i_cls, clip_i_spatial = self._encode_iframe(iframe)

        clip_i_cls = clip_i_cls.float()
        clip_i_spatial = clip_i_spatial.float()
        motion_vectors = motion_vectors.float()

        bsz, gops = clip_i_cls.shape[:2]
        if input_mask_gop is None:
            valid_gop_mask = torch.ones((bsz, gops), device=clip_i_cls.device, dtype=torch.bool)
        else:
            if input_mask_gop.dtype == torch.bool:
                valid_gop_mask = ~input_mask_gop
            else:
                valid_gop_mask = (1 - input_mask_gop.long()).bool()

        zero_diag = torch.tensor(0.0, device=clip_i_cls.device)
        _nan = torch.tensor(float("nan"), device=clip_i_cls.device)
        # CLS-token diversity is the key cls_only diagnostic: it tells you whether
        # the per-GOP summary tokens (SigLIP2 MAP-pool or CLIP CLS) are distinct.
        cls_within_pairc = self._within_pairc(clip_i_cls, clip_i_cls.device)
        motion_within_pairc = residual_within_pairc = action_within_pairc = _nan
        patch_within_pairc = _nan
        ae_attn_motion = ae_attn_residual = ae_patch_top10 = _nan
        router_cls_act_agree = router_patch_top10 = _nan
        if self.cls_only:
            # CLS-only baseline: ignore motion vectors and the whole AGDTR
            # stack; GPT-2 sees only the per-GOP CLIP CLS tokens.
            visual = self._build_cls_only_visual(clip_i_cls)
            budgets = torch.zeros((bsz, gops), device=clip_i_cls.device, dtype=torch.long)
            gate_mean = zero_diag
            action_norm = zero_diag
            budget_mean = zero_diag
            budget_std = zero_diag
            patch_diversity = zero_diag
        else:
            motion_tokens, residual_tokens = self._extract_motion_residual_tokens(
                motion_vectors,
                input_mask_mv,
                residual,
                input_mask_res,
                clip_i_cls,
            )

            bg_patches = clip_i_spatial.reshape(bsz * gops, 196, 768)
            action_bg = self.action_encoder(motion_tokens, residual_tokens, bg_patches)
            action = action_bg.view(bsz, gops, 8, 768)

            budgets = self.budget_allocator(clip_i_cls, action, valid_gop_mask)
            routed = self.patch_router(clip_i_cls, action, clip_i_spatial, budgets)

            # Token-diversity + internal-attention probes (defensive: never crash).
            motion_within_pairc = self._within_pairc(motion_tokens, clip_i_cls.device)
            residual_within_pairc = self._within_pairc(residual_tokens, clip_i_cls.device)
            action_within_pairc = self._within_pairc(action_bg, clip_i_cls.device)
            patch_within_pairc = self._within_pairc(routed["weighted_patches"], clip_i_cls.device)
            aep = getattr(self.action_encoder, "attn_probe", {}) or {}
            ae_attn_motion = aep.get("ae_attn_motion", ae_attn_motion)
            ae_attn_residual = aep.get("ae_attn_residual", ae_attn_residual)
            ae_patch_top10 = aep.get("ae_patch_top10", ae_patch_top10)
            rp = getattr(self.patch_router, "attn_probe", {}) or {}
            router_cls_act_agree = rp.get("router_cls_act_agree", router_cls_act_agree)
            router_patch_top10 = rp.get("router_patch_top10", router_patch_top10)

            # Diagnostics: per-batch health signals for the AGDTR + Action stack.
            with torch.no_grad():
                action_norm = action.float().norm(dim=-1).mean()
                budgets_f = budgets.float()
                valid_gops = valid_gop_mask.float().sum(dim=1).clamp_min(1.0)
                budget_mean = (budgets_f.sum(dim=1) / valid_gops).mean()
                budget_std = budgets_f.std(dim=1, unbiased=False).mean()
                patch_indices_t = routed["patch_indices"]
                patch_diversity = torch.tensor(0.0, device=action.device)
                for b in range(bsz):
                    idx_b = patch_indices_t[b]
                    patch_diversity = patch_diversity + (idx_b.unique().numel() / max(int(idx_b.numel()), 1))
                patch_diversity = patch_diversity / max(bsz, 1)

            visual = self._build_visual_payload(
                clip_i_cls=clip_i_cls,
                action_tokens=action,
                weighted_patches=routed["weighted_patches"],
                patch_indices=routed["patch_indices"],
                patch_gop_ids=routed["patch_gop_ids"],
            )
            gate_mean = routed["gate_mean"]

        # Post-projection magnitude probe — tells you whether GPT-2 even SEES
        # each block. If patch_norm collapses near 0, the AGDTR sigmoid gates
        # have shut and GPT-2 only reads CLS+Action. If action_norm_post is
        # tiny, the Modality Projector has zeroed out the action stream.
        with torch.no_grad():
            cls_block = visual[:, :gops, :]
            act_block = visual[:, gops:gops + gops * 8, :]
            patch_block = visual[:, gops + gops * 8:, :]
            cls_norm_post = cls_block.float().norm(dim=-1).mean()
            act_norm_post = act_block.float().norm(dim=-1).mean() if act_block.shape[1] > 0 else zero_diag
            patch_norm_post = patch_block.float().norm(dim=-1).mean() if patch_block.shape[1] > 0 else zero_diag

        # Optional block-dropout: during training, randomly suppress one block
        # type so GPT-2 cannot collapse to relying on a single source. Default
        # off (p=0); flip via base.yaml if attribution metrics show dominance.
        if self.training and self.block_dropout_p > 0.0:
            r = torch.rand(1, device=visual.device).item()
            if r < self.block_dropout_p:
                which = int(torch.randint(0, 3, (1,)).item())
                if which == 0:
                    visual = torch.cat([torch.zeros_like(cls_block), act_block, patch_block], dim=1)
                elif which == 1:
                    visual = torch.cat([cls_block, torch.zeros_like(act_block), patch_block], dim=1)
                else:
                    visual = torch.cat([cls_block, act_block, torch.zeros_like(patch_block)], dim=1)

        vis_end = self.vis_end.expand(bsz, -1, -1)

        bos_id = self.gpt2.config.bos_token_id
        if bos_id is None:
            bos_id = self.gpt2.config.eos_token_id
        bos = torch.full((bsz, 1), bos_id, dtype=input_ids.dtype, device=input_ids.device)
        text_ids = torch.cat([bos, input_ids], dim=1)

        text_embeds = self._text_embedding_layer()(text_ids)
        inputs_embeds = torch.cat([visual, vis_end, text_embeds], dim=1)

        vis_mask = torch.ones((bsz, visual.shape[1] + 1), dtype=attention_mask.dtype, device=attention_mask.device)
        text_mask = torch.cat([torch.ones((bsz, 1), dtype=attention_mask.dtype, device=attention_mask.device), attention_mask], dim=1)
        full_mask = torch.cat([vis_mask, text_mask], dim=1)

        ignore_prefix = torch.full((bsz, visual.shape[1] + 1), -100, dtype=labels.dtype, device=labels.device)
        text_labels = torch.cat([
            torch.full((bsz, 1), -100, dtype=labels.dtype, device=labels.device),
            labels,
        ], dim=1)
        full_labels = torch.cat([ignore_prefix, text_labels], dim=1)

        request_attn = bool(self.force_probe) or (self.training and self.attn_probe_every > 0 and (self._fwd_step % self.attn_probe_every == 0))
        self.force_probe = False
        out = self.gpt2(
            inputs_embeds=inputs_embeds,
            attention_mask=full_mask,
            return_dict=True,
            output_attentions=request_attn,
        )

        # Caption→Visual attention attribution. Tracks which fraction of GPT-2's
        # attention from the caption tokens lands on the [CLS / Action / Patch]
        # blocks. If patch_attn ≪ cls_attn, GPT-2 is largely ignoring the AGDTR.
        cls_attn = act_attn = patch_attn = torch.tensor(0.0, device=visual.device)
        if request_attn and out.attentions is not None:
            with torch.no_grad():
                vis_n = visual.shape[1]
                # Clamp to actual prefix length: in cls_only the prefix is just
                # the `gops` CLS tokens, so ACT/PATCH buckets collapse to empty
                # instead of spilling into VIS_END/BOS/caption columns.
                cls_end = min(gops, vis_n)
                act_end = min(gops + gops * 8, vis_n)
                # Average attention mass over all layers and heads, restricted
                # to caption-token rows (everything past VIS_END+BOS).
                tot_cls = tot_act = tot_pat = torch.tensor(0.0, device=visual.device)
                for layer_attn in out.attentions:
                    a = torch.nan_to_num(layer_attn.float(), nan=0.0).mean(dim=1)
                    cap_rows = a[:, vis_n + 1:, :]      # caption queries only
                    tot_cls = tot_cls + cap_rows[:, :, :cls_end].sum(dim=-1).mean()
                    tot_act = tot_act + cap_rows[:, :, cls_end:act_end].sum(dim=-1).mean()
                    tot_pat = tot_pat + cap_rows[:, :, act_end:vis_n].sum(dim=-1).mean()
                n_layers = max(float(len(out.attentions)), 1.0)
                cls_attn = tot_cls / n_layers
                act_attn = tot_act / n_layers
                patch_attn = tot_pat / n_layers
        self._fwd_step += 1

        return {
            "logits": out.logits,
            "labels": full_labels,
            "gop_budgets": budgets,
            "gate_mean": gate_mean,
            "action_norm": action_norm,
            "budget_mean": budget_mean,
            "budget_std": budget_std,
            "patch_diversity": patch_diversity,
            "cls_norm_post": cls_norm_post,
            "act_norm_post": act_norm_post,
            "patch_norm_post": patch_norm_post,
            "attn_cls_mass": cls_attn,
            "attn_act_mass": act_attn,
            "attn_patch_mass": patch_attn,
            "cls_within_pairc": cls_within_pairc,
            "patch_within_pairc": patch_within_pairc,
            "motion_within_pairc": motion_within_pairc,
            "residual_within_pairc": residual_within_pairc,
            "action_within_pairc": action_within_pairc,
            "ae_attn_motion": ae_attn_motion,
            "ae_attn_residual": ae_attn_residual,
            "ae_patch_top10": ae_patch_top10,
            "router_cls_act_agree": router_cls_act_agree,
            "router_patch_top10": router_patch_top10,
        }

    @torch.no_grad()
    def generate(
        self,
        clip_i_cls: Optional[torch.Tensor],
        clip_i_spatial: Optional[torch.Tensor],
        motion_vectors: torch.Tensor,
        input_mask_mv: torch.Tensor,
        input_mask_gop: Optional[torch.Tensor] = None,
        residual: Optional[torch.Tensor] = None,
        input_mask_res: Optional[torch.Tensor] = None,
        iframe: Optional[torch.Tensor] = None,
        max_new_tokens: int = 60,
        min_new_tokens: int = 5,
        num_beams: int = 4,
        no_repeat_ngram_size: int = 3,
        length_penalty: float = 1.0,
    ) -> torch.Tensor:
        self.eval()
        if (clip_i_cls is None or clip_i_spatial is None) and (iframe is None or not self._has_vision_tower()):
            raise RuntimeError("Need clip_i_cls/clip_i_spatial or raw iframe with a vision tower loaded.")

        if clip_i_cls is None or clip_i_spatial is None:
            clip_i_cls, clip_i_spatial = self._encode_iframe(iframe)

        clip_i_cls = clip_i_cls.float()
        clip_i_spatial = clip_i_spatial.float()
        motion_vectors = motion_vectors.float()

        bsz, gops = clip_i_cls.shape[:2]
        if input_mask_gop is None:
            valid_gop_mask = torch.ones((bsz, gops), device=clip_i_cls.device, dtype=torch.bool)
        else:
            valid_gop_mask = (~input_mask_gop.bool()) if input_mask_gop.dtype == torch.bool else (1 - input_mask_gop.long()).bool()

        if self.cls_only:
            visual = self._build_cls_only_visual(clip_i_cls)
        else:
            motion_tokens, residual_tokens = self._extract_motion_residual_tokens(
                motion_vectors,
                input_mask_mv,
                residual,
                input_mask_res,
                clip_i_cls,
            )

            action = self.action_encoder(
                motion_tokens,
                residual_tokens,
                clip_i_spatial.view(bsz * gops, 196, 768),
            ).view(bsz, gops, 8, 768)

            budgets = self.budget_allocator(clip_i_cls, action, valid_gop_mask)
            routed = self.patch_router(clip_i_cls, action, clip_i_spatial, budgets)
            visual = self._build_visual_payload(
                clip_i_cls=clip_i_cls,
                action_tokens=action,
                weighted_patches=routed["weighted_patches"],
                patch_indices=routed["patch_indices"],
                patch_gop_ids=routed["patch_gop_ids"],
            )

        vis_end = self.vis_end.expand(bsz, -1, -1)
        bos_id = self.gpt2.config.bos_token_id
        if bos_id is None:
            bos_id = self.gpt2.config.eos_token_id
        bos = torch.full((bsz, 1), bos_id, dtype=torch.long, device=clip_i_cls.device)
        bos_emb = self._text_embedding_layer()(bos)

        prefix = torch.cat([visual, vis_end, bos_emb], dim=1)
        prefix_mask = torch.ones((bsz, prefix.shape[1]), dtype=torch.long, device=clip_i_cls.device)

        return self.gpt2.generate(
            inputs_embeds=prefix,
            attention_mask=prefix_mask,
            max_new_tokens=max_new_tokens,
            min_new_tokens=min_new_tokens,
            num_beams=num_beams,
            no_repeat_ngram_size=no_repeat_ngram_size,
            length_penalty=length_penalty,
            early_stopping=True,
            pad_token_id=self.gpt2.config.eos_token_id,
            eos_token_id=self.gpt2.config.eos_token_id,
        )
