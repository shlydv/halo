"""Module-level fast kernel patching and selective gradient checkpointing for Muse Glimmer models."""

from __future__ import annotations

import logging
import types

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerModelOutputWithPast,
    apply_rotary_pos_emb,
    eager_attention_forward,
)

from halo.env import env_flag
from halo.kernels.fused_glu import resolve_fused_glu_mul
from halo.kernels.muse_glimmer import fused_mul_sigmoid
from halo.models.introspection.config_access import config_sources
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model
from halo.runtime.ranks import is_global_main_process

try:
    from liger_kernel.transformers import LigerRMSNorm
    from liger_kernel.transformers.rope import liger_rotary_pos_emb
except ImportError:
    LigerRMSNorm = None
    liger_rotary_pos_emb = None

logger = logging.getLogger(__name__)

_MUSE_FAST_KERNELS_ENABLED = env_flag("HALO_MUSE_FAST_KERNELS", True)


def is_muse_glimmer_model(model_or_config) -> bool:
    config = getattr(model_or_config, "config", model_or_config)
    if config is None:
        return False
    return any(
        getattr(src, "model_type", None) in ("muse_glimmer", "muse_glimmer_text") for src in config_sources(config)
    )


def _norm_eps(mod: nn.Module) -> float:
    return float(getattr(mod, "eps", getattr(mod, "variance_epsilon", 1e-6)))


def _native_muse_rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    has_weight = getattr(self, "with_scale", True) and getattr(self, "weight", None) is not None
    weight = self.weight.float() if has_weight else None
    out = F.rms_norm(hidden_states.float(), (hidden_states.shape[-1],), weight, _norm_eps(self))
    return out.to(hidden_states.dtype)


def _fast_muse_centered_rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    if hidden_states.is_cuda and LigerRMSNorm is not None:
        return LigerRMSNorm.forward(self, hidden_states)
    return self._halo_orig_centered_norm_forward(hidden_states)


def _fused_muse_mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.down_proj(self._halo_muse_glu(self.gate_proj(x), self.up_proj(x)))


def _fused_muse_attention_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    attention_mask: torch.Tensor | None = None,
    cache=None,
    **kwargs,
):
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    eps = _norm_eps(self.qk_norm)
    query_states = F.rms_norm(query_states.float(), (self.head_dim,), None, eps).to(query_states.dtype)
    key_states = F.rms_norm(key_states.float(), (self.head_dim,), None, eps).to(key_states.dtype)

    if position_embeddings is not None:
        cos, sin = position_embeddings
        liger_rope = getattr(self, "_halo_liger_rope", None)
        if liger_rope is not None and query_states.is_cuda:
            query_states, key_states = liger_rope(query_states, key_states, cos, sin)
        else:
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    if cache is not None:
        key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, eager_attention_forward
    )

    # RoPE is linear & orthogonal, so folding constant qk_scale_factor into softmax scaling is mathematically
    # identical to scaling query_states beforehand while saving 2x full-Q HBM passes per layer.
    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=self.attention_dropout if self.training else 0.0,
        scaling=self.scaling * self.qk_scale_factor,
        sliding_window=self.sliding_window,
        **kwargs,
    )

    attn_output = attn_output.reshape(*input_shape, -1)
    attn_output = fused_mul_sigmoid(attn_output, self.gate_proj(hidden_states))
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


def _fast_muse_composite_forward(
    self,
    input_ids=None,
    attention_mask=None,
    position_ids=None,
    cache=None,
    inputs_embeds=None,
    use_cache=None,
    pixel_values=None,
    image_grid_thw=None,
    pixel_values_videos=None,
    video_grid_thw=None,
    mm_encoder_outputs=None,
    **kwargs,
):
    if (
        pixel_values is None
        and pixel_values_videos is None
        and mm_encoder_outputs is None
        and inputs_embeds is None
        and input_ids is not None
    ):
        outputs = self.language_model(
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
            cache=cache,
            inputs_embeds=None,
            use_cache=use_cache,
            **kwargs,
        )
        return MuseGlimmerModelOutputWithPast(**outputs, image_outputs=None, video_outputs=None)
    return self._halo_orig_muse_forward(
        input_ids=input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        cache=cache,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        pixel_values_videos=pixel_values_videos,
        video_grid_thw=video_grid_thw,
        mm_encoder_outputs=mm_encoder_outputs,
        **kwargs,
    )


def apply_muse_glimmer_fast_kernels(model: nn.Module) -> bool:
    """Install fused Triton/Liger kernels on a Muse Glimmer model in place. Idempotent; returns True if applied."""
    if not _MUSE_FAST_KERNELS_ENABLED or not is_muse_glimmer_model(model):
        return False
    base = base_transformers_model(model)
    if getattr(base, "_halo_muse_fast_patched", False):
        return True

    counts = {"centered_norm": 0, "rms_norm": 0, "mlp": 0, "attn": 0}
    for mod in base.modules():
        cls_name = type(mod).__name__
        if cls_name == "MuseGlimmerTextCenteredRMSNorm" and LigerRMSNorm is not None:
            mod.variance_epsilon = _norm_eps(mod)
            mod.offset = 1.0
            mod.casting_mode = "gemma"
            mod.in_place = False
            mod.row_mode = None
            mod._halo_orig_centered_norm_forward = mod.forward
            mod.forward = types.MethodType(_fast_muse_centered_rms_norm_forward, mod)
            counts["centered_norm"] += 1
        elif cls_name == "MuseGlimmerRMSNorm":
            mod.forward = types.MethodType(_native_muse_rms_norm_forward, mod)
            counts["rms_norm"] += 1
        elif cls_name == "MuseGlimmerTextMLP":
            glu_fn = resolve_fused_glu_mul(mod.act_fn)
            if glu_fn is not None:
                mod._halo_muse_glu = glu_fn
                mod.forward = types.MethodType(_fused_muse_mlp_forward, mod)
                counts["mlp"] += 1
        elif cls_name == "MuseGlimmerTextAttention":
            mod._halo_liger_rope = liger_rotary_pos_emb
            mod.forward = types.MethodType(_fused_muse_attention_forward, mod)
            counts["attn"] += 1
        elif cls_name == "MuseGlimmerModel" and not hasattr(mod, "_halo_orig_muse_forward"):
            mod._halo_orig_muse_forward = mod.forward
            mod.forward = types.MethodType(_fast_muse_composite_forward, mod)

    base._halo_muse_fast_patched = True
    if is_global_main_process():
        logger.info(
            "Applied Muse Glimmer fast kernels: %d centered RMSNorms, %d RMSNorms, "
            "%d SwiGLU MLPs, %d gated attentions",
            counts["centered_norm"],
            counts["rms_norm"],
            counts["mlp"],
            counts["attn"],
        )
    return True


def configure_muse_selective_checkpointing(model: nn.Module, keep_gc_layers: int, *, log: bool = True) -> int:
    """Set gradient checkpointing on only the first ``keep_gc_layers`` decoder layers (preserving their installed
    checkpoint functions so the count can move safely between steps). Returns the number of uncheckpointed layers."""
    backbone = backbone_with_layers(base_transformers_model(model))
    layers = list(decoder_layers(backbone)) if backbone is not None else []
    if not layers or not any(getattr(layer, "_gradient_checkpointing_func", None) is not None for layer in layers):
        return 0
    keep = max(0, min(keep_gc_layers, len(layers)))
    uncheckpointed = 0
    for idx, layer in enumerate(layers):
        want_gc = idx < keep
        if getattr(layer, "gradient_checkpointing", False) != want_gc:
            layer.gradient_checkpointing = want_gc
        if not want_gc:
            uncheckpointed += 1
    if log and is_global_main_process():
        logger.info(
            "Muse Glimmer selective checkpointing: %d/%d decoder layers uncheckpointed (kept %d)",
            uncheckpointed,
            len(layers),
            keep,
        )
    return uncheckpointed
