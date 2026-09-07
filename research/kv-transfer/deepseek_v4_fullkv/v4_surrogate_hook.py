"""Research-only DeepSeek V4 full-prompt state surrogate hook.

The working candidate preserves every prompt token and executes native target
attention so vLLM writes target-shaped mixed cache state.  For selected final
prefill layers it bypasses the routed FFN, then uses the complete target for
decode and DSpark verification.

This is approximate prompt state.  It is not safe to present as exact target
inference, and ``v4_moe_only_global`` is only valid for isolated serial tests.
"""

import os
import re

import torch
import vllm.models.deepseek_v4.nvidia.model as _v4m

CUTOFF = int(os.environ.get("FULLKV_MOE_CUTOFF", "41"))
MIN_TOKENS = int(os.environ.get("FULLKV_MIN_PREFILL_TOKENS", "16"))
MODE = os.environ.get("FULLKV_MODE", "v4_moe_only")


def _layer_index(attention) -> int:
    match = re.search(r"layers\.(\d+)\.", str(getattr(attention, "prefix", "")))
    return int(match.group(1)) if match else -1


def _selected_on_all_ep_ranks(layer_idx: int, token_count: int, device) -> bool:
    selected = layer_idx >= CUTOFF and token_count >= MIN_TOKENS
    if MODE != "v4_moe_only_global" or layer_idx < CUTOFF:
        return selected

    # Expert parallelism spans the DP ranks.  During an isolated serial test,
    # synchronize the prefill decision so every rank either enters or bypasses
    # the routed-FFN collectives.  Concurrent decode and prefill must not use
    # this mode because one global decision would apply to both request types.
    global_prefill = torch.tensor(int(selected), dtype=torch.int32, device=device)
    torch.distributed.all_reduce(global_prefill, op=torch.distributed.ReduceOp.MAX)
    return bool(global_prefill.item())


def fullkv_v4_decoder_override(
    self, x, positions, input_ids, post_mix=None, res_mix=None, residual=None
):
    """Return an overridden V4 decoder result, or ``None`` for native execution."""
    if MODE not in {"v4_moe_only", "v4_moe_only_global"}:
        return None

    layer_idx = _layer_index(self.attn)
    if not _selected_on_all_ep_ranks(layer_idx, positions.shape[0], x.device):
        return None

    attn_norm_weight = self.attn_norm.weight.data
    attn_norm_eps = self.attn_norm.variance_epsilon
    if residual is None:
        residual = x
        post_mix, res_mix, x = _v4m.mhc_pre_tilelang(
            x,
            self.hc_attn_fn,
            self.hc_attn_scale,
            self.hc_attn_base,
            self.rms_norm_eps,
            self.hc_eps,
            self.hc_eps,
            self.hc_post_alpha,
            self.hc_sinkhorn_iters,
            norm_weight=attn_norm_weight,
            norm_eps=attn_norm_eps,
        )
    else:
        residual, post_mix, res_mix, x = _v4m.mhc_fused_post_pre_tilelang(
            x,
            residual,
            post_mix,
            res_mix,
            self.hc_attn_fn,
            self.hc_attn_scale,
            self.hc_attn_base,
            self.rms_norm_eps,
            self.hc_eps,
            self.hc_eps,
            self.hc_post_alpha,
            self.hc_sinkhorn_iters,
            n_splits=1,
            tile_n=1,
            norm_weight=attn_norm_weight,
            norm_eps=attn_norm_eps,
        )

    # Native V4 attention constructs the real MLA, CSA/HCA, and indexer state.
    x = self.attn(positions, x, None)

    # Preserve the native mHC transition while replacing this prefill layer's
    # expensive routed FFN contribution with zero.  Decode calls are shorter
    # than MIN_TOKENS and therefore execute the complete target layer.
    ffn_norm_weight = self.ffn_norm.weight.data
    ffn_norm_eps = self.ffn_norm.variance_epsilon
    residual, post_mix, res_mix, x = _v4m.mhc_fused_post_pre_tilelang(
        x,
        residual,
        post_mix,
        res_mix,
        self.hc_ffn_fn,
        self.hc_ffn_scale,
        self.hc_ffn_base,
        self.rms_norm_eps,
        self.hc_eps,
        self.hc_eps,
        self.hc_post_alpha,
        self.hc_sinkhorn_iters,
        n_splits=1,
        tile_n=1,
        norm_weight=ffn_norm_weight,
        norm_eps=ffn_norm_eps,
    )
    return torch.zeros_like(x), residual, post_mix, res_mix


print(
    f"FULLKV_PATCH_ACTIVE mode={MODE} cutoff={CUTOFF} min_tokens={MIN_TOKENS}",
    flush=True,
)
