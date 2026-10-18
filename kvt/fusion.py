"""1017 big->small FUSION: a "dual prefill" source = the big model's cache followed by the small (decode) model's OWN
cache of the same prefix, so a linear KVLingo map can read [the small model's own K/V at the target layer ; the big
model's relative-depth band] (scratchpads/1017_bigsmall_brainstorm.md I1; tools/fusion_1017.py).

Registry name ``"<big>&<small>"`` (kvt.registry.DUAL, e.g. "8B&1.7B"): ``load_model`` returns a
:class:`DualPrefillModel`; ``resolve`` returns the big model's pin (tokenizer / revision / source model id). The
source cache has big-layers 0..Lb-1, then small-layers Lb..Lb+Ls-1. Both are Qwen3 with 8 KV heads x 128 and the same
RoPE (theta 1e6), so the big model's rotary strips every layer's keys.

The PREFILL interface (``model(input_ids, use_cache=True, logits_to_keep=...)``), optionally EXTENDING a dual cache
(``past_key_values`` = a previous call's [big ; small] layers: each model extends its own part -- protocol B's "full"
split extends the context cache with the question). ``use_cache=False`` goes to the big model alone (its logits)."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch


class DualPrefillModel(torch.nn.Module):
    def __init__(self, big: Any, small: Any) -> None:
        super().__init__()
        self.big, self.small = big, small
        self.model = big.model  # rotary_emb for kvt.modeling.QwenRotaryAdapter (identical RoPE in both models)
        self.config = big.config
        self.n_big = int(big.config.num_hidden_layers)
        self.n_small = int(small.config.num_hidden_layers)

    def forward(self, input_ids: Any = None, use_cache: bool = True, logits_to_keep: int = 0, **kw: Any) -> Any:
        from .cache_adapter import to_legacy_cache

        if not use_cache:
            return self.big(input_ids=input_ids, use_cache=use_cache, logits_to_keep=logits_to_keep, **kw)
        dev_b = next(self.big.parameters()).device
        dev_s = next(self.small.parameters()).device
        past = kw.pop("past_key_values", None)
        kb, ks = dict(kw), dict(kw)
        if past is not None:  # EXTEND a dual cache (protocol B: the context cache, then the question): split it per model
            from .cache_adapter import create_dynamic_cache

            legacy = tuple(to_legacy_cache(past))
            if len(legacy) != self.n_big + self.n_small:
                raise ValueError(f"DualPrefillModel: past cache has {len(legacy)} layers, expected "
                                 f"{self.n_big} + {self.n_small}")
            kb["past_key_values"] = create_dynamic_cache([(k.to(dev_b), v.to(dev_b)) for k, v in legacy[:self.n_big]])
            ks["past_key_values"] = create_dynamic_cache([(k.to(dev_s), v.to(dev_s)) for k, v in legacy[self.n_big:]])
            for d_, dev in ((kb, dev_b), (ks, dev_s)):
                for name in ("cache_position", "position_ids"):
                    if d_.get(name) is not None:
                        d_[name] = d_[name].to(dev)
        ob = self.big(input_ids=input_ids.to(dev_b), use_cache=True, logits_to_keep=logits_to_keep, **kb)
        os_ = self.small(input_ids=input_ids.to(dev_s), use_cache=True, logits_to_keep=1, **ks)
        legacy = tuple(to_legacy_cache(ob.past_key_values)) + tuple(
            (k.to(dev_b), v.to(dev_b)) for k, v in to_legacy_cache(os_.past_key_values))
        return SimpleNamespace(past_key_values=legacy, logits=ob.logits)


def fusion_base(n_big: int, n_small: int, n_kv: int, hd: int, nu: int, model_id: str = "m", revision: str = "r",
                target_model_id: str = "t", target_revision: str = "r") -> Any:
    """TransferMapArtifact dual -> small: target layer t reads [the small model's own layer t (dual index n_big + t) ;
    the nu big layers nearest c(t) = t (n_big-1)/(n_small-1)] with W0 = the identity on the own block (zeros on the big
    band), no means: at init the mapped cache IS the small model's native cache."""
    from .layer_selection import relative_depth_scores, select_top_k_source_layers
    from .mapper import LinearHeadMap, TargetLayerMap, TransferMapArtifact

    scores = relative_depth_scores(n_big, n_small)
    maps = []
    for t in range(n_small):
        band = tuple(select_top_k_source_layers(scores, target_layer=t, k=nu))
        src = (n_big + t, *band)
        in_f = len(src) * n_kv * hd
        heads = {}
        for kind in ("key", "value"):
            hm = []
            for h in range(n_kv):
                w = torch.zeros(in_f, hd)
                w[h * hd:(h + 1) * hd, :] = torch.eye(hd)  # block 0 = own layer t; head-major within a layer
                hm.append(LinearHeadMap(weights=w, x_mean=torch.zeros(in_f), y_mean=torch.zeros(hd),
                                        source_layers=src, target_layer=t, target_head=h, kind=kind))
            heads[kind] = tuple(hm)
        maps.append(TargetLayerMap(target_layer=t, source_layers=src, key_maps=heads["key"], value_maps=heads["value"]))
    return TransferMapArtifact(source_model_id=model_id, source_revision=revision, target_model_id=target_model_id,
                               target_revision=target_revision, layer_maps=tuple(maps), source_kv_heads=n_kv,
                               head_dim=hd, metadata={"fit": "fusion_base", "base": (
                                   f"identity on the decode model's own layer t (dual index {n_big}+t) + zero on the "
                                   f"big model's nu={nu} relative-depth band")})
