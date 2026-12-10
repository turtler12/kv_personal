"""Distinct Mini12 + native Small5 global mapper; never accepts Mini6 proxies.

The initial validated native-anchor overlay also writes provisional late banks.
This diagnostic implementation overwrites them with the hybrid prediction; its
extra provisional work must be included in timing until a fused path is gated.
"""

import json
from pathlib import Path

import torch

from kvt_vllm.inkling_depth_transfer import DepthMapper
from kvt_vllm.inkling_small_aux_map import AuxMapper as BaseMapper
from kvt_vllm.inkling_small_aux_map import AuxWeights as BaseWeights
from kvt_vllm.inkling_transfer import file_digest
from kvt_vllm.inkling_worker import _require
from scripts.inkling_hybrid_anchor_fit import FEATURE_ORDER, FORMAT, ORDER


class AuxWeights(BaseWeights):
    def __init__(self, directory, device, temporal=None, global_conv_policy="mapped"):
        _require(temporal is None and global_conv_policy == "mapped", "hybrid policy is fixed")
        super().__init__(directory / "native-anchor-base", device, global_conv_policy=global_conv_policy)
        _require(self.anchor == 5, "hybrid requires native Small5")
        index = json.loads((directory / "index.json").read_text())
        _require(
            index["complete"] and index["format"] == FORMAT and index["source_visit_limit"] == 12,
            "hybrid checkpoint requires genuine Mini12",
        )
        _require(index["native_anchor_base_sha256"] == self.sha256, "hybrid native-anchor base changed")
        ref = index["selected"]
        path = directory / ref["path"]
        _require(file_digest(path) == ref["sha256"], "hybrid weights changed")
        obj = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
        _require(
            obj["format"] == FORMAT
            and tuple(obj["feature_order"]) == FEATURE_ORDER
            and tuple(obj["output_order"]) == ORDER
            and obj["W"].shape == (8704, 14336)
            and obj["bias"].shape == (14336,),
            "hybrid feature layout differs",
        )
        self.hybrid_w = obj["W"].to(device=device, dtype=torch.bfloat16)
        self.hybrid_bias = obj["bias"].to(device=device, dtype=torch.bfloat16)
        self.hybrid_sha256 = file_digest(directory / "index.json")


@torch.inference_mode()
def apply_hybrid_globals(arena, weights, head_length):
    _require(arena.config.get("source_visit_limit") == 12, "hybrid source is not Mini12")
    length, device = arena.config["length"], weights.hybrid_w.device
    tw = arena.config["target"]["identity"]["world"]
    sw = arena.config["source"]["identity"]["world"]
    parts = []
    for role, world, visit in (("target", tw, 5), ("source", sw, 11)):
        for state in ("cached_k", "cached_v"):
            bank = torch.cat(
                [arena.tensor(f"{role}/{r}/{visit}/{state}").flatten(1).to(device) for r in range(world)], 1
            )
            _require(bank.shape == (length, 1024), "hybrid must use every original prefix position")
            parts.append(bank)
    embeddings = arena.tensor("embeddings").flatten(1).to(device)
    _require(embeddings.shape == (length, 4608), "hybrid embedding layout differs")
    for start in range(head_length, length, 512):
        stop = min(length, start + 512)
        x = torch.cat([part[start:stop] for part in parts] + [embeddings[start:stop]], 1)
        values = (x @ weights.hybrid_w + weights.hybrid_bias).reshape(-1, 14, 1024)
        _require(torch.isfinite(values).all(), "hybrid predicted nonfinite state")
        for group, name in enumerate(ORDER):
            visit, state = name.split(".")
            for rank in range(tw):
                dest = arena.tensor(f"target/{rank}/{visit}/{state}").flatten(1)
                _require(dest.shape == (length, 1024 // tw), "hybrid receiver shape differs")
                dest[start:stop].copy_(values[:, group, rank * 1024 // tw : (rank + 1) * 1024 // tw])
    for target_device in {arena.buffers[f"target/{r}"].device for r in range(tw)}:
        if target_device.type == "cuda":
            torch.cuda.synchronize(target_device)
    return dict(
        hybrid_index_sha256=weights.hybrid_sha256,
        source_visit_limit=12,
        feature_order=FEATURE_ORDER,
        all_original_prefix_positions=True,
        native_head_tokens=head_length,
        implementation_sha256=file_digest(Path(__file__)),
        provisional_affine_overlay_executed=True,
        timing_claim=False,
    )


class AuxMapper(BaseMapper):
    def __init__(self, *args, auxiliary, capture, result_root, **kwargs):
        DepthMapper.__init__(self, *args, **kwargs)
        _require(self.depth == 12, "hybrid runtime rejects Mini6 source")
        self.auxiliary, self.capture, self.result_root = auxiliary, capture, result_root

    @torch.inference_mode()
    def replace_globals(self, head_length):
        result = BaseMapper.replace_globals(self, head_length)
        result.update(apply_hybrid_globals(self.arena, self.auxiliary, head_length))
        return result
