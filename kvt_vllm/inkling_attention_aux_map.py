"""Full-position causal softmax correction of native-anchor global cache maps."""

import json
from pathlib import Path

import torch

from kvt_vllm.inkling_small_aux_map import AuxMapper as BaseMapper
from kvt_vllm.inkling_small_aux_map import AuxWeights as BaseWeights
from kvt_vllm.inkling_transfer import file_digest
from kvt_vllm.inkling_worker import _require
from scripts.inkling_attention_aux_fit import GlobalAttentionAux


class AuxWeights(BaseWeights):
    def __init__(self, directory, device, temporal=None, global_conv_policy="mapped"):
        super().__init__(directory, device, temporal=None, global_conv_policy=global_conv_policy)
        _require(self.anchor == 17 and global_conv_policy == "mapped", "attention candidate requires native anchor17")
        trained = Path(temporal) if temporal else directory / "attention"
        metadata = json.loads((trained / "complete.json").read_text())
        path = trained / "weights.pt"
        _require(file_digest(path) == metadata["sha256"], "attention checkpoint changed")
        obj = torch.load(path, weights_only=True, map_location=device)
        recipe, state = obj["recipe"], obj["state"]
        _require(
            recipe["format"] == "inkling-native-aux17-full-attention-v1"
            and recipe["base_sha256"] == self.sha256
            and recipe["source_visit_limit"] == 6
            and recipe["small_aux_anchor"] == 17
            and recipe["causal"] is True,
            "attention candidate base or geometry differs",
        )
        self.attention = GlobalAttentionAux(
            len(state["loc"]), recipe["width"], state["loc"], state["inv"], state["scale"], heads=recipe["heads"]
        ).to(device)
        self.attention.load_state_dict(state)
        self.attention.eval()
        self.attention_sha256 = metadata["sha256"]
        self.attention_recipe = recipe


@torch.inference_mode()
def apply_attention_correction(arena, weights, head_length):
    """Apply the same learned correction to live or verified disk-staged target tensors."""
    device = weights.w.device
    world = arena.config["target"]["identity"]["world"]
    parts = []
    for visit in weights.exact:
        for state in ("cached_k", "cached_v"):
            parts.append(
                torch.cat([arena.tensor(f"target/{r}/{visit}/{state}").flatten(1).to(device) for r in range(world)], 1)
            )
    x = torch.cat([*parts, arena.tensor("embeddings").flatten(1).to(device)], 1)
    _require(len(x) == arena.config["length"], "attention correction omitted prefix rows")
    with torch.autocast(device.type, dtype=torch.bfloat16):
        h = weights.attention.encode(x)
    _require(torch.isfinite(h).all(), "nonfinite full-prefix attention features")
    for group, visit in enumerate(range(5, 48, 6)):
        if visit <= weights.anchor:
            continue
        for rank in range(world):
            with torch.autocast(device.type, dtype=torch.bfloat16):
                delta = weights.attention.correction(h, group, rank)
            _require(torch.isfinite(delta).all(), "nonfinite attention correction")
            for column, state in enumerate(("cached_k", "cached_v")):
                target = arena.tensor(f"target/{rank}/{visit}/{state}").flatten(1)
                target[head_length:].copy_(
                    (target[head_length:].to(device).float() + delta[head_length:, column]).bfloat16()
                )
    for target_device in {arena.buffers[f"target/{r}"].device for r in range(world)}:
        if target_device.type == "cuda":
            torch.cuda.synchronize(target_device)
    return dict(
        attention_weights_sha256=weights.attention_sha256,
        attention_format=weights.attention_recipe["format"],
        attention_causal=True,
        attention_original_prefix_rows=len(x),
        attention_width=weights.attention.width,
        attention_heads=weights.attention.heads,
    )


class AuxMapper(BaseMapper):
    @torch.inference_mode()
    def replace_globals(self, head_length):
        result = BaseMapper.replace_globals(self, head_length)
        result.update(apply_attention_correction(self.arena, self.auxiliary, head_length))
        return result
