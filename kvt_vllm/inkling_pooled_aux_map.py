"""All-position native Small5 cache residuals with fixed pooled causal history."""

import json
from pathlib import Path

import torch

from kvt_vllm.inkling_attention_aux_map import apply_attention_correction
from kvt_vllm.inkling_small_aux_map import AuxMapper as BaseMapper
from kvt_vllm.inkling_small_aux_map import AuxWeights as BaseWeights
from kvt_vllm.inkling_transfer import file_digest
from kvt_vllm.inkling_worker import _require
from scripts.inkling_pooled_progressive import PooledProgressiveAux


class AuxWeights(BaseWeights):
    def __init__(self, directory, device, temporal=None, global_conv_policy="mapped"):
        super().__init__(directory, device, temporal=None, global_conv_policy=global_conv_policy)
        _require(self.anchor == 5 and global_conv_policy == "mapped", "pooled residual pins native Small5")
        folder = Path(temporal) if temporal else directory / "attention"
        metadata = json.loads((folder / "complete.json").read_text())
        path = folder / "weights.pt"
        _require(file_digest(path) == metadata["sha256"], "pooled residual changed")
        obj = torch.load(path, weights_only=True, map_location=device)
        recipe, state = obj["recipe"], obj["state"]
        _require(
            recipe["format"] == "inkling-small5-pooled-progressive-readout-v1"
            and recipe["base_sha256"] == self.sha256
            and recipe["source_visit_limit"] == 6
            and recipe["small_aux_anchor"] == 5
            and recipe["all_prefix_positions"]
            and len(state["loc"]) == 6656,
            "pooled residual policy or feature layout changed",
        )
        self.attention = PooledProgressiveAux(
            6656,
            recipe["width"],
            state["loc"],
            state["inv"],
            state["scale"],
            anchor=5,
            heads=recipe["heads"],
            block_size=recipe["block_size"],
            progressive=recipe["progressive"],
        ).to(device)
        self.attention.load_state_dict(state)
        self.attention.eval()
        self.attention_sha256, self.attention_recipe = metadata["sha256"], recipe


class AuxMapper(BaseMapper):
    @torch.inference_mode()
    def replace_globals(self, head_length):
        result = BaseMapper.replace_globals(self, head_length)
        result.update(apply_attention_correction(self.arena, self.auxiliary, head_length))
        result["pooled_history"] = dict(
            block_size=self.auxiliary.attention.block_size,
            progressive=self.auxiliary.attention.progressive,
            all_original_positions=True,
            selector=False,
            implementation_sha256=file_digest(Path(__file__)),
        )
        return result
