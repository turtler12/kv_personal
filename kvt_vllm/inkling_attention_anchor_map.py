"""Full-position causal softmax correction of native-anchor global cache maps."""

import json
from pathlib import Path

import torch

from kvt_vllm.inkling_attention_aux_map import apply_attention_correction
from kvt_vllm.inkling_small_aux_map import AuxMapper as BaseMapper
from kvt_vllm.inkling_small_aux_map import AuxWeights as BaseWeights
from kvt_vllm.inkling_transfer import file_digest
from kvt_vllm.inkling_worker import _require
from scripts.inkling_attention_aux_fit import GlobalAttentionAux


class AuxWeights(BaseWeights):
    def __init__(self, directory, device, temporal=None, global_conv_policy="mapped"):
        super().__init__(directory, device, temporal=None, global_conv_policy=global_conv_policy)
        _require(
            self.anchor in (5, 11) and global_conv_policy == "mapped",
            "attention candidate requires native anchor5 or11",
        )
        trained = Path(temporal) if temporal else directory / "attention"
        metadata = json.loads((trained / "complete.json").read_text())
        path = trained / "weights.pt"
        _require(file_digest(path) == metadata["sha256"], "attention checkpoint changed")
        obj = torch.load(path, weights_only=True, map_location=device)
        recipe, state = obj["recipe"], obj["state"]
        _require(
            recipe["format"] == "inkling-native-anchor-full-attention-v1"
            and recipe["base_sha256"] == self.sha256
            and recipe["source_visit_limit"] == 6
            and recipe["small_aux_anchor"] == self.anchor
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


class AuxMapper(BaseMapper):
    @torch.inference_mode()
    def replace_globals(self, head_length):
        result = BaseMapper.replace_globals(self, head_length)
        result.update(apply_attention_correction(self.arena, self.auxiliary, head_length))
        return result
