"""Stream a linear-attention correction from native Small5/11 anchors into later global K/V."""

import json
from pathlib import Path

import torch

from kvt_vllm.inkling_small_aux_map import AuxMapper as BaseMapper
from kvt_vllm.inkling_small_aux_map import AuxWeights as BaseWeights
from kvt_vllm.inkling_transfer import file_digest
from kvt_vllm.inkling_worker import _require
from scripts.inkling_anchor_associative_fit import AnchorMemory
from scripts.inkling_associative_global import AssociativeGlobal


class AuxWeights(BaseWeights):
    def __init__(self, directory, device, temporal=None, global_conv_policy="mapped"):
        super().__init__(directory, device, temporal=None, global_conv_policy=global_conv_policy)
        trained = Path(temporal) if temporal else directory / "anchor-memory"
        receipt = json.loads((trained / "complete.json").read_text())
        recipe = receipt["recipe"]
        _require(
            self.anchor == recipe["anchor"]
            and self.anchor in (5, 11)
            and recipe["base_sha256"] == self.sha256
            and recipe["format"] == "inkling-associative-small-anchor-v1"
            and recipe["memory_source_sha256"] == file_digest(Path(AssociativeGlobal.memory.__code__.co_filename))
            and recipe["source_sha256"] == file_digest(Path(AnchorMemory.isolated.__code__.co_filename)),
            "different anchor, base or memory implementation",
        )
        p = trained / "weights.pt"
        _require(file_digest(p) == receipt["sha256"], "anchor memory weights changed")
        obj = torch.load(p, weights_only=True, map_location="cpu", mmap=True)
        _require(obj["recipe"] == recipe, "different training metadata")
        st = obj["state"]
        self.memory = AnchorMemory(len(st["loc"]), recipe["width"], st["loc"], st["inv"], st["scale"])
        self.memory.load_state_dict(st)
        self.memory.to(device).eval()
        self.memory_sha256 = receipt["sha256"]


@torch.inference_mode()
def apply_memory(arena, weights, head):
    device = weights.w.device
    early = [
        arena.tensor(f"target/{r}/{v}/{s}").flatten(1)
        for v in weights.exact
        for s in ("cached_k", "cached_v")
        for r in range(8)
    ]
    early.append(arena.tensor("embeddings").flatten(1))
    destinations = {
        (g, r, col): arena.tensor(f"target/{r}/{v}/{s}").flatten(1)
        for g, v in enumerate(range(5, 48, 6))
        if v > weights.anchor
        for r in range(8)
        for col, s in enumerate(("cached_k", "cached_v"))
    }
    net = weights.memory
    n = arena.config["length"]
    state = None
    for lo in range(0, n, 1024):
        hi = min(n, lo + 1024)
        start = max(0, lo - 21)
        x = torch.cat([a[start:hi].to(device) for a in early], 1)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            h, state = net.stream(x, lo - start, state)
            write = max(lo, head)
            if write >= hi:
                continue
            delta = (
                torch.einsum("tw,grswd->tgrsd", h[write - lo :], net.output).float() * net.scale[None, :, :, :, None]
            )
        _require(torch.isfinite(delta).all(), "invalid associative value")
        for (g, r, col), target in destinations.items():
            target[write:hi].copy_((target[write:hi].to(device).float() + delta[:, g, r, col]).bfloat16())
    for d in {t.device for t in destinations.values()}:
        if d.type == "cuda":
            torch.cuda.synchronize(d)
    return dict(
        associative_sha256=weights.memory_sha256,
        associative_anchor=weights.anchor,
        fully_causal=True,
        covered_context_tokens=n,
        translated_after_opening=n - head,
        history_elements=state.numel(),
    )


class AuxMapper(BaseMapper):
    @torch.inference_mode()
    def replace_globals(self, head_length):
        result = super().replace_globals(head_length)
        result.update(apply_memory(self.arena, self.auxiliary, head_length))
        return result
