"""Replace late global output-convolution buffers from exact native early state."""

import json

import torch

from kvt_vllm.inkling_map import _start
from kvt_vllm.inkling_small_aux_map import AuxMapper
from kvt_vllm.inkling_transfer import file_digest
from kvt_vllm.inkling_worker import _require
from scripts.inkling_aux_conv_fit import FORMAT, target_global_visits


class NativeConvolutionWeights:
    def __init__(self, directory, device):
        index = json.loads((directory / "index.json").read_text())
        _require(index["complete"] and index["format"] == FORMAT, "incomplete native convolution fit")
        self.source_visit = index["source_visit"]
        self.sha256 = file_digest(directory / "index.json")
        expected = {f"{v}.{s}" for v in target_global_visits(self.source_visit) for s in ("conv_attn", "conv_mlp")}
        _require(set(index["maps"]) == expected, "missing convolution heads")
        self.maps = {}
        for key, ref in index["maps"].items():
            path = directory / ref["path"]
            _require(file_digest(path) == ref["sha256"], "native convolution weights changed")
            obj = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
            _require(
                obj["source_visit"] == self.source_visit and obj["W"].shape == (4608, 4608), "wrong source geometry"
            )
            self.maps[key] = (
                obj["W"].to(device=device, dtype=torch.bfloat16),
                obj["bias"].to(device=device, dtype=torch.bfloat16),
            )


def replace_convolutions(arena, weights, head_length, exact_before):
    _require(weights.source_visit < exact_before, "convolution source must be an exact native completed block")
    count = 0
    for key, (w, bias) in weights.maps.items():
        visit, state = key.split(".")
        visit = int(visit)
        if visit < exact_before:
            continue
        source = arena.tensor(f"target/0/{weights.source_visit}/{state}").flatten(1)
        start = _start(arena.config["target"]["signature"][visit], state, arena.config["length"])
        _require(
            start == _start(arena.config["target"]["signature"][weights.source_visit], state, arena.config["length"]),
            "convolution positions differ",
        )
        pred = source.to(w.device) @ w + bias
        offset = max(0, head_length - start)
        for rank in range(arena.config["target"]["identity"]["world"]):
            target = arena.tensor(f"target/{rank}/{visit}/{state}").flatten(1)
            _require(target.shape == pred.shape, "convolution output geometry differs")
            target[offset:].copy_(pred[offset:])
            count += 1
    return count


class NativeConvolutionMapper(AuxMapper):
    def __init__(self, *args, convolution, **kwargs):
        super().__init__(*args, **kwargs)
        self.convolution = convolution
        _require(
            self.capture.get("capture_early") and self.auxiliary.global_conv_policy == "mapped",
            "requires exact early state and separate learned policy",
        )

    def replace_globals(self, head_length):
        result = super().replace_globals(head_length)
        result["native_convolution_tensors"] = replace_convolutions(
            self.arena, self.convolution, head_length, self.auxiliary.anchor
        )
        for device in {
            self.arena.buffers[f"target/{r}"].device for r in range(self.arena.config["target"]["identity"]["world"])
        }:
            torch.cuda.synchronize(device)
        result["native_convolution_index_sha256"] = self.convolution.sha256
        return result
