"""Explicit nonlinear correction to a pinned frozen Inkling ridge checkpoint.

Prediction is ridge(x) + gate * scale * (SiLU(normalize(x) @ down + bias)
@ up + out_bias). Inputs retain the original canonical Mini feature order.
No Small token/state/context is an inference input. Unadapted maps pass through.
"""
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from scripts.inkling_ridge_fit import file_digest, require

FORMAT = "inkling-normalized-residual-v1"
TENSORS = ("mean", "invstd", "scale", "down", "bias", "up", "out_bias")


def correction(x, weights):
    hidden = F.silu(((x - weights["mean"]) * weights["invstd"]) @ weights["down"] + weights["bias"])
    return (hidden @ weights["up"] + weights["out_bias"]) * weights["scale"] * weights["gate"]


class ResidentResidual:
    format = FORMAT

    def __init__(self, directory, baseline, provenance, *, device="cpu"):
        self.directory, baseline = Path(directory), Path(baseline)
        self.device = torch.device(device)
        self.adapter_sha256 = file_digest(self.directory / "index.json")
        self.index = json.loads((self.directory / "index.json").read_text())
        self.closed = False
        run = self.index["run"]
        require(self.index["complete"] is True and run["format"] == FORMAT, "incomplete/unknown residual adapter")
        require(file_digest(baseline / "index.json") == run["baseline_index_sha256"], "residual baseline checkpoint differs")
        original = json.loads((baseline / "index.json").read_text())
        require(original["run"]["provenance"] == run["provenance"] == provenance, "residual model/capture provenance differs")
        self.baseline_maps = set(original["maps"])
        require(set(self.index["maps"]) == set(run["adapted_map_ids"]) <= self.baseline_maps, "residual maps incomplete or unknown")
        self.weights = {}
        for map_id, ref in self.index["maps"].items():
            path = (self.directory / ref["path"]).resolve()
            require(path.is_relative_to(self.directory.resolve()) and file_digest(path) == ref["sha256"], "residual file hash/path differs")
            value = torch.load(path, map_location="cpu", weights_only=True)
            require(value["run"] == run and value["map_id"] == map_id
                    and value["baseline_map_sha256"] == original["maps"][map_id]["sha256"], "residual lineage differs")
            w = value["weights"]
            a, b, rank = len(w["mean"]), len(w["scale"]), run["rank"]
            shapes = {"mean": (a,), "invstd": (a,), "scale": (b,), "down": (a, rank),
                      "bias": (rank,), "up": (rank, b), "out_bias": (b,)}
            require(all(w[k].dtype == torch.float32 and tuple(w[k].shape) == shapes[k]
                        and bool(torch.isfinite(w[k]).all()) for k in TENSORS), "invalid residual tensors")
            require(0 <= w["gate"] <= 1 and bool((w["invstd"] > 0).all()) and bool((w["scale"] > 0).all()), "invalid residual normalization/gate")
            self.weights[map_id] = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in w.items()}

    @torch.no_grad()
    def predict(self, map_id, x, baseline_prediction):
        require(not self.closed, "residual adapter is closed")
        require(map_id in self.baseline_maps, "unknown baseline map")
        require(x.dtype == baseline_prediction.dtype == torch.float32 and x.device == baseline_prediction.device == self.device,
                "residual requires same-device FP32 features/prediction")
        w = self.weights.get(map_id)
        if w is None or w["gate"] == 0:
            return baseline_prediction
        require(x.ndim == baseline_prediction.ndim == 2 and x.shape[1] == len(w["mean"])
                and baseline_prediction.shape == (x.shape[0], len(w["scale"])), "residual feature/output shape differs")
        return baseline_prediction + correction(x, w)

    def close(self):
        self.weights.clear()
        self.closed = True
