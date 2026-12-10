"""Apply a trained receiver-vocabulary correction to the eight predicted global K/V banks."""

import argparse
import json
import os
import tempfile
from pathlib import Path

import torch

from kvt_vllm import inkling_depth_transfer as depth
from kvt_vllm.inkling_shared_global_mapper import delay_publication
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import _require
from scripts.inkling_lexical_global_fit import lexical_features
from scripts.inkling_shared_global_fit import ORDER

implementation_digest = depth.implementation_digest


def create_arena(path, mini, small, ids):
    arena = depth.create_arena(path, mini, small, ids)
    arena.lexical_ids = ids
    return arena


class LexicalWeights:
    def __init__(self, path, device, base_sha256):
        self.spec = json.loads((path / "index.json").read_text())
        s = self.spec
        _require(
            s["format"] == "inkling-small-lexical-global-v1"
            and s["complete"]
            and list(ORDER) == s["output_order"]
            and s["source_visit_limit"] == 6
            and s["base_sha256"] == base_sha256
            and s["lags"][0] == 0,
            "incompatible lexical checkpoint",
        )
        for name, key in (("vocabulary.pt", "table_sha256"), ("weights.pt", "weights_sha256")):
            _require(file_digest(path / name) == s[key], "lexical checkpoint changed")
        v = torch.load(path / "vocabulary.pt", map_location="cpu", mmap=True, weights_only=True)
        obj = torch.load(path / "weights.pt", map_location="cpu", mmap=True, weights_only=True)
        _require(
            v["recipe"] == s["vocabulary"] and obj["alpha"] == s["selected"]["alpha"], "vocabulary or gain changed"
        )
        self.table = v["table"].to(device)
        self.w = obj["W"].to(device)
        self.bias = obj["bias"].to(device)
        self.gain = obj["alpha"]
        width = s["vocabulary"]["width"]
        _require(
            self.table.shape == (201024, width)
            and self.w.shape == (width * len(s["lags"]), 16 * 1024)
            and self.bias.shape == (16 * 1024,),
            "lexical tensor layout differs",
        )
        self.index_sha256 = file_digest(path / "index.json")


@torch.inference_mode()
def apply_lexical(arena, ids, head, weight):
    n = arena.config["length"]
    dev = weight.table.device
    _require(len(ids) == n and digest(ids) == arena.config["prefix_sha256"], "lexical target positions changed")
    source = torch.tensor(ids, dtype=torch.long, device=dev)
    slots = [
        (r, arena.tensor(f"target/{r}/{v}/{state}").flatten(1), 2 * g + t)
        for g, v in enumerate(range(5, 48, 6))
        for t, state in enumerate(("cached_k", "cached_v"))
        for r in range(8)
    ]
    for lo in range(head, n, 512):
        hi = min(n, lo + 512)
        pos = torch.arange(lo, hi, device=dev)
        x = lexical_features(weight.table, source, pos, weight.spec["lags"])
        delta = (x @ weight.w + weight.bias).reshape(-1, 16, 1024).float() * weight.gain
        _require(torch.isfinite(delta).all(), "nonfinite vocabulary correction")
        for r, target, g in slots:
            target[lo:hi].copy_((target[lo:hi].to(dev).float() + delta[:, g, r * 128 : (r + 1) * 128]).bfloat16())
    for d in {target.device for _, target, _ in slots}:
        if d.type == "cuda":
            torch.cuda.synchronize(d)
    return dict(
        lexical_index_sha256=weight.index_sha256,
        lexical_lags=weight.spec["lags"],
        small_embedding_sha256=weight.spec["vocabulary"]["sha256"],
        prefix_tokens=n,
        native_head_tokens=head,
        all_original_positions=True,
        selector=False,
    )


def package(base, trained, out):
    _require(not out.exists(), "checkpoint path exists")
    spec = json.loads((trained / "index.json").read_text())
    _require(spec["base_sha256"] == file_digest(base / "index.json"), "base differs")
    index = json.loads((base / "index.json").read_text())
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "model"
        stage.mkdir()
        for ref in index["maps"].values():
            target = stage / ref["path"]
            target.parent.mkdir(exist_ok=True, parents=True)
            if not target.exists():
                os.link(base / ref["path"], target)
        features = stage / "lexical"
        features.mkdir()
        for name in ("index.json", "vocabulary.pt", "weights.pt"):
            os.link(trained / name, features / name)
        index["receiver_lexical"] = dict(
            base_index_sha256=spec["base_sha256"],
            index_sha256=file_digest(features / "index.json"),
            implementation_sha256=file_digest(Path(__file__)),
        )
        atomic_write(stage / "index.json", index)
        os.rename(stage, out)


def resident_class(checkpoint, provenance, *, device):
    r = depth.resident_class(checkpoint, provenance, device=device)
    try:
        ref = r.index["receiver_lexical"]
        _require(file_digest(Path(__file__)) == ref["implementation_sha256"], "lexical runtime changed")
        r.lexical = LexicalWeights(Path(checkpoint) / "lexical", device, ref["base_index_sha256"])
        _require(r.lexical.index_sha256 == ref["index_sha256"], "wrong lexical overlay")
        r.resident_bytes += sum(t.numel() * t.element_size() for t in (r.lexical.table, r.lexical.w, r.lexical.bias))
        return r
    except BaseException:
        r.close()
        raise


class FastMapper(depth.DepthMapper):
    @torch.inference_mode()
    def run_head(self, request_id, heads, head_length):
        with delay_publication(self.arena, request_id):
            r = super().run_head(request_id, heads, head_length)
            r["lexical"] = apply_lexical(self.arena, self.arena.lexical_ids, head_length, self.resident.lexical)
            return r


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "trained", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    package(a.base, a.trained, a.output)
