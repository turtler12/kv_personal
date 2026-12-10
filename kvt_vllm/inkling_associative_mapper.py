"""Serve the causal associative mapper with a fixed-size memory across token chunks."""

import argparse
import json
import os
import tempfile
from pathlib import Path

import torch

from kvt_vllm import inkling_depth_transfer as depth
from kvt_vllm import inkling_temporal_mapper as temporal
from kvt_vllm.inkling_transfer import atomic_write, file_digest
from kvt_vllm.inkling_worker import _require
from scripts.inkling_associative_global import AssociativeGlobal
from scripts.inkling_shared_global_fit import GLOBAL

create_arena = depth.create_arena
implementation_digest = depth.implementation_digest


def package(base, train, output):
    _require(not output.exists(), "associative checkpoint path exists")
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        staging = Path(scratch) / "checkpoint"
        temporal.package(base, train, staging)
        index = json.loads((staging / "index.json").read_text())
        spec = index.pop("temporal_global")
        _require(spec["training"]["architecture"] == "causal-linear-attention-v1", "different trained architecture")
        spec.update(
            source_sha256=file_digest(Path(__file__)),
            network_source_sha256=file_digest(Path(AssociativeGlobal.encode.__code__.co_filename)),
        )
        index["associative_global"] = spec
        atomic_write(staging / "index.json", index)
        os.rename(staging, output)


def resident_class(checkpoint, provenance, *, device):
    resident = depth.resident_class(checkpoint, provenance, device=device)
    try:
        ref = resident.index["associative_global"]
        path = Path(checkpoint) / ref["file"]
        _require(
            ref["source_sha256"] == file_digest(Path(__file__))
            and ref["sha256"] == file_digest(path)
            and ref["network_source_sha256"] == file_digest(Path(AssociativeGlobal.encode.__code__.co_filename)),
            "associative deployment changed",
        )
        ck = torch.load(path, map_location=device, weights_only=True)
        s, recipe = ck["state"], ck["recipe"]
        _require(
            recipe == ref["training"] and recipe["depth"] == resident.index["source_visit_limit"],
            "unmatched training recipe",
        )
        m = AssociativeGlobal(len(s["loc"]), recipe["width"], s["loc"], s["inv"], s["scale"]).to(device)
        m.load_state_dict(s)
        resident.associative = m.eval()
        resident.resident_bytes += sum(t.numel() * t.element_size() for t in m.state_dict().values())
        return resident
    except BaseException:
        resident.close()
        raise


class FastMapper(temporal.FastMapper):
    def correct(self, receipt, head_length):
        a, dev, net = self.arena, self.resident.device, self.resident.associative
        visits = (5,) if self.depth == 6 else (5, 11)
        parts = [
            a.tensor(f"source/{r}/{v}/{s}").flatten(1)
            for s in ("cached_k", "cached_v")
            for v in visits
            for r in range(8)
        ]
        parts.append(a.tensor("embeddings").flatten(1))
        dest = {
            (g, r, j): a.tensor(f"target/{r}/{v}/{name}").flatten(1)
            for g, v in enumerate(GLOBAL)
            for r in range(8)
            for j, name in enumerate(("cached_k", "cached_v"))
        }
        n = a.config["length"]
        state = None
        for lo in range(0, n, 1024):
            hi = min(n, lo + 1024)
            start = max(0, lo - 21)
            x = torch.cat([v[start:hi].to(dev) for v in parts], 1)
            with torch.autocast(dev.type, dtype=torch.bfloat16):
                h, state = net.stream(x, lo - start, state)
                write = max(lo, head_length)
                if write >= hi:
                    continue
                delta = (
                    torch.einsum("tw,grswd->tgrsd", h[write - lo :], net.output).float()
                    * net.scale[None, :, :, :, None]
                )
            _require(torch.isfinite(delta).all(), "nonfinite full-prefix associative update")
            for (g, r, j), t in dest.items():
                t[write:hi].add_(delta[:, g, r, j].to(t.device))
        for target_device in {t.device for t in dest.values()}:
            if target_device.type == "cuda":
                torch.cuda.synchronize(target_device)
        return dict(
            **receipt,
            associative_global_sha256=self.resident.index["associative_global"]["sha256"],
            every_original_position=True,
            causal_history="full prefix",
            persistent_memory_elements=state.numel(),
            memory_width=net.key_dim,
            model_reads_question=False,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("base", "train", "output"):
        p.add_argument("--" + n, type=Path, required=True)
    a = p.parse_args()
    package(a.base, a.train, a.output)
