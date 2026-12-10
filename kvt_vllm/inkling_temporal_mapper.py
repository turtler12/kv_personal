"""Deploy the trained causal global-cache correction at every translated token."""

import argparse
import json
import os
from pathlib import Path

import torch

from kvt_vllm import inkling_depth_transfer as depth
from kvt_vllm.inkling_shared_global_mapper import delay_publication
from kvt_vllm.inkling_transfer import atomic_write, file_digest
from scripts.inkling_shared_global_fit import GLOBAL
from scripts.inkling_temporal_global import TemporalGlobal

create_arena = depth.create_arena
implementation_digest = depth.implementation_digest


def package(base, train, output):
    meta = json.loads((train / "complete.json").read_text())
    assert file_digest(base / "index.json") == meta["recipe"]["base_sha256"]
    assert file_digest(train / "weights.pt") == meta["sha256"]
    index = json.loads((base / "index.json").read_text())
    assert index["source_visit_limit"] == meta["recipe"]["depth"] and index["complete"]
    output.mkdir(parents=True, exist_ok=True)
    for ref in index["maps"].values():
        target = output / ref["path"]
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(base / ref["path"], target)
        assert os.path.samefile(target, base / ref["path"])
    target = output / "temporal.pt"
    if not target.exists():
        os.link(train / "weights.pt", target)
    assert file_digest(target) == meta["sha256"]
    index["temporal_global"] = dict(
        file=target.name,
        sha256=meta["sha256"],
        source_sha256=file_digest(Path(__file__)),
        training=meta["recipe"],
        loss=meta["selected_score"],
        base_sha256=file_digest(base / "index.json"),
    )
    if (output / "index.json").exists():
        assert json.loads((output / "index.json").read_text()) == index
    else:
        atomic_write(output / "index.json", index)


def resident_class(checkpoint, provenance, *, device):
    ridge = depth.resident_class(checkpoint, provenance, device=device)
    try:
        pin = ridge.index["temporal_global"]
        p = Path(checkpoint) / pin["file"]
        assert pin["sha256"] == file_digest(p) and pin["source_sha256"] == file_digest(Path(__file__))
        obj = torch.load(p, weights_only=True, map_location=device)
        s = obj["state"]
        recipe = obj["recipe"]
        assert recipe == pin["training"] and recipe["depth"] == ridge.index["source_visit_limit"]
        m = TemporalGlobal(len(s["loc"]), recipe["width"], s["loc"], s["inv"], s["scale"]).to(device)
        m.load_state_dict(s)
        ridge.temporal = m.eval()
        ridge.resident_bytes += sum(t.numel() * t.element_size() for t in m.state_dict().values())
        return ridge
    except BaseException:
        ridge.close()
        raise


class FastMapper(depth.DepthMapper):
    @torch.inference_mode()
    def run_head(self, request_id, heads, head_length):
        with delay_publication(self.arena, request_id):
            receipt = super().run_head(request_id, heads, head_length)
            return self.correct(receipt, head_length)

    def correct(self, receipt, head_length):
        arena, device, m = self.arena, self.resident.device, self.resident.temporal
        visits = (5,) if self.depth == 6 else (5, 11)
        features = [
            arena.tensor(f"source/{r}/{v}/{s}").flatten(1)
            for s in ("cached_k", "cached_v")
            for v in visits
            for r in range(8)
        ]
        embedding = arena.tensor("embeddings").flatten(1)
        dest = {
            (g, r, s): arena.tensor(f"target/{r}/{v}/{name}").flatten(1)
            for g, v in enumerate(GLOBAL)
            for r in range(8)
            for s, name in enumerate(("cached_k", "cached_v"))
        }
        length = arena.config["length"]
        for start in range(head_length, length, 1024):
            stop = min(length, start + 1024)
            # Exact causal receptive field of the three learned lagged residual mixers.
            offset = max(0, start - 21)
            x = torch.cat([*(f[offset:stop].to(device) for f in features), embedding[offset:stop].to(device)], 1)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                encoded = m.encode(x)[start - offset :]
                y = torch.einsum("tw,grswd->tgrsd", encoded, m.output).float() * m.scale[None, :, :, :, None]
            assert torch.isfinite(y).all()
            for (g, r, s), t in dest.items():
                t[start:stop].add_(y[:, g, r, s].to(t.device))
        for r in range(8):
            torch.cuda.synchronize(arena.local_buffer(f"target/{r}").device)
        receipt.update(
            temporal_weight_sha256=self.resident.index["temporal_global"]["sha256"], causal_receptive_field=22
        )
        return receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "train", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    package(a.base, a.train, a.output)
