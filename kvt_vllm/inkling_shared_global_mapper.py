"""Apply the frozen joint nonlinear correction after the ordinary depth-specific ridge."""

import argparse
import json
import os
from contextlib import contextmanager
from pathlib import Path

import torch

from kvt_vllm import inkling_depth_transfer as depth
from kvt_vllm.inkling_transfer import atomic_write, file_digest
from scripts.inkling_shared_global_fit import ORDER, SharedCorrection

create_arena = depth.create_arena
implementation_digest = depth.implementation_digest


def package(base, fitted, output, mode):
    original = base / "index.json"
    proof = json.loads((fitted / "excluded.json").read_text())
    weights = fitted / "correction.pt"
    assert proof["sha256"] == file_digest(weights)
    model = torch.load(weights, weights_only=True, map_location="cpu")
    assert model["design"]["base_sha256"] == file_digest(original) and list(model["design"]["order"]) == list(ORDER)
    index = json.loads(original.read_text())
    assert index["complete"] and index["source_visit_limit"] == model["design"]["depth"]
    output.mkdir(exist_ok=True, parents=True)
    pins = [(base / ref["path"], output / ref["path"], ref["sha256"]) for ref in index["maps"].values()]
    pins += [
        (weights, output / "shared-global.pt", proof["sha256"]),
        (original, output / "base-index.json", file_digest(original)),
    ]
    for source, target, expected in pins:
        target.parent.mkdir(exist_ok=True, parents=True)
        if not target.exists():
            os.link(source, target)
        assert os.path.samefile(source, target) or file_digest(target) == expected
    index["global_residual"] = dict(
        file="shared-global.pt",
        sha256=proof["sha256"],
        mode=mode,
        base_sha256=file_digest(original),
        code_sha256=file_digest(Path(__file__)),
    )
    if (output / "index.json").exists():
        assert json.loads((output / "index.json").read_text()) == index
    else:
        atomic_write(output / "index.json", index)


def predict(x, model, loc, inv, basis, scale):
    z = model((x.float() - loc) * inv)
    return torch.einsum("bgr,gdr->bgd", z.reshape(len(z), len(ORDER), -1), basis) * scale


def resident_class(checkpoint, provenance, *, device):
    resident = depth.resident_class(checkpoint, provenance, device=device)
    try:
        root = Path(checkpoint)
        spec = resident.index["global_residual"]
        assert spec["code_sha256"] == file_digest(Path(__file__))
        assert spec["base_sha256"] == file_digest(root / "base-index.json")
        assert file_digest(root / spec["file"]) == spec["sha256"] and spec["mode"] in {"k", "v", "kv"}
        w = torch.load(root / spec["file"], map_location=device, weights_only=True)
        design = w["design"]
        assert design["base_sha256"] == spec["base_sha256"] and design["depth"] == resident.index["source_visit_limit"]
        model = SharedCorrection(w["loc"].numel(), design["width"], len(ORDER), design["rank"]).to(device)
        model.load_state_dict(w["model"])
        resident.global_residual = (model.eval(), w["loc"], w["inv"], w["basis"], w["scale"])
        resident.resident_bytes += sum(
            t.numel() * t.element_size() for t in (*model.parameters(), *resident.global_residual[1:])
        )
        return resident
    except BaseException:
        resident.close()
        raise


@contextmanager
def delay_publication(arena, request_id):
    """Release rank receipts only after the entire corrected cache is synchronized."""
    original, pending = arena.publish, []

    def hold(role, rank, rid):
        assert role == "target" and rid == request_id
        pending.append((role, rank, rid))

    arena.publish = hold
    try:
        yield
    finally:
        arena.publish = original
    assert sorted(rank for _, rank, _ in pending) == list(range(arena.config["target"]["identity"]["world"]))
    for record in pending:
        original(*record)


class FastMapper(depth.DepthMapper):
    @torch.inference_mode()
    def run_head(self, request_id, heads, head_length):
        with delay_publication(self.arena, request_id):
            result = super().run_head(request_id, heads, head_length)
            return self.correct(result, head_length)

    def correct(self, result, head_length):
        arena, device = self.arena, self.resident.device
        spec = self.resident.index["global_residual"]
        visits = [5] if self.depth == 6 else [5, 11]
        keys = [(v, s) for s in ("cached_k", "cached_v") for v in visits]
        sources = [[arena.tensor(f"source/{r}/{v}/{s}").flatten(1) for r in range(8)] for v, s in keys]
        dest = {
            g: [arena.tensor(f"target/{r}/" + name.replace(".", "/")).flatten(1) for r in range(8)]
            for g, name in enumerate(ORDER)
            if spec["mode"] == "kv" or name[-1] == spec["mode"]
        }
        emb = arena.tensor("embeddings").flatten(1)
        for start in range(head_length, arena.config["length"], min(512, self.batch_rows)):
            stop = min(arena.config["length"], start + min(512, self.batch_rows))
            parts = [s[start:stop].to(device) for shards in sources for s in shards]
            x = torch.cat([*parts, emb[start:stop].to(device)], dim=1)
            delta = predict(x, *self.resident.global_residual)
            assert torch.isfinite(delta).all()
            for g, targets in dest.items():
                for rank, target in enumerate(targets):
                    value = delta[:, g, rank * 128 : (rank + 1) * 128].to(target.device)
                    target[start:stop].add_(value)
        for rank in range(8):
            torch.cuda.synchronize(arena.local_buffer(f"target/{rank}").device)
        result.update(correction=spec, mapped_global_groups=len(dest))
        return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "fitted", "output"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--mode", choices=("k", "v", "kv"), required=True)
    a = p.parse_args()
    package(a.base, a.fitted, a.output, a.mode)
