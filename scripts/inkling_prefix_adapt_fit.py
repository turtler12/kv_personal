"""Hold opening size fixed and test prompt-specific calibration against a shared Mini ridge."""

import argparse
from pathlib import Path

import torch

from kvt_vllm.inkling_grid_memory import projected
from kvt_vllm.inkling_prefix_adapt import correction, design, prefix_budget
from kvt_vllm.inkling_transfer import atomic_write, file_digest
from scripts.inkling_grid_readout_fit import load
from scripts.inkling_official_inventory import read
from scripts.inkling_shared_global_fit import ORDER


class Base:
    def __init__(self, path):
        index = read(path / "index.json")
        assert index["complete"] and index["source_visit_limit"] == 6
        self.maps = []
        for name in ORDER:
            ref = index["maps"][name]
            f = path / ref["path"]
            assert file_digest(f) == ref["sha256"]
            obj = torch.load(f, mmap=True, weights_only=True)
            meta = obj["metadata"]["map"]
            assert set(meta["source_visits"]) == {5} and meta["state"] == name.split(".")[1]
            self.maps.append((len(meta["source_visits"]), obj["W"].bfloat16()))

    def __call__(self, x):
        sk, _, sv, _, e0, e1 = x.split([1024, 1024, 1024, 1024, 2304, 2304], 1)
        result = []
        for i, (count, w) in enumerate(self.maps):
            features = torch.cat([*([sk if i % 2 == 0 else sv] * count), e0, e1], 1)
            assert w.shape == (features.shape[1], 1024)
            result.append(features @ w)
        return torch.stack(result, 1).flatten(1).float()


def sample(start, end, k):
    return torch.linspace(start, end - 1, min(end - start, k)).round().long().unique()


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    meta = read(a.data / "manifest.json")
    assert meta["complete"]
    docs = meta["docs"]
    assert len({d["context_sha256"] for d in docs}) == len(docs) == 160
    assert len([d for d in docs if d["split"] == "fit"]) == 128
    base = Base(a.base)
    idx = read(a.grid / "index.json")
    assert idx["complete"] and file_digest(a.grid / "weights.pt") == idx["weights_sha256"]
    proj = torch.load(a.grid / "weights.pt", mmap=True, weights_only=True)["projection"]
    checked = set()
    train = []
    cal = []
    for count, doc in enumerate(docs):
        dense = load(a.data, doc["dense"], checked)
        n = dense["prefix_length"]
        b = prefix_budget(n, dense["head_length"])
        assert b < n and doc["id"] == dense["uid"]
        ix = sample(0, n, 384) if doc["split"] == "fit" else torch.cat([torch.arange(b), sample(b, n, 384)])
        x = dense["x"][ix].bfloat16()
        y = dense["y"][ix].flatten(1).float()
        initial = base(x)
        s = dict(
            z=projected(x, proj),
            residual=(y - initial).bfloat16(),
            energy=y.square().reshape(-1, 16, 1024).sum((0, 2)),
            b=b,
            ids=dense["token_ids"][ix],
            uid=doc["id"],
        )
        (train if doc["split"] == "fit" else cal).append(s)
        if (count + 1) % 16 == 0:
            print("prepared", count + 1, flush=True)
    scale = torch.stack([r["z"].float().square().mean(0) for r in train]).mean(0).clamp_min(1e-8).sqrt()
    gram = torch.zeros(65, 65, dtype=torch.double)
    cross = torch.zeros(65, 16384, dtype=torch.double)
    for r in train:
        x = design(r["z"], scale).double()
        gram.addmm_(x.T, x, alpha=1 / len(x))
        cross.addmm_(x.T, r["residual"].double(), alpha=1 / len(x))
    gram.diagonal().add_(0.01 * len(train))
    prior = torch.cholesky_solve(cross, torch.linalg.cholesky(gram)).float()
    errors = {}

    def track(name, err, energy):
        v = err.reshape(len(err), 16, 1024).square().sum((0, 2)) / energy.clamp_min(1e-8)
        errors.setdefault(name, []).append(v)

    for r in cal:
        b = r["b"]
        x = design(r["z"], scale)
        res = r["residual"].float()
        gold = res[b:]
        # Common exact target opening is excluded from every validation loss.
        dense = load(a.data, next(d["dense"] for d in docs if d["id"] == r["uid"]), checked)
        ev = sample(b, dense["prefix_length"], 384)
        energy = dense["y"][ev].float().reshape(len(ev), 16, 1024).square().sum((0, 2))
        track("base", gold, energy)
        delta = res - x @ prior
        track("prior", delta[b:], energy)
        for penalty in (0.03, 0.3, 3.0):
            affine, memo = correction(r["ids"][:b], x[:b], delta[:b], r["ids"][b:], x[b:], penalty)
            for strength in (0.5, 1.0):
                for memory in (0.0, 1.0):
                    track(f"{penalty}/{strength}/{memory}", delta[b:] - strength * affine - memory * memo, energy)
    aggregated = {k: torch.stack(v).mean(0) for k, v in errors.items()}
    keys = [k for k in aggregated if "/" in k]
    # Choose one policy for keys and one for values using calibration documents only.
    sk, sv = (min(keys + ["prior"], key=lambda k: float(aggregated[k][off::2].mean())) for off in (0, 1))
    a.output.mkdir(parents=True, exist_ok=False)
    atomic_write(a.output / "weights.pt", dict(projection=proj, scale=scale, prior=prior), tensor=True)
    report = {
        k: dict(key=float(v[::2].mean()), value=float(v[1::2].mean()), by_state=v.tolist())
        for k, v in aggregated.items()
    }
    atomic_write(
        a.output / "index.json",
        dict(
            complete=True,
            base_index=file_digest(a.base / "index.json"),
            grid_index=file_digest(a.grid / "index.json"),
            data=file_digest(a.data / "manifest.json"),
            weights_sha256=file_digest(a.output / "weights.pt"),
            fit=128,
            calibration=32,
            prefix="original opening up to 256; shrinks on short documents",
            selection=[sk, sv],
            calibration_error=report,
            base_global_count=16,
            selector=False,
            fit_code=file_digest(Path(__file__)),
        ),
    )
    print("base,prior,best", report["base"], report["prior"], sk, sv, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "grid", "base", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--threads", type=int, default=16)
    run(p.parse_args())
