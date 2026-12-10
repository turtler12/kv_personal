"""Fixed-split CPU feature ablation: visit0 pre-attention K/V, not Mini1 output."""

import argparse
import copy
import inspect
import json
import time
from pathlib import Path

import torch

from kvt_vllm.inkling_first_projection import load_weights, reconstruct
from kvt_vllm.inkling_grid_memory import token_features
from kvt_vllm.inkling_grid_projection_student import entries, from_entries, load_student
from kvt_vllm.inkling_transfer import atomic_write, file_digest
from scripts.inkling_grid_query_distill import example, losses
from scripts.inkling_grid_readout_fit import load
from scripts.inkling_periodic_fit import fitted


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    assert not torch.cuda.is_available()
    gate = json.loads(a.gate.read_text())
    assert gate["passed"] and gate["threshold_nmse"] == 1e-4
    assert gate["source_sha256"] == file_digest(Path(inspect.getfile(inspect.unwrap(reconstruct))))
    meta = json.loads((a.data / "manifest.json").read_text())
    fit = [d for d in meta["docs"] if d["split"] == "fit"]
    cal = [d for d in meta["docs"] if d["split"] == "calibration"]
    assert len(fit) == 128 and len(cal) == 32
    assert {d["context_sha256"] for d in fit}.isdisjoint(d["context_sha256"] for d in cal)
    target_meta = json.loads((a.target / "index.json").read_text())
    assert target_meta["queries"] == 6 and not target_meta["compact_features_only"]
    assert set(target_meta["fit_ids"]) == {d["id"] for d in fit} and set(target_meta["calibration_ids"]) == {
        d["id"] for d in cal
    }
    assert file_digest(a.target / "weights.pt") == target_meta["weights_sha256"]
    target = torch.load(a.target / "weights.pt", weights_only=True, mmap=True, map_location="cpu")
    student = load_student(a.student)
    native = load_weights(a.model)
    probes = {
        name: torch.randn(width, 256, generator=torch.Generator().manual_seed(seed)).bfloat16() / (width**0.5)
        for name, width, seed in [("first_kv", 2048, 8347), ("embedding_only", 2304, 8348)]
    }
    stats = {
        name: dict(
            gram=torch.zeros(256, 256, dtype=torch.float64),
            cross=torch.zeros(256, 64, dtype=torch.float64),
            mx=torch.zeros(256, dtype=torch.float64),
            my=torch.zeros(64, dtype=torch.float64),
        )
        for name in probes
    }
    a.output.mkdir(exist_ok=False, parents=True)
    seen = set()
    start = time.monotonic()
    for i, doc in enumerate(fit):
        d = load(a.data, doc["dense"], seen)
        x = d["x"]
        e = x[:, 4096:6400]
        ix = torch.linspace(0, len(x) - 1, min(len(x), 512)).round().long().unique()
        z = from_entries(entries(e, student), student).float()
        truth = torch.cat([x[ix, :1024], x[ix, 2048:3072], x[ix, 4096:]], 1) @ target["projection"]
        residual = (truth.float() - z[ix]).double()
        cache, _ = reconstruct(e, native)
        features = {
            "first_kv": torch.cat([cache["k"][ix], cache["v"][ix]], 1) @ probes["first_kv"],
            "embedding_only": e[ix] @ probes["embedding_only"],
        }
        for name, phi in features.items():
            f = phi.double()
            s = stats[name]
            rate = 1 / (len(fit) * len(ix))
            s["gram"].addmm_(f.T, f, alpha=rate)
            s["cross"].addmm_(f.T, residual, alpha=rate)
            s["mx"].add_(f.sum(0), alpha=rate)
            s["my"].add_(residual.sum(0), alpha=rate)
        if (i + 1) % 8 == 0:
            print("fit", i + 1, "seconds", time.monotonic() - start, flush=True)
    corrections = {
        name: dict(zip(("weight", "bias"), fitted(s["gram"], s["cross"], s["mx"], s["my"], 0.1), strict=True))
        for name, s in stats.items()
    }
    checkpoint = dict(probes=probes, corrections=corrections)
    atomic_write(a.output / "weights.pt", checkpoint, tensor=True)
    frozen_sha = file_digest(a.output / "weights.pt")
    rows = []
    for i, doc in enumerate(cal):
        d = load(a.data, doc["dense"], seen)
        x = d["x"]
        e = x[:, 4096:6400]
        true = torch.cat([x[:, :1024], x[:, 2048:3072], x[:, 4096:]], 1) @ target["projection"]
        baseline = from_entries(entries(e, student), student)
        cache, _ = reconstruct(e, native)
        feats = {
            "first_kv": torch.cat([cache["k"], cache["v"]], 1) @ probes["first_kv"],
            "embedding_only": e @ probes["embedding_only"],
        }
        zs = {"true_mini6": true, "distilled": baseline}
        for name, phi in feats.items():
            c = corrections[name]
            zs[name] = (baseline.float() + phi.float() @ c["weight"].float() + c["bias"].float()).bfloat16()
        row = example(a.data, doc, target["projection"], seen, None, 6, False)
        coarse = load(a.data, doc["periodic_auxiliary"], seen)
        from kvt_vllm.inkling_grid_memory import group_indices

        pos = coarse["positions"]
        groups = group_indices(d["prefix_length"], d["head_length"], pos)
        metrics = {}
        for name, z in zs.items():
            view = copy.copy(row)
            view["x"] = row["x"].clone()
            t = token_features(z, pos, groups)[row["h"] :].bfloat16()
            view["x"][..., :128] = t[None]
            result = losses(view, target["key"].float(), target["value"].float()).mean(0)
            metrics[name] = dict(
                feature_nmse=float(
                    (z.float() - true.float()).square().sum() / true.float().square().sum().clamp_min(1e-8)
                ),
                readout_nmse=float(result[0]),
                attention_kl=float(result[1]),
            )
        rows.append(dict(uid=doc["id"], metrics=metrics))
        atomic_write(a.output / "progress.json", dict(n=len(rows), rows=rows))
        print("cal", i + 1, metrics, flush=True)
    assert file_digest(a.output / "weights.pt") == frozen_sha
    means = {
        arm: {metric: sum(r["metrics"][arm][metric] for r in rows) / 32 for metric in rows[0]["metrics"][arm]}
        for arm in rows[0]["metrics"]
    }
    report = dict(
        complete=True,
        fit_ids=[d["id"] for d in fit],
        calibration_ids=[d["id"] for d in cal],
        means=means,
        rows=rows,
        trained_parameters_per_arm=256 * 64 + 64,
        manifest_sha256=file_digest(a.data / "manifest.json"),
        weights_sha256=frozen_sha,
        target_index_sha256=file_digest(a.target / "index.json"),
        student_index_sha256=file_digest(a.student / "index.json"),
        gate_sha256=file_digest(a.gate),
        script_sha256=file_digest(Path(__file__)),
        representation="Mini visit0 pre-attention K/V, static four-token causal convolution; not completed local-attention block",
        matched_control="same256-dimensional fixed projection and256x64 affine residual; current embedding-only versus first K/V; frozen existing distilled sibling in both",
        selection="fixed ridge0.1; no heldout gain or epoch selection; weights frozen before32cal",
        seconds=time.monotonic() - start,
        gpu_calls=0,
    )
    atomic_write(a.output / "index.json", report)
    print("MEANS", means, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "model", "target", "student", "gate", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--threads", type=int, default=8)
    run(p.parse_args())
