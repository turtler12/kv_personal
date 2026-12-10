"""Fit compressed Small K/V memory from all Mini tokens on a fixed, content-independent grid."""

import argparse
import json
from pathlib import Path

import torch

from kvt_vllm.inkling_grid_memory import features, group_indices, pool, projected, token_features
from kvt_vllm.inkling_grid_projection_student import entries, from_entries, load_student
from kvt_vllm.inkling_periodic_aux import positions
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from scripts.inkling_query_grounded_fit import attention, query_data

WIDTH = 64
D = 2 * WIDTH + 257
FRACTIONS = (0.0, 0.5, 1.0)


def solve(gram, cross, ridge):
    scale = gram.diagonal(dim1=-2, dim2=-1).clamp_min(1e-7).clone()
    m = gram.clone()
    m.diagonal(dim1=-2, dim2=-1).add_(scale * ridge + 1e-6)
    return torch.cholesky_solve(cross, torch.linalg.cholesky(m)).float()


def load(root, ref, checked):
    path = root / ref["file"]
    if path not in checked:
        assert file_digest(path) == ref["sha256"]
        checked.add(path)
    return torch.load(path, weights_only=True, map_location="cpu", mmap=True)


def prepare(root, doc, projection, checked, student=None):
    dense = load(root, doc["dense"], checked)
    coarse = load(root, doc["periodic_auxiliary"], checked)
    n, h = dense["prefix_length"], dense["head_length"]
    a = coarse["positions"]
    assert dense["uid"] == coarse["uid"] == doc["id"]
    assert a.tolist() == positions(n, h) and digest(dense["token_ids"][:n].tolist()) == coarse["original_prefix_sha256"]
    ix = group_indices(n, h, a)
    x = dense["x"]
    mini = projected(x, projection) if student is None else from_entries(entries(x[:, 4096:6400], student), student)
    tokens = token_features(mini, a, ix)
    source = coarse["y"].reshape(len(a), 8, 2, 8, 128).permute(1, 3, 0, 2, 4).reshape(64, len(a), 2, 128)
    phi = torch.stack([features(tokens, k) for k in source])
    return dense, a, ix, phi, source


def query_examples(row, root, doc, checked, keys, qi=8):
    dense, a, ix, phi, source = row
    n, h = dense["prefix_length"], dense["head_length"]
    suffix = len(dense["y"]) - n
    orig = torch.arange(len(dense["y"]))
    shifted = torch.arange(len(a) + suffix) + n - len(a)
    seen = set()
    for ref in doc["query_shards"]:
        state = load(root, ref, checked)
        rank = state["rank"]
        assert 0 <= rank < 8 and rank not in seen and state["input_ids_sha256"] in (None, dense["prompt_sha256"])
        seen.add(rank)
        for bank in range(8):
            cell = bank * 8 + rank
            src = source[cell].float()
            x = phi[cell]
            actual = dense["y"][:, 2 * bank : 2 * bank + 2, rank * 128 : (rank + 1) * 128].float()
            native = state["visits"][6 * bank + 5]
            ids = (
                torch.linspace(0, len(native["positions"]) - 1, min(qi, len(native["positions"])))
                .round()
                .long()
                .unique()
            )
            q, bias, sinks, target = query_data(native, shifted, ids)
            _, g_bias, _, _ = query_data(native, orig, ids)
            logp, oracle = attention(q, actual[:, 0], actual[:, 1], g_bias, sinks)
            oracle_err = (oracle - target).square().sum() / target.square().sum().clamp_min(1e-6)
            assert oracle_err < 0.006
            pt = logp.exp()
            teacher = torch.zeros(*pt.shape[:-1], len(a) + suffix + 1)
            teacher.scatter_add_(-1, ix.expand(*pt.shape[:-1], -1), pt[..., :n])
            teacher[..., len(a) :] = pt[..., n:]
            k0 = torch.cat([src[:, 0], actual[n:, 0]])
            v0 = torch.cat([src[:, 1], actual[n:, 1]])
            delta = x[h:] @ keys[cell]
            energy = target.square().sum(-1, keepdim=True).clamp_min(1e-4).sqrt()
            for b, frac in enumerate(FRACTIONS):
                kk = k0.clone()
                kk[h : len(a)] = (kk[h : len(a)] + frac * delta).bfloat16().float()
                lp, v = attention(q, kk, v0, bias, sinks)
                mass = lp[..., h : len(a)].exp()
                design = (mass @ x[h:]).flatten(0, 1)
                diff = (target - v).flatten(0, 1)
                shared = teacher > 0
                kl = (
                    (teacher[shared] * (teacher[shared].log() - lp[shared])).sum() / teacher.shape[0] / teacher.shape[1]
                )
                yield b, cell, design / energy.flatten(0, 1), diff / energy.flatten(0, 1), kl.item()
    assert seen == set(range(8))


def run(args):
    torch.set_num_threads(args.threads)
    path = args.pilot_manifest or args.data / "manifest.json"
    manifest = json.loads(path.read_text())
    docs = manifest["docs"]
    fit = [d for d in docs if d["split"] == "fit"]
    cal = [d for d in docs if d["split"] == "calibration"]
    if args.pilot_manifest:
        assert not manifest["complete"] and len(fit) == 37 and len(cal) == 9
    else:
        assert manifest["complete"] and len(fit) == 128 and len(cal) == 32
    assert {d["context_sha256"] for d in fit}.isdisjoint(d["context_sha256"] for d in cal)
    student = load_student(args.projection_student) if args.projection_student else None
    args.output.mkdir(parents=True, exist_ok=False)
    proj = (torch.randn(6656, WIDTH, generator=torch.Generator().manual_seed(7207)) / 6656**0.5).bfloat16()
    checked = set()
    gram = torch.zeros(64, D, D, dtype=torch.double)
    cross = torch.zeros(64, D, 128, dtype=torch.double)
    for i, d in enumerate(fit):
        dense, a, ix, x, coarse = prepare(args.data, d, proj, checked, student)
        n, h = dense["prefix_length"], dense["head_length"]
        target = (
            pool(dense["y"][:n, ::2], ix, len(a))
            .reshape(len(a), 8, 8, 128)
            .permute(1, 2, 0, 3)
            .reshape(64, len(a), 128)
        )
        design = x[:, h:].double()
        err = (target[:, h:] - coarse[:, h:, 0].float()).double()
        rate = 1 / max(1, len(a) - h)
        gram.baddbmm_(design.transpose(1, 2), design, alpha=rate)
        cross.baddbmm_(design.transpose(1, 2), err, alpha=rate)
        if i % 16 == 15:
            print("keys", i + 1, flush=True)
    keys = solve(gram, cross, 0.15).bfloat16().float()
    del gram, cross
    gram = torch.zeros(len(FRACTIONS), 64, D, D, dtype=torch.double)
    cross = torch.zeros(len(FRACTIONS), 64, D, 128, dtype=torch.double)
    for i, d in enumerate(fit):
        row = prepare(args.data, d, proj, checked, student)
        for b, c, x, y, _ in query_examples(row, args.data, d, checked, keys):
            x = x.double()
            y = y.double()
            gram[b, c].addmm_(x.T, x, alpha=1 / len(x))
            cross[b, c].addmm_(x.T, y, alpha=1 / len(x))
        if i % 8 == 7:
            print("value readout", i + 1, flush=True)
    values = solve(gram, cross, 0.2).bfloat16().float()
    del gram, cross
    rows = []
    for d in cal:
        row = prepare(args.data, d, proj, checked, student)
        for b, c, x, y, kl in query_examples(row, args.data, d, checked, keys):
            delta = x @ values[b, c]
            errs = [(f * delta - y).square().sum(-1).mean().item() for f in FRACTIONS]
            rows.append(dict(uid=d["id"], bank=c // 8, rank=c % 8, k=b, kl=kl, readout_nmse=errs))
    scores = []
    for b in range(len(FRACTIONS)):
        subset = [r for r in rows if r["k"] == b]
        for v, frac in enumerate(FRACTIONS):
            scores.append(
                dict(
                    key_fraction=FRACTIONS[b],
                    value_fraction=frac,
                    k=b,
                    v=v,
                    kl=sum(r["kl"] for r in subset) / len(subset),
                    readout_nmse=sum(r["readout_nmse"][v] for r in subset) / len(subset),
                )
            )
    baseline = scores[0]
    selected = min(
        scores,
        key=lambda r: r["readout_nmse"] / max(baseline["readout_nmse"], 1e-6)
        + 0.2 * r["kl"] / max(baseline["kl"], 1e-6),
    )
    obj = dict(
        projection=proj,
        key=(keys * selected["key_fraction"]).bfloat16(),
        value=(values[selected["k"]] * selected["value_fraction"]).bfloat16(),
    )
    path = args.output / "weights.pt"
    atomic_write(path, obj, tensor=True)
    atomic_write(args.output / "calibration.json", rows)
    report = dict(
        complete=True,
        format="inkling-compact-grid-readout-v1",
        selected=selected,
        calibration=scores,
        training_manifest_sha256=file_digest(args.pilot_manifest or args.data / "manifest.json"),
        pilot_count=len(docs) if args.pilot_manifest else None,
        source_student_index_sha256=file_digest(args.projection_student / "index.json") if student else None,
        weights_sha256=file_digest(path),
        fit_ids=[d["id"] for d in fit],
        calibration_ids=[d["id"] for d in cal],
        calibration_design="native original queries and suffix K/V; shifted compact position bias; Small compressed prefix and all-position Mini block means",
        parameters=sum(t.numel() for t in obj.values()),
        selector=False,
    )
    atomic_write(args.output / "index.json", report)
    print(selected, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--pilot-manifest", type=Path)
    p.add_argument("--projection-student", type=Path)
    p.add_argument("--threads", type=int, default=24)
    run(p.parse_args())
