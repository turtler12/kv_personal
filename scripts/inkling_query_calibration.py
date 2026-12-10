"""Fold headwise key calibration and query-supervised value transforms into an early donor ridge."""

import argparse
import os
from pathlib import Path

import torch

from scripts.inkling_query_grounded_fit import attention, load_doc, query_data, read
from scripts.inkling_ridge_fit import atomic_save, file_digest
from scripts.inkling_shared_global_fit import GLOBAL

GAINS = (0.65, 0.85, 1.0, 1.15, 1.35, 1.65, 2.0)
D = 128


def statistics():
    return dict(
        xx=torch.zeros(D, D, dtype=torch.float64),
        xr=torch.zeros(D, D, dtype=torch.float64),
        rr=0.0,
        den=0.0,
        kl=0.0,
        n=0,
    )


def update(stats, x, residual, target, kl):
    # Each native query head contributes equally after normalizing output energy
    # over this prompt's sampled questions. Ridge penalty is applied after summation.
    denom = target.square().mean().clamp_min(1e-5)
    x = x.flatten(0, 1).double() / denom.sqrt()
    residual = residual.flatten(0, 1).double() / denom.sqrt()
    stats["xx"] += x.T @ x
    stats["xr"] += x.T @ residual
    stats["rr"] += residual.square().sum().item()
    stats["den"] += (target.double().square().sum() / denom).item()
    stats["kl"] += kl.sum().item()
    stats["n"] += kl.numel()


def scalar_or_matrix(s, kind):
    eye = torch.eye(D, dtype=torch.float64)
    if kind == "identity":
        return eye * 0
    if kind == "scalar":
        scale = (s["xr"].trace() / s["xx"].trace().clamp_min(1e-8)).clamp(-0.65, 2)
        return eye * scale
    ridge = float(kind) * s["xx"].trace().clamp_min(1e-8) / D
    return torch.linalg.solve(s["xx"] + ridge * eye, s["xr"])


def errors(s, correction):
    sse = s["rr"] - 2 * (correction * s["xr"]).sum() + (correction * (s["xx"] @ correction)).sum()
    return dict(readout=(sse / max(1e-8, s["den"])).item(), kl=s["kl"] / s["n"])


def measurements(kv, qt, baseline, group, visit, rank, results):
    native = qt["visits"][visit]
    stride = max(1, len(native["positions"]) // 8)
    qidx = torch.arange(stride - 1, len(native["positions"]), stride)
    n, lo, hi = len(kv["y"]), kv["head_length"], kv["prefix_length"]
    q, bias, sinks, target = query_data(native, torch.arange(n), qidx)
    cols = slice(rank * D, (rank + 1) * D)
    nk, nv = [kv["y"][:, 2 * group + i, cols].float() for i in (0, 1)]
    bk, bv = [baseline[lo:hi, 2 * group + i, cols].float() for i in (0, 1)]
    native_log, native_out = attention(q, nk, nv, bias, sinks)
    replay_error = (native_out - target).square().mean() / target.square().mean().clamp_min(1e-7)
    assert replay_error < 0.0025, (kv["uid"], rank, visit, replay_error)
    native_probs = native_log.exp()
    qflat = q.reshape(-1, D)
    content = (qflat @ bk.T).reshape(*q.shape[:2], -1) * (D**-0.5)
    logits = torch.einsum("qhd,td->qht", q, nk) * (D**-0.5) + bias
    for alpha, stats in zip(GAINS, results, strict=True):
        logits[..., lo:hi] = alpha * content + bias[..., lo:hi]
        logp = torch.cat([logits, sinks[..., None]], -1).log_softmax(-1)
        prob = logp[..., :-1].exp()
        # Frozen head and tail are genuine native Small state. Only the prefix may change.
        fixed = prob[..., :lo] @ nv[:lo] + prob[..., hi:] @ nv[hi:]
        read = prob[..., lo:hi] @ bv
        diff = (native_log - logp).masked_fill(~native_log.isfinite(), 0)
        kl = (native_probs * diff).sum(-1)
        update(stats, read, target - fixed - read, target, kl)


def fit(args):
    args.output.mkdir(parents=True, exist_ok=True)
    idx = read(args.data / "manifest.json")
    prior = read(args.priors / "manifest.json")
    assert idx["complete"] and prior["complete"] and len(idx["docs"]) == len(prior["docs"]) == 48
    assert prior["data_sha256"] == file_digest(args.data / "manifest.json")
    ref = {r["id"]: r for r in prior["docs"]}
    for rank in args.ranks:
        groups = {split: [[statistics() for _ in GAINS] for _ in GLOBAL] for split in ("fit", "cal")}
        report, transforms = [], {"kv": [], "k": [], "v": []}
        for doc in idx["docs"]:
            split = "fit" if int(doc["id"].rsplit("/", 1)[1]) < 12 else "cal"
            kv, qt = load_doc(args, doc, rank, verify=False)
            bp = args.priors / ref[doc["id"]]["file"]
            obj = torch.load(bp, weights_only=True, mmap=True)
            assert obj["uid"] == qt["uid"] and obj["base_sha256"] == prior["base_sha256"]
            for g, v in enumerate(GLOBAL):
                measurements(kv, qt, obj["baseline"], g, v, rank, groups[split][g])
        for g, v in enumerate(GLOBAL):
            design = {"visit": v, "rank": rank}
            for mode in ("kv", "k", "v"):
                choices = []
                for i, alpha in enumerate(GAINS):
                    if mode == "v" and alpha != 1:
                        continue
                    kinds = ("identity",) if mode == "k" else ("identity", "scalar", "0.2", "1", "5")
                    for kind in kinds:
                        delta = scalar_or_matrix(groups["fit"][g][i], kind)
                        val = errors(groups["cal"][g][i], delta)
                        loss = val["readout"] + val["kl"]
                        choices.append((loss, alpha, kind, delta, val))
                _, alpha, kind, delta, val = min(choices, key=lambda t: t[0])
                transforms[mode].append(dict(alpha=alpha, value=(torch.eye(D) + delta).float()))
                design[mode] = dict(alpha=alpha, value_kind=kind, calibration=val)
            design["baseline"] = errors(groups["cal"][g][GAINS.index(1.0)], torch.zeros(D, D, dtype=torch.float64))
            report.append(design)
        atomic_save(
            args.output / f"rank{rank}.pt",
            dict(
                base_sha256=prior["base_sha256"],
                rank=rank,
                source_sha256=file_digest(Path(__file__)),
                transforms=transforms,
                report=report,
            ),
            tensor=True,
        )
        atomic_save(args.output / f"rank{rank}.json", report)
        print(
            rank,
            [(round(r["baseline"]["readout"], 3), round(r["kv"]["calibration"]["readout"], 3)) for r in report],
            flush=True,
        )


def assemble(a):
    base, out = a.base, a.output
    out.mkdir(parents=True, exist_ok=True)
    assert not (out / "index.json").exists()
    index = read(base / "index.json")
    files = [a.fit / f"rank{r}.pt" for r in range(8)]
    parts = [torch.load(f, weights_only=True) for f in files]
    source = file_digest(base / "index.json")
    assert all(p["base_sha256"] == source and p["rank"] == r for r, p in enumerate(parts))
    saved = []
    for name, ref in index["maps"].items():
        src, dst = base / ref["path"], out / ref["path"]
        dst.parent.mkdir(exist_ok=True, parents=True)
        visit, state = name.split(".")
        if int(visit) not in GLOBAL or state not in {"cached_" + k for k in a.mode}:
            if not dst.exists():
                os.link(src, dst)
            assert os.path.samefile(src, dst)
            continue
        assert file_digest(src) == ref["sha256"]
        ckpt = torch.load(src, weights_only=True, mmap=True)
        ws = ckpt["W"].bfloat16().float()
        g = GLOBAL.index(int(visit))
        for rank, part in enumerate(parts):
            params = part["transforms"][a.mode][g]
            w = ws[:, rank * D : (rank + 1) * D]
            if state == "cached_k":
                w.mul_(params["alpha"])
            else:
                w.copy_(w @ params["value"])
        ckpt["W"] = ws
        atomic_save(dst, ckpt, tensor=True)
        ref["sha256"] = file_digest(dst)
        saved.append(name)
    index["native_query_calibration"] = dict(
        base_sha256=source,
        changed=sorted(saved),
        mode=a.mode,
        fitted_synthetic_documents=36,
        calibration_documents=12,
        rank_fits_sha256=[file_digest(f) for f in files],
        loss="native full-prompt attention KL plus actual kernel readout relative SSE; folded before deployment",
    )
    atomic_save(out / "index.json", index)
    print("frozen", a.mode, file_digest(out / "index.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("fit", "assemble"))
    for key in ("data", "queries", "priors", "output", "fit", "base"):
        p.add_argument("--" + key, type=Path)
    p.add_argument("--ranks", nargs="+", type=int, default=list(range(8)))
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--mode", choices=("k", "v", "kv"), default="kv")
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    (fit if args.action == "fit" else assemble)(args)
