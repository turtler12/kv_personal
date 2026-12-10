"""Train foldable input-conditioned K/V residuals against sampled native attention.

No benchmark answers enter fitting. The residual is folded into ordinary ridge
matrices, so serving needs no extra network or token selector. Attention probes
are sparse teacher-query diagnostics, not a full downstream loss.
"""

import argparse
import copy
import json
import time
from pathlib import Path

import torch
from torch import nn

from scripts.inkling_early_full_fit import Captures, read
from scripts.inkling_plato_queries import load_probe
from scripts.inkling_ridge_fit import atomic_save, file_digest, load_shard


class Residual(nn.Module):
    def __init__(self, features, width, rank):
        super().__init__()
        self.register_buffer("scale", features.square().mean((0, 1)).sqrt().clamp_min(0.1))
        self.down = nn.Parameter(torch.randn(features.shape[-1], rank, device=features.device) * 0.005)
        self.up = nn.Parameter(torch.zeros(rank, width, device=features.device))

    def forward(self, x):
        return ((x / self.scale) @ self.down) @ self.up

    def fold(self, weight):
        return weight + (self.down / self.scale[:, None]) @ self.up


def attention(q, k, v, bias, sinks):
    score = torch.einsum("bqhd,bkhd->bhqk", q, k) / (128**0.5) + bias
    logp = torch.cat([score, sinks.permute(0, 2, 1)[..., None]], -1).log_softmax(-1)
    output = torch.einsum("bhqk,bkhd->bqhd", logp[..., :-1].exp(), v)
    return logp, output


def losses(q, k, v, bias, sinks, tk, tv):
    truth, output = attention(q, tk, tv, bias, sinks)
    pred, approx = attention(q, k, v, bias, sinks)
    finite = truth.isfinite()
    kl = (truth.exp() * (truth.masked_fill(~finite, 0) - pred.masked_fill(~finite, 0))).sum(-1).mean()

    def mse(a, b):
        return (a - b).square().mean() / b.square().mean().clamp_min(1e-5)

    return torch.stack([kl, mse(approx, output), mse(k, tk), mse(v, tv)])


def objective(metrics, mode, state_penalty):
    kl, readout, kmse, vmse = metrics
    if mode == "k":
        return kl + readout + state_penalty * kmse
    if mode == "v":
        return readout + state_penalty * vmse
    return kl + readout + state_penalty * (kmse + vmse)


def document_features(captures, doc, sources, state, live):
    parts = []
    for visit in sources:
        source, _, embedding = captures.paired(doc, f"{visit}.{state}")
        spec = captures.table[f"{visit}.{state}"]
        parts.append(source[live, spec["source_visits"].index(visit)])
    return torch.cat([*parts, embedding[live].flatten(1)], -1).float()


def prepare(args, visit, train, held, index):
    documents = [(train, d) for d in train.docs] + [(held, d) for d in held.docs]
    assert len(train.docs) == 24 and len(held.docs) == 6
    inputs = {"k": [], "v": []}
    targets = {"k": [], "v": []}
    q, bias, sinks = [], [], []
    checkpoints = {}
    for state in ("k", "v"):
        key = f"{visit}.cached_{state}"
        checkpoints[state] = load_shard(args.base, index["maps"][key], {})
    for captures, doc in documents:
        shared = captures.shared[doc["id"]]
        live, queries, b, s = load_probe(args.queries, doc["id"], captures.manifest, shared, visit, args.device)
        live = live.cpu()
        q.append(queries)
        bias.append(b)
        sinks.append(s)
        for state in ("k", "v"):
            spec = checkpoints[state]["metadata"]["map"]
            inputs[state].append(document_features(captures, doc, spec["source_visits"], spec["state"], live))
            _, target, _ = captures.paired(doc, f"{visit}.cached_{state}")
            targets[state].append(target[live].float())
    return (
        {s: torch.stack(x).to(args.device) for s, x in inputs.items()},
        {s: torch.stack(x).to(args.device).reshape(30, -1, 8, 128) for s, x in targets.items()},
        torch.cat(q),
        torch.cat(bias),
        torch.cat(sinks),
        checkpoints,
    )


def fit_visit(args, visit, train, held, index):
    started = time.monotonic()
    x, truth, q, bias, sinks, checkpoints = prepare(args, visit, train, held, index)
    weights = {s: cp["W"].to(args.device) for s, cp in checkpoints.items()}
    # Frozen BF16 serving matrices; dense products match deployment's dtype.
    with torch.no_grad():
        baseline = {s: (x[s].bfloat16() @ w.bfloat16()).float().reshape(30, -1, 8, 128) for s, w in weights.items()}
    train_ids = torch.arange(18, device=args.device)
    tune_ids = torch.arange(18, 24, device=args.device)
    test_ids = torch.arange(24, 30, device=args.device)
    reports = {}
    for mode in args.modes:
        torch.manual_seed(120 + visit)
        modules = nn.ModuleDict({s: Residual(x[s][:18], 1024, args.rank) for s in mode})
        opt = torch.optim.AdamW(modules.parameters(), lr=args.lr, weight_decay=0.001)

        def score(ids, *, folded=None, modules=modules):
            prediction = {}
            for state in ("k", "v"):
                value = baseline[state][ids]
                if folded is not None and state in folded:
                    value = (x[state][ids].bfloat16() @ folded[state].bfloat16()).float().reshape_as(value)
                elif state in modules:
                    value = (value + modules[state](x[state][ids]).reshape_as(value)).bfloat16().float()
                prediction[state] = value
            return losses(
                q[ids], prediction["k"], prediction["v"], bias[ids], sinks[ids], truth["k"][ids], truth["v"][ids]
            )

        with torch.no_grad():
            before = score(test_ids).tolist()
            best = float(objective(score(tune_ids), mode, args.state_penalty))
            initial = best
            selected = copy.deepcopy(modules.state_dict())
            chosen_epoch = 0
        history = []
        for epoch in range(args.epochs):
            for ids in train_ids[torch.randperm(18, device=args.device)].split(3):
                loss = objective(score(ids), mode, args.state_penalty)
                assert torch.isfinite(loss)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(modules.parameters(), 1)
                opt.step()
            with torch.no_grad():
                value = float(objective(score(tune_ids), mode, args.state_penalty))
                history.append(value)
                if value < best:
                    best, chosen_epoch, selected = value, epoch + 1, copy.deepcopy(modules.state_dict())
        modules.load_state_dict(selected)
        with torch.no_grad():
            folded = {s: modules[s].fold(weights[s]) for s in mode}
            after = score(test_ids, folded=folded).tolist()
            actual_calibration = score(tune_ids, folded=folded).tolist()
        output = args.output / mode
        output.mkdir(exist_ok=True)
        refs = {}
        for state, weight in folded.items():
            key = f"{visit}.cached_{state}"
            path = output / (key + ".pt")
            cp = dict(checkpoints[state], W=weight.detach().float().cpu())
            cp["metadata"] = dict(
                cp["metadata"],
                attention_fit=dict(
                    mode=mode,
                    rank=args.rank,
                    selected_epoch=chosen_epoch,
                    training_documents=18,
                    calibration_documents=6,
                    objective="native-query KL + readout + supervised KV",
                    deployment_dtype="bfloat16",
                    state_penalty=args.state_penalty,
                ),
            )
            atomic_save(path, cp, tensor=True)
            refs[key] = dict(index["maps"][key], path=path.name, sha256=file_digest(path))
        report = dict(
            visit=visit,
            mode=mode,
            before=before,
            after=after,
            metric_order=["attention_kl", "readout_relative_mse", "k_relative_mse", "v_relative_mse"],
            calibration_initial=initial,
            calibration_best_proxy=best,
            calibration_folded=actual_calibration,
            selected_epoch=chosen_epoch,
            history=history,
            maps=refs,
            elapsed_seconds=time.monotonic() - started,
        )
        atomic_save(output / f"visit{visit}.json", report)
        reports[mode] = report
        print(json.dumps({k: v for k, v in report.items() if k not in ("history", "maps")}), flush=True)
    return reports


def main(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    index = read(args.base / "index.json")
    train, held = Captures(args.train, 2048, "train"), Captures(args.heldout, 2048, "selection")
    assert {d["text_sha256"] for d in train.docs}.isdisjoint({d["text_sha256"] for d in held.docs})
    args.output.mkdir(exist_ok=True, parents=True)
    provenance = dict(
        base_index_sha256=file_digest(args.base / "index.json"),
        train_manifest_sha256=file_digest(args.train),
        heldout_manifest_sha256=file_digest(args.heldout),
        training_documents=[d["id"] for d in train.docs[:18]],
        calibration_documents=[d["id"] for d in train.docs[18:]],
        diagnostic_documents=[d["id"] for d in held.docs],
        source_visit_limit=index.get("source_visit_limit", 48),
        modes=args.modes,
        epochs=args.epochs,
        rank=args.rank,
        lr=args.lr,
        state_penalty=args.state_penalty,
        scope="sampled native queries and sampled causal keys; one query head per KV head; no QA labels",
    )
    atomic_save(args.output / f"provenance-part{args.part}.json", provenance)
    for visit in args.visits[args.part :: args.parts]:
        if all((args.output / mode / f"visit{visit}.json").exists() for mode in args.modes):
            continue
        fit_visit(args, visit, train, held, index)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "heldout", "base", "queries", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument("--state-penalty", type=float, default=0.05)
    p.add_argument("--modes", nargs="+", choices=["k", "v", "kv"], default=["k", "v", "kv"])
    p.add_argument("--visits", nargs="+", type=int, default=list(range(48)))
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    main(p.parse_args())
