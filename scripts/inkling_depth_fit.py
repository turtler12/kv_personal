"""Fit compatible full-position six-state maps for a bounded Mini execution depth."""

import argparse
import copy
import json
import os
import shutil
import time
from pathlib import Path

import torch

from scripts.inkling_early_full_fit import Captures, read
from scripts.inkling_ridge_fit import STATES, atomic_save, file_digest, load_shard


def neighbors(layout, target, depth):
    assert depth in (6, 12, 24, 48) and len(layout) == 48
    compatible = [v for v in range(depth) if layout[v]["type"] == layout[target]["type"]]
    ordered = sorted(compatible, key=lambda v: (abs(v / 47 - target / 47), v))
    assert ordered
    # Depth six has one global visit. Repeat it rather than silently use visit11.
    return ordered[:2] if len(ordered) > 1 else ordered * 2


def features(captures, sources, state):
    chunks = []
    for doc in captures.docs:
        parts = []
        for visit in sources:
            spec = captures.table[f"{visit}.{state}"]
            values, _, embeddings = captures.paired(doc, spec["id"])
            parts.append(values[captures.indices[doc["id"]], spec["source_visits"].index(visit)])
        chunks.append(torch.cat([*parts, embeddings[captures.indices[doc["id"]]].flatten(1)], 1).float())
    return torch.cat(chunks)


def ridge_factor(x, penalty):
    gram = x.double().T @ x.double()
    gram.diagonal().add_(penalty)
    return torch.linalg.cholesky(gram)


def fit(args):
    torch.set_num_threads(args.threads)
    os.nice(10)
    start = time.monotonic()
    base = read(args.base / "index.json")
    train = Captures(args.train, args.rows, "train")
    held = Captures(args.heldout, args.eval_rows, "selection")
    assert {d["text_sha256"] for d in train.docs}.isdisjoint({d["text_sha256"] for d in held.docs})
    assert train.manifest["provenance"] == base["run"]["provenance"]
    a, b = (copy.deepcopy(c.manifest["provenance"]) for c in (train, held))
    for p in (a, b):
        p["capture"].pop("revision")
        for role in ("mini", "small"):
            p["capture"]["settings"][role].pop("capture_revision", None)
            p["capture"]["settings"][role].pop("split", None)
    assert a == b
    layout = base["run"]["provenance"]["capture"]["settings"]["visits"]["small"]
    args.output.mkdir(parents=True, exist_ok=False)
    index = dict(
        run=base["run"],
        maps={},
        complete=False,
        source_visit_limit=args.depth,
        heldout={},
        fit=dict(
            method="full-row-fp64-primal-ridge",
            penalty=args.penalty,
            rows_per_document=args.rows,
            base_index_sha256=file_digest(args.base / "index.json"),
            train_manifest_sha256=file_digest(args.train),
            heldout_manifest_sha256=file_digest(args.heldout),
            train_documents=[d["id"] for d in train.docs],
            heldout_documents=[d["id"] for d in held.docs],
            benchmark_answers_used=False,
            sole_global_source_policy="duplicate same observed visit",
        ),
    )
    groups = {}
    for key, spec in train.table.items():
        sources = neighbors(layout, spec["target_visit"], args.depth)
        if sources == spec["source_visits"]:
            ref = base["maps"][key]
            source = args.base / ref["path"]
            assert file_digest(source) == ref["sha256"]
            target = args.output / source.name
            try:
                os.link(source, target)
            except OSError:
                shutil.copyfile(source, target)
            index["maps"][key] = dict(ref, path=target.name)
        else:
            groups.setdefault((spec["state"], tuple(sources)), []).append(key)
    atomic_save(args.output / "index.json", index)
    for (state, sources), keys in groups.items():
        x = features(train, sources, state)
        xe = features(held, sources, state)
        assert len(x) >= x.shape[1], "use enough rows for a stable full-rank fit"
        factor = ridge_factor(x, args.penalty)
        for key in keys:
            spec = copy.deepcopy(train.table[key])
            spec.pop("shards")
            spec["source_visits"] = list(sources)
            target = train.targets(spec["target_visit"], state)
            weight = torch.cholesky_solve(x.double().T @ target.double(), factor).float()
            assert torch.isfinite(weight).all()
            path = args.output / (key + ".pt")
            metadata = dict(
                base["run"],
                map=spec,
                quantity=STATES[state],
                source_visit_limit=args.depth,
                training_rows=len(x),
                fitted_regularizer=dict(type="identity", coefficient=args.penalty),
            )
            atomic_save(path, dict(metadata=metadata, W=weight), tensor=True)
            truth = held.targets(spec["target_visit"], state)
            pred = (xe @ weight).bfloat16().float()
            energy = truth.double().square().sum().item()
            sse = (pred - truth).double().square().sum().item()
            original = load_shard(args.base, base["maps"][key], {})["W"]
            old_x = features(held, train.table[key]["source_visits"], state)
            old_sse = ((old_x @ original).bfloat16().float() - truth).double().square().sum().item()
            index["maps"][key] = dict(
                path=path.name,
                sha256=file_digest(path),
                training_rows=len(x),
                mini_state_width=(x.shape[1] - 4608) // 2,
                small_state_width=target.shape[1],
                embedding_width=2304,
                fit_device="cpu",
            )
            index["heldout"][key] = dict(
                rows=len(xe),
                sse=sse,
                baseline_sse=old_sse,
                target_energy=energy,
                relative_mse=sse / energy,
                baseline_relative_mse=old_sse / energy,
            )
            atomic_save(args.output / "index.json", index)
            print(json.dumps(dict(map=key, elapsed=time.monotonic() - start, **index["heldout"][key])), flush=True)
    assert len(index["maps"]) == 288
    index.update(complete=True, fit_seconds=time.monotonic() - start)
    atomic_save(args.output / "index.json", index)
    print(json.dumps(dict(complete=True, depth=args.depth, fit_seconds=index["fit_seconds"])), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "heldout", "base", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--depth", type=int, choices=[6, 12, 24], required=True)
    p.add_argument("--rows", type=int, default=2048)
    p.add_argument("--eval-rows", type=int, default=32)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--penalty", type=float, default=0.01)
    fit(p.parse_args())
