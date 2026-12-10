"""Fit all late six-state maps from the first24 Mini visits using archived aligned captures.

The first24 target maps reuse the base checkpoint. Later local targets use source
visits22/21, and later global targets use23/17. Sampling is fixed by token position.
Held-out documents are used only for reconstruction metrics after fitting.
"""

import argparse
import copy
import json
import os
import shutil
import time
from pathlib import Path

import torch

from scripts.inkling_ridge_fit import STATES, aligned_rows, atomic_save, file_digest, load_shard, validate_manifest


def read(path):
    return json.loads(path.read_text())


def sample_rows(count, maximum):
    if count <= maximum:
        return torch.arange(count)
    return torch.linspace(0, count - 1, maximum).round().long()


def dual_factor(x, penalty):
    """Factor the sample-space ridge system using full-precision moments."""
    values = x.double()
    kernel = values @ values.T
    kernel.diagonal().add_(penalty)
    return torch.linalg.cholesky(kernel)


def dual_weights(x, targets, factor):
    coefficients = torch.cholesky_solve(targets.double(), factor)
    return (x.double().T @ coefficients).float()


class Captures:
    def __init__(self, manifest, rows, split):
        self.path = manifest
        self.manifest = read(manifest)
        validate_manifest(self.manifest, shard_split=split)
        self.table = {s["id"]: s for s in self.manifest["maps"]}
        self.docs = [d for d in self.manifest["documents"] if d.get("shared") and d["split"] == split]
        self.shared = {}
        self.indices = {}
        for document in self.docs:
            shared = load_shard(manifest.parent, document["shared"], {})
            self.shared[document["id"]] = shared
            self.indices[document["id"]] = sample_rows(len(shared["positions"]), rows)

    def paired(self, document, map_id):
        spec = self.table[map_id]
        ref = next(r for r in spec["shards"] if r["document_id"] == document["id"])
        state = load_shard(self.path.parent, ref, {})
        return aligned_rows(self.shared[document["id"]], state, document, spec)

    def features(self, anchor, state):
        rows = []
        for doc in self.docs:
            source, _, embeddings = self.paired(doc, f"{anchor}.{state}")
            indices = self.indices[doc["id"]]
            rows.append(torch.cat([source[indices].flatten(1), embeddings[indices].flatten(1)], dim=1).float())
        return torch.cat(rows)

    def targets(self, visit, state):
        rows = []
        for doc in self.docs:
            _, target, _ = self.paired(doc, f"{visit}.{state}")
            rows.append(target[self.indices[doc["id"]]].float())
        return torch.cat(rows)


def fit(args):
    torch.set_num_threads(args.threads)
    os.nice(10)
    began = time.perf_counter()
    base = read(args.base / "index.json")
    train, heldout = Captures(args.train, args.train_rows, "train"), Captures(args.heldout, args.eval_rows, "selection")
    assert len(train.docs) == 24 and len(heldout.docs) == 6
    assert {d["text_sha256"] for d in train.docs}.isdisjoint({d["text_sha256"] for d in heldout.docs})
    assert train.manifest["provenance"] == base["run"]["provenance"]
    # Selection captures carry their own capture revision and split label.
    # Require identical model/tokenizer revisions, runtime, and state geometry.
    train_provenance = copy.deepcopy(train.manifest["provenance"])
    heldout_provenance = copy.deepcopy(heldout.manifest["provenance"])
    for provenance in (train_provenance, heldout_provenance):
        provenance["capture"].pop("revision")
        for role in ("mini", "small"):
            settings = provenance["capture"]["settings"][role]
            settings.pop("capture_revision", None)
            settings.pop("split", None)
    assert train_provenance == heldout_provenance
    layout = base["run"]["provenance"]["capture"]["settings"]["visits"]["small"]
    assert [i for i, s in enumerate(layout) if s["type"] == "full_attention"] == [5, 11, 17, 23, 29, 35, 41, 47]
    args.output.mkdir(parents=True, exist_ok=False)
    index = dict(
        run=base["run"],
        maps={},
        complete=False,
        source_visit_limit=24,
        early_fit=dict(
            method="primal-or-dual-ridge",
            penalty=0.01,
            regularizer="identity",
            train_rows_per_document=args.train_rows,
            eval_rows_per_document=args.eval_rows,
            train_documents=[d["id"] for d in train.docs],
            heldout_documents=[d["id"] for d in heldout.docs],
            base_index_sha256=file_digest(args.base / "index.json"),
            train_manifest_sha256=file_digest(args.train),
            heldout_manifest_sha256=file_digest(args.heldout),
            heldout_provenance=heldout.manifest["provenance"],
            selection="uniform original token positions",
            prediction_quality_tested=False,
        ),
        heldout={},
    )
    for key, ref in base["maps"].items():
        if int(key.split(".")[0]) >= 24:
            continue
        source = args.base / ref["path"]
        target = args.output / source.name
        assert file_digest(source) == ref["sha256"]
        checkpoint = torch.load(source, weights_only=True, mmap=True, map_location="cpu")
        assert max(checkpoint["metadata"]["map"]["source_visits"]) < 24
        try:
            os.link(source, target)
        except OSError:
            shutil.copyfile(source, target)
        assert file_digest(target) == ref["sha256"]
        index["maps"][key] = dict(ref, path=target.name)
    atomic_save(args.output / "index.json", index)
    existing = read(args.existing_global / "index.json") if args.existing_global else None
    if existing:
        assert existing["complete"] and existing["pinned_base_sha256"] == file_digest(args.base / "index.json")
        index["early_fit"]["existing_global_index_sha256"] = file_digest(args.existing_global / "index.json")
        index["early_fit"]["existing_global_regularizer"] = {"type": "gram_diagonal", "coefficient": 0.05}
    for state in STATES:
        for kind, anchor, neighbors in [("sliding_attention", 22, [22, 21]), ("full_attention", 23, [23, 17])]:
            started = time.perf_counter()
            visits = [v for v in range(24, 48) if layout[v]["type"] == kind]
            assert train.table[f"{anchor}.{state}"]["source_visits"] == neighbors
            x = train.features(anchor, state)
            xe = heldout.features(anchor, state)
            factor = None
            for visit in visits:
                key = f"{visit}.{state}"
                target = train.targets(visit, state)
                test_target = heldout.targets(visit, state)
                if existing and key in existing["weights"]:
                    ref = existing["weights"][key]
                    path = args.existing_global / ref["path"]
                    assert file_digest(path) == ref["sha256"] and ref["source_visits"] == neighbors
                    weights = torch.load(path, weights_only=True, map_location="cpu")
                    fit_source = "existing-early24-global49k"
                else:
                    if factor is None:
                        if len(x) > x.shape[1]:
                            gram = x.double().T @ x.double()
                            gram.diagonal().add_(0.01)
                            factor = torch.linalg.cholesky(gram)
                        else:
                            factor = dual_factor(x, 0.01)
                    if len(x) > x.shape[1]:
                        weights = torch.cholesky_solve(x.double().T @ target.double(), factor).float()
                    else:
                        weights = dual_weights(x, target, factor)
                    fit_source = "reduced-row-ridge"
                assert weights.shape == (x.shape[1], target.shape[1]) and torch.isfinite(weights).all()
                spec = copy.deepcopy(train.table[key])
                spec.pop("shards")
                spec["source_visits"] = neighbors
                actual_training_rows = (
                    sum(len(train.shared[d["id"]]["positions"]) for d in train.docs)
                    if fit_source == "existing-early24-global49k"
                    else len(x)
                )
                meta = {
                    **base["run"],
                    "map": spec,
                    "quantity": STATES[state],
                    "early_fit_source": fit_source,
                    "source_visit_limit": 24,
                    "training_rows": actual_training_rows,
                    "fitted_regularizer": (
                        {"type": "gram_diagonal", "coefficient": 0.05}
                        if fit_source == "existing-early24-global49k"
                        else {"type": "identity", "coefficient": 0.01}
                    ),
                }
                path = args.output / (key + ".pt")
                atomic_save(path, dict(metadata=meta, W=weights), tensor=True)
                pred = (xe @ weights).bfloat16().float()
                old = load_shard(args.base, base["maps"][key], {})["W"]
                old_errors = []
                for doc in heldout.docs:
                    src, y, emb = heldout.paired(doc, key)
                    idx = heldout.indices[doc["id"]]
                    old_x = torch.cat([src[idx].flatten(1), emb[idx].flatten(1)], 1).float()
                    old_errors.append(
                        ((old_x @ old).bfloat16().float() - y[idx].float()).square().sum(dtype=torch.float64).item()
                    )
                energy = test_target.square().sum(dtype=torch.float64).item()
                sse = (pred - test_target).square().sum(dtype=torch.float64).item()
                metrics = dict(
                    rows=len(xe),
                    target_energy=energy,
                    early_sse=sse,
                    baseline_sse=sum(old_errors),
                    early_relative_mse=sse / max(energy, 1e-30),
                    baseline_relative_mse=sum(old_errors) / max(energy, 1e-30),
                )
                index["maps"][key] = dict(
                    path=path.name,
                    sha256=file_digest(path),
                    training_rows=actual_training_rows,
                    mini_state_width=(x.shape[1] - 4608) // 2,
                    small_state_width=target.shape[1],
                    embedding_width=2304,
                    fit_device="cpu",
                    early_fit_source=fit_source,
                )
                index["heldout"][key] = metrics
                atomic_save(args.output / "index.json", index)
                print(
                    json.dumps(
                        dict(map=key, fit_source=fit_source, elapsed_seconds=time.perf_counter() - began, **metrics)
                    ),
                    flush=True,
                )
            print(
                json.dumps(dict(state=state, kind=kind, group_elapsed_seconds=time.perf_counter() - started)),
                flush=True,
            )
    assert len(index["maps"]) == 288 and len(index["heldout"]) == 144
    index["complete"] = True
    index["fit_seconds"] = time.perf_counter() - began
    atomic_save(args.output / "index.json", index)
    print(json.dumps(dict(complete=True, maps=288, fit_seconds=index["fit_seconds"])), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "heldout", "base", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--existing-global", type=Path)
    parser.add_argument("--train-rows", type=int, default=128)
    parser.add_argument("--eval-rows", type=int, default=32)
    parser.add_argument("--threads", type=int, default=16)
    fit(parser.parse_args())


if __name__ == "__main__":
    main()
