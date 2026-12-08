"""Bounded full32K/stride16 causal hidden-to-local experiment.

Three prespecified visits only. Fit18, choose on6 tuning documents, refit24,
then score six excluded documents. All teacher states already exist on disk.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from kvt_vllm.inkling_hidden_anchor import FORMAT, anchor_positions, features
from kvt_vllm.inkling_transfer import digest
from scripts.inkling_hidden_anchor_fit import selected_indices
from scripts.inkling_lexical_adapter import gather_features
from scripts.inkling_ridge_fit import aligned_rows, atomic_save, file_digest, load_shard, require, validate_manifest

VISITS = [0, 24, 46]
FORMAT_DENSE = "inkling-dense-causal-hidden-local-v1"


def read(path):
    return json.loads(Path(path).read_text())


def declare(documents, joint):
    rows = [json.loads(line) for line in Path(documents).read_text().splitlines() if line.strip()]
    require(
        len(rows) == 30 and len({r["id"] for r in rows}) == 30 and all(len(r["input_ids"]) == 32768 for r in rows),
        "require thirty exact original32K documents",
    )
    fit, tune = joint["design"]["fit"], joint["design"]["hold"]
    excluded = sorted(r["id"] for r in rows if r["split"] == "select")
    require(
        [len(x) for x in (fit, tune, excluded)] == [18, 6, 6]
        and len(set(fit + tune + excluded)) == 30
        and set(fit + tune) == {r["id"] for r in rows if r["split"] == "train"},
        "document split leak",
    )
    return dict(
        format=FORMAT_DENSE,
        length=32768,
        stride=16,
        lags=4,
        target_visits=VISITS,
        source_visits=VISITS,
        fit=fit,
        tune=tune,
        excluded=excluded,
        linear_penalty=0.01,
        residual_penalty=0.1,
        residual_rank=64,
        fit_rows=18 * 2048,
        tune_rows=6 * 2048,
        final_fit_rows=24 * 2048,
        selection="one global method chosen by total BF16 target SSE on tune; residual gains tune-only; then refit24",
        joint_lineage="frozen joint comparator was already refit on24; six excluded documents unseen by both",
        documents_sha256=file_digest(documents),
        documents={r["id"]: dict(split=r["split"], input_ids_sha256=digest(r["input_ids"])) for r in rows},
    )


def freeze(path, value):
    if path.exists():
        require(read(path) == value, "frozen experiment design changed")
    else:
        atomic_save(path, value)


def capture(a):
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    design = read(a.design)
    rows = [json.loads(line) for line in a.documents.read_text().splitlines() if line.strip()]
    require(file_digest(a.documents) == design["documents_sha256"], "capture documents changed")
    a.output.mkdir(parents=True, exist_ok=True)
    index_path = a.output / "index.json"
    report = (
        read(index_path)
        if index_path.exists()
        else dict(
            format=FORMAT,
            revision=a.revision,
            length=32768,
            stride=16,
            captured_visits=VISITS,
            design_sha256=file_digest(a.design),
            records=[],
            complete=False,
        )
    )
    require(
        report["design_sha256"] == file_digest(a.design) and report["revision"] == a.revision, "capture resume differs"
    )
    verified = {}
    for ref in report["records"]:
        h = load_shard(a.output, ref, verified)
        require(
            h["input_ids_sha256"] == design["documents"][ref["uid"]]["input_ids_sha256"]
            and h["length"] == 32768
            and h["stride"] == 16
            and h["captured_visits"] == VISITS,
            "captured prefix differs",
        )
    done = {r["uid"] for r in report["records"]}
    if len(done) == 30:
        return
    engine = LLM(
        model=str(a.model),
        revision=a.revision,
        tensor_parallel_size=1,
        worker_extension_cls="kvt_vllm.inkling_hidden_anchor.HiddenAnchorWorker",
        dtype="bfloat16",
        kv_cache_dtype="bfloat16",
        enforce_eager=True,
        enable_prefix_caching=False,
        async_scheduling=False,
        speculative_config=None,
        max_num_seqs=1,
        max_model_len=32769,
        max_num_batched_tokens=1024,
        enable_chunked_prefill=True,
        generation_config="vllm",
        gpu_memory_utilization=0.85,
        language_model_only=True,
        seed=42,
    )
    geometry = engine.collective_rpc("inkling_geometry", args=(a.revision,))[0]
    require(
        all(geometry["signature"][v]["window"] == 1024 for v in VISITS), "predeclared source visit geometry differs"
    )
    report["geometry"] = geometry
    report["placement"] = engine.collective_rpc("inkling_placement")
    for row in rows:
        uid, ids = row["id"], row["input_ids"]
        if uid in done:
            continue
        attempt = a.output / (digest(uid) + ".attempt.json")
        require(not attempt.exists(), "interrupted unreceipted capture requires explicit investigation")
        atomic_save(attempt, dict(uid=uid, input_ids_sha256=digest(ids), status="attempting", started_unix=time.time()))
        started = time.perf_counter()
        engine.collective_rpc("inkling_begin_anchors", args=(uid, digest(ids), len(ids), 16, a.revision, None, VISITS))
        result = engine.generate(
            [TokensPrompt(prompt_token_ids=ids)],
            SamplingParams(max_tokens=1, temperature=0, ignore_eos=True, detokenize=False),
            use_tqdm=False,
        )[0]
        require(result.finished and list(result.prompt_token_ids) == ids, "native capture token order differs")
        replies = engine.collective_rpc("inkling_end_anchors", args=(str(a.output),))
        require(len(replies) == 1 and replies[0]["uid"] == uid, "native capture identity differs")
        report["records"].append(
            {
                **replies[0],
                "split": row["split"],
                "input_ids_sha256": digest(ids),
                "capture_wall_seconds": time.perf_counter() - started,
            }
        )
        report["complete"] = len(report["records"]) == 30
        atomic_save(index_path, report)
        print(json.dumps(report["records"][-1]), flush=True)


class Moments:
    def __init__(self, width, target_width, device):
        self.gram = torch.zeros((width, width), device=device, dtype=torch.float64)
        self.cross = torch.zeros((width, target_width), device=device, dtype=torch.float64)
        self.residual = torch.zeros_like(self.cross)
        self.rows = 0

    def add(self, x, y, baseline):
        x, y, baseline = x.double(), y.double(), baseline.double()
        require(x.shape[0] == y.shape[0] == baseline.shape[0], "moment rows differ")
        self.gram.addmm_(x.T, x)
        self.cross.addmm_(x.T, y)
        self.residual.addmm_(x.T, y - baseline)
        self.rows += len(x)

    def solve(self, cross, penalty):
        require(self.rows > 0 and penalty > 0, "empty or unregularized regression")
        scale = (self.gram.diagonal() / self.rows).sqrt().clamp_min(1e-4)
        normalized = self.gram / scale[:, None] / scale[None, :]
        regularization = penalty * normalized.diagonal().mean()
        normalized.diagonal().add_(regularization)
        factor = torch.linalg.cholesky(normalized)
        weights = torch.cholesky_solve(cross / scale[:, None], factor) / scale[:, None]
        require(bool(torch.isfinite(weights).all()), "nonfinite ridge solve")
        return weights

    def candidates(self, rank):
        linear = self.solve(self.cross, 0.01)
        residual = self.solve(self.residual, 0.1)
        covariance = residual.T @ self.gram @ residual
        _, basis = torch.linalg.eigh((covariance + covariance.T) * 0.5)
        right = basis[:, -min(rank, basis.shape[1]) :].T.contiguous()
        return dict(linear=linear.float(), left=(residual @ right.T).float(), right=right.float())


def predictions(weights, x, baseline, gain):
    return dict(
        joint=baseline.bfloat16().float(),
        linear=(x @ weights["linear"]).bfloat16().float(),
        residual=(baseline + ((x @ weights["left"]) @ weights["right"]) * gain).bfloat16().float(),
    )


def best_method(scores):
    # Stable ordering leaves exact ties with the existing comparator.
    return min(("joint", "linear", "residual"), key=lambda key: scores[key])


class Dataset:
    def __init__(self, a, design):
        train, excluded = read(a.train), read(a.hold)
        validate_manifest(train)
        validate_manifest(excluded, shard_split="selection")
        self.index, self.joint = read(a.hidden / "index.json"), read(a.joint / "index.json")
        require(
            self.index["complete"] and self.index["captured_visits"] == VISITS and self.joint["complete"],
            "incomplete capture or comparator",
        )
        require(
            train["provenance"]["mini"] == excluded["provenance"]["mini"]
            and self.index["revision"] == train["provenance"]["mini"]["revision"]
            and train["provenance"]["small"] == excluded["provenance"]["small"] == self.joint["design"]["target"],
            "model provenance differs",
        )
        require(self.index["design_sha256"] == file_digest(a.design), "capture design differs")
        require(
            self.joint["design"]["manifest"] == train["manifest_sha256"]
            and self.joint["design"]["fit"] == design["fit"]
            and self.joint["design"]["hold"] == design["tune"],
            "joint training corpus or partition differs",
        )
        require(
            set(design["excluded"]) == {d["id"] for d in excluded["documents"] if d.get("shared")},
            "excluded target documents differ",
        )
        self.records = {r["uid"]: r for r in self.index["records"]}
        require(
            len(self.records) == len(self.index["records"]) == 30 and set(self.records) == set(design["documents"]),
            "capture corpus differs",
        )
        self.documents, self.seen = {}, {}
        for manifest, path in ((train, a.train), (excluded, a.hold)):
            maps = {s["id"]: s for s in manifest["maps"]}
            for doc in manifest["documents"]:
                if doc.get("shared"):
                    self.documents[doc["id"]] = (doc, path.parent, maps)
        require(set(self.documents) == set(self.records), "target corpus differs")
        self.table = load_shard(
            a.joint, dict(path="token-table.pt", sha256=self.joint["design"]["table_sha256"]), self.seen
        )
        self.a, self.design = a, design

    def rows(self, key, ids):
        a = self.a
        jw = load_shard(
            a.joint, dict(path=key + ".weights.pt", sha256=self.joint["maps"][key]["sha256"]), self.seen
        ).to(a.device)
        visit, state = key.split(".")
        for uid in ids:
            doc, root, maps = self.documents[uid]
            shared = load_shard(root, doc["shared"], self.seen)
            hidden = load_shard(a.hidden, self.records[uid], self.seen)
            require(
                hidden["format"] == FORMAT
                and hidden["uid"] == uid
                and hidden["captured_visits"] == VISITS
                and hidden["identity"]["model_revision"] == self.index["revision"]
                and hidden["length"] == 32768
                and hidden["stride"] == 16
                and hidden["lags"] == 4
                and hidden["input_ids_sha256"] == self.design["documents"][uid]["input_ids_sha256"],
                "hidden source provenance differs",
            )
            positions, ix = selected_indices(shared, hidden)
            require(
                len(positions) == 2048 and torch.equal(positions, anchor_positions(32768, 16)[0]),
                "dense exact positions missing",
            )
            spec = maps[key]
            ref = next(r for r in spec["shards"] if r["document_id"] == uid)
            src, target, emb = aligned_rows(shared, load_shard(root, ref, self.seen), doc, spec)
            hx = features(hidden, int(visit), state[-1], positions)
            for start in range(0, len(positions), a.batch_rows):
                sl = slice(start, start + a.batch_rows)
                selected = ix[sl]
                lex = gather_features(
                    self.table, shared["small_input_ids"], positions[sl], self.joint["design"]["width"]
                )
                canonical = torch.cat((src[selected].flatten(1), emb[selected].flatten(1), lex), 1).to(a.device).float()
                baseline = (canonical @ jw).bfloat16().float()
                x, y = hx[sl].to(a.device), target[selected].to(a.device).float()
                require(
                    bool(torch.isfinite(x).all() & torch.isfinite(y).all() & torch.isfinite(baseline).all()),
                    "nonfinite native rows",
                )
                yield uid, x, y, baseline


def moments(data, key, ids):
    result = None
    for _, x, y, baseline in data.rows(key, ids):
        if result is None:
            result = Moments(x.shape[1], y.shape[1], x.device)
        result.add(x, y, baseline)
    return result


def score(data, key, ids, weights, gain):
    result = {}
    for uid, x, y, baseline in data.rows(key, ids):
        row = result.setdefault(uid, dict(joint=0.0, linear=0.0, residual=0.0, rows=0, values=0))
        for method, pred in predictions(weights, x, baseline, gain).items():
            row[method] += float((pred - y).square().sum(dtype=torch.float64))
        row["rows"] += len(y)
        row["values"] += y.numel()
    return result


@torch.inference_mode()
def fit(a):
    torch.set_num_threads(a.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    design = read(a.design)
    require(design["format"] == FORMAT_DENSE and design["target_visits"] == VISITS, "foreign experiment")
    a.output.mkdir(parents=True, exist_ok=True)
    lineage = dict(
        design=design,
        train_sha256=file_digest(a.train),
        hold_sha256=file_digest(a.hold),
        hidden_sha256=file_digest(a.hidden / "index.json"),
        joint_sha256=file_digest(a.joint / "index.json"),
    )
    freeze(a.output / "lineage.json", lineage)
    data = Dataset(a, design)
    keys = [f"{v}.cached_{s}" for v in VISITS for s in ("k", "v")]
    tuning, tuning_totals = {}, dict(joint=0.0, linear=0.0, residual=0.0)
    for key in keys:
        path = a.output / (key + ".tune.json")
        if path.exists():
            record = read(path)
        else:
            started = time.perf_counter()
            gram = moments(data, key, design["fit"])
            weights = gram.candidates(design["residual_rank"])
            del gram
            numerator = torch.zeros((), dtype=torch.float64, device=a.device)
            denominator = torch.zeros_like(numerator)
            for _, x, y, baseline in data.rows(key, design["tune"]):
                delta = (x @ weights["left"]) @ weights["right"]
                numerator += (delta.double() * (y - baseline).double()).sum()
                denominator += delta.square().sum(dtype=torch.float64)
            gain = float((numerator / denominator.clamp_min(1e-20)).clamp(0, 1))
            scores = score(data, key, design["tune"], weights, gain)
            record = dict(
                gain=gain, scores=scores, wall_seconds=time.perf_counter() - started, training_rows=design["fit_rows"]
            )
            atomic_save(path, record)
        tuning[key] = record
        for row in record["scores"].values():
            for method in tuning_totals:
                tuning_totals[method] += row[method]
        print(json.dumps(dict(stage="tune", map=key, record=record)), flush=True)
    chosen = best_method(tuning_totals)
    selection = dict(
        method=chosen, scores=tuning_totals, gains={k: r["gain"] for k, r in tuning.items()}, excluded_labels_used=False
    )
    freeze(a.output / "selection.json", selection)
    report = dict(format=FORMAT_DENSE, complete=False, lineage=lineage, selection=selection, maps={})
    for key in keys:
        path = a.output / (key + ".json")
        if path.exists():
            record = read(path)
            require(file_digest(a.output / record["path"]) == record["sha256"], "fitted weight changed")
        else:
            started = time.perf_counter()
            gram = moments(data, key, design["fit"] + design["tune"])
            weights = gram.candidates(design["residual_rank"])
            require(gram.rows == design["final_fit_rows"], "final fit rows differ")
            del gram
            gain = tuning[key]["gain"]
            # Method and gains were frozen before reading excluded target values.
            scores = score(data, key, design["excluded"], weights, gain)
            weights_path = a.output / (key + ".pt")
            atomic_save(
                weights_path, {**{k: v.cpu() for k, v in weights.items()}, "gain": gain, "method": chosen}, tensor=True
            )
            record = dict(
                path=weights_path.name,
                sha256=file_digest(weights_path),
                excluded=scores,
                training_rows=design["final_fit_rows"],
                wall_seconds=time.perf_counter() - started,
            )
            atomic_save(path, record)
        report["maps"][key] = record
        atomic_save(a.output / "index.json", report)
        print(json.dumps(dict(stage="excluded", map=key, record=record)), flush=True)
    totals = {
        method: sum(r["excluded"][uid][method] for r in report["maps"].values() for uid in design["excluded"])
        for method in ("joint", "linear", "residual")
    }
    report.update(
        complete=True,
        excluded_sse=totals,
        selected_ratio_to_joint=totals[chosen] / totals["joint"],
        overlay_eligible=chosen != "joint" and totals[chosen] < totals["joint"],
        conclusion="prepare original-position n8 only if selected adapter improves excluded SSE; otherwise stop",
    )
    atomic_save(a.output / "index.json", report)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    d = sub.add_parser("declare")
    for name in ("documents", "joint", "output"):
        d.add_argument("--" + name, type=Path, required=True)
    c = sub.add_parser("capture")
    for name in ("design", "documents", "model", "output"):
        c.add_argument("--" + name, type=Path, required=True)
    c.add_argument("--revision", required=True)
    f = sub.add_parser("fit")
    for name in ("design", "train", "hold", "hidden", "joint", "output"):
        f.add_argument("--" + name, type=Path, required=True)
    f.add_argument("--device", default="cpu")
    f.add_argument("--batch-rows", type=int, default=512)
    f.add_argument("--threads", type=int, default=8)
    a = p.parse_args()
    if a.mode == "declare":
        a.output.parent.mkdir(parents=True, exist_ok=True)
        freeze(a.output, declare(a.documents, read(a.joint / "index.json")))
    elif a.mode == "capture":
        capture(a)
    else:
        fit(a)


if __name__ == "__main__":
    main()
