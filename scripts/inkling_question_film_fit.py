"""Fit question-conditioned and matched unconditional V gains, without changing token routing."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

from kvt_vllm.inkling_question_film import gains, question_feature
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from scripts.inkling_grid_readout_fit import load
from scripts.inkling_query_grounded_fit import attention, query_data


def question_positions(row, ids, prefix):
    assert row["input_ids_sha256"] == digest(ids)
    pos = row["question_positions"]
    assert pos == sorted(set(pos)) and pos
    assert min(pos) >= prefix and max(pos) < len(ids)
    assert set(pos).isdisjoint(row["continuation_positions"])
    if row["continuation_positions"]:
        assert max(pos) < min(row["continuation_positions"])
    return pos


def chosen_queries(capture, row):
    native = capture["positions"].tolist()
    expected = row["requested_capture_positions"]
    assert native == expected
    result = []
    for kind, key in (("question", "question_positions"), ("answer", "continuation_positions")):
        allowed = set(row[key])
        found = [i for i, p in enumerate(native) if p in allowed]
        # Fixed last two captured positions in each verified category.
        if found:
            result.append((kind, torch.tensor(found[-2:])))
    return result


def examples(a, doc, prepared, side, checked, audit=False):
    dense = load(a.data, doc["dense"], checked)
    ids = dense["token_ids"].tolist()
    assert digest(ids) == prepared["original_ids_sha256"]
    n, h = prepared["prefix_length"], prepared["head_length"]
    source = prepared["native"]
    delta = prepared["correction"]
    m = len(source)
    assert n == dense["prefix_length"] and m == len(prepared["compact_ids"])
    shifted = torch.arange(m + len(dense["y"]) - n) + n - m
    ranks = set()
    for ref in doc["query_shards"]:
        state = load(a.data, ref, checked)
        rank = state["rank"]
        assert rank not in ranks and state["input_ids_sha256"] in (None, dense["prompt_sha256"])
        ranks.add(rank)
        cols = slice(rank * 128, (rank + 1) * 128)
        for bank in range(8):
            capture = state["visits"][6 * bank + 5]
            queries = chosen_queries(capture, side)
            original = dense["y"][:, 2 * bank : 2 * bank + 2, cols].float()
            native = source[:, 2 * bank : 2 * bank + 2, cols].float()
            correction = delta[:, 2 * bank : 2 * bank + 2, cols]
            frozen = (native + correction).bfloat16().float()
            assert torch.equal(frozen[:h], native[:h])
            key = torch.cat([frozen[:, 0], original[n:, 0]])
            value = torch.cat([frozen[:, 1], original[n:, 1]])
            for kind, idx in queries:
                q, bias, sinks, target = query_data(capture, shifted, idx)
                logp, predicted = attention(q, key, value, bias, sinks)
                mass = logp[..., h:m].exp()
                direction = mass @ correction[h:, 1]
                energy = target.square().sum(-1).clamp_min(1e-4)
                if audit:
                    _, full_bias, _, _ = query_data(capture, torch.arange(len(original)), idx)
                    _, exact = attention(q, original[:, 0], original[:, 1], full_bias, sinks)
                    assert float((exact - target).square().sum() / target.square().sum().clamp_min(1e-6)) < 0.006
                yield dict(
                    bank=bank,
                    rank=rank,
                    kind=kind,
                    categories=len(queries),
                    direction=direction,
                    error=target - predicted,
                    energy=energy,
                    mass=mass,
                    native=native[h:, 1],
                    correction=correction[h:, 1],
                    frozen=frozen[h:, 1],
                )
    assert ranks == set(range(8))


def actual_error(example, gain):
    adjusted = (example["native"] + example["correction"] * gain).bfloat16().float()
    change = example["mass"] @ (adjusted - example["frozen"])
    return float(((change - example["error"]).square().sum(-1) / example["energy"]).mean())


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    manifest = json.loads((a.data / "manifest.json").read_text())
    assert manifest["complete"] and len(manifest["docs"]) == 160
    prepared_manifest = json.loads((a.prepared / "manifest.json").read_text())
    assert prepared_manifest["complete"]
    assert file_digest(a.data / "manifest.json") == prepared_manifest["contract"]["data_manifest_sha256"]
    records = {r["uid"]: r for r in prepared_manifest["records"]}
    sidecar = json.loads(a.sidecar.read_text())
    side = {r["uid"]: r for r in sidecar["rows"]}
    model_index = json.loads((a.model / "model.safetensors.index.json").read_text())
    name = "model.llm.embed.weight"
    shard = a.model / model_index["weight_map"][name]
    with safe_open(shard, framework="pt", device="cpu") as f:
        table = f.get_tensor(name)
    assert table.shape[1] == 2304
    projection = torch.randn(2304, 16, generator=torch.Generator().manual_seed(9011))
    a.output.mkdir(parents=True, exist_ok=False)
    checked, features, evidence = set(), {}, []
    for doc in manifest["docs"]:
        dense = load(a.data, doc["dense"], checked)
        ids = dense["token_ids"].tolist()
        pos = question_positions(side[doc["id"]], ids, dense["prefix_length"])
        features[doc["id"]] = question_feature(ids, pos, table, projection)
        evidence.append(
            dict(
                uid=doc["id"],
                split=doc["split"],
                original_ids_sha256=digest(ids),
                positions=pos,
                question_token_ids=[ids[i] for i in pos],
                question_ids_sha256=digest([ids[i] for i in pos]),
                continuation_excluded=True,
                source_char_span=side[doc["id"]]["question_char_span"],
            )
        )
    del table
    fit = [d for d in manifest["docs"] if d["split"] == "fit"]
    cal = [d for d in manifest["docs"] if d["split"] == "calibration"]
    assert (len(fit), len(cal)) == (128, 32)
    matrix = torch.stack([features[d["id"]] for d in fit])
    mean, scale = matrix.mean(0), matrix.std(0).clamp_min(0.05)
    gram, cross = torch.zeros(8, 17, 17, dtype=torch.double), torch.zeros(8, 17, dtype=torch.double)
    stats, counts = [], {}
    for num, doc in enumerate(fit):
        row = records[doc["id"]]
        prepared = load(a.prepared, row, checked)
        x = torch.cat([torch.ones(1), (features[doc["id"]] - mean) / scale]).double()
        aa, bb, cc = torch.zeros(3, 8, dtype=torch.double)
        for ex in examples(a, doc, prepared, side[doc["id"]], checked, audit=num == 0):
            inv = 1 / (8 * ex["categories"])
            bank, direction, err, energy = ex["bank"], ex["direction"], ex["error"], ex["energy"]
            aa[bank] += float((direction.square().sum(-1) / energy).mean()) * inv
            bb[bank] += float(((direction * err).sum(-1) / energy).mean()) * inv
            cc[bank] += float((err.square().sum(-1) / energy).mean()) * inv
            counts[ex["kind"]] = counts.get(ex["kind"], 0) + 1
        gram += aa[:, None, None] * x[None, :, None] * x[None, None, :]
        cross += bb[:, None] * x
        stats.append(dict(uid=doc["id"], a=aa.tolist(), b=bb.tolist(), c=cc.tolist()))
        if (num + 1) % 8 == 0:
            print("fit", num + 1, flush=True)
    penalized = gram.clone()
    penalized.diagonal(dim1=-2, dim2=-1).add_(gram.diagonal(dim1=-2, dim2=-1).clamp_min(1e-6) * 0.2 + 1e-6)
    conditional = torch.linalg.solve(penalized, cross).float()
    unconditional = (cross[:, 0] / (gram[:, 0, 0] * 1.2 + 1e-6)).float()
    weights = dict(projection=projection, mean=mean, scale=scale, conditional=conditional, unconditional=unconditional)
    rows = []
    for num, doc in enumerate(cal):
        prepared = load(a.prepared, records[doc["id"]], checked)
        options = dict(
            frozen=torch.ones(8),
            unconditional=gains(features[doc["id"]], weights, conditional=False),
            question=gains(features[doc["id"]], weights, conditional=True),
        )
        totals = {name: [] for name in options}
        by_kind = {name: {} for name in options}
        for ex in examples(a, doc, prepared, side[doc["id"]], checked):
            for name, value in options.items():
                error = actual_error(ex, value[ex["bank"]])
                totals[name].append(error / ex["categories"])
                by_kind[name].setdefault(ex["kind"], []).append(error)
        assert totals["frozen"], "no verified native readout query in calibration doc"
        rows.append(
            dict(
                uid=doc["id"],
                family=doc["family"],
                nmse={name: sum(value) / 64 for name, value in totals.items()},
                by_kind={name: {kind: sum(v) / len(v) for kind, v in value.items()} for name, value in by_kind.items()},
                gains={name: value.tolist() for name, value in options.items()},
            )
        )
        if (num + 1) % 8 == 0:
            print("calibration", num + 1, flush=True)
    scores = {name: sum(r["nmse"][name] for r in rows) / len(rows) for name in ("frozen", "unconditional", "question")}
    atomic_write(a.output / "weights.pt", weights, tensor=True)
    atomic_write(a.output / "question-boundaries.json", evidence)
    atomic_write(a.output / "fit-stats.json", stats)
    atomic_write(a.output / "calibration.json", rows)
    report = dict(
        complete=True,
        format="inkling-question-value-film-v1",
        scores=scores,
        nominated="question" if scores["question"] < min(scores["unconditional"], scores["frozen"]) * 0.99 else None,
        learned_parameters=136,
        unconditional_parameters=8,
        conditioner_dimension=16,
        fit_ids=[d["id"] for d in fit],
        calibration_ids=[d["id"] for d in cal],
        fit_query_groups=counts,
        prepared_manifest_sha256=file_digest(a.prepared / "manifest.json"),
        base_index_sha256=prepared_manifest["contract"]["checkpoint_index_sha256"],
        base_weights_sha256=prepared_manifest["contract"]["checkpoint_weights_sha256"],
        model_index_sha256=file_digest(a.model / "model.safetensors.index.json"),
        model_embedding_shard_sha256=file_digest(shard),
        sidecar_sha256=file_digest(a.sidecar),
        weights_sha256=file_digest(a.output / "weights.pt"),
        source_sha256=file_digest(Path(__file__)),
        runtime_sha256=file_digest(Path(__file__).parents[1] / "kvt_vllm/inkling_question_film.py"),
        policy="fixed head+8of64, question-only mean frozen Mini token embeddings; all local/conv/K unchanged",
        objective="native-query readout NMSE; fit float correction shadow, heldout actual BF16 value cache",
        regularization=0.2,
        gain_bounds=[0, 2],
        downstream_quality="pending",
        latency="pending",
    )
    atomic_write(a.output / "index.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "prepared", "sidecar", "model", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--threads", type=int, default=16)
    run(p.parse_args())
