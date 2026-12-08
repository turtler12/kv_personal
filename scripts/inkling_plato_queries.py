"""Evaluate frozen key maps using native Small queries and values on held-out documents.

The 32-bin KL groups sampled-token probabilities. It measures coarse attention
agreement and does not simulate insertion of a compressed cache into Small.
"""

from __future__ import annotations

import argparse
import statistics
from pathlib import Path

import torch

from kvt_vllm.inkling_transfer import digest
from scripts.inkling_attention_distill import read_attention
from scripts.inkling_lexical_adapter import gather_features, read
from scripts.inkling_plato_keys import predict
from scripts.inkling_ridge_fit import aligned_rows, atomic_save, file_digest, load_shard, validate_manifest


def attention_kl(truth, prediction):
    valid = truth.isfinite()
    delta = truth.masked_fill(~valid, 0) - prediction.masked_fill(~valid, 0)
    return (truth.exp() * delta).sum(-1).mean()


def attention_logp(q, keys, bias, sinks):
    scores = torch.einsum("bqhd,bkhd->bhqk", q, keys) * (128**-0.5) + bias
    return torch.cat((scores, sinks.permute(0, 2, 1).unsqueeze(-1)), dim=-1).log_softmax(-1)


def bin_probabilities(logp, bins=32):
    probabilities = logp.exp()
    count = probabilities.shape[-1] - 1
    boundaries = torch.linspace(0, count, min(bins, count) + 1).long().tolist()
    groups = [probabilities[..., a:b].sum(-1) for a, b in zip(boundaries[:-1], boundaries[1:], strict=True)]
    return torch.stack(groups + [probabilities[..., -1]], -1)


@torch.inference_mode()
def score_keys(q, native_k, predicted_k, native_v, bias, sinks):
    truth, native_output = read_attention(q, native_k, native_v, bias, sinks)
    prediction, output = read_attention(q, predicted_k, native_v, bias, sinks)
    native_top = truth.argmax(-1, keepdim=True)
    token_top = truth[..., :-1].argmax(-1, keepdim=True)
    native_bins = bin_probabilities(truth)
    predicted_bins = bin_probabilities(prediction)
    values = dict(
        attention_kl=attention_kl(truth, prediction),
        readout_relative_mse=(output - native_output).square().mean() / native_output.square().mean().clamp_min(1e-5),
        top1_agreement=(native_top == prediction.argmax(-1, keepdim=True)).float().mean(),
        token_top1_agreement=(token_top == prediction[..., :-1].argmax(-1, keepdim=True)).float().mean(),
        native_top_token_mass=truth.gather(-1, token_top).exp().mean(),
        mapped_top_token_mass=prediction.gather(-1, token_top).exp().mean(),
        native_sink_mass=truth[..., -1].exp().mean(),
        mapped_sink_mass=prediction[..., -1].exp().mean(),
        coarse_bin32_kl=(native_bins * (native_bins.clamp_min(1e-30).log() - predicted_bins.clamp_min(1e-30).log()))
        .sum(-1)
        .mean(),
    )
    result = {k: float(v) for k, v in values.items()}
    assert all(torch.isfinite(v) for v in values.values()), result
    return result


def load_probe(queries, uid, manifest, shared, visit, device):
    stem = digest(uid)
    receipt = read(queries / (stem + ".json"))
    ranks = [torch.load(queries / (stem + f".rank{i}.pt"), weights_only=True, mmap=True) for i in range(8)]
    length = ranks[0]["length"]
    assert receipt["uid"] == uid and receipt["revision"] == manifest["provenance"]["small"]["revision"]
    assert receipt["prompt_sha256"] == digest(shared["small_input_ids"][:length].tolist())
    entries = [rank["visits"][visit] for rank in ranks]
    positions = entries[0]["positions"].to(device)
    assert all(torch.equal(entry["positions"].to(device), positions) for entry in entries)
    live = shared["positions"] < length
    key_positions = shared["positions"][live].to(device)
    distance = positions[:, None] - key_positions[None, :]
    relative = torch.stack([entry["relative"] for entry in entries]).to(device).float()
    bases = ranks[0]["bases"][visit].to(device).float()
    bias = (relative @ bases).gather(-1, distance.clamp(0, bases.shape[-1] - 1).expand(8, -1, -1))
    bias = bias.masked_fill(distance >= bases.shape[-1], 0).masked_fill(distance < 0, float("-inf"))
    if visit % 6 != 5:
        bias = bias.masked_fill(distance >= 1024, float("-inf"))
    assert torch.isfinite(bias).any(-1).all(), "A query has no sampled causal token"
    q = torch.stack([entry["q"] for entry in entries], 1).to(device).float()
    sinks = torch.stack([entry["sinks"] for entry in entries], 1).to(device).float()
    return live, q[None], bias[None], sinks[None]


def document_data(args, uid, visit, docs, adapter_index, baseline_index, table):
    manifest, root, doc = docs[uid]
    shared = load_shard(root, doc["shared"], {})
    live, q, bias, sinks = load_probe(args.queries, uid, manifest, shared, visit, args.device)
    states = {}
    for state in ("cached_k", "cached_v"):
        spec = next(s for s in manifest["maps"] if s["target_visit"] == visit and s["state"] == state)
        ref = next(r for r in spec["shards"] if r["document_id"] == uid)
        source, native, embedding = aligned_rows(shared, load_shard(root, ref, {}), doc, spec)
        states[state] = native[live].to(args.device).float().reshape(1, -1, 8, 128)
        if state == "cached_k":
            source = source[live].to(args.device).float()
            lexical = gather_features(
                table,
                shared["small_input_ids"].to(args.device),
                shared["positions"][live].to(args.device),
                adapter_index["design"]["width"],
            )
            canonical = torch.cat([source.flatten(1), embedding[live].to(args.device).flatten(1)], 1).float()
            features = torch.cat([canonical, lexical], 1)
            original_weight = load_shard(args.baseline, baseline_index["maps"][f"{visit}.cached_k"], {})["W"].to(
                args.device
            )
            deployed = canonical @ original_weight
            path = args.adapter / f"{visit}.cached_k.weights.pt"
            assert file_digest(path) == adapter_index["maps"][f"{visit}.cached_k"]["sha256"]
            weight = torch.load(path, weights_only=True, mmap=True).to(args.device)
            joint = features @ weight
            source_keys = source
    return (
        dict(q=q, bias=bias, sinks=sinks, native_k=states["cached_k"], native_v=states["cached_v"]),
        source_keys,
        joint,
        deployed,
    )


@torch.inference_mode()
def run(args):
    train, hold = read(args.manifest), read(args.holdout)
    validate_manifest(train)
    validate_manifest(hold, shard_split="selection")
    adapter_index = read(args.adapter / "index.json")
    design = adapter_index["design"]
    baseline_index = read(args.baseline / "index.json")
    assert design["source_checkpoint"] == file_digest(args.baseline / "index.json")
    assert design["format"] == "inkling-joint-lexical-kv-v1"
    assert file_digest(args.adapter / "token-table.pt") == design["table_sha256"]
    docs = {
        doc["id"]: (manifest, root, doc)
        for manifest, root in [(train, args.manifest.parent), (hold, args.holdout.parent)]
        for doc in manifest["documents"]
        if doc.get("shared")
    }
    tuning = design["hold"]
    testing = sorted(set(docs) - set(design["fit"]) - set(tuning))
    assert len(tuning) == len(testing) == 6
    assert set(tuning).isdisjoint(testing)
    table = torch.load(args.adapter / "token-table.pt", weights_only=True, mmap=True).to(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    for visit in args.visits[args.part :: args.parts]:
        checkpoint_path = args.candidates / f"visit{visit}.pt"
        checkpoint = torch.load(checkpoint_path, weights_only=True, map_location=args.device)
        fitted = read(args.candidates / f"visit{visit}.json")
        assert file_digest(checkpoint_path) == fitted["checkpoint_sha256"]
        assert checkpoint["target_visit"] == visit
        expected = next(spec for spec in train["maps"] if spec["target_visit"] == visit and spec["state"] == "cached_k")
        assert checkpoint["source_visits"] == expected["source_visits"]
        data = {
            uid: document_data(args, uid, visit, docs, adapter_index, baseline_index, table) for uid in tuning + testing
        }
        # The fixed grid is selected using calibration documents alone.
        native_logp = {
            uid: attention_logp(
                data[uid][0]["q"], data[uid][0]["native_k"], data[uid][0]["bias"], data[uid][0]["sinks"]
            )
            for uid in tuning
        }
        calibration = {}
        selected_scales = {}
        for name, index in [("joint", 2), ("deployed", 3)]:
            calibration[name] = {}
            for scale in args.scales:
                calibration[name][str(scale)] = statistics.mean(
                    float(
                        attention_kl(
                            native_logp[uid],
                            attention_logp(
                                data[uid][0]["q"],
                                (data[uid][index] * scale).bfloat16().float().reshape(1, -1, 8, 128),
                                data[uid][0]["bias"],
                                data[uid][0]["sinks"],
                            ),
                        )
                    )
                    for uid in tuning
                )
            selected_scales[name] = float(min(calibration[name], key=calibration[name].get))
        rows = []
        for uid, (probe, source, joint, deployed) in data.items():
            predictions = {
                name: predict(candidate, source, joint, deployed)
                for name, candidate in checkpoint["candidates"].items()
                if name != "baseline"
            }
            predictions.update(
                deployed=deployed,
                joint_query_scaled=joint * selected_scales["joint"],
                deployed_query_scaled=deployed * selected_scales["deployed"],
            )
            for name, prediction in predictions.items():
                prediction = prediction.bfloat16().float().reshape(1, -1, 8, 128)
                rows.append(
                    dict(
                        document=uid,
                        split="calibration" if uid in tuning else "test",
                        candidate=name,
                        **score_keys(**probe, predicted_k=prediction),
                    )
                )
        report = dict(
            visit=visit,
            layer=visit + 1,
            candidate_sha256=file_digest(checkpoint_path),
            joint_adapter_sha256=file_digest(args.adapter / "index.json"),
            deployed_adapter_sha256=file_digest(args.baseline / "index.json"),
            query_scales=selected_scales,
            calibration=calibration,
            rows=rows,
            metric_scope="Sampled causal keys, one query head per KV head, native values held fixed. Bin KL groups probabilities and is not a compressed-serving simulation.",
        )
        atomic_save(args.output / f"visit{visit}.json", report)
        print(visit, selected_scales, flush=True)


def finish(args):
    reports = [read(args.output / f"visit{visit}.json") for visit in args.visits]
    for report in reports:
        assert report["joint_adapter_sha256"] == file_digest(args.adapter / "index.json")
        assert report["deployed_adapter_sha256"] == file_digest(args.baseline / "index.json")
        assert report["candidate_sha256"] == file_digest(args.candidates / f"visit{report['visit']}.pt")
    rows = [dict(visit=r["visit"], **row) for r in reports for row in r["rows"]]
    names = sorted({row["candidate"] for row in rows})
    metrics = [key for key in rows[0] if key not in ("visit", "document", "split", "candidate")]
    summary = {}
    for split in ("calibration", "test"):
        summary[split] = {}
        for name in names:
            selected = [row for row in rows if row["split"] == split and row["candidate"] == name]
            assert len(selected) == len(args.visits) * 6
            summary[split][name] = {metric: statistics.mean(row[metric] for row in selected) for metric in metrics}
    eligible = [name for name in names if name not in {"deployed", "joint", "ridge"}]
    assert eligible, "No experimental candidate available"
    winner = min(
        names,
        key=lambda name: (
            summary["calibration"][name]["attention_kl"],
            summary["calibration"][name]["readout_relative_mse"],
        ),
    )
    tested = summary["test"][winner]
    control = summary["test"]["deployed"]
    gate = winner in eligible and all(
        tested[metric] < control[metric] for metric in ("attention_kl", "readout_relative_mse")
    )
    if winner.endswith("_query_scaled") or winner == "joint_scaled":
        parent_name = "joint" if winner == "joint_scaled" else winner.removesuffix("_query_scaled")
        parent = summary["test"][parent_name]
        gate = gate and all(tested[metric] < parent[metric] for metric in ("attention_kl", "readout_relative_mse"))
    if winner == "procrustes":
        same_input_ridge = summary["test"]["ridge"]
        gate = gate and all(
            tested[metric] < same_input_ridge[metric] for metric in ("attention_kl", "readout_relative_mse")
        )
    atomic_save(
        args.output / "summary.json",
        dict(
            selected_family=winner,
            eligible_families=eligible,
            best_novel_family_descriptive=min(
                eligible,
                key=lambda name: (
                    summary["calibration"][name]["attention_kl"],
                    summary["calibration"][name]["readout_relative_mse"],
                ),
            ),
            selection_rule="Lowest equal-document and equal-visit calibration KL, readout MSE breaks ties",
            independent_screen_pass=gate,
            summary=summary,
            visits=reports,
            note="A passed diagnostic screen permits a serving test. It does not establish improved answer quality. The existing joint adapter was fitted on training plus calibration documents; final six documents remain independent of every fitted candidate.",
        ),
    )
    print(winner, gate, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["evaluate", "finish"], nargs="?", default="evaluate")
    for name in ("manifest", "holdout", "adapter", "baseline", "queries", "candidates", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--visits", type=int, nargs="+", default=list(range(5, 48, 6)))
    parser.add_argument(
        "--scales",
        type=float,
        nargs="+",
        default=[0.5, 0.75, 0.85, 0.90, 0.95, 1.0, 1.05, 1.10, 1.15, 1.25, 1.5, 2.0, 3.0],
    )
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    assert args.parts > 0 and 0 <= args.part < args.parts
    assert args.scales and all(scale > 0 for scale in args.scales)
    assert len(set(args.visits)) == len(args.visits) and all(visit in range(5, 48, 6) for visit in args.visits)
    if args.mode == "finish":
        finish(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
