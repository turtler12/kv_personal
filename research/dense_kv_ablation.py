"""Oracle K/V substitutions for the frozen Qwen ladder pilot.

Run as a standalone script with the pilot's immutable source on PYTHONPATH.
Native receiver caches are diagnostic oracles, not an inference-time shortcut.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import time

import torch

from dense_ladder.cache import CacheLoader, canonical_tokenizer, validate_complete
from dense_ladder.data import PROMPT_PROTOCOL
from dense_ladder.evaluate import (
    FORCED_CHOICE_PROTOCOL, _score_arm, _to_device, _validate_rows,
    canonical_source_ids,
)
from dense_ladder.registry import NODES, SIZES, TRAIN_EDGES
from dense_ladder.train import load_adapter_checkpoint
from dense_latent_replication.runtime import content_to_cache, load_model
from dense_latent_replication.train import append, read_rows, sha256, write_json


ARMS = ("native", "mapped", "mapped_k_native_v", "native_k_mapped_v")
SCHEMA = "dense-kv-oracle-ablation.v1"


def mix_content(native, mapped, *, mapped_keys, mapped_values):
    """Select whole components before applying the receiver's actual RoPE."""
    if not native or len(native) != len(mapped):
        raise ValueError("native and mapped caches must have the same nonzero layer count")
    mixed = []
    for layer, ((nk, nv), (mk, mv)) in enumerate(zip(native, mapped)):
        if nk.ndim != 4 or any(t.shape != nk.shape for t in (nv, mk, mv)):
            raise ValueError(f"native/mapped geometry mismatch at layer {layer}")
        if any(t.device != nk.device for t in (nv, mk, mv)):
            raise ValueError(f"native/mapped device mismatch at layer {layer}")
        mixed.append((mk if mapped_keys else nk, mv if mapped_values else nv))
    return tuple(mixed)


def choice_distribution(scores):
    labels = sorted(scores)
    values = [float(scores[label]) for label in labels]
    if not values or not all(math.isfinite(value) for value in values):
        raise ValueError("choice log probabilities must be nonempty and finite")
    maximum = max(values)
    log_z = maximum + math.log(sum(math.exp(value - maximum) for value in values))
    return {label: value - log_z for label, value in zip(labels, values)}


def choice_metrics(native, candidate, gold):
    """Conditional choice KL and NLL, not full-vocabulary language-model KL."""
    p = choice_distribution(native)
    q = choice_distribution(candidate)
    if p.keys() != q.keys() or gold not in q:
        raise ValueError("choice label mismatch")
    return dict(choice_kl_from_native=max(0.0, sum(
        math.exp(p[label]) * (p[label] - q[label]) for label in p)),
        gold_choice_nll=-q[gold])


def reference_rows(path, mode):
    # Evaluation files contain several arms for each question, unlike training rows.
    values = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    selected = [row for row in values if row["mode"] == mode]
    indexed = {row["id"]: row for row in selected}
    if len(indexed) != len(selected):
        raise ValueError(f"duplicate reference IDs: {path}")
    return indexed


def replay_delta(result, reference, row):
    if (reference["id"] != row["id"] or reference["task"] != row["task"]
            or reference["gold"] != row["gold_answer"].strip().upper()
            or reference["metric_protocol"] != FORCED_CHOICE_PROTOCOL
            or reference["prompt_protocol"] != PROMPT_PROTOCOL):
        raise ValueError("reference row identity or protocol mismatch")
    if (result["candidate_token_ids"] != reference["candidate_token_ids"]
            or result["candidate_token_counts"] != reference["candidate_token_counts"]):
        raise ValueError("reference answer tokenization mismatch")
    actual, expected = result["candidate_logprobs"], reference["candidate_logprobs"]
    if actual.keys() != expected.keys():
        raise ValueError("reference choice labels mismatch")
    difference = max(abs(actual[k] - expected[k]) for k in actual)
    if not math.isfinite(difference):
        raise ValueError("nonfinite replay")
    return dict(prediction_matches=result["prediction"] == reference["prediction"],
                max_absolute_logprob_delta=difference)


@torch.no_grad()
def run(args):
    pilot, output = Path(args.pilot), Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    models = json.loads(Path(args.models).read_text())
    rows = _validate_rows(read_rows(pilot / "sample/eval.jsonl"))
    if len(rows) != 128 or len({r["id"] for r in rows}) != 128:
        raise ValueError("expected the original 128 unique held-out pilot examples")
    sample_sha = sha256(pilot / "sample/manifest.json")
    manifests = {}
    for node in SIZES:
        if models[NODES[node].model_id]["revision"] != NODES[node].revision:
            raise ValueError(f"model revision mismatch: {node}")
        manifests[node] = validate_complete(pilot / "caches", node, sample_sha)
    manifest = dict(schema=SCHEMA, pilot=str(pilot), models_sha256=sha256(Path(args.models)),
        script_sha256=sha256(Path(__file__)), sample_manifest_sha256=sample_sha,
        eval_rows_sha256=sha256(pilot / "sample/eval.jsonl"),
        prompt_protocol=PROMPT_PROTOCOL, metric_protocol=FORCED_CHOICE_PROTOCOL,
        phase1_steps=256, phase2_steps=32, examples_per_pair=len(rows),
        arms=ARMS, edges=TRAIN_EDGES, torch_version=str(torch.__version__),
        native_cache_ledger_sha256={k: v["artifacts_sha256"] for k, v in manifests.items()},
        interpretation="Oracle substitutions in pilot checkpoints; includes K/V interactions.",
        started=time.time())
    write_json(output / "manifest.json", manifest)
    tokenizer = canonical_tokenizer(models)
    if args.preflight_only:
        for source, target in TRAIN_EDGES:
            pair = f"{source}-to-{target}"
            checkpoint = pilot / "adapters" / pair / "phase2-adapter.pt"
            receipt = json.loads(checkpoint.with_name("complete.json").read_text())
            if sha256(checkpoint) != receipt["checkpoint_sha"]:
                raise ValueError("preflight checkpoint SHA mismatch")
            for path, mode in ((pilot / "evaluation" / f"{pair}.jsonl", "mapped_unaware"),
                               (pilot / "evaluation" / f"{target}-baselines.jsonl", "native")):
                if set(reference_rows(path, mode)) != {row["id"] for row in rows}:
                    raise ValueError("preflight reference sample mismatch")
        write_json(output / "status.json", dict(phase="preflight-complete", time=time.time()))
        print(json.dumps(dict(phase="preflight-complete", examples=len(rows))), flush=True)
        return

    def event(**fields):
        value = dict(time=time.time(), **fields)
        write_json(output / "status.json", value)
        print(json.dumps(value), flush=True)

    def score(model, row, content):
        result, protocol = _score_arm(model, tokenizer, row,
            content_to_cache(model, content), aware=False, device=device, max_new_tokens=0)
        if protocol != FORCED_CHOICE_PROTOCOL:
            raise ValueError("unexpected evaluation metric")
        result["correct"] = result["prediction"] == row["gold_answer"].strip().upper()
        return result

    native_results = {}
    for target in SIZES:
        event(phase="loading-receiver", target=target)
        model, own_tokenizer = load_model(models, NODES[target].model_id, device)
        if own_tokenizer.get_vocab() != tokenizer.get_vocab():
            raise ValueError("receiver and canonical tokenizer vocabularies differ")
        native_loader = CacheLoader(pilot / "caches", target, "eval")
        native_reference = reference_rows(pilot / "evaluation" / f"{target}-baselines.jsonl", "native")
        for source, receiver in TRAIN_EDGES:
            if receiver != target:
                continue
            pair = f"{source}-to-{target}"
            checkpoint = pilot / "adapters" / pair / "phase2-adapter.pt"
            receipt = json.loads(checkpoint.with_name("complete.json").read_text())
            checkpoint_sha = sha256(checkpoint)
            if (receipt["checkpoint_sha"] != checkpoint_sha
                    or receipt["source"] != source or receipt["target"] != target):
                raise ValueError(f"checkpoint identity mismatch: {pair}")
            mapped_reference = reference_rows(pilot / "evaluation" / f"{pair}.jsonl", "mapped_unaware")
            if set(native_reference) != {r["id"] for r in rows} or set(mapped_reference) != set(native_reference):
                raise ValueError("reference held-out sample mismatch")
            for reference in mapped_reference.values():
                provenance = reference["provenance"]
                if (provenance["checkpoint_sha"] != checkpoint_sha
                        or provenance["sample_manifest_sha"] != sample_sha):
                    raise ValueError("mapped reference checkpoint/sample mismatch")
            adapter, metadata = load_adapter_checkpoint(checkpoint, device=device)
            write_json(output / f"{pair}-provenance.json", dict(
                source=source, target=target, checkpoint_sha256=checkpoint_sha,
                checkpoint_metadata=metadata,
                mapped_reference_sha256=sha256(pilot / "evaluation" / f"{pair}.jsonl"),
                native_reference_sha256=sha256(pilot / "evaluation" / f"{target}-baselines.jsonl")))
            source_loader = CacheLoader(pilot / "caches", source, "eval")
            for index, row in enumerate(rows):
                source_item, native_item = source_loader(row), native_loader(row)
                ids = canonical_source_ids(tokenizer, row["question"])
                if source_item["token_ids"] != ids or native_item["token_ids"] != ids:
                    raise ValueError("source and receiver caches have different token positions")
                native = _to_device(native_item, device)
                staged = _to_device(source_item, device)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                    enabled=device.type == "cuda"):
                    mapped = adapter(staged)
                del staged, source_item, native_item
                key = (target, row["id"])
                if key not in native_results:
                    native_results[key] = score(model, row, native)
                results = {"native": native_results[key]}
                for arm, map_k, map_v in (("mapped", True, True),
                        ("mapped_k_native_v", True, False), ("native_k_mapped_v", False, True)):
                    content = mix_content(native, mapped, mapped_keys=map_k, mapped_values=map_v)
                    results[arm] = score(model, row, content)
                    del content
                gold = row["gold_answer"].strip().upper()
                for result in results.values():
                    result.update(choice_metrics(results["native"]["candidate_logprobs"],
                                                 result["candidate_logprobs"], gold))
                replay = {"native": replay_delta(results["native"], native_reference[row["id"]], row),
                          "mapped": replay_delta(results["mapped"], mapped_reference[row["id"]], row)}
                append(output / f"{pair}.jsonl", dict(schema=SCHEMA, source=source, target=target,
                    id=row["id"], task=row["task"], gold=gold, checkpoint_sha256=checkpoint_sha,
                    arms=results, replay=replay))
                del native, mapped
                if (index + 1) % 16 == 0:
                    event(phase="evaluating", pair=pair, row=index + 1, total=len(rows))
            del adapter
            gc.collect()
            torch.cuda.empty_cache()
            event(phase="pair-complete", pair=pair)
        del model, own_tokenizer
        gc.collect()
        torch.cuda.empty_cache()
    digests = {p.name: sha256(p) for p in sorted(output.glob("*.jsonl"))}
    write_json(output / "complete.json", dict(schema=SCHEMA, pairs=len(digests),
        examples_per_pair=len(rows), artifacts_sha256=digests, finished=time.time()))
    event(phase="complete", pairs=len(digests))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", required=True)
    parser.add_argument("--models", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--preflight-only", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
