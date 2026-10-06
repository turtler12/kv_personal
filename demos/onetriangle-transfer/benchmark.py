#!/usr/bin/env python3
"""Evaluate a frozen mapper through the public API; retain every output."""

from __future__ import annotations
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics
import time
import random
from urllib.request import urlopen

from onetriangle import Client
from dataset import assert_split_integrity


def exact(text, answer):
    return text.strip() == answer.strip()


def correct_answer(decode, answer):
    return exact(decode["text"], answer) and decode["finish_reason"] == "eos"


def strict_answer(decode, answer):
    return decode["text"] == answer and decode["finish_reason"] == "eos"


def negative_control_result(decode, answer):
    answered_gold = correct_answer(decode, answer)
    return {"correct": not answered_gold, "answered_gold": answered_gold}


def require_prefill_evidence(prefill):
    expected = int(prefill["context_tokens"])
    if prefill.get("forward_audit") != "model_forward_pre_hook" or prefill.get(
        "forward_lengths"
    ) != [expected]:
        raise AssertionError(
            f"invalid prefill forward evidence: {prefill.get('forward_lengths')}"
        )


def require_decode_evidence(decode):
    lengths = decode.get("target_forward_lengths")
    generated = decode.get("generation_token_ids")
    if (
        decode.get("forward_audit") != "model_forward_pre_hook"
        or not isinstance(lengths, list)
        or not isinstance(generated, list)
    ):
        raise AssertionError("decode is missing forward/token evidence")
    if (
        len(lengths) != len(generated)
        or not lengths
        or any(length != 1 for length in lengths[1:])
    ):
        raise AssertionError(f"invalid decode forward lengths: {lengths}")
    if decode.get("target_forward_tokens") != sum(lengths):
        raise AssertionError("decode forward-token total does not match observed calls")
    visible = len(generated) - int(decode.get("finish_reason") == "eos")
    if decode.get("generated_tokens") != visible:
        raise AssertionError("generated token count is inconsistent with EOS evidence")


def require_mapped_transfer(transfer, mapper_sha256=None):
    if (
        transfer.get("mode") != "mapped"
        or transfer.get("forward_audit") != "model_forward_pre_hook"
    ):
        raise AssertionError("mapped transfer is missing audited mode evidence")
    if (
        transfer.get("target_prefill_tokens") != 0
        or transfer.get("target_forward_lengths") != []
    ):
        raise AssertionError("mapped transfer performed a target-model forward")
    mapper = transfer.get("mapper") or {}
    digest = mapper.get("sha256")
    if not isinstance(digest, str) or not digest:
        raise AssertionError("mapped transfer is missing mapper SHA-256")
    if mapper_sha256 is not None and digest != mapper_sha256:
        raise AssertionError("mapper SHA-256 changed during benchmark")
    metadata = mapper.get("metadata") or {}
    expected_identity = {
        "source_model_id": "Qwen/Qwen3-8B",
        "source_revision": "b968826d9c46dd6066d109eabc6255188de91218",
        "target_model_id": "Qwen/Qwen3-32B",
        "target_revision": "9216db5781bf21249d130ec9da846c4624c16137",
    }
    if any(metadata.get(key) != value for key, value in expected_identity.items()):
        raise AssertionError("mapper metadata does not match pinned model identities")
    return digest


def require_zero_forward_transfer(transfer):
    if transfer.get("forward_audit") != "model_forward_pre_hook":
        raise AssertionError("transfer is missing forward audit")
    if (
        transfer.get("target_prefill_tokens") != 0
        or transfer.get("target_forward_lengths") != []
    ):
        raise AssertionError("transfer unexpectedly performed a target-model forward")


def fetch_registry(base_url):
    with urlopen(base_url.rstrip("/") + "/api/models", timeout=30) as response:
        return json.load(response)


def validate_registry(registry):
    expected = {
        "qwen3-8b": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
        "qwen3-32b": ("Qwen/Qwen3-32B", "9216db5781bf21249d130ec9da846c4624c16137"),
    }
    observed = {
        item["alias"]: (item["model_id"], item["revision"])
        for item in registry.get("models", [])
    }
    if any(observed.get(alias) != identity for alias, identity in expected.items()):
        raise AssertionError(
            f"server model registry does not match pinned benchmark identities: {observed}"
        )
    return observed


def cluster_interval(items, samples=2000, seed=20261003):
    grouped = defaultdict(list)
    for row in items:
        grouped[row["document_id"]].append(float(row["correct"]))
    documents = sorted(grouped)
    if not documents:
        return 0.0, 0.0
    rng = random.Random(seed)
    estimates = []
    for _ in range(samples):
        values = []
        for _ in documents:
            values.extend(grouped[rng.choice(documents)])
        estimates.append(statistics.mean(values))
    estimates.sort()
    return estimates[int(0.025 * (samples - 1))], estimates[int(0.975 * (samples - 1))]


def atomic_json(path, data):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def summarize(rows, confidence=False):
    quality = defaultdict(list)
    for row in rows:
        if row["experiment"] == "quality":
            quality[row["arm"]].append(row)
    metrics = []
    for arm, items in quality.items():
        low, high = cluster_interval(items) if confidence else (None, None)
        metrics.append(
            {
                "arm": arm,
                "passed": sum(r["correct"] for r in items),
                "total": len(items),
                "accuracy": statistics.mean(r["correct"] for r in items),
                "strict_accuracy": statistics.mean(r["strict_correct"] for r in items),
                "confidence_low": low,
                "confidence_high": high,
                "confidence_method": "document-cluster bootstrap"
                if confidence
                else None,
                "document_clusters": len({r["document_id"] for r in items}),
                "truncated": sum(
                    r["decode"]["finish_reason"] == "length" for r in items
                ),
                "median_first_token_ms": statistics.median(
                    r["full_first_token_ms"] for r in items
                ),
            }
        )
    categories = defaultdict(list)
    for row in rows:
        if row["experiment"] == "quality":
            categories[(row["arm"], row["category"])].append(row["correct"])
    per_category = [
        {
            "arm": k[0],
            "category": k[1],
            "accuracy": statistics.mean(v),
            "passed": sum(v),
            "total": len(v),
        }
        for k, v in categories.items()
    ]
    lengths = defaultdict(list)
    for row in rows:
        if row["experiment"] == "latency":
            lengths[(row["nominal_length"], row["arm"])].append(row)
    latency = [
        {
            "nominal_length": key[0],
            "arm": key[1],
            "samples": len(items),
            "context_tokens": statistics.median(r["context_tokens"] for r in items),
            **{
                field: statistics.median(r[field] for r in items)
                for field in [
                    "source_prefill_ms",
                    "transfer_ms",
                    "receiver_first_token_ms",
                    "full_first_token_ms",
                    "decode_ms",
                ]
            },
            "accuracy": statistics.mean(r["correct"] for r in items),
        }
        for key, items in lengths.items()
    ]
    control = defaultdict(list)
    for row in rows:
        if row["experiment"] == "control":
            control[row["arm"]].append(row)
    controls = [
        {"arm": arm, "passed": sum(r["correct"] for r in items), "total": len(items)}
        for arm, items in control.items()
    ]
    return {
        "title": "Qwen3-8B → Qwen3-32B: measured quality and latency",
        "quality": metrics,
        "categories": per_category,
        "latency": latency,
        "controls": controls,
        "fanout": [r for r in rows if r["experiment"] == "fanout"],
        "notes": [
            "Synthetic operational documents; this does not establish general-language equivalence.",
            "Primary accuracy is whitespace-normalized exact match plus EOS; strict raw-text match is also retained.",
            "Quality intervals use a deterministic document-cluster bootstrap because four questions share each context.",
            "First-token latency includes source prefill, learned mapping, and receiver suffix; loading and HTTP transport excluded.",
            "Fanout compares reuse on both mapped and native 32B caches; native is not forced to re-prefill every query.",
            "All generations, failures, token counts, and stage times remain in raw JSONL.",
        ],
    }


def _run(args):
    if (
        args.documents <= 0
        or args.latency_documents <= 0
        or args.repetitions <= 0
        or not 1 <= args.max_new_tokens <= 256
        or not args.lengths
        or any(length <= 0 for length in args.lengths)
        or args.repetitions > 20
        or args.latency_documents > 64
        or len(args.lengths) > 16
    ):
        raise ValueError(
            "benchmark bounds require 1-256 generation tokens, at most 20 repetitions, 64 latency documents, and 16 positive lengths"
        )
    data = json.loads(Path(args.dataset).read_text())
    assert_split_integrity(data["splits"])
    dataset_metadata = data.get("metadata") or {}
    dataset_schema = dataset_metadata.get("schema")
    if not isinstance(dataset_schema, str) or not dataset_schema:
        raise ValueError("dataset metadata must include a non-empty schema")
    if dataset_metadata.get("test_split_sealed_before_training") is not True:
        raise ValueError("benchmark requires a test split sealed before training")
    observed_test_sha = hashlib.sha256(
        json.dumps(
            data["splits"]["test"], sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()
    if observed_test_sha != data["metadata"]["test_split_sha256"]:
        raise ValueError("test split SHA-256 does not match sealed dataset metadata")
    docs = data["splits"]["test"][: args.documents]
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    raw_path = out / "benchmark-rows.jsonl"
    if raw_path.exists():
        raise ValueError(
            "Refusing to overwrite a previous benchmark. Choose a fresh output directory."
        )
    client = Client(args.base_url, timeout=900)
    registry = fetch_registry(args.base_url)
    identities = validate_registry(registry)
    rows = []
    provenance = {
        "dataset_sha256": hashlib.sha256(Path(args.dataset).read_bytes()).hexdigest(),
        "dataset_file": Path(args.dataset).name,
        "dataset_schema": dataset_schema,
        "dataset_seed": dataset_metadata.get("seed"),
        "dataset_purpose": dataset_metadata.get("purpose"),
        "test_split_sha256": observed_test_sha,
        "started": time.time(),
        "source": "qwen3-8b",
        "target": "qwen3-32b",
        "source_revision": "b968826d9c46dd6066d109eabc6255188de91218",
        "target_revision": "9216db5781bf21249d130ec9da846c4624c16137",
        "max_new_tokens": args.max_new_tokens,
        "documents": len(docs),
        "lengths": args.lengths,
        "latency_documents": min(args.latency_documents, len(docs)),
        "repetitions": args.repetitions,
        "model_registry": registry,
        "validated_identities": identities,
        "score_definition": "whitespace-normalized exact match and EOS",
        "strict_score_retained": True,
    }

    def record(row):
        rows.append(row)
        with raw_path.open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        atomic_json(
            out / "benchmark.json",
            {
                "status": "running",
                "provenance": provenance,
                "summary": summarize(rows, confidence=False),
                "row_count": len(rows),
                "rows_file": raw_path.name,
            },
        )

    def clean(handles):
        errors = []
        for handle in reversed(handles):
            try:
                client.delete(handle)
            except Exception as error:
                errors.append(error)
                record(
                    {
                        "experiment": "cleanup_failure",
                        "cache_id": handle.get("id")
                        if isinstance(handle, dict)
                        else str(handle),
                        "error_type": type(error).__name__,
                        "error": str(error),
                    }
                )
        if errors:
            raise RuntimeError(
                f"failed to delete {len(errors)} benchmark cache sessions"
            ) from errors[0]

    # Warm both model paths and mapper before reporting timings, then pin it.
    handles = []
    try:
        s = client.prefill("qwen3-8b", "Warmup record: the deployment owner is Alex.")
        require_prefill_evidence(s)
        handles.append(s)
        m = client.transfer(s, "qwen3-32b", mode="mapped")
        mapper_sha256 = require_mapped_transfer(m)
        handles.append(m)
        n = client.prefill("qwen3-32b", "Warmup record: the deployment owner is Alex.")
        require_prefill_evidence(n)
        handles.append(n)
        for h in [s, m, n]:
            warm_decode = client.decode(
                h, "Return only the owner name.", max_new_tokens=8
            )
            require_decode_evidence(warm_decode)
    finally:
        clean(handles)
    provenance["mapper_sha256"] = mapper_sha256
    for index, doc in enumerate(docs):
        handles = []
        try:
            s = client.prefill("qwen3-8b", doc["context"])
            require_prefill_evidence(s)
            handles.append(s)
            m = client.transfer(s, "qwen3-32b", mode="mapped")
            require_mapped_transfer(m, mapper_sha256)
            handles.append(m)
            n = client.prefill("qwen3-32b", doc["context"])
            require_prefill_evidence(n)
            handles.append(n)
            prepared = {
                "source_native": (s, s["prefill_ms"]),
                "target_native": (n, n["prefill_ms"]),
                "mapped": (m, s["prefill_ms"] + m["transfer_ms"]),
            }
            outputs = {}
            # Rotate order to reduce time/order bias.
            arms = list(prepared)
            arms = arms[index % 3 :] + arms[: index % 3]
            for qi, q in enumerate(doc["questions"]):
                for arm in arms:
                    handle, setup = prepared[arm]
                    d = client.decode(
                        handle, q["query"], max_new_tokens=args.max_new_tokens
                    )
                    require_decode_evidence(d)
                    outputs[(arm, qi)] = d
                    record(
                        {
                            "experiment": "quality",
                            "document_id": doc["id"],
                            "question_index": qi,
                            "category": q["category"],
                            "arm": arm,
                            "answer": q["answer"],
                            "query": q["query"],
                            "correct": correct_answer(d, q["answer"]),
                            "strict_correct": strict_answer(d, q["answer"]),
                            "context_tokens": s["context_tokens"],
                            "prefill": s if arm != "target_native" else n,
                            "transfer": m if arm == "mapped" else None,
                            "decode": d,
                            "full_first_token_ms": setup + d["first_token_ms"],
                        }
                    )
            if index < 8:
                c = client.transfer(n, "qwen3-32b", mode="direct")
                require_zero_forward_transfer(c)
                handles.append(c)
                d = client.decode(
                    c, doc["questions"][0]["query"], max_new_tokens=args.max_new_tokens
                )
                require_decode_evidence(d)
                expected = outputs[("target_native", 0)]
                record(
                    {
                        "experiment": "control",
                        "arm": "same_model_reinjection",
                        "document_id": doc["id"],
                        "correct": d["generation_token_ids"]
                        == expected["generation_token_ids"],
                        "decode": d,
                        "expected_text": expected["text"],
                        "expected_generation_token_ids": expected[
                            "generation_token_ids"
                        ],
                    }
                )
                repeated = client.decode(
                    m, doc["questions"][0]["query"], max_new_tokens=args.max_new_tokens
                )
                require_decode_evidence(repeated)
                record(
                    {
                        "experiment": "control",
                        "arm": "immutable_fanout",
                        "document_id": doc["id"],
                        "correct": repeated["generation_token_ids"]
                        == outputs[("mapped", 0)]["generation_token_ids"],
                        "decode": repeated,
                    }
                )
            # Causal check: another source cache must carry its changed fact.
            ws = client.prefill("qwen3-8b", doc["control"]["wrong_context"])
            require_prefill_evidence(ws)
            handles.append(ws)
            wm = client.transfer(ws, "qwen3-32b", mode="mapped")
            require_mapped_transfer(wm, mapper_sha256)
            handles.append(wm)
            wd = client.decode(
                wm, doc["questions"][0]["query"], max_new_tokens=args.max_new_tokens
            )
            require_decode_evidence(wd)
            record(
                {
                    "experiment": "control",
                    "arm": "wrong_source_counterfactual",
                    "document_id": doc["id"],
                    "correct": correct_answer(
                        wd, doc["control"]["wrong_context_question0_answer"]
                    ),
                    "expected": doc["control"]["wrong_context_question0_answer"],
                    "decode": wd,
                }
            )
            nc = client.prefill(
                "qwen3-32b", "No deployment document has been supplied."
            )
            require_prefill_evidence(nc)
            handles.append(nc)
            nd = client.decode(
                nc, doc["questions"][0]["query"], max_new_tokens=args.max_new_tokens
            )
            require_decode_evidence(nd)
            negative = negative_control_result(nd, doc["questions"][0]["answer"])
            record(
                {
                    "experiment": "control",
                    "arm": "no_context_answer",
                    "document_id": doc["id"],
                    **negative,
                    "expected_control_behavior": "must not reproduce held-out gold without context",
                    "decode": nd,
                }
            )
            print(
                json.dumps(
                    {
                        "stage": "quality",
                        "document": index + 1,
                        "total": len(docs),
                        "summary": summarize(rows)["quality"],
                    }
                ),
                flush=True,
            )
        finally:
            clean(handles)
    # Fixed length variants of the selected held-out documents, factual text retained.
    # These are approximate nominal lengths; actual tokenizer lengths are reported.
    filler = " Routine operational notes are archived for later review; the service record remains authoritative."
    for length in args.lengths:
        for di, doc in enumerate(docs[: args.latency_documents]):
            repeats = max(0, (length - 300) // 18)
            context = doc["context"] + "\n\n" + filler * repeats
            q = doc["questions"][0]
            for rep in range(args.repetitions + 1):
                handles = []
                try:
                    if (di + rep) % 2:
                        preparation_order = "target_native_then_source_mapped"
                        n = client.prefill("qwen3-32b", context)
                        require_prefill_evidence(n)
                        handles.append(n)
                    s = client.prefill("qwen3-8b", context)
                    require_prefill_evidence(s)
                    handles.append(s)
                    m = client.transfer(s, "qwen3-32b", mode="mapped")
                    require_mapped_transfer(m, mapper_sha256)
                    handles.append(m)
                    if not (di + rep) % 2:
                        preparation_order = "source_mapped_then_target_native"
                        n = client.prefill("qwen3-32b", context)
                        require_prefill_evidence(n)
                        handles.append(n)
                    latency_arms = [
                        ("mapped", m, s["prefill_ms"], m["transfer_ms"]),
                        ("target_native", n, n["prefill_ms"], 0),
                        ("source_native", s, s["prefill_ms"], 0),
                    ]
                    offset = (di + rep) % len(latency_arms)
                    latency_arms = latency_arms[offset:] + latency_arms[:offset]
                    decode_order = [item[0] for item in latency_arms]
                    for arm, cache, sp, tr in latency_arms:
                        d = client.decode(
                            cache, q["query"], max_new_tokens=args.max_new_tokens
                        )
                        require_decode_evidence(d)
                        if rep:
                            record(
                                {
                                    "experiment": "latency",
                                    "document_id": doc["id"],
                                    "repetition": rep,
                                    "nominal_length": length,
                                    "context_tokens": s["context_tokens"],
                                    "arm": arm,
                                    "preparation_order": preparation_order,
                                    "decode_order": decode_order,
                                    "source_prefill_ms": sp,
                                    "transfer_ms": tr,
                                    "receiver_first_token_ms": d["first_token_ms"],
                                    "full_first_token_ms": sp
                                    + tr
                                    + d["first_token_ms"],
                                    "decode_ms": d["decode_ms"],
                                    "correct": correct_answer(d, q["answer"]),
                                    "strict_correct": strict_answer(d, q["answer"]),
                                    "decode": d,
                                }
                            )
                    if di == 0 and rep == 1:
                        for count in [1, 4, 16]:
                            totals = {}
                            accuracies = {}
                            fanout_decodes = {}
                            fanout_arms = [
                                ("mapped", m, s["prefill_ms"] + m["transfer_ms"]),
                                ("target_native", n, n["prefill_ms"]),
                            ]
                            if count % 3 == 1:
                                fanout_arms.reverse()
                            for arm, cache, setup in fanout_arms:
                                total = setup
                                correct = 0
                                arm_decodes = []
                                for i in range(count):
                                    query = doc["questions"][i % 4]
                                    d = client.decode(
                                        cache,
                                        query["query"],
                                        max_new_tokens=args.max_new_tokens,
                                    )
                                    require_decode_evidence(d)
                                    total += d["decode_ms"]
                                    correct += correct_answer(d, query["answer"])
                                    arm_decodes.append(
                                        {
                                            "query_index": i % 4,
                                            "answer": query["answer"],
                                            "correct": correct_answer(
                                                d, query["answer"]
                                            ),
                                            "strict_correct": strict_answer(
                                                d, query["answer"]
                                            ),
                                            "decode": d,
                                        }
                                    )
                                totals[arm] = total
                                accuracies[arm] = correct / count
                                fanout_decodes[arm] = arm_decodes
                            record(
                                {
                                    "experiment": "fanout",
                                    "queries": count,
                                    "nominal_length": length,
                                    "context_tokens": s["context_tokens"],
                                    "reuse_ms": totals["mapped"],
                                    "native_ms": totals["target_native"],
                                    "speedup": totals["target_native"]
                                    / totals["mapped"],
                                    "accuracies": accuracies,
                                    "decodes": fanout_decodes,
                                    "execution_order": [
                                        item[0] for item in fanout_arms
                                    ],
                                }
                            )
                finally:
                    clean(handles)
        print(json.dumps({"stage": "latency", "length": length}), flush=True)
    final = {
        "status": "complete",
        "provenance": {**provenance, "completed": time.time()},
        "summary": summarize(rows, confidence=True),
        "rows": rows,
    }
    atomic_json(out / "benchmark.json", final)
    print(json.dumps({"status": "complete", "summary": final["summary"]}), flush=True)


def run(args):
    out = Path(args.output)
    raw_path = out / "benchmark-rows.jsonl"
    preexisting = raw_path.exists()
    try:
        return _run(args)
    except Exception as error:
        if not preexisting:
            out.mkdir(parents=True, exist_ok=True)
            failure = {
                "experiment": "failure",
                "error_type": type(error).__name__,
                "error": str(error),
                "timestamp": time.time(),
            }
            with raw_path.open("a") as stream:
                stream.write(json.dumps(failure) + "\n")
            artifact_path = out / "benchmark.json"
            existing = {}
            if artifact_path.exists():
                try:
                    existing = json.loads(artifact_path.read_text())
                except (OSError, json.JSONDecodeError):
                    existing = {}
            atomic_json(
                artifact_path,
                {
                    **existing,
                    "status": "failed",
                    "failure": failure,
                    "rows_file": raw_path.name,
                },
            )
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--base-url", default="http://127.0.0.1:8766")
    p.add_argument("--documents", type=int, default=128)
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--lengths", type=int, nargs="+", default=[512, 2048, 8192])
    p.add_argument("--latency-documents", type=int, default=4)
    p.add_argument("--repetitions", type=int, default=3)
    run(p.parse_args())
