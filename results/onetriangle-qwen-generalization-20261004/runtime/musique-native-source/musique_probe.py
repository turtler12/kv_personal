"""Freeze and run the preregistered MuSiQue native/mapped diagnostic."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import statistics
import time
from typing import Any

import benchmark
import musique_data
from onetriangle import Client


NATIVE_ARMS = ("source_native", "target_native")
SAMPLING = {
    "temperature": musique_data.TEMPERATURE,
    "top_p": musique_data.TOP_P,
    "top_k": musique_data.TOP_K,
}


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def tokenizer_and_metadata(cache_dir: str | None):
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    snapshot = snapshot_download(
        musique_data.SOURCE_MODEL_ID,
        revision=musique_data.SOURCE_MODEL_REVISION,
        cache_dir=cache_dir,
        local_files_only=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    vocab_sha256 = musique_data.sha256_bytes(
        musique_data.canonical_json(sorted(tokenizer.get_vocab().items())).encode()
    )
    if vocab_sha256 != musique_data.TOKENIZER_VOCAB_SHA256:
        raise AssertionError("pinned Qwen tokenizer vocabulary changed")
    close_ids = tokenizer.encode("</think>", add_special_tokens=False)
    if len(close_ids) != 1:
        raise AssertionError("Qwen closing-think marker is not exactly one token")
    metadata = {
        "model_id": musique_data.SOURCE_MODEL_ID,
        "revision": musique_data.SOURCE_MODEL_REVISION,
        "class": type(tokenizer).__name__,
        "vocab_sha256": vocab_sha256,
    }
    return tokenizer, metadata, int(close_ids[0])


def prepare_data(args: argparse.Namespace) -> dict[str, Any]:
    root = Path(args.data_dir)
    source = root / "musique_ans_v1.0_dev.jsonl"
    provenance = root / "provenance.json"
    commit = root / "upstream-commit.json"
    evaluator = root / "official_scorer/evaluate_v1.0.py"
    answer = root / "official_scorer/metrics/answer.py"
    rows = musique_data.load_dev(source)
    provenance_metadata = {
        "provenance": musique_data.validate_file(
            provenance, size=None, sha256=musique_data.PROVENANCE_SHA256
        ),
        "upstream_commit": musique_data.validate_file(
            commit, size=None, sha256=musique_data.UPSTREAM_COMMIT_SHA256
        ),
    }
    scorer_metadata = {
        "evaluator": musique_data.validate_file(
            evaluator, size=None, sha256=musique_data.OFFICIAL_EVALUATOR_SHA256
        ),
        "answer_metric": musique_data.validate_file(
            answer, size=None, sha256=musique_data.OFFICIAL_ANSWER_SHA256
        ),
    }
    tokenizer, tokenizer_metadata, close_id = tokenizer_and_metadata(args.tokenizer_cache)
    def tokenize(text: str) -> list[int]:
        return list(tokenizer.encode(text, add_special_tokens=False))
    selection = musique_data.freeze_selection(
        rows,
        tokenize,
        source_metadata=musique_data.file_metadata(source),
        provenance_metadata=provenance_metadata,
        scorer_metadata=scorer_metadata,
        tokenizer_metadata=tokenizer_metadata,
        close_think_token_id=close_id,
    )
    musique_data.validate_selection(selection, tokenize)
    return selection


def run_data_only(args: argparse.Namespace) -> dict[str, Any]:
    output = Path(args.output)
    if output.exists():
        raise ValueError("refusing to overwrite MuSiQue selection")
    output.parent.mkdir(parents=True, exist_ok=True)
    selection = prepare_data(args)
    atomic_json(output, selection)
    return selection


def parse_thinking_output(
    generated_ids: list[int], close_id: int, tokenizer: Any
) -> dict[str, Any]:
    positions = [index for index, token_id in enumerate(generated_ids) if token_id == close_id]
    if len(positions) != 1:
        return {
            "parse_ok": False,
            "parse_failure": "missing_closing_think" if not positions else "duplicate_closing_think",
            "reasoning_token_ids": [],
            "final_token_ids": [],
            "reasoning": "",
            "final_text": "",
        }
    position = positions[0]
    eos = tokenizer.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    final_ids = generated_ids[position + 1 :]
    if final_ids and final_ids[-1] in eos_ids:
        final_ids = final_ids[:-1]
    reasoning_ids = generated_ids[:position]
    return {
        "parse_ok": True,
        "parse_failure": None,
        "reasoning_token_ids": reasoning_ids,
        "final_token_ids": final_ids,
        "reasoning": tokenizer.decode(reasoning_ids, skip_special_tokens=True).strip(),
        "final_text": tokenizer.decode(final_ids, skip_special_tokens=True).strip(),
    }


def require_runtime_identity(
    context_prefill: dict[str, Any],
    cache: dict[str, Any],
    decode: dict[str, Any],
    case: dict[str, Any],
) -> None:
    if context_prefill.get("context_sha256") != case["context_sha256"]:
        raise AssertionError("MuSiQue runtime context hash changed")
    if cache.get("context_tokens") != case["prefix_tokens"]:
        raise AssertionError("MuSiQue runtime prefix count changed")
    if cache.get("token_sha256") != case["prefix_token_sha256"]:
        raise AssertionError("MuSiQue runtime prefix token hash changed")
    if decode.get("query_tokens") != case["query_tokens"]:
        raise AssertionError("MuSiQue runtime query count changed")
    if decode.get("suffix_token_ids") != case["suffix_token_ids"]:
        raise AssertionError("MuSiQue runtime suffix IDs changed")
    if decode.get("suffix_token_sha256") != case["suffix_token_sha256"]:
        raise AssertionError("MuSiQue runtime suffix hash changed")
    lengths = decode.get("target_forward_lengths") or []
    if not lengths or lengths[0] != case["suffix_tokens"]:
        raise AssertionError("MuSiQue runtime first suffix forward changed")
    expected_sampling = {"mode": "sample", **SAMPLING, "seed": case["generation_seed"]}
    if decode.get("sampling_policy") != expected_sampling:
        raise AssertionError("MuSiQue runtime sampling policy changed")


def require_native_prefill_evidence(
    source: dict[str, Any], target: dict[str, Any]
) -> None:
    benchmark.require_prefill_evidence(source)
    benchmark.require_prefill_evidence(target)


def coverage(rows: list[dict[str, Any]], selection: dict[str, Any], arms) -> dict[str, Any]:
    expected = {(case["id"], arm) for case in selection["cases"] for arm in arms}
    observed_list = [(row["id"], row["arm"]) for row in rows]
    observed = set(observed_list)
    def format_keys(keys):
        return [{"id": case_id, "arm": arm} for case_id, arm in sorted(keys)]
    return {
        "expected": len(expected),
        "observed": len(observed_list),
        "unique_observed": len(observed),
        "missing": format_keys(expected - observed),
        "extra": format_keys(observed - expected),
        "duplicates": len(observed_list) - len(observed),
        "complete": observed == expected and len(observed_list) == len(expected),
    }


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def native_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["arm"]].append(row)
    arms = {}
    for arm in NATIVE_ARMS:
        items = grouped[arm]
        arms[arm] = {
            "rows": len(items),
            "mean_f1": statistics.mean(item["score"]["f1"] for item in items),
            "mean_em": statistics.mean(item["score"]["em"] for item in items),
            "parse_failures": sum(not item["parse"]["parse_ok"] for item in items),
            "by_hop": {
                str(hop): {
                    "rows": sum(item["hop_count"] == hop for item in items),
                    "mean_f1": statistics.mean(
                        item["score"]["f1"] for item in items if item["hop_count"] == hop
                    ),
                    "mean_em": statistics.mean(
                        item["score"]["em"] for item in items if item["hop_count"] == hop
                    ),
                }
                for hop in (2, 3, 4)
            },
        }
    delta = arms["target_native"]["mean_f1"] - arms["source_native"]["mean_f1"]
    paired = {
        (row["id"], row["arm"]): row["score"]["f1"] for row in rows
    }
    by_hop = defaultdict(list)
    for row in rows:
        if row["arm"] == "source_native":
            by_hop[row["hop_count"]].append(row["id"])
    rng = random.Random(20261004)
    replicates = []
    for _ in range(10_000):
        sampled = []
        for hop in (2, 3, 4):
            ids = by_hop[hop]
            sampled.extend(rng.choice(ids) for _ in ids)
        replicates.append(
            statistics.mean(
                paired[(case_id, "target_native")] - paired[(case_id, "source_native")]
                for case_id in sampled
            )
        )
    return {
        "arms": arms,
        "target_minus_source_f1": delta,
        "native_headroom_gate": delta >= 0.05,
        "paired_stratified_bootstrap_95": [
            _percentile(replicates, 0.025),
            _percentile(replicates, 0.975),
        ],
        "bootstrap_replicates": 10_000,
        "bootstrap_seed": 20261004,
    }


def validate_native_gate(
    native: dict[str, Any], selection: dict[str, Any]
) -> dict[str, Any]:
    if native.get("status") != "complete" or not native.get("evaluable"):
        raise AssertionError("MuSiQue native artifact is incomplete")
    rows = native.get("rows") or []
    report = coverage(rows, selection, NATIVE_ARMS)
    if not report["complete"]:
        raise AssertionError("MuSiQue native artifact raw coverage is incomplete")
    cases = {case["id"]: case for case in selection["cases"]}
    rescored = []
    for row in rows:
        case = cases[row["id"]]
        if row.get("hop_count") != case["hop_count"]:
            raise AssertionError("MuSiQue native row hop count differs from selection")
        parsed = row.get("parse") or {}
        references = [case["answer"], *case["answer_aliases"]]
        score = (
            musique_data.answer_score(parsed.get("final_text", ""), references)
            if parsed.get("parse_ok") is True
            else {"f1": 0.0, "em": 0.0, "reference_scores": []}
        )
        rescored.append({**row, "score": score})
    summary = native_summary(rescored)
    if not summary["native_headroom_gate"]:
        raise AssertionError("MuSiQue native receiver-headroom gate did not pass")
    return summary


def mapped_summary(
    native: dict[str, Any], mapped_rows: list[dict[str, Any]], selection: dict[str, Any]
) -> dict[str, Any]:
    native_result = validate_native_gate(native, selection)
    report = coverage(mapped_rows, selection, ("mapped",))
    if not report["complete"]:
        raise AssertionError("MuSiQue mapped raw coverage is incomplete")
    cases = {case["id"]: case for case in selection["cases"]}
    rescored = []
    for row in mapped_rows:
        case = cases[row["id"]]
        if row.get("hop_count") != case["hop_count"]:
            raise AssertionError("MuSiQue mapped row hop count differs from selection")
        parsed = row.get("parse") or {}
        references = [case["answer"], *case["answer_aliases"]]
        score = (
            musique_data.answer_score(parsed.get("final_text", ""), references)
            if parsed.get("parse_ok") is True
            else {"f1": 0.0, "em": 0.0, "reference_scores": []}
        )
        rescored.append({**row, "score": score})
    mapped_f1 = statistics.mean(row["score"]["f1"] for row in rescored)
    mapped_em = statistics.mean(row["score"]["em"] for row in rescored)
    source_f1 = native_result["arms"]["source_native"]["mean_f1"]
    target_f1 = native_result["arms"]["target_native"]["mean_f1"]
    native_headroom = target_f1 - source_f1
    return {
        "native": native_result,
        "mapped": {
            "rows": len(rescored),
            "mean_f1": mapped_f1,
            "mean_em": mapped_em,
            "parse_failures": sum(not row["parse"]["parse_ok"] for row in rescored),
        },
        "mapped_minus_source_f1": mapped_f1 - source_f1,
        "target_minus_mapped_f1": target_f1 - mapped_f1,
        "recovered_native_headroom": (mapped_f1 - source_f1) / native_headroom,
    }


def run_probe(args: argparse.Namespace) -> dict[str, Any]:
    selection_path = Path(args.selection)
    receipt = musique_data.validate_receipt(selection_path, Path(args.selection_receipt))
    selection = json.loads(selection_path.read_text())
    musique_data.validate_selection(
        selection, expected_semantic_sha256=musique_data.EXPECTED_SELECTION_SEMANTIC_SHA256
    )
    tokenizer, _, close_id = tokenizer_and_metadata(args.tokenizer_cache)
    if close_id != selection["policy"]["close_think_token_id"]:
        raise AssertionError("MuSiQue closing-think token changed")
    if args.phase == "mapped":
        if not args.native_artifact:
            raise ValueError("mapped phase requires --native-artifact")
        native_path = Path(args.native_artifact)
        native = json.loads(native_path.read_text())
        if (
            native.get("provenance", {}).get("selection_file_sha256")
            != musique_data.EXPECTED_SELECTION_FILE_SHA256
        ):
            raise AssertionError("MuSiQue native artifact used another selection")
        validate_native_gate(native, selection)
        native_artifact_metadata = musique_data.file_metadata(native_path)
        arms = ("mapped",)
    else:
        native = None
        native_artifact_metadata = None
        arms = NATIVE_ARMS

    output = Path(args.output)
    if output.exists():
        raise ValueError("refusing to overwrite MuSiQue probe output")
    output.parent.mkdir(parents=True, exist_ok=True)
    registry = benchmark.fetch_registry(args.base_url)
    benchmark.validate_registry(registry)
    client = Client(args.base_url, timeout=args.timeout)
    rows = []
    preparations = []
    provenance = {
        "schema": "onetriangle.musique-probe.v1",
        "phase": args.phase,
        "selection_file_sha256": musique_data.file_metadata(selection_path)["sha256"],
        "selection_semantic_sha256": selection["selection_semantic_sha256"],
        "selection_receipt": receipt,
        "model_registry": registry,
        "sampling": {**SAMPLING, "max_new_tokens": musique_data.RESPONSE_BUDGET},
        "native_artifact": native_artifact_metadata,
        "started": time.time(),
    }

    def save(status: str, error: str | None = None) -> None:
        report = coverage(rows, selection, arms)
        evaluable = status == "complete" and report["complete"]
        artifact = {
            "status": status,
            "evaluable": evaluable,
            "provenance": provenance,
            "coverage": report,
            "summary": (
                native_summary(rows)
                if evaluable and args.phase == "native"
                else mapped_summary(native, rows, selection)
                if evaluable and args.phase == "mapped"
                else None
            ),
            "rows": rows,
            "preparations": preparations,
        }
        if error:
            artifact["error"] = error
        atomic_json(output, artifact)

    try:
        for case_index, case in enumerate(selection["cases"]):
            handles = []
            try:
                if args.phase == "native":
                    source = client.prefill("qwen3-8b", case["context"])
                    handles.append(source)
                    target = client.prefill("qwen3-32b", case["context"])
                    handles.append(target)
                    require_native_prefill_evidence(source, target)
                    prepared = {"source_native": source, "target_native": target}
                    case_preparation = {
                        "id": case["id"],
                        "source_prefill": source,
                        "target_prefill": target,
                    }
                else:
                    source = client.prefill("qwen3-8b", case["context"])
                    handles.append(source)
                    mapped = client.transfer(source, "qwen3-32b", mode="mapped")
                    handles.append(mapped)
                    benchmark.require_mapped_transfer(mapped, musique_data.MAPPER_SHA256)
                    prepared = {"mapped": mapped}
                    case_preparation = {
                        "id": case["id"],
                        "source_prefill": source,
                        "mapped_transfer": mapped,
                    }
                preparations.append(case_preparation)
                for arm in arms:
                    cache = prepared[arm]
                    decode = client.decode(
                        cache,
                        case["query"],
                        max_new_tokens=musique_data.RESPONSE_BUDGET,
                        thinking=True,
                        seed=case["generation_seed"],
                        **SAMPLING,
                    )
                    benchmark.require_decode_evidence(decode)
                    require_runtime_identity(
                        source if arm == "mapped" else cache,
                        cache,
                        decode,
                        case,
                    )
                    parsed = parse_thinking_output(
                        decode["generation_token_ids"], close_id, tokenizer
                    )
                    references = [case["answer"], *case["answer_aliases"]]
                    score = (
                        musique_data.answer_score(parsed["final_text"], references)
                        if parsed["parse_ok"]
                        else {"f1": 0.0, "em": 0.0, "reference_scores": []}
                    )
                    rows.append(
                        {
                            "id": case["id"],
                            "hop_count": case["hop_count"],
                            "arm": arm,
                            "seed": case["generation_seed"],
                            "question": case["question"],
                            "references": references,
                            "raw_text": decode["text"],
                            "generation_token_ids": decode["generation_token_ids"],
                            "parse": parsed,
                            "score": score,
                            "finish_reason": decode["finish_reason"],
                            "eos": decode["finish_reason"] == "eos",
                            "truncated": decode["finish_reason"] == "length",
                            "decode": decode,
                            "arm_prefill_ms": (
                                cache["prefill_ms"] if arm != "mapped" else source["prefill_ms"]
                            ),
                            "transfer_ms": cache.get("transfer_ms", 0.0),
                            "receiver_first_token_ms": decode["first_token_ms"],
                            "full_first_token_ms": (
                                (cache["prefill_ms"] if arm != "mapped" else source["prefill_ms"])
                                + cache.get("transfer_ms", 0.0)
                                + decode["first_token_ms"]
                            ),
                            "full_answer_ms": (
                                (cache["prefill_ms"] if arm != "mapped" else source["prefill_ms"])
                                + cache.get("transfer_ms", 0.0)
                                + decode["decode_ms"]
                            ),
                        }
                    )
            finally:
                for handle in reversed(handles):
                    client.delete(handle)
            save("running")
            print(json.dumps({"case": case_index + 1, "total": 64}), flush=True)
        report = coverage(rows, selection, arms)
        if not report["complete"]:
            raise AssertionError(f"MuSiQue coverage incomplete: {report}")
        provenance["completed"] = time.time()
        save("complete")
        return json.loads(output.read_text())
    except Exception as error:
        save("failed", f"{type(error).__name__}: {error}")
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-only", action="store_true")
    parser.add_argument("--data-dir")
    parser.add_argument("--selection")
    parser.add_argument("--selection-receipt")
    parser.add_argument("--phase", choices=("native", "mapped"), default="native")
    parser.add_argument("--native-artifact")
    parser.add_argument("--base-url", default="http://127.0.0.1:8776")
    parser.add_argument("--output", required=True)
    parser.add_argument("--tokenizer-cache")
    parser.add_argument("--timeout", type=int, default=7200)
    args = parser.parse_args()
    if args.data_only and not args.data_dir:
        parser.error("--data-only requires --data-dir")
    if not args.data_only and (not args.selection or not args.selection_receipt):
        parser.error("live run requires --selection and --selection-receipt")
    return args


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.data_only:
        run_data_only(arguments)
    else:
        run_probe(arguments)
