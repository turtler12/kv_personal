"""Freeze and run the preregistered MuSiQue no-context control."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import statistics
import time
from typing import Any, Callable
from urllib.request import urlopen

import benchmark
import musique_data
import musique_probe
from onetriangle import Client


CONTROL_CONTEXT = "Answer the question."
CONTROL_ARM = "target_native_no_context"
EXPECTED_MANIFEST_FILE_SHA256 = "93ea7dae3f4bc7cab61de05e54f63c28385559ba5bd8ff590014d264d49bf70c"
EXPECTED_MANIFEST_SEMANTIC_SHA256 = "ae82c2a2c810bf692fcf4456e52fa618c13b507a3319b56176c07b57f52ed785"
EXPECTED_RECEIPT_FILE_SHA256 = "5ce56d67a2c0f43856577b601241e59f4c21cc1e250a2c17e540079fe0a8def1"
ENGINE_SHA256 = "962952889ae7d4a83773021a13a5bbe6a6fe13a3793677f1c873a437f64b20e2"
SDK_SHA256 = "71375ff1794cc80d8de9047841f14ca65e5ee8fed1cb7c54042da1f8ca1f6e1d"
SERVER_SHA256 = "9ea0684546f88f82fb1bfc7ee8781ba90ff135695b4d2cc5cb35d8a5c54c6fd5"
DEPLOYMENT_RECEIPT_SHA256 = "b3d1882177eb1ce83fbc975e468b855c2aa33db4aa6e28f446dccc37288c9b8f"
SAMPLING = {
    "temperature": musique_data.TEMPERATURE,
    "top_p": musique_data.TOP_P,
    "top_k": musique_data.TOP_K,
}


def _file_metadata(path: Path) -> dict[str, Any]:
    return musique_data.file_metadata(path)


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def _semantic(document: dict[str, Any]) -> str:
    frozen = {key: document[key] for key in ("schema", "provenance", "policy", "cases")}
    return musique_data.sha256_bytes(musique_data.canonical_json(frozen).encode())


def freeze_manifest(
    selection: dict[str, Any],
    selection_metadata: dict[str, Any],
    receipt_metadata: dict[str, Any],
    tokenize: Callable[[str], list[int]],
) -> dict[str, Any]:
    prefix = musique_data.token_record(tokenize, musique_data.prefix_wire(CONTROL_CONTEXT))
    cases = []
    for source in selection["cases"]:
        query = musique_data.build_query(source["question"])
        query_record = musique_data.token_record(tokenize, query)
        suffix = musique_data.token_record(tokenize, musique_data.thinking_suffix_wire(query))
        cases.append(
            {
                "id": source["id"],
                "hop_count": source["hop_count"],
                "question": source["question"],
                "query": query,
                "answer": source["answer"],
                "answer_aliases": source["answer_aliases"],
                "generation_seed": source["generation_seed"],
                "context": CONTROL_CONTEXT,
                "context_sha256": musique_data.sha256_bytes(CONTROL_CONTEXT.encode()),
                "prefix_token_ids": prefix["token_ids"],
                "prefix_tokens": prefix["tokens"],
                "prefix_token_sha256": prefix["token_sha256"],
                "query_token_ids": query_record["token_ids"],
                "query_tokens": query_record["tokens"],
                "query_token_sha256": query_record["token_sha256"],
                "suffix_token_ids": suffix["token_ids"],
                "suffix_tokens": suffix["tokens"],
                "suffix_token_sha256": suffix["token_sha256"],
                "runtime_tokens": prefix["tokens"] + suffix["tokens"] + musique_data.RESPONSE_BUDGET,
            }
        )
    document = {
        "status": "frozen-before-control-inference",
        "schema": "onetriangle.musique-no-context.v1",
        "provenance": {
            "parent_selection": selection_metadata,
            "parent_selection_semantic_sha256": selection["selection_semantic_sha256"],
            "parent_selection_receipt": receipt_metadata,
            "target_model_id": musique_data.TARGET_MODEL_ID,
            "target_model_revision": musique_data.TARGET_MODEL_REVISION,
            "tokenizer_vocab_sha256": musique_data.TOKENIZER_VOCAB_SHA256,
            "model_outcomes_accessed": False,
        },
        "policy": {
            "context": CONTROL_CONTEXT,
            "suffix_template": musique_data.SUFFIX_TEMPLATE,
            "thinking": True,
            "close_think_token_id": selection["policy"]["close_think_token_id"],
            "response_budget": musique_data.RESPONSE_BUDGET,
            **SAMPLING,
            "expected_rows": 64,
            "source_model_forward_allowed": False,
        },
        "cases": cases,
    }
    document["manifest_semantic_sha256"] = _semantic(document)
    return document


def validate_manifest(
    document: dict[str, Any], tokenize: Callable[[str], list[int]] | None = None
) -> None:
    if document.get("schema") != "onetriangle.musique-no-context.v1" or document.get("status") != "frozen-before-control-inference":
        raise AssertionError("MuSiQue no-context manifest is not frozen v1")
    if document["provenance"]["parent_selection"]["sha256"] != musique_data.EXPECTED_SELECTION_FILE_SHA256:
        raise AssertionError("no-context parent selection changed")
    if document["provenance"]["parent_selection_semantic_sha256"] != musique_data.EXPECTED_SELECTION_SEMANTIC_SHA256:
        raise AssertionError("no-context parent semantic selection changed")
    if document["provenance"]["parent_selection_receipt"]["sha256"] != musique_data.EXPECTED_RECEIPT_SHA256:
        raise AssertionError("no-context parent receipt changed")
    cases = document.get("cases") or []
    if len(cases) != 64 or len({case["id"] for case in cases}) != 64:
        raise AssertionError("no-context control must contain exactly 64 unique cases")
    if document["policy"] != {
        "context": CONTROL_CONTEXT,
        "suffix_template": musique_data.SUFFIX_TEMPLATE,
        "thinking": True,
        "close_think_token_id": 151668,
        "response_budget": 4096,
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "expected_rows": 64,
        "source_model_forward_allowed": False,
    }:
        raise AssertionError("no-context control policy changed")
    for case in cases:
        if case["context"] != CONTROL_CONTEXT or case["context_sha256"] != musique_data.sha256_bytes(CONTROL_CONTEXT.encode()):
            raise AssertionError("no-context literal changed")
        if case["query"] != musique_data.build_query(case["question"]):
            raise AssertionError("no-context query changed")
        wires = {
            "prefix": musique_data.prefix_wire(CONTROL_CONTEXT),
            "query": case["query"],
            "suffix": musique_data.thinking_suffix_wire(case["query"]),
        }
        for name, wire in wires.items():
            ids = case[f"{name}_token_ids"]
            if case[f"{name}_tokens"] != len(ids) or case[f"{name}_token_sha256"] != musique_data.token_ids_sha256(ids):
                raise AssertionError(f"no-context {name} token record changed")
            if tokenize and ids != list(tokenize(wire)):
                raise AssertionError(f"no-context {name} tokenizer output changed")
        expected_runtime = case["prefix_tokens"] + case["suffix_tokens"] + 4096
        if case["runtime_tokens"] != expected_runtime or expected_runtime > musique_data.SESSION_CAP:
            raise AssertionError("no-context runtime admission changed")
    if document.get("manifest_semantic_sha256") != _semantic(document):
        raise AssertionError("no-context semantic digest changed")


def _normalized_source_metadata(path: Path) -> dict[str, Any]:
    pattern = re.compile(r'EXPECTED_(MANIFEST_FILE_SHA256|MANIFEST_SEMANTIC_SHA256|RECEIPT_FILE_SHA256) = "[^"]+"')
    normalized, substitutions = pattern.subn(
        lambda match: f'EXPECTED_{match.group(1)} = "<PIN>"', path.read_text()
    )
    if substitutions != 3:
        raise AssertionError("no-context source normalization changed")
    payload = normalized.encode()
    return {
        "path": str(path),
        "algorithm": "replace three EXPECTED_* SHA-256 string assignments with <PIN>",
        "substitutions": substitutions,
        "normalized_bytes": len(payload),
        "normalized_sha256": hashlib.sha256(payload).hexdigest(),
    }


def freeze_receipt(manifest_path: Path, source_path: Path, test_path: Path) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text())
    validate_manifest(manifest)
    return {
        "schema": "onetriangle.musique-no-context-receipt.v1",
        "status": "frozen-before-control-inference",
        "manifest": _file_metadata(manifest_path),
        "manifest_semantic_sha256": manifest["manifest_semantic_sha256"],
        "parent_selection_sha256": musique_data.EXPECTED_SELECTION_FILE_SHA256,
        "parent_selection_receipt_sha256": musique_data.EXPECTED_RECEIPT_SHA256,
        "code": {
            "musique_no_context_normalized": _normalized_source_metadata(source_path),
            "test_musique_no_context": _file_metadata(test_path),
            "engine_sha256": ENGINE_SHA256,
            "sdk_sha256": SDK_SHA256,
            "server_sha256": SERVER_SHA256,
        },
        "runtime": {
            "deployment_receipt_v3_sha256": DEPLOYMENT_RECEIPT_SHA256,
            "required_base_url": "http://127.0.0.1:8777",
            "source_forward_delta_required": 0,
        },
        "superseded_pre_inference": {
            "path": "results/onetriangle-qwen-generalization-20261004/data/musique-no-context-receipt-v1-superseded-pre-inference.json",
            "receipt_sha256": "607eece3b5ab913bf791a0ce08b7f398375211851a912d08ae42dbdd10cd2e59",
            "runner_sha256": "161700a6e09a143982433e0360479f86aa120d6f170faa95c1fb9ed2ef87e48f",
            "normalized_runner_sha256": "30c4f0d69557fc8ee1b615e990c4e8230997e36e208462179a0f69322c543f90",
            "reason": "Pre-inference protocol repair added fail-closed normalized self-source validation; no control model request had run.",
        },
        "model_outcomes_accessed": False,
    }


def _require_current_source(receipt: dict[str, Any], source_path: Path) -> None:
    expected = receipt.get("code", {}).get("musique_no_context_normalized")
    observed = _normalized_source_metadata(source_path)
    pinned_fields = ("algorithm", "substitutions", "normalized_bytes", "normalized_sha256")
    if not isinstance(expected, dict) or any(
        expected.get(key) != observed.get(key) for key in pinned_fields
    ):
        raise AssertionError("no-context runner source differs from frozen receipt")


def validate_frozen_files(manifest_path: Path, receipt_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    if "PENDING" in {EXPECTED_MANIFEST_FILE_SHA256, EXPECTED_MANIFEST_SEMANTIC_SHA256, EXPECTED_RECEIPT_FILE_SHA256}:
        raise AssertionError("no-context freeze pins are pending")
    if _file_metadata(manifest_path)["sha256"] != EXPECTED_MANIFEST_FILE_SHA256:
        raise AssertionError("no-context manifest file changed")
    if _file_metadata(receipt_path)["sha256"] != EXPECTED_RECEIPT_FILE_SHA256:
        raise AssertionError("no-context receipt file changed")
    manifest = json.loads(manifest_path.read_text())
    receipt = json.loads(receipt_path.read_text())
    validate_manifest(manifest)
    if manifest["manifest_semantic_sha256"] != EXPECTED_MANIFEST_SEMANTIC_SHA256:
        raise AssertionError("no-context manifest semantic digest changed")
    if receipt["manifest"]["sha256"] != EXPECTED_MANIFEST_FILE_SHA256 or receipt["manifest_semantic_sha256"] != EXPECTED_MANIFEST_SEMANTIC_SHA256:
        raise AssertionError("no-context receipt does not pin the manifest")
    _require_current_source(receipt, Path(__file__))
    return manifest, receipt


def _fetch_health(base_url: str) -> dict[str, Any]:
    with urlopen(base_url.rstrip("/") + "/api/health", timeout=30) as response:
        return json.load(response)


def _source_telemetry(health: dict[str, Any]) -> dict[str, int]:
    values = health.get("telemetry", {}).get("qwen3-8b")
    if not isinstance(values, dict):
        raise AssertionError("source telemetry is unavailable")
    return {key: int(value) for key, value in values.items()}


def require_zero_source_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, int]:
    first, second = _source_telemetry(before), _source_telemetry(after)
    delta = {key: second.get(key, 0) - value for key, value in first.items()}
    if any(delta.values()):
        raise AssertionError(f"source model telemetry changed: {delta}")
    return delta


def coverage(rows: list[dict[str, Any]], manifest: dict[str, Any]) -> dict[str, Any]:
    expected = {case["id"] for case in manifest["cases"]}
    observed_list = [row["id"] for row in rows]
    observed = set(observed_list)
    return {
        "expected": 64,
        "observed": len(observed_list),
        "unique_observed": len(observed),
        "missing": sorted(expected - observed),
        "extra": sorted(observed - expected),
        "duplicates": len(observed_list) - len(observed),
        "complete": observed == expected and len(observed_list) == 64,
    }


def require_runtime_identity(prefill: dict[str, Any], decode: dict[str, Any], case: dict[str, Any]) -> None:
    benchmark.require_prefill_evidence(prefill)
    benchmark.require_decode_evidence(decode)
    musique_probe.require_runtime_identity(prefill, prefill, decode, case)


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "rows": len(rows),
        "mean_f1": statistics.mean(row["score"]["f1"] for row in rows),
        "mean_em": statistics.mean(row["score"]["em"] for row in rows),
        "parse_failures": sum(not row["parse"]["parse_ok"] for row in rows),
        "by_hop": {
            str(hop): {
                "rows": sum(row["hop_count"] == hop for row in rows),
                "mean_f1": statistics.mean(row["score"]["f1"] for row in rows if row["hop_count"] == hop),
                "mean_em": statistics.mean(row["score"]["em"] for row in rows if row["hop_count"] == hop),
            }
            for hop in (2, 3, 4)
        },
    }


def _run_case(
    client: Client, case: dict[str, Any], tokenizer: Any, close_id: int
) -> tuple[dict[str, Any], dict[str, Any]]:
    cache = None
    try:
        cache = client.prefill("qwen3-32b", CONTROL_CONTEXT)
        decode = client.decode(
            cache,
            case["query"],
            max_new_tokens=4096,
            thinking=True,
            seed=case["generation_seed"],
            **SAMPLING,
        )
        require_runtime_identity(cache, decode, case)
        parsed = musique_probe.parse_thinking_output(
            decode["generation_token_ids"], close_id, tokenizer
        )
        references = [case["answer"], *case["answer_aliases"]]
        score = (
            musique_data.answer_score(parsed["final_text"], references)
            if parsed["parse_ok"]
            else {"f1": 0.0, "em": 0.0, "reference_scores": []}
        )
        preparation = {"id": case["id"], "target_prefill": cache}
        row = {
            "id": case["id"],
            "hop_count": case["hop_count"],
            "arm": CONTROL_ARM,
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
            "prefill_ms": cache["prefill_ms"],
            "receiver_first_token_ms": decode["first_token_ms"],
            "full_first_token_ms": cache["prefill_ms"] + decode["first_token_ms"],
            "full_answer_ms": cache["prefill_ms"] + decode["decode_ms"],
        }
        return preparation, row
    finally:
        if cache is not None:
            client.delete(cache)


def run_control(args: argparse.Namespace) -> dict[str, Any]:
    manifest_path, receipt_path = Path(args.manifest), Path(args.receipt)
    manifest, receipt = validate_frozen_files(manifest_path, receipt_path)
    tokenizer, metadata, close_id = musique_probe.tokenizer_and_metadata(args.tokenizer_cache)
    validate_manifest(manifest, lambda text: list(tokenizer.encode(text, add_special_tokens=False)))
    if close_id != manifest["policy"]["close_think_token_id"]:
        raise AssertionError("no-context closing-think token changed")
    registry = benchmark.fetch_registry(args.base_url)
    benchmark.validate_registry(registry)
    output = Path(args.output)
    if output.exists():
        raise ValueError("refusing to overwrite no-context output")
    output.parent.mkdir(parents=True, exist_ok=True)
    client = Client(args.base_url, timeout=args.timeout)
    rows: list[dict[str, Any]] = []
    preparations: list[dict[str, Any]] = []
    before = _fetch_health(args.base_url)
    provenance = {
        "schema": "onetriangle.musique-no-context-run.v1",
        "manifest": _file_metadata(manifest_path),
        "receipt": _file_metadata(receipt_path),
        "receipt_contents": receipt,
        "registry": registry,
        "tokenizer": metadata,
        "sampling": {**SAMPLING, "max_new_tokens": 4096},
        "health_before": before,
        "started": time.time(),
    }

    def save(status: str, error: str | None = None) -> None:
        report = coverage(rows, manifest)
        evaluable = status == "complete" and report["complete"]
        artifact = {
            "status": status,
            "evaluable": evaluable,
            "provenance": provenance,
            "coverage": report,
            "summary": _summary(rows) if evaluable else None,
            "rows": rows,
            "preparations": preparations,
        }
        if error:
            artifact["error"] = error
        _atomic_json(output, artifact)

    try:
        for index, case in enumerate(manifest["cases"], start=1):
            preparation, row = _run_case(client, case, tokenizer, close_id)
            preparations.append(preparation)
            rows.append(row)
            save("running")
            print(json.dumps({"case": index, "total": 64}), flush=True)
        report = coverage(rows, manifest)
        if not report["complete"]:
            raise AssertionError(f"no-context coverage incomplete: {report}")
        after = _fetch_health(args.base_url)
        provenance["health_after"] = after
        provenance["source_telemetry_delta"] = require_zero_source_delta(before, after)
        provenance["completed"] = time.time()
        save("complete")
        return json.loads(output.read_text())
    except Exception as error:
        try:
            after = _fetch_health(args.base_url)
            provenance["health_after_failure"] = after
            provenance["source_telemetry_delta"] = require_zero_source_delta(before, after)
        except Exception as telemetry_error:
            provenance["source_telemetry_error"] = f"{type(telemetry_error).__name__}: {telemetry_error}"
        save("failed", f"{type(error).__name__}: {error}")
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8777")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--receipt", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tokenizer-cache")
    parser.add_argument("--timeout", type=int, default=7200)
    return parser.parse_args()


if __name__ == "__main__":
    run_control(parse_args())
