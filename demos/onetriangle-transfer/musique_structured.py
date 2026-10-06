"""Freeze and run the disjoint MuSiQue structured-answer replication."""

from __future__ import annotations

import argparse
from collections import Counter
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


NAMESPACE = "onetriangle-musique-structured-generalization-20261005-v1"
CALIBRATION_IDS = (
    "2hop__203955_25719",
    "2hop__552607_126089",
    "2hop__435184_67370",
    "2hop__123148_5385",
)
SELECTION_BY_HOP = {2: 22, 3: 21, 4: 21}
CONTROL_CONTEXT = "Answer the question."
SUFFIX_TEMPLATE = (
    "Question: {question}\n"
    "Reason privately. After exactly one </think>, output exactly one "
    "<final_answer>short answer</final_answer> field and nothing else."
)
EXPECTED_MANIFEST_SHA256 = "238215c1656e31eb561cb9ed7cc48d641eb972860f5ca6a48ec0a8c161ec2579"
EXPECTED_SEMANTIC_SHA256 = "5ada767f9cb2d0b50db2f8a9f17328fe60e50c8dfbffd43850fe81c6c04b73ce"
EXPECTED_RECEIPT_SHA256 = "39c37738b3c19cbcda4ba133e12db0a6492fe0458cdb14fa6962468412dfe9ee"
SAMPLING = {
    "temperature": musique_data.TEMPERATURE,
    "top_p": musique_data.TOP_P,
    "top_k": musique_data.TOP_K,
}
NATIVE_ARMS = ("source_native", "target_native")


def _atomic_json(path: Path, document: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def build_query(question: str) -> str:
    return SUFFIX_TEMPLATE.format(question=question)


def generation_seed(case_id: str) -> int:
    digest = hashlib.sha256(
        "\x00".join((NAMESPACE, "generation", case_id)).encode()
    ).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def selection_rank(case_id: str) -> str:
    return musique_data.sha256_bytes("\x00".join((NAMESPACE, case_id)).encode())


def _semantic(document: dict[str, Any]) -> str:
    fields = ("schema", "provenance", "policy", "eligibility", "calibration", "cases")
    return musique_data.sha256_bytes(
        musique_data.canonical_json({key: document[key] for key in fields}).encode()
    )


def _token_records(
    tokenize: Callable[[str], list[int]], context: str, question: str
) -> dict[str, Any]:
    query = build_query(question)
    return {
        "query": query,
        "prefix": musique_data.token_record(tokenize, musique_data.prefix_wire(context)),
        "question": musique_data.token_record(tokenize, question),
        "query_record": musique_data.token_record(tokenize, query),
        "suffix": musique_data.token_record(
            tokenize, musique_data.thinking_suffix_wire(query)
        ),
    }


def _case(
    row: dict[str, Any], tokenize: Callable[[str], list[int]], *, hop_rank: int
) -> dict[str, Any]:
    context, paragraph_audit = musique_data.render_context(row)
    records = _token_records(tokenize, context, row["question"])
    return {
        "id": row["id"],
        "hop_count": len(row["question_decomposition"]),
        "hop_rank": hop_rank,
        "selection_rank": selection_rank(row["id"]),
        "context": context,
        "context_sha256": musique_data.sha256_bytes(context.encode()),
        "paragraphs": [
            {key: paragraph[key] for key in ("idx", "title", "paragraph_text")}
            for paragraph in row["paragraphs"]
        ],
        "paragraph_audit": paragraph_audit,
        "question": row["question"],
        "query": records["query"],
        "answer": row["answer"],
        "answer_aliases": row["answer_aliases"],
        "prefix_token_ids": records["prefix"]["token_ids"],
        "prefix_tokens": records["prefix"]["tokens"],
        "prefix_token_sha256": records["prefix"]["token_sha256"],
        "question_token_ids": records["question"]["token_ids"],
        "question_tokens": records["question"]["tokens"],
        "question_token_sha256": records["question"]["token_sha256"],
        "query_token_ids": records["query_record"]["token_ids"],
        "query_tokens": records["query_record"]["tokens"],
        "query_token_sha256": records["query_record"]["token_sha256"],
        "suffix_token_ids": records["suffix"]["token_ids"],
        "suffix_tokens": records["suffix"]["tokens"],
        "suffix_token_sha256": records["suffix"]["token_sha256"],
        "runtime_tokens": (
            records["prefix"]["tokens"]
            + records["suffix"]["tokens"]
            + musique_data.RESPONSE_BUDGET
        ),
        "generation_seed": generation_seed(row["id"]),
    }


def freeze_selection(
    rows: list[dict[str, Any]],
    parent: dict[str, Any],
    tokenize: Callable[[str], list[int]],
    tokenizer_metadata: dict[str, Any],
    close_think_token_id: int,
    source_metadata: dict[str, Any],
) -> dict[str, Any]:
    original_ids = {case["id"] for case in parent["cases"]}
    by_id = {row.get("id"): row for row in rows}
    if len(by_id) != len(rows):
        raise AssertionError("MuSiQue dev IDs are not unique")
    eligibility: list[dict[str, Any]] = []
    candidates: dict[int, list[dict[str, Any]]] = {2: [], 3: [], 4: []}
    for row in rows:
        hops, reasons = musique_data.validate_schema(row)
        case_id = str(row.get("id") or "")
        if case_id in original_ids:
            reasons.append("original_selection_id")
        record: dict[str, Any] = {
            "id": case_id,
            "hop_count": hops,
            "selection_rank": selection_rank(case_id),
            "schema_exclusion_reasons": sorted(set(reasons)),
        }
        if not reasons:
            context, paragraph_audit = musique_data.render_context(row)
            records = _token_records(tokenize, context, row["question"])
            runtime = (
                records["prefix"]["tokens"]
                + records["suffix"]["tokens"]
                + musique_data.RESPONSE_BUDGET
            )
            if runtime > musique_data.SESSION_CAP:
                reasons.append("session_exceeds_16384")
            record.update(
                {
                    "context_sha256": musique_data.sha256_bytes(context.encode()),
                    "paragraph_audit": paragraph_audit,
                    "prefix_tokens": records["prefix"]["tokens"],
                    "prefix_token_sha256": records["prefix"]["token_sha256"],
                    "question_tokens": records["question"]["tokens"],
                    "question_token_sha256": records["question"]["token_sha256"],
                    "query_tokens": records["query_record"]["tokens"],
                    "query_token_sha256": records["query_record"]["token_sha256"],
                    "suffix_tokens": records["suffix"]["tokens"],
                    "suffix_token_sha256": records["suffix"]["token_sha256"],
                    "runtime_tokens": runtime,
                }
            )
        record["exclusion_reasons"] = sorted(set(reasons))
        record["eligible"] = not reasons
        record["selected"] = False
        eligibility.append(record)
        if not reasons:
            candidates[hops].append(record)

    selected: list[dict[str, Any]] = []
    for hop, count in SELECTION_BY_HOP.items():
        ranked = sorted(candidates[hop], key=lambda item: item["selection_rank"])
        if len(ranked) < count:
            raise AssertionError(f"insufficient eligible {hop}-hop rows")
        for hop_rank, record in enumerate(ranked[:count], start=1):
            record["selected"] = True
            selected.append(_case(by_id[record["id"]], tokenize, hop_rank=hop_rank))

    calibration = []
    for calibration_rank, case_id in enumerate(CALIBRATION_IDS, start=1):
        item = _case(by_id[case_id], tokenize, hop_rank=calibration_rank)
        item["calibration_rank"] = calibration_rank
        calibration.append(item)

    control_prefix = musique_data.token_record(
        tokenize, musique_data.prefix_wire(CONTROL_CONTEXT)
    )
    document = {
        "status": "frozen-before-structured-inference",
        "schema": "onetriangle.musique-structured-selection.v1",
        "provenance": {
            "namespace": NAMESPACE,
            "source": source_metadata,
            "parent_selection_sha256": musique_data.EXPECTED_SELECTION_FILE_SHA256,
            "parent_selection_semantic_sha256": musique_data.EXPECTED_SELECTION_SEMANTIC_SHA256,
            "source_model_id": musique_data.SOURCE_MODEL_ID,
            "source_model_revision": musique_data.SOURCE_MODEL_REVISION,
            "target_model_id": musique_data.TARGET_MODEL_ID,
            "target_model_revision": musique_data.TARGET_MODEL_REVISION,
            "v4_mapper_sha256": musique_data.MAPPER_SHA256,
            "tokenizer": tokenizer_metadata,
            "sealed_test_members_opened": False,
            "model_outcomes_accessed_for_selection": False,
        },
        "policy": {
            "prefix_instruction": musique_data.PREFIX_INSTRUCTION,
            "suffix_template": SUFFIX_TEMPLATE,
            "parser": "exactly one closing-think token, then whitespace plus exactly one nonempty <final_answer>...</final_answer> field plus whitespace",
            "session_cap": musique_data.SESSION_CAP,
            "response_budget": musique_data.RESPONSE_BUDGET,
            "selection_by_hop": {str(key): value for key, value in SELECTION_BY_HOP.items()},
            "selection_rank": "sha256(namespace NUL id), after excluding original 64 IDs",
            "generation_seed": "big-endian first 8 SHA-256 bytes of namespace NUL generation NUL id, masked to 63 bits",
            "thinking": True,
            **SAMPLING,
            "close_think_token_id": close_think_token_id,
            "context_truncation": False,
            "calibration_ids": list(CALIBRATION_IDS),
            "calibration_selection": "first four cases in original frozen selection order; fixed before structured outputs",
            "no_context_control": {
                "context": CONTROL_CONTEXT,
                "prefix_token_ids": control_prefix["token_ids"],
                "prefix_tokens": control_prefix["tokens"],
                "prefix_token_sha256": control_prefix["token_sha256"],
                "arm": "target_native_no_context_structured",
            },
        },
        "eligibility": eligibility,
        "calibration": calibration,
        "cases": selected,
    }
    document["selection_semantic_sha256"] = _semantic(document)
    return document


def validate_selection(
    document: dict[str, Any], tokenize: Callable[[str], list[int]] | None = None
) -> None:
    if document.get("schema") != "onetriangle.musique-structured-selection.v1":
        raise AssertionError("structured MuSiQue selection schema changed")
    if document.get("status") != "frozen-before-structured-inference":
        raise AssertionError("structured MuSiQue selection is not frozen")
    if len(document.get("eligibility", [])) != musique_data.DEV_ROWS:
        raise AssertionError("structured eligibility population changed")
    cases = document.get("cases", [])
    calibration = document.get("calibration", [])
    if len(cases) != 64 or len({case["id"] for case in cases}) != 64:
        raise AssertionError("structured selection requires 64 unique cases")
    if Counter(case["hop_count"] for case in cases) != Counter(SELECTION_BY_HOP):
        raise AssertionError("structured selection hop strata changed")
    if [case["id"] for case in calibration] != list(CALIBRATION_IDS):
        raise AssertionError("structured calibration identities changed")
    parent_ids = {
        item["id"]
        for item in document["eligibility"]
        if "original_selection_id" in item["exclusion_reasons"]
    }
    if len(parent_ids) != 64 or parent_ids & {case["id"] for case in cases}:
        raise AssertionError("structured cases are not disjoint from original 64")
    policy = document["policy"]
    if policy["suffix_template"] != SUFFIX_TEMPLATE or policy["response_budget"] != 4096:
        raise AssertionError("structured prompt policy changed")
    control = policy["no_context_control"]
    if control["context"] != CONTROL_CONTEXT or control["prefix_tokens"] != 7:
        raise AssertionError("structured no-context prefix changed")
    if control["prefix_token_sha256"] != musique_data.token_ids_sha256(
        control["prefix_token_ids"]
    ):
        raise AssertionError("structured no-context token record changed")
    selected_ids = {item["id"] for item in document["eligibility"] if item["selected"]}
    if selected_ids != {case["id"] for case in cases}:
        raise AssertionError("structured selected identities changed")
    for case in [*calibration, *cases]:
        context, audit = musique_data.render_context({"paragraphs": case["paragraphs"]})
        if context != case["context"] or audit != case["paragraph_audit"]:
            raise AssertionError("structured full context changed")
        if case["query"] != build_query(case["question"]):
            raise AssertionError("structured query changed")
        wires = {
            "prefix": musique_data.prefix_wire(context),
            "question": case["question"],
            "query": case["query"],
            "suffix": musique_data.thinking_suffix_wire(case["query"]),
        }
        for name, wire in wires.items():
            ids = case[f"{name}_token_ids"]
            if case[f"{name}_tokens"] != len(ids):
                raise AssertionError(f"structured {name} token count changed")
            if case[f"{name}_token_sha256"] != musique_data.token_ids_sha256(ids):
                raise AssertionError(f"structured {name} token hash changed")
            if tokenize and ids != list(tokenize(wire)):
                raise AssertionError(f"structured {name} tokenizer output changed")
        runtime = case["prefix_tokens"] + case["suffix_tokens"] + 4096
        if case["runtime_tokens"] != runtime or runtime > 16384:
            raise AssertionError("structured session admission changed")
        if case["generation_seed"] != generation_seed(case["id"]):
            raise AssertionError("structured generation seed changed")
    if document.get("selection_semantic_sha256") != _semantic(document):
        raise AssertionError("structured semantic digest changed")


def parse_structured_output(
    generated_ids: list[int], close_id: int, tokenizer: Any
) -> dict[str, Any]:
    positions = [index for index, token in enumerate(generated_ids) if token == close_id]
    if len(positions) != 1:
        return _parse_failure(
            "missing_closing_think" if not positions else "duplicate_closing_think"
        )
    position = positions[0]
    eos = tokenizer.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    final_ids = list(generated_ids[position + 1 :])
    if final_ids and final_ids[-1] in eos_ids:
        final_ids.pop()
    special_ids = set(tokenizer.all_special_ids)
    illegal_special_ids = [token_id for token_id in final_ids if token_id in special_ids]
    if illegal_special_ids:
        return _parse_failure("special_token_after_closing_think")
    payload = tokenizer.decode(final_ids, skip_special_tokens=False)
    open_count = payload.count("<final_answer>")
    close_count = payload.count("</final_answer>")
    if open_count != 1 or close_count != 1:
        return _parse_failure(
            "duplicate_final_answer_tag"
            if open_count > 1 or close_count > 1
            else "missing_final_answer_tag"
        )
    match = re.fullmatch(
        r"\s*<final_answer>(.*?)</final_answer>\s*", payload, flags=re.DOTALL
    )
    if match is None:
        return _parse_failure("text_outside_final_answer_tag")
    answer = match.group(1).strip()
    if not answer:
        return _parse_failure("empty_final_answer")
    return {
        "parse_ok": True,
        "parse_failure": None,
        "reasoning_token_ids": generated_ids[:position],
        "final_token_ids": final_ids,
        "reasoning": tokenizer.decode(
            generated_ids[:position], skip_special_tokens=False
        ).strip(),
        "tagged_text": payload,
        "final_text": answer,
    }


def _parse_failure(reason: str) -> dict[str, Any]:
    return {
        "parse_ok": False,
        "parse_failure": reason,
        "reasoning_token_ids": [],
        "final_token_ids": [],
        "reasoning": "",
        "tagged_text": "",
        "final_text": "",
    }


def coverage(
    rows: list[dict[str, Any]], cases: list[dict[str, Any]], arms: tuple[str, ...]
) -> dict[str, Any]:
    expected = {(case["id"], arm) for case in cases for arm in arms}
    observed_list = [(row["id"], row["arm"]) for row in rows]
    observed = set(observed_list)
    return {
        "expected": len(expected),
        "observed": len(observed_list),
        "unique_observed": len(observed),
        "missing": sorted(expected - observed),
        "extra": sorted(observed - expected),
        "duplicates": len(observed_list) - len(observed),
        "complete": observed == expected and len(observed_list) == len(expected),
    }


def summarize(rows: list[dict[str, Any]], arms: tuple[str, ...]) -> dict[str, Any]:
    result = {}
    for arm in arms:
        items = [row for row in rows if row["arm"] == arm]
        result[arm] = {
            "rows": len(items),
            "mean_f1": statistics.mean(row["score"]["f1"] for row in items),
            "mean_em": statistics.mean(row["score"]["em"] for row in items),
            "parse_failures": sum(not row["parse"]["parse_ok"] for row in items),
            "by_hop": {
                str(hop): {
                    "rows": sum(row["hop_count"] == hop for row in items),
                    "mean_f1": statistics.mean(
                        row["score"]["f1"]
                        for row in items
                        if row["hop_count"] == hop
                    ),
                    "mean_em": statistics.mean(
                        row["score"]["em"]
                        for row in items
                        if row["hop_count"] == hop
                    ),
                }
                for hop in (2, 3, 4)
                if any(row["hop_count"] == hop for row in items)
            },
        }
    if set(NATIVE_ARMS).issubset(result):
        delta = result["target_native"]["mean_f1"] - result["source_native"]["mean_f1"]
        result["native_gate"] = {
            "target_minus_source_f1": delta,
            "passes": delta >= 0.05,
            "threshold": 0.05,
        }
    return result


def validate_native_gate(
    artifact: dict[str, Any], manifest: dict[str, Any], tokenizer: Any
) -> dict[str, Any]:
    provenance = artifact.get("provenance") or {}
    if (
        provenance.get("schema") != "onetriangle.musique-structured-run.v1"
        or provenance.get("phase") != "native"
    ):
        raise AssertionError("structured native artifact provenance phase changed")
    if provenance.get("manifest", {}).get("sha256") != EXPECTED_MANIFEST_SHA256:
        raise AssertionError("structured native artifact manifest provenance changed")
    if provenance.get("receipt", {}).get("sha256") != EXPECTED_RECEIPT_SHA256:
        raise AssertionError("structured native artifact receipt provenance changed")
    benchmark.validate_registry(provenance.get("registry") or {})
    tokenizer_provenance = provenance.get("tokenizer") or {}
    if (
        tokenizer_provenance.get("model_id") != musique_data.SOURCE_MODEL_ID
        or tokenizer_provenance.get("revision") != musique_data.SOURCE_MODEL_REVISION
        or tokenizer_provenance.get("vocab_sha256")
        != musique_data.TOKENIZER_VOCAB_SHA256
    ):
        raise AssertionError("structured native tokenizer provenance changed")
    if provenance.get("sampling") != {**SAMPLING, "max_new_tokens": 4096}:
        raise AssertionError("structured native sampling provenance changed")
    if provenance.get("runner_normalized_sha256") != _normalized_source(
        Path(__file__)
    )["normalized_sha256"]:
        raise AssertionError("structured native runner provenance changed")
    report = coverage(artifact.get("rows", []), manifest["cases"], NATIVE_ARMS)
    if (
        artifact.get("status") != "complete"
        or not artifact.get("evaluable")
        or not report["complete"]
    ):
        raise AssertionError("structured native artifact is incomplete")
    preparations = artifact.get("preparations") or []
    if len(preparations) != 64 or len({item.get("id") for item in preparations}) != 64:
        raise AssertionError("structured native preparations are incomplete")
    preparation_by_id = {}
    for preparation in preparations:
        if preparation.get("phase") != "native":
            raise AssertionError("structured native preparation phase changed")
        prepared = preparation.get("prepared") or {}
        if set(prepared) != set(NATIVE_ARMS):
            raise AssertionError("structured native preparation arms changed")
        musique_probe.require_native_prefill_evidence(
            prepared["source_native"], prepared["target_native"]
        )
        preparation_by_id[preparation["id"]] = prepared
    rows = []
    cases = {case["id"]: case for case in manifest["cases"]}
    for row in artifact["rows"]:
        case = cases[row["id"]]
        references = [case["answer"], *case["answer_aliases"]]
        if (
            row.get("hop_count") != case["hop_count"]
            or row.get("question") != case["question"]
            or row.get("references") != references
            or row.get("seed") != case["generation_seed"]
        ):
            raise AssertionError("structured native row identity changed")
        arm = row["arm"]
        prefill = preparation_by_id[row["id"]][arm]
        expected_model = "qwen3-8b" if arm == "source_native" else "qwen3-32b"
        if prefill.get("model") != expected_model:
            raise AssertionError("structured native prefill model changed")
        decode = row.get("decode") or {}
        if decode.get("model") != expected_model or decode.get("id") != prefill.get("id"):
            raise AssertionError("structured native decode cache identity changed")
        benchmark.require_decode_evidence(decode)
        musique_probe.require_runtime_identity(prefill, prefill, decode, case)
        generated_ids = row.get("generation_token_ids")
        if generated_ids != decode.get("generation_token_ids"):
            raise AssertionError("structured native raw generation IDs changed")
        if row.get("raw_text") != decode.get("text"):
            raise AssertionError("structured native raw text changed")
        parsed = parse_structured_output(
            generated_ids, manifest["policy"]["close_think_token_id"], tokenizer
        )
        if row.get("parse") != parsed:
            raise AssertionError("structured native saved parse differs from raw tokens")
        score = (
            musique_data.answer_score(parsed.get("final_text", ""), references)
            if parsed.get("parse_ok") is True
            else {"f1": 0.0, "em": 0.0, "reference_scores": []}
        )
        if row.get("score") != score:
            raise AssertionError("structured native saved score differs from raw tokens")
        rows.append({**row, "score": score})
    summary = summarize(rows, NATIVE_ARMS)
    if not summary["native_gate"]["passes"]:
        raise AssertionError("structured native receiver-headroom gate did not pass")
    return summary


def _fetch_health(base_url: str) -> dict[str, Any]:
    with urlopen(base_url.rstrip("/") + "/api/health", timeout=30) as response:
        return json.load(response)


def _source_telemetry(health: dict[str, Any]) -> dict[str, int]:
    values = health.get("telemetry", {}).get("qwen3-8b")
    if not isinstance(values, dict):
        raise AssertionError("source telemetry is unavailable")
    return {key: int(value) for key, value in values.items()}


def require_zero_source_delta(
    before: dict[str, Any], after: dict[str, Any]
) -> dict[str, int]:
    first, second = _source_telemetry(before), _source_telemetry(after)
    delta = {key: second.get(key, 0) - value for key, value in first.items()}
    if any(delta.values()):
        raise AssertionError(f"source model telemetry changed: {delta}")
    return delta


def validate_mapped_authorization(
    authorization_path: Path, native_path: Path
) -> dict[str, Any]:
    authorization = json.loads(authorization_path.read_text())
    if (
        authorization.get("schema")
        != "onetriangle.musique-structured-mapped-authorization.v1"
        or authorization.get("status") != "reviewed"
    ):
        raise AssertionError("structured mapped authorization is not reviewed")
    review = authorization.get("review") or {}
    if (
        review.get("reviewer_role") != "completion_architect"
        or not isinstance(review.get("reviewed_at"), str)
        or not review["reviewed_at"]
    ):
        raise AssertionError("structured mapped authorization lacks reviewer evidence")
    expected = {
        "manifest_sha256": EXPECTED_MANIFEST_SHA256,
        "receipt_sha256": EXPECTED_RECEIPT_SHA256,
        "native_artifact_sha256": musique_data.file_metadata(native_path)["sha256"],
        "allowed_mapper_sha256": musique_data.MAPPER_SHA256,
        "allowed_phase": "mapped-v4",
    }
    if any(authorization.get(key) != value for key, value in expected.items()):
        raise AssertionError("structured mapped authorization pins changed")
    return authorization


def _phase_contract(
    args: argparse.Namespace, manifest: dict[str, Any], tokenizer: Any
):
    if args.phase == "calibration":
        return manifest["calibration"], NATIVE_ARMS
    if args.phase == "native":
        return manifest["cases"], NATIVE_ARMS
    if args.phase == "no-context":
        return manifest["cases"], ("target_native_no_context_structured",)
    if args.phase != "mapped-v4":
        raise AssertionError("natural mapped phase has no frozen checkpoint receipt")
    if not args.native_artifact or not args.mapped_authorization:
        raise ValueError(
            "mapped-v4 requires --native-artifact and --mapped-authorization"
        )
    native = json.loads(Path(args.native_artifact).read_text())
    validate_native_gate(native, manifest, tokenizer)
    validate_mapped_authorization(
        Path(args.mapped_authorization), Path(args.native_artifact)
    )
    return manifest["cases"], (args.phase.replace("-", "_"),)


def validate_phase_base_url(phase: str, base_url: str) -> None:
    expected = (
        "http://127.0.0.1:8777"
        if phase == "no-context"
        else "http://127.0.0.1:8776"
    )
    if base_url.rstrip("/") != expected:
        raise AssertionError(f"structured {phase} phase requires {expected}")


def run_probe(args: argparse.Namespace) -> dict[str, Any]:
    manifest_path = Path(args.manifest)
    receipt_path = Path(args.receipt)
    validate_frozen_files(manifest_path, receipt_path)
    manifest = json.loads(manifest_path.read_text())
    tokenizer, tokenizer_metadata, close_id = musique_probe.tokenizer_and_metadata(
        args.tokenizer_cache
    )
    def tokenize(text: str) -> list[int]:
        return list(tokenizer.encode(text, add_special_tokens=False))
    validate_selection(manifest, tokenize)
    if close_id != manifest["policy"]["close_think_token_id"]:
        raise AssertionError("structured closing-think token changed")
    validate_phase_base_url(args.phase, args.base_url)
    cases, arms = _phase_contract(args, manifest, tokenizer)
    output = Path(args.output)
    if output.exists():
        raise ValueError("refusing to overwrite structured MuSiQue output")
    output.parent.mkdir(parents=True, exist_ok=True)
    registry = benchmark.fetch_registry(args.base_url)
    benchmark.validate_registry(registry)
    client = Client(args.base_url, timeout=args.timeout)
    rows: list[dict[str, Any]] = []
    preparations: list[dict[str, Any]] = []
    provenance = {
        "schema": "onetriangle.musique-structured-run.v1",
        "phase": args.phase,
        "manifest": musique_data.file_metadata(manifest_path),
        "receipt": musique_data.file_metadata(receipt_path),
        "runner_normalized_sha256": _normalized_source(Path(__file__))[
            "normalized_sha256"
        ],
        "native_artifact": (
            musique_data.file_metadata(Path(args.native_artifact))
            if args.native_artifact
            else None
        ),
        "expected_mapper_sha256": (
            musique_data.MAPPER_SHA256 if args.phase == "mapped-v4" else None
        ),
        "mapped_authorization": (
            musique_data.file_metadata(Path(args.mapped_authorization))
            if args.mapped_authorization
            else None
        ),
        "registry": registry,
        "tokenizer": tokenizer_metadata,
        "sampling": {**SAMPLING, "max_new_tokens": 4096},
        "started": time.time(),
    }
    if args.phase == "no-context":
        provenance["health_before"] = _fetch_health(args.base_url)

    def save(status: str, error: str | None = None) -> None:
        report = coverage(rows, cases, arms)
        evaluable = status == "complete" and report["complete"]
        artifact = {
            "status": status,
            "evaluable": evaluable,
            "provenance": provenance,
            "coverage": report,
            "summary": summarize(rows, arms) if evaluable else None,
            "rows": rows,
            "preparations": preparations,
        }
        if error:
            artifact["error"] = error
        _atomic_json(output, artifact)

    try:
        for index, case in enumerate(cases, start=1):
            handles = []
            try:
                if args.phase in ("calibration", "native"):
                    source = client.prefill("qwen3-8b", case["context"])
                    handles.append(source)
                    target = client.prefill("qwen3-32b", case["context"])
                    handles.append(target)
                    musique_probe.require_native_prefill_evidence(source, target)
                    prepared = {"source_native": source, "target_native": target}
                elif args.phase == "no-context":
                    target = client.prefill("qwen3-32b", CONTROL_CONTEXT)
                    handles.append(target)
                    benchmark.require_prefill_evidence(target)
                    prepared = {arms[0]: target}
                else:
                    source = client.prefill("qwen3-8b", case["context"])
                    handles.append(source)
                    mapped = client.transfer(source, "qwen3-32b", mode="mapped")
                    handles.append(mapped)
                    benchmark.require_mapped_transfer(
                        mapped, musique_data.MAPPER_SHA256
                    )
                    prepared = {arms[0]: mapped}
                preparations.append(
                    {"id": case["id"], "phase": args.phase, "prepared": prepared}
                )
                for arm in arms:
                    cache = prepared[arm]
                    decode = client.decode(
                        cache,
                        case["query"],
                        max_new_tokens=4096,
                        thinking=True,
                        seed=case["generation_seed"],
                        **SAMPLING,
                    )
                    benchmark.require_decode_evidence(decode)
                    if args.phase == "no-context":
                        control = manifest["policy"]["no_context_control"]
                        runtime_case = {
                            **case,
                            "context_sha256": musique_data.sha256_bytes(
                                CONTROL_CONTEXT.encode()
                            ),
                            "prefix_tokens": control["prefix_tokens"],
                            "prefix_token_sha256": control["prefix_token_sha256"],
                        }
                        musique_probe.require_runtime_identity(
                            cache, cache, decode, runtime_case
                        )
                    else:
                        prefix = source if args.phase.startswith("mapped") else cache
                        musique_probe.require_runtime_identity(
                            prefix, cache, decode, case
                        )
                    parsed = parse_structured_output(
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
                            "prefill_ms": (
                                prefix["prefill_ms"]
                                if args.phase.startswith("mapped")
                                else cache["prefill_ms"]
                            ),
                            "transfer_ms": cache.get("transfer_ms", 0.0),
                            "receiver_first_token_ms": decode["first_token_ms"],
                            "full_first_token_ms": (
                                (
                                    prefix["prefill_ms"]
                                    if args.phase.startswith("mapped")
                                    else cache["prefill_ms"]
                                )
                                + cache.get("transfer_ms", 0.0)
                                + decode["first_token_ms"]
                            ),
                            "full_answer_ms": (
                                (
                                    prefix["prefill_ms"]
                                    if args.phase.startswith("mapped")
                                    else cache["prefill_ms"]
                                )
                                + cache.get("transfer_ms", 0.0)
                                + decode["decode_ms"]
                            ),
                        }
                    )
            finally:
                for handle in reversed(handles):
                    client.delete(handle)
            save("running")
            print(json.dumps({"case": index, "total": len(cases)}), flush=True)
        if not coverage(rows, cases, arms)["complete"]:
            raise AssertionError("structured MuSiQue coverage incomplete")
        if args.phase == "no-context":
            provenance["health_after"] = _fetch_health(args.base_url)
            provenance["source_telemetry_delta"] = require_zero_source_delta(
                provenance["health_before"], provenance["health_after"]
            )
        provenance["completed"] = time.time()
        save("complete")
        return json.loads(output.read_text())
    except Exception as error:
        save("failed", f"{type(error).__name__}: {error}")
        raise


def _normalized_source(path: Path) -> dict[str, Any]:
    pattern = re.compile(
        r'EXPECTED_(MANIFEST_SHA256|SEMANTIC_SHA256|RECEIPT_SHA256) = "[^"]+"'
    )
    normalized, count = pattern.subn(
        lambda match: f'EXPECTED_{match.group(1)} = "<PIN>"', path.read_text()
    )
    if count != 3:
        raise AssertionError("structured source normalization changed")
    payload = normalized.encode()
    return {
        "algorithm": "replace three EXPECTED_* SHA-256 assignments with <PIN>",
        "substitutions": count,
        "normalized_bytes": len(payload),
        "normalized_sha256": hashlib.sha256(payload).hexdigest(),
    }


def freeze_receipt(
    manifest_path: Path, source_path: Path, test_path: Path
) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text())
    validate_selection(manifest)
    return {
        "status": "frozen-before-structured-inference",
        "schema": "onetriangle.musique-structured-receipt.v2",
        "manifest": musique_data.file_metadata(manifest_path),
        "manifest_semantic_sha256": manifest["selection_semantic_sha256"],
        "code": {
            "musique_structured_normalized": _normalized_source(source_path),
            "test_musique_structured": musique_data.file_metadata(test_path),
            "musique_data": musique_data.file_metadata(source_path.parent / "musique_data.py"),
            "musique_probe": musique_data.file_metadata(source_path.parent / "musique_probe.py"),
            "benchmark": musique_data.file_metadata(source_path.parent / "benchmark.py"),
            "protocol_plan": musique_data.file_metadata(
                source_path.parents[2]
                / "results/onetriangle-qwen-generalization-20261004/MUSIQUE-STRUCTURED-PLAN.md"
            ),
            "deployed_engine_sha256": "962952889ae7d4a83773021a13a5bbe6a6fe13a3793677f1c873a437f64b20e2",
            "deployed_sdk_sha256": "71375ff1794cc80d8de9047841f14ca65e5ee8fed1cb7c54042da1f8ca1f6e1d",
            "deployed_server_sha256": "9ea0684546f88f82fb1bfc7ee8781ba90ff135695b4d2cc5cb35d8a5c54c6fd5",
        },
        "runtime": {
            "deployment_receipt_v3_sha256": "b3d1882177eb1ce83fbc975e468b855c2aa33db4aa6e28f446dccc37288c9b8f",
            "native_base_url": "http://127.0.0.1:8776",
            "no_context_base_url": "http://127.0.0.1:8777",
        },
        "model_outcomes_accessed_for_selection": False,
        "superseded_pre_inference": {
            "runner_path": "demos/onetriangle-transfer/musique_structured-v1-superseded-pre-inference.py",
            "runner_sha256": "555e6c5d7b39547a7209360558fc5674ad38164bc29adf24f6275b702232524f",
            "receipt_path": "results/onetriangle-qwen-generalization-20261004/data/musique-structured-receipt-v1-superseded-pre-inference.json",
            "receipt_sha256": "1e15ca3a063c65ca88432c9cce8d7514e382994a60309f256b1ef443469cc974",
            "plan_path": "results/onetriangle-qwen-generalization-20261004/MUSIQUE-STRUCTURED-PLAN-v1-superseded-pre-inference.md",
            "plan_sha256": "82c1432ea60235bbd18989bc41eecdeb79bdec90f9e24f8e976b7ab7d6a1f34a",
            "reason": "Pre-inference repair rejects hidden special tokens, independently revalidates native artifacts, fixes V4 identity, disables unfrozen natural mapping, and pins live endpoints/tests.",
            "model_requests_before_repair": 0,
        },
    }


def validate_frozen_files(manifest_path: Path, receipt_path: Path) -> None:
    if "PENDING" in {
        EXPECTED_MANIFEST_SHA256,
        EXPECTED_SEMANTIC_SHA256,
        EXPECTED_RECEIPT_SHA256,
    }:
        raise AssertionError("structured freeze pins are pending")
    manifest_meta = musique_data.file_metadata(manifest_path)
    receipt_meta = musique_data.file_metadata(receipt_path)
    if manifest_meta["sha256"] != EXPECTED_MANIFEST_SHA256:
        raise AssertionError("structured manifest bytes changed")
    if receipt_meta["sha256"] != EXPECTED_RECEIPT_SHA256:
        raise AssertionError("structured receipt bytes changed")
    manifest = json.loads(manifest_path.read_text())
    receipt = json.loads(receipt_path.read_text())
    validate_selection(manifest)
    if manifest["selection_semantic_sha256"] != EXPECTED_SEMANTIC_SHA256:
        raise AssertionError("structured semantic selection changed")
    if receipt["manifest"]["sha256"] != EXPECTED_MANIFEST_SHA256:
        raise AssertionError("structured receipt manifest pin changed")
    if receipt["manifest_semantic_sha256"] != EXPECTED_SEMANTIC_SHA256:
        raise AssertionError("structured receipt semantic pin changed")
    expected = receipt["code"]["musique_structured_normalized"]
    if expected != _normalized_source(Path(__file__)):
        raise AssertionError("structured runner differs from frozen receipt")
    expected_test = receipt["code"]["test_musique_structured"]
    observed_test = musique_data.file_metadata(
        Path(__file__).parent / "tests/test_musique_structured.py"
    )
    if any(
        expected_test[field] != observed_test[field] for field in ("bytes", "sha256")
    ):
        raise AssertionError("structured tests differ from frozen receipt")
    for key, filename in (
        ("musique_data", "musique_data.py"),
        ("musique_probe", "musique_probe.py"),
        ("benchmark", "benchmark.py"),
    ):
        expected_helper = receipt["code"][key]
        observed_helper = musique_data.file_metadata(Path(__file__).parent / filename)
        if any(
            expected_helper[field] != observed_helper[field]
            for field in ("bytes", "sha256")
        ):
            raise AssertionError(f"structured helper differs from frozen receipt: {filename}")
    expected_plan = receipt["code"]["protocol_plan"]
    observed_plan = musique_data.file_metadata(
        Path(__file__).parents[2]
        / "results/onetriangle-qwen-generalization-20261004/MUSIQUE-STRUCTURED-PLAN.md"
    )
    if any(
        expected_plan[field] != observed_plan[field] for field in ("bytes", "sha256")
    ):
        raise AssertionError("structured protocol plan differs from frozen receipt")


def prepare_data(args: argparse.Namespace) -> dict[str, Any]:
    data_dir = Path(args.data_dir)
    source = data_dir / "musique_ans_v1.0_dev.jsonl"
    rows = musique_data.load_dev(source)
    parent = json.loads(Path(args.parent_selection).read_text())
    musique_data.validate_selection(
        parent, expected_semantic_sha256=musique_data.EXPECTED_SELECTION_SEMANTIC_SHA256
    )
    tokenizer, metadata, close_id = musique_probe.tokenizer_and_metadata(
        args.tokenizer_cache
    )
    def tokenize(text: str) -> list[int]:
        return list(tokenizer.encode(text, add_special_tokens=False))
    selection = freeze_selection(
        rows,
        parent,
        tokenize,
        metadata,
        close_id,
        musique_data.file_metadata(source),
    )
    validate_selection(selection, tokenize)
    return selection


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--data-dir")
    parser.add_argument("--parent-selection")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--receipt")
    parser.add_argument(
        "--phase",
        choices=("calibration", "native", "no-context", "mapped-v4"),
        default="calibration",
    )
    parser.add_argument("--native-artifact")
    parser.add_argument("--mapped-authorization")
    parser.add_argument("--base-url")
    parser.add_argument("--output")
    parser.add_argument("--tokenizer-cache")
    parser.add_argument("--timeout", type=int, default=7200)
    args = parser.parse_args()
    if args.prepare:
        if not args.data_dir or not args.parent_selection:
            parser.error("--prepare requires --data-dir and --parent-selection")
    elif not args.receipt or not args.output or not args.base_url:
        parser.error("live phases require --receipt, --output, and explicit --base-url")
    return args


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.prepare:
        output = Path(arguments.manifest)
        if output.exists():
            raise ValueError("refusing to overwrite structured selection")
        output.parent.mkdir(parents=True, exist_ok=True)
        _atomic_json(output, prepare_data(arguments))
    else:
        run_probe(arguments)
