from __future__ import annotations

from pathlib import Path
import sys

import pytest


DEMO = Path(__file__).parents[1]
REPO = Path(__file__).parents[3]
DATA = REPO / "results/onetriangle-qwen-generalization-20261004/data"
sys.path.insert(0, str(DEMO))

import musique_data  # noqa: E402
import musique_no_context  # noqa: E402
import plot_musique  # noqa: E402


RECEIPT = {"receipt": True, "selection_file_sha256": "selection"}


def _selection() -> dict:
    case = {
        "id": "2hop__fixture",
        "hop_count": 2,
        "question": "Question?",
        "answer": "answer",
        "answer_aliases": ["alias"],
        "context_sha256": "context",
        "prefix_tokens": 3,
        "prefix_token_sha256": "prefix",
        "query_tokens": 2,
        "suffix_tokens": 2,
        "suffix_token_ids": [8, 9],
        "suffix_token_sha256": musique_data.token_ids_sha256([8, 9]),
        "generation_seed": 17,
    }
    return {
        "provenance": {
            "source_model_id": musique_data.SOURCE_MODEL_ID,
            "source_model_revision": musique_data.SOURCE_MODEL_REVISION,
            "target_model_id": musique_data.TARGET_MODEL_ID,
            "target_model_revision": musique_data.TARGET_MODEL_REVISION,
        },
        "policy": {"close_think_token_id": 42},
        "cases": [case],
        "selection_semantic_sha256": "semantic",
    }


def _registry() -> dict:
    return {
        "models": [
            {
                "id": "qwen3-8b",
                "model_id": musique_data.SOURCE_MODEL_ID,
                "revision": musique_data.SOURCE_MODEL_REVISION,
                "loaded": True,
            },
            {
                "id": "qwen3-32b",
                "model_id": musique_data.TARGET_MODEL_ID,
                "revision": musique_data.TARGET_MODEL_REVISION,
                "loaded": True,
            },
        ]
    }


def _prefill(model: str) -> dict:
    return {
        "id": f"{model}-cache",
        "model": model,
        "context_sha256": "context",
        "context_tokens": 3,
        "token_sha256": "prefix",
        "forward_lengths": [3],
        "forward_audit": "model_forward_pre_hook",
        "prefill_ms": 2.0,
    }


def _row(arm: str) -> dict:
    generated = [1, 42, 2, 99]
    decode = {
        "model": "qwen3-8b" if arm == "source_native" else "qwen3-32b",
        "query_tokens": 2,
        "suffix_token_ids": [8, 9],
        "suffix_token_sha256": musique_data.token_ids_sha256([8, 9]),
        "target_forward_lengths": [2, 1, 1, 1, 1],
        "sampling_policy": {
            "mode": "sample",
            "temperature": musique_data.TEMPERATURE,
            "top_p": musique_data.TOP_P,
            "top_k": musique_data.TOP_K,
            "seed": 17,
        },
        "generation_token_ids": generated,
        "generated_tokens": len(generated) - 1,
        "finish_reason": "eos",
        "decode_ms": 4.0,
    }
    score = musique_data.answer_score("answer", ["answer", "alias"])
    return {
        "id": "2hop__fixture",
        "hop_count": 2,
        "arm": arm,
        "seed": 17,
        "question": "Question?",
        "references": ["answer", "alias"],
        "generation_token_ids": generated,
        "parse": {
            "parse_ok": True,
            "parse_failure": None,
            "reasoning_token_ids": [1],
            "final_token_ids": [2],
            "final_text": "answer",
        },
        "score": score,
        "finish_reason": "eos",
        "eos": True,
        "truncated": False,
        "decode": decode,
        "arm_prefill_ms": 2.0,
        "transfer_ms": 0.0,
        "receiver_first_token_ms": 1.0,
        "full_first_token_ms": 3.0,
        "full_answer_ms": 6.0,
    }


def _artifact() -> dict:
    rows = [_row("source_native"), _row("target_native")]
    return {
        "status": "complete",
        "evaluable": True,
        "provenance": {
            "schema": "onetriangle.musique-probe.v1",
            "phase": "native",
            "selection_receipt": RECEIPT,
            "selection_file_sha256": "selection",
            "selection_semantic_sha256": "semantic",
            "sampling": {
                "temperature": musique_data.TEMPERATURE,
                "top_p": musique_data.TOP_P,
                "top_k": musique_data.TOP_K,
                "max_new_tokens": musique_data.RESPONSE_BUDGET,
            },
            "model_registry": _registry(),
        },
        "coverage": {
            "expected": 2,
            "observed": 2,
            "unique_observed": 2,
            "missing": [],
            "extra": [],
            "duplicates": 0,
            "complete": True,
        },
        "preparations": [
            {
                "id": "2hop__fixture",
                "source_prefill": _prefill("qwen3-8b"),
                "target_prefill": _prefill("qwen3-32b"),
            }
        ],
        "rows": rows,
    }


def test_validator_rejects_partial_native_coverage() -> None:
    artifact = _artifact()
    artifact["rows"].pop()
    with pytest.raises(AssertionError, match="coverage mismatch"):
        plot_musique._validate_artifact(artifact, _selection(), RECEIPT, "native")


def test_validator_rejects_tampered_stored_score() -> None:
    artifact = _artifact()
    artifact["rows"][0]["score"]["f1"] = 0.0
    with pytest.raises(AssertionError, match="stored MuSiQue F1"):
        plot_musique._validate_artifact(artifact, _selection(), RECEIPT, "native")


def test_validator_rejects_sampling_or_suffix_drift() -> None:
    artifact = _artifact()
    artifact["rows"][0]["decode"]["sampling_policy"]["seed"] = 18
    with pytest.raises(AssertionError, match="sampling policy"):
        plot_musique._validate_artifact(artifact, _selection(), RECEIPT, "native")
    artifact = _artifact()
    artifact["rows"][0]["decode"]["suffix_token_ids"] = [9, 8]
    with pytest.raises(AssertionError, match="suffix evidence"):
        plot_musique._validate_artifact(artifact, _selection(), RECEIPT, "native")


def test_stratified_bootstrap_is_deterministic() -> None:
    cases = [
        {
            "hop_count": hop,
            "source_f1": 0.1 * index,
            "target_f1": 0.2 * index,
            "mapped_f1": 0.15 * index,
        }
        for hop in (2, 3, 4)
        for index in (1, 2)
    ]
    first = plot_musique._paired_bootstrap(cases, "target_f1", "source_f1")
    second = plot_musique._paired_bootstrap(cases, "target_f1", "source_f1")
    assert first == second
    assert first[0] <= first[1]


def test_no_context_validator_requires_zero_source_telemetry() -> None:
    manifest, receipt = musique_no_context.validate_frozen_files(
        DATA / "musique-no-context-manifest.json",
        DATA / "musique-no-context-receipt.json",
    )
    artifact = {
        "status": "complete",
        "evaluable": True,
        "provenance": {
            "schema": "onetriangle.musique-no-context-run.v1",
            "manifest": {"sha256": musique_no_context.EXPECTED_MANIFEST_FILE_SHA256},
            "receipt": {"sha256": musique_no_context.EXPECTED_RECEIPT_FILE_SHA256},
            "receipt_contents": receipt,
            "sampling": {
                "temperature": musique_data.TEMPERATURE,
                "top_p": musique_data.TOP_P,
                "top_k": musique_data.TOP_K,
                "max_new_tokens": musique_data.RESPONSE_BUDGET,
            },
            "registry": _registry(),
            "tokenizer": {"vocab_sha256": musique_data.TOKENIZER_VOCAB_SHA256},
            "source_telemetry_delta": {"forward_calls": 1},
        },
        "preparations": [],
        "rows": [],
    }
    with pytest.raises(AssertionError, match="source model telemetry"):
        plot_musique._validate_control_artifact(artifact, manifest, receipt)


def _complete_control_artifact(manifest: dict, receipt: dict) -> dict:
    rows = []
    preparations = []
    for case in manifest["cases"]:
        prefill = {
            "id": f"cache-{case['id']}",
            "model": "qwen3-32b",
            "context_sha256": case["context_sha256"],
            "context_tokens": case["prefix_tokens"],
            "token_sha256": case["prefix_token_sha256"],
            "forward_lengths": [case["prefix_tokens"]],
            "forward_audit": "model_forward_pre_hook",
            "prefill_ms": 2.0,
        }
        preparations.append({"id": case["id"], "target_prefill": prefill})
        generated = [1, manifest["policy"]["close_think_token_id"], 2, 99]
        references = [case["answer"], *case["answer_aliases"]]
        score = musique_data.answer_score(case["answer"], references)
        decode = {
            "model": "qwen3-32b",
            "query_tokens": case["query_tokens"],
            "suffix_token_ids": case["suffix_token_ids"],
            "suffix_token_sha256": case["suffix_token_sha256"],
            "target_forward_lengths": [case["suffix_tokens"], 1, 1, 1, 1],
            "sampling_policy": {
                "mode": "sample",
                "temperature": musique_data.TEMPERATURE,
                "top_p": musique_data.TOP_P,
                "top_k": musique_data.TOP_K,
                "seed": case["generation_seed"],
            },
            "generation_token_ids": generated,
            "generated_tokens": len(generated) - 1,
            "finish_reason": "eos",
            "decode_ms": 4.0,
        }
        rows.append(
            {
                "id": case["id"],
                "hop_count": case["hop_count"],
                "arm": musique_no_context.CONTROL_ARM,
                "seed": case["generation_seed"],
                "question": case["question"],
                "references": references,
                "generation_token_ids": generated,
                "parse": {
                    "parse_ok": True,
                    "parse_failure": None,
                    "reasoning_token_ids": [1],
                    "final_token_ids": [2],
                    "final_text": case["answer"],
                },
                "score": score,
                "finish_reason": "eos",
                "eos": True,
                "truncated": False,
                "decode": decode,
                "prefill_ms": 2.0,
                "receiver_first_token_ms": 1.0,
                "full_first_token_ms": 3.0,
                "full_answer_ms": 6.0,
            }
        )
    by_hop = {}
    for hop in (2, 3, 4):
        count = sum(row["hop_count"] == hop for row in rows)
        by_hop[str(hop)] = {
            "rows": count,
            "mean_f1": 1.0,
            "mean_em": 1.0,
        }
    return {
        "status": "complete",
        "evaluable": True,
        "provenance": {
            "schema": "onetriangle.musique-no-context-run.v1",
            "manifest": {"sha256": musique_no_context.EXPECTED_MANIFEST_FILE_SHA256},
            "receipt": {"sha256": musique_no_context.EXPECTED_RECEIPT_FILE_SHA256},
            "receipt_contents": receipt,
            "sampling": {
                "temperature": musique_data.TEMPERATURE,
                "top_p": musique_data.TOP_P,
                "top_k": musique_data.TOP_K,
                "max_new_tokens": musique_data.RESPONSE_BUDGET,
            },
            "registry": _registry(),
            "tokenizer": {"vocab_sha256": musique_data.TOKENIZER_VOCAB_SHA256},
            "source_telemetry_delta": {"forward_calls": 0, "prefill_tokens": 0},
        },
        "coverage": {
            "expected": 64,
            "observed": 64,
            "unique_observed": 64,
            "missing": [],
            "extra": [],
            "duplicates": 0,
            "complete": True,
        },
        "summary": {
            "rows": 64,
            "mean_f1": 1.0,
            "mean_em": 1.0,
            "parse_failures": 0,
            "by_hop": by_hop,
        },
        "rows": rows,
        "preparations": preparations,
    }


def test_no_context_validator_accepts_complete_frozen_pairing_and_rejects_tampering() -> (
    None
):
    manifest, receipt = musique_no_context.validate_frozen_files(
        DATA / "musique-no-context-manifest.json",
        DATA / "musique-no-context-receipt.json",
    )
    artifact = _complete_control_artifact(manifest, receipt)
    assert (
        len(plot_musique._validate_control_artifact(artifact, manifest, receipt)) == 64
    )
    artifact["rows"][0]["score"]["f1"] = 0.0
    with pytest.raises(AssertionError, match="stored MuSiQue F1"):
        plot_musique._validate_control_artifact(artifact, manifest, receipt)
