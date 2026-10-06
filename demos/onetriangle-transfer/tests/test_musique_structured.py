from __future__ import annotations

import copy
import json
from pathlib import Path
import sys

import pytest


DEMO = Path(__file__).parents[1]
ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(DEMO))

import musique_data  # noqa: E402
import musique_structured as structured  # noqa: E402


BASE = ROOT / "results/onetriangle-qwen-generalization-20261004"
MANIFEST = BASE / "data/musique-structured-selection.json"


class FakeTokenizer:
    eos_token_id = 0
    all_special_ids = [0, 98, 99]

    def __init__(self, decoded: dict[tuple[int, ...], str]):
        self.decoded = decoded

    def decode(self, ids, skip_special_tokens=True):
        del skip_special_tokens
        return self.decoded.get(tuple(ids), "")


def native_artifact_fixture(manifest):
    decoded = {}
    rows = []
    preparations = []
    close_id = manifest["policy"]["close_think_token_id"]
    tokenizer = FakeTokenizer(decoded)
    for index, case in enumerate(manifest["cases"]):
        prepared = {}
        for arm_index, arm in enumerate(structured.NATIVE_ARMS):
            model = "qwen3-8b" if arm == "source_native" else "qwen3-32b"
            cache_id = f"{case['id']}:{arm}"
            prefill = {
                "id": cache_id,
                "model": model,
                "context_tokens": case["prefix_tokens"],
                "forward_lengths": [case["prefix_tokens"]],
                "forward_audit": "model_forward_pre_hook",
                "context_sha256": case["context_sha256"],
                "token_sha256": case["prefix_token_sha256"],
                "prefill_ms": 1.0,
            }
            prepared[arm] = prefill
            answer_token = 1000 + index * 2 + arm_index
            answer = "wrong" if arm == "source_native" else case["answer"]
            decoded[(answer_token,)] = (
                f"<final_answer>{answer}</final_answer>"
            )
            generated = [close_id, answer_token, 0]
            decode = {
                "id": cache_id,
                "model": model,
                "text": f"raw:{answer}",
                "generation_token_ids": generated,
                "generated_tokens": 2,
                "finish_reason": "eos",
                "query_tokens": case["query_tokens"],
                "suffix_token_ids": case["suffix_token_ids"],
                "suffix_token_sha256": case["suffix_token_sha256"],
                "target_forward_tokens": case["suffix_tokens"] + 2,
                "target_forward_lengths": [case["suffix_tokens"], 1, 1],
                "forward_audit": "model_forward_pre_hook",
                "sampling_policy": {
                    "mode": "sample",
                    **structured.SAMPLING,
                    "seed": case["generation_seed"],
                },
            }
            parsed = structured.parse_structured_output(
                generated, close_id, tokenizer
            )
            references = [case["answer"], *case["answer_aliases"]]
            rows.append(
                {
                    "id": case["id"],
                    "hop_count": case["hop_count"],
                    "arm": arm,
                    "seed": case["generation_seed"],
                    "question": case["question"],
                    "references": references,
                    "raw_text": decode["text"],
                    "generation_token_ids": generated,
                    "parse": parsed,
                    "score": musique_data.answer_score(
                        parsed["final_text"], references
                    ),
                    "decode": decode,
                }
            )
        preparations.append(
            {"id": case["id"], "phase": "native", "prepared": prepared}
        )
    artifact = {
        "status": "complete",
        "evaluable": True,
        "provenance": {
            "schema": "onetriangle.musique-structured-run.v1",
            "phase": "native",
            "manifest": {"sha256": structured.EXPECTED_MANIFEST_SHA256},
            "receipt": {"sha256": structured.EXPECTED_RECEIPT_SHA256},
            "registry": {
                "models": [
                    {
                        "alias": "qwen3-8b",
                        "model_id": musique_data.SOURCE_MODEL_ID,
                        "revision": musique_data.SOURCE_MODEL_REVISION,
                    },
                    {
                        "alias": "qwen3-32b",
                        "model_id": musique_data.TARGET_MODEL_ID,
                        "revision": musique_data.TARGET_MODEL_REVISION,
                    },
                ]
            },
            "tokenizer": {
                "model_id": musique_data.SOURCE_MODEL_ID,
                "revision": musique_data.SOURCE_MODEL_REVISION,
                "vocab_sha256": musique_data.TOKENIZER_VOCAB_SHA256,
            },
            "sampling": {**structured.SAMPLING, "max_new_tokens": 4096},
            "runner_normalized_sha256": structured._normalized_source(
                Path(structured.__file__)
            )["normalized_sha256"],
        },
        "rows": rows,
        "preparations": preparations,
    }
    return artifact, tokenizer


def test_structured_parser_accepts_one_exact_field_after_one_close() -> None:
    tokenizer = FakeTokenizer(
        {(1,): "private reasoning", (2,): " <final_answer>Paris</final_answer> \n"}
    )
    parsed = structured.parse_structured_output([1, 99, 2, 0], 99, tokenizer)
    assert parsed["parse_ok"] is True
    assert parsed["final_text"] == "Paris"


@pytest.mark.parametrize(
    ("ids", "payload", "reason"),
    [
        ([1, 2], "<final_answer>x</final_answer>", "missing_closing_think"),
        ([99, 2, 99], "<final_answer>x</final_answer>", "duplicate_closing_think"),
        ([99, 2], "answer", "missing_final_answer_tag"),
        (
            [99, 2],
            "<final_answer>x</final_answer><final_answer>y</final_answer>",
            "duplicate_final_answer_tag",
        ),
        ([99, 2], "prefix <final_answer>x</final_answer>", "text_outside_final_answer_tag"),
        ([99, 2], "<final_answer> </final_answer>", "empty_final_answer"),
        ([99, 2, 98], "<final_answer>x</final_answer>", "special_token_after_closing_think"),
    ],
)
def test_structured_parser_fails_closed(ids, payload, reason) -> None:
    tokenizer = FakeTokenizer({(1,): "reason", (2,): payload})
    parsed = structured.parse_structured_output(ids, 99, tokenizer)
    assert parsed == {
        "parse_ok": False,
        "parse_failure": reason,
        "reasoning_token_ids": [],
        "final_token_ids": [],
        "reasoning": "",
        "tagged_text": "",
        "final_text": "",
    }


def test_frozen_selection_is_disjoint_stratified_and_ranked() -> None:
    manifest = json.loads(MANIFEST.read_text())
    structured.validate_selection(manifest)
    parent = json.loads((BASE / "data/musique-selection.json").read_text())
    selected = {case["id"] for case in manifest["cases"]}
    assert not selected & {case["id"] for case in parent["cases"]}
    assert [case["id"] for case in manifest["calibration"]] == list(
        structured.CALIBRATION_IDS
    )
    for hop, count in structured.SELECTION_BY_HOP.items():
        eligible = sorted(
            (
                item
                for item in manifest["eligibility"]
                if item["eligible"] and item["hop_count"] == hop
            ),
            key=lambda item: item["selection_rank"],
        )
        assert {case["id"] for case in manifest["cases"] if case["hop_count"] == hop} == {
            item["id"] for item in eligible[:count]
        }
    assert manifest["policy"]["no_context_control"]["prefix_tokens"] == 7
    assert max(case["runtime_tokens"] for case in manifest["cases"]) <= 16384


def test_frozen_manifest_receipt_and_current_runner_match() -> None:
    structured.validate_frozen_files(
        MANIFEST, BASE / "data/musique-structured-receipt.json"
    )


def test_selection_mutation_is_rejected() -> None:
    manifest = json.loads(MANIFEST.read_text())
    changed = copy.deepcopy(manifest)
    changed["cases"][0]["question"] += " altered"
    with pytest.raises(AssertionError, match="query changed"):
        structured.validate_selection(changed)
    changed = copy.deepcopy(manifest)
    changed["selection_semantic_sha256"] = "0" * 64
    with pytest.raises(AssertionError, match="semantic digest"):
        structured.validate_selection(changed)


def test_coverage_requires_exact_case_arm_keys() -> None:
    cases = [{"id": "a"}, {"id": "b"}]
    rows = [
        {"id": case["id"], "arm": arm}
        for case in cases
        for arm in structured.NATIVE_ARMS
    ]
    assert structured.coverage(rows, cases, structured.NATIVE_ARMS)["complete"]
    rows[-1] = rows[0]
    report = structured.coverage(rows, cases, structured.NATIVE_ARMS)
    assert report["complete"] is False
    assert report["duplicates"] == 1


def test_native_gate_recomputes_raw_tokens_and_all_runtime_evidence() -> None:
    manifest = json.loads(MANIFEST.read_text())
    artifact, tokenizer = native_artifact_fixture(manifest)
    summary = structured.validate_native_gate(artifact, manifest, tokenizer)
    assert summary["native_gate"]["passes"] is True

    mutations = []
    changed = copy.deepcopy(artifact)
    changed["provenance"]["phase"] = "mapped-v4"
    mutations.append(changed)
    changed = copy.deepcopy(artifact)
    changed["provenance"]["runner_normalized_sha256"] = "0" * 64
    mutations.append(changed)
    changed = copy.deepcopy(artifact)
    changed["rows"][0]["seed"] += 1
    mutations.append(changed)
    changed = copy.deepcopy(artifact)
    changed["rows"][0]["generation_token_ids"][1] += 10000
    mutations.append(changed)
    changed = copy.deepcopy(artifact)
    changed["preparations"][0]["prepared"]["source_native"][
        "forward_lengths"
    ] = []
    mutations.append(changed)
    for mutation in mutations:
        with pytest.raises(AssertionError):
            structured.validate_native_gate(mutation, manifest, tokenizer)


def test_mapped_authorization_pins_reviewed_native_bytes_and_v4(tmp_path: Path) -> None:
    native = tmp_path / "native.json"
    native.write_text("{}\n")
    authorization = {
        "schema": "onetriangle.musique-structured-mapped-authorization.v1",
        "status": "reviewed",
        "review": {
            "reviewer_role": "completion_architect",
            "reviewed_at": "2026-10-05T00:00:00Z",
        },
        "manifest_sha256": structured.EXPECTED_MANIFEST_SHA256,
        "receipt_sha256": structured.EXPECTED_RECEIPT_SHA256,
        "native_artifact_sha256": musique_data.file_metadata(native)["sha256"],
        "allowed_mapper_sha256": musique_data.MAPPER_SHA256,
        "allowed_phase": "mapped-v4",
    }
    path = tmp_path / "authorization.json"
    path.write_text(json.dumps(authorization))
    assert structured.validate_mapped_authorization(path, native) == authorization
    authorization["allowed_mapper_sha256"] = "caller-chosen"
    path.write_text(json.dumps(authorization))
    with pytest.raises(AssertionError, match="authorization pins"):
        structured.validate_mapped_authorization(path, native)


def test_phase_endpoints_are_explicit_and_fixed() -> None:
    structured.validate_phase_base_url("native", "http://127.0.0.1:8776")
    structured.validate_phase_base_url("no-context", "http://127.0.0.1:8777/")
    with pytest.raises(AssertionError, match="requires"):
        structured.validate_phase_base_url("native", "http://127.0.0.1:8777")
    with pytest.raises(AssertionError, match="requires"):
        structured.validate_phase_base_url("no-context", "http://127.0.0.1:8776")


def test_normalized_source_receipt_detects_non_pin_change(tmp_path: Path) -> None:
    source = Path(structured.__file__)
    changed = tmp_path / "musique_structured.py"
    changed.write_text(source.read_text() + "\n# mutation\n")
    assert structured._normalized_source(source) != structured._normalized_source(changed)


def test_structured_score_uses_official_answer_helper() -> None:
    score = musique_data.answer_score("The 11,900", ["11,900"])
    assert score["f1"] == 1.0
    assert score["em"] == 1.0
