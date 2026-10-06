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
import musique_no_context as control  # noqa: E402


DATA = ROOT / "results/onetriangle-qwen-generalization-20261004/data"


def _parent() -> dict:
    return json.loads((DATA / "musique-selection.json").read_text())


def _tokenizer_from_parent(selection: dict):
    records = {musique_data.prefix_wire(control.CONTROL_CONTEXT): [701, 702, 703]}
    for case in selection["cases"]:
        records[case["query"]] = case["query_token_ids"]
        records[musique_data.thinking_suffix_wire(case["query"])] = case[
            "suffix_token_ids"
        ]
    return lambda text: list(records[text])


def _manifest() -> dict:
    selection = _parent()
    return control.freeze_manifest(
        selection,
        musique_data.file_metadata(DATA / "musique-selection.json"),
        musique_data.file_metadata(DATA / "musique-selection-receipt.json"),
        _tokenizer_from_parent(selection),
    )


def test_freeze_changes_only_context_and_preserves_frozen_case_contract() -> None:
    selection = _parent()
    manifest = _manifest()
    control.validate_manifest(manifest, _tokenizer_from_parent(selection))
    parent = {case["id"]: case for case in selection["cases"]}
    assert len(manifest["cases"]) == 64
    for case in manifest["cases"]:
        source = parent[case["id"]]
        assert case["context"] == "Answer the question."
        assert case["prefix_token_ids"] == [701, 702, 703]
        for key in (
            "hop_count",
            "question",
            "query",
            "answer",
            "answer_aliases",
            "generation_seed",
            "query_token_ids",
            "suffix_token_ids",
        ):
            assert case[key] == source[key]
        serialized_prefix = json.dumps(
            {
                "context": case["context"],
                "prefix_token_ids": case["prefix_token_ids"],
            }
        )
        assert source["answer"] not in serialized_prefix
        assert source["question"] not in serialized_prefix
        assert "paragraphs" not in case


def test_manifest_validation_rejects_context_suffix_and_parent_tampering() -> None:
    for mutation, message in (
        (
            lambda value: value["cases"][0].update(context="changed"),
            "literal changed",
        ),
        (
            lambda value: value["cases"][0]["suffix_token_ids"].append(1),
            "suffix token record changed",
        ),
        (
            lambda value: value["provenance"]["parent_selection"].update(
                sha256="0" * 64
            ),
            "parent selection changed",
        ),
    ):
        manifest = _manifest()
        mutation(manifest)
        with pytest.raises(AssertionError, match=message):
            control.validate_manifest(manifest)


class _Tokenizer:
    eos_token_id = 99

    @staticmethod
    def decode(ids, skip_special_tokens=True):
        del skip_special_tokens
        return "answer" if ids == [2] else "reasoning"


class _Client:
    def __init__(self, case):
        self.case = case
        self.calls = []

    def prefill(self, model, context):
        self.calls.append(("prefill", model, context))
        return {
            "id": "cache",
            "context_sha256": self.case["context_sha256"],
            "context_tokens": self.case["prefix_tokens"],
            "token_sha256": self.case["prefix_token_sha256"],
            "prefill_ms": 4.0,
            "forward_audit": "model_forward_pre_hook",
            "forward_lengths": [self.case["prefix_tokens"]],
        }

    def decode(self, cache, query, **options):
        self.calls.append(("decode", cache["id"], query, options))
        generated = [1, 42, 2, 99]
        lengths = [self.case["suffix_tokens"], 1, 1, 1]
        return {
            "text": "raw",
            "generation_token_ids": generated,
            "finish_reason": "eos",
            "query_tokens": self.case["query_tokens"],
            "suffix_token_ids": self.case["suffix_token_ids"],
            "suffix_token_sha256": self.case["suffix_token_sha256"],
            "sampling_policy": {
                "mode": "sample",
                "temperature": 0.6,
                "top_p": 0.95,
                "top_k": 20,
                "seed": self.case["generation_seed"],
            },
            "forward_audit": "model_forward_pre_hook",
            "target_forward_lengths": lengths,
            "target_forward_tokens": sum(lengths),
            "generated_tokens": 3,
            "first_token_ms": 5.0,
            "decode_ms": 9.0,
        }

    def delete(self, cache):
        self.calls.append(("delete", cache["id"]))


def test_case_runner_calls_only_target_and_retains_raw_evidence() -> None:
    case = copy.deepcopy(_manifest()["cases"][0])
    case["answer"] = "answer"
    case["answer_aliases"] = []
    client = _Client(case)
    preparation, row = control._run_case(client, case, _Tokenizer(), 42)
    assert client.calls[0] == (
        "prefill",
        "qwen3-32b",
        "Answer the question.",
    )
    assert all("qwen3-8b" not in repr(call) for call in client.calls)
    assert client.calls[-1] == ("delete", "cache")
    assert preparation["target_prefill"]["forward_lengths"] == [
        case["prefix_tokens"]
    ]
    assert row["parse"]["final_text"] == "answer"
    assert row["score"]["f1"] == 1.0
    assert row["decode"]["generation_token_ids"] == [1, 42, 2, 99]
    assert row["full_first_token_ms"] == 9.0
    assert row["full_answer_ms"] == 13.0


def test_source_telemetry_and_coverage_fail_closed() -> None:
    health = {
        "telemetry": {
            "qwen3-8b": {
                "prefill_tokens": 7,
                "transfer_native_tokens": 0,
                "transfer_refresh_tokens": 0,
                "decode_forward_tokens": 11,
            }
        }
    }
    assert not any(control.require_zero_source_delta(health, copy.deepcopy(health)).values())
    changed = copy.deepcopy(health)
    changed["telemetry"]["qwen3-8b"]["prefill_tokens"] += 1
    with pytest.raises(AssertionError, match="source model telemetry changed"):
        control.require_zero_source_delta(health, changed)
    manifest = _manifest()
    rows = [{"id": case["id"]} for case in manifest["cases"]]
    assert control.coverage(rows, manifest)["complete"]
    assert not control.coverage(rows[:-1], manifest)["complete"]
    assert not control.coverage(rows + rows[:1], manifest)["complete"]


def test_frozen_control_manifest_and_receipt_are_pinned() -> None:
    manifest, receipt = control.validate_frozen_files(
        DATA / "musique-no-context-manifest.json",
        DATA / "musique-no-context-receipt.json",
    )
    assert manifest["policy"]["expected_rows"] == 64
    assert receipt["model_outcomes_accessed"] is False


def test_frozen_receipt_rejects_runner_source_mutation(tmp_path: Path) -> None:
    receipt = json.loads((DATA / "musique-no-context-receipt.json").read_text())
    source = Path(control.__file__)
    altered = tmp_path / source.name
    altered.write_text(source.read_text() + "\n# mutation\n")
    with pytest.raises(AssertionError, match="runner source differs"):
        control._require_current_source(receipt, altered)
