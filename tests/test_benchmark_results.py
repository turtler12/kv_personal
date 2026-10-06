from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).parents[1]
DEMO = ROOT / "demos" / "onetriangle-transfer"
sys.path.insert(0, str(DEMO))


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


benchmark = _load("onetriangle_benchmark", DEMO / "benchmark.py")
plot_results = _load("onetriangle_plot_results", DEMO / "plot_results.py")


def _decode(text="answer", *, eos=True):
    ids = [9, 2] if eos else [9, 8]
    return {
        "text": text,
        "finish_reason": "eos" if eos else "length",
        "generation_token_ids": ids,
        "generated_tokens": 1 if eos else 2,
        "target_forward_lengths": [7, 1],
        "target_forward_tokens": 8,
        "forward_audit": "model_forward_pre_hook",
    }


def test_forward_evidence_and_mapper_pin_fail_closed() -> None:
    benchmark.require_prefill_evidence(
        {
            "context_tokens": 12,
            "forward_lengths": [12],
            "forward_audit": "model_forward_pre_hook",
        }
    )
    benchmark.require_decode_evidence(_decode())
    transfer = {
        "mode": "mapped",
        "forward_audit": "model_forward_pre_hook",
        "target_prefill_tokens": 0,
        "target_forward_lengths": [],
        "mapper": {
            "sha256": "abc",
            "metadata": {
                "source_model_id": "Qwen/Qwen3-8B",
                "source_revision": "b968826d9c46dd6066d109eabc6255188de91218",
                "target_model_id": "Qwen/Qwen3-32B",
                "target_revision": "9216db5781bf21249d130ec9da846c4624c16137",
            },
        },
    }
    assert benchmark.require_mapped_transfer(transfer) == "abc"
    benchmark.require_zero_forward_transfer(
        {
            "forward_audit": "model_forward_pre_hook",
            "target_prefill_tokens": 0,
            "target_forward_lengths": [],
        }
    )
    with pytest.raises(AssertionError, match="changed"):
        benchmark.require_mapped_transfer(transfer, "different")
    bad = _decode()
    bad["target_forward_lengths"] = [7, 2]
    with pytest.raises(AssertionError, match="forward lengths"):
        benchmark.require_decode_evidence(bad)


def test_summary_uses_deterministic_document_cluster_intervals() -> None:
    rows = []
    for document, passed in (("a", True), ("b", False), ("c", True)):
        for question in range(4):
            rows.append(
                {
                    "experiment": "quality",
                    "document_id": document,
                    "question_index": question,
                    "category": f"c{question}",
                    "arm": "mapped",
                    "correct": passed,
                    "strict_correct": passed,
                    "decode": {"finish_reason": "eos"},
                    "full_first_token_ms": 1.0,
                }
            )
    first = benchmark.summarize(rows, confidence=True)["quality"][0]
    second = benchmark.summarize(rows, confidence=True)["quality"][0]
    assert first == second
    assert first["document_clusters"] == 3
    assert first["confidence_method"] == "document-cluster bootstrap"
    assert first["confidence_low"] <= first["accuracy"] <= first["confidence_high"]


def test_negative_control_polarity_and_whitespace_metric_are_explicit() -> None:
    decode = _decode(" answer\n")
    assert benchmark.correct_answer(decode, "answer")
    assert not benchmark.strict_answer(decode, "answer")
    assert benchmark.negative_control_result(decode, "answer") == {
        "correct": False,
        "answered_gold": True,
    }


def test_registry_validation_rejects_wrong_server_revision() -> None:
    registry = {
        "models": [
            {
                "alias": "qwen3-8b",
                "model_id": "Qwen/Qwen3-8B",
                "revision": "wrong",
            },
            {
                "alias": "qwen3-32b",
                "model_id": "Qwen/Qwen3-32B",
                "revision": "9216db5781bf21249d130ec9da846c4624c16137",
            },
        ]
    }
    with pytest.raises(AssertionError, match="registry"):
        benchmark.validate_registry(registry)


def test_failure_is_persisted_and_publisher_refuses_partial(
    monkeypatch, tmp_path: Path
) -> None:
    def fail(_args):
        raise RuntimeError("gpu failed")

    monkeypatch.setattr(benchmark, "_run", fail)
    args = SimpleNamespace(output=str(tmp_path))
    with pytest.raises(RuntimeError, match="gpu failed"):
        benchmark.run(args)
    artifact = __import__("json").loads((tmp_path / "benchmark.json").read_text())
    assert artifact["status"] == "failed"
    assert "gpu failed" in (tmp_path / "benchmark-rows.jsonl").read_text()
    with pytest.raises(ValueError, match="refusing to publish"):
        plot_results.run(tmp_path)


def test_plot_labels_dataset_and_refuses_cross_mapper_composition() -> None:
    assert (
        plot_results.dataset_label(
            {"dataset_schema": "onetriangle.synthetic-operational-qa.v4"}
        )
        == "V4"
    )
    assert plot_results.dataset_label({"dataset_sha256": "abcdef0123456789"}) == (
        "dataset abcdef012345"
    )
    assert plot_results.dataset_label(
        {
            "dataset_sha256": "5400c0290bbf727e547c3c8d4a138158034eb3a38dc6bad2c2b5e9b24d80ba71"
        }
    ) == "V3"
    assert plot_results.completed_date({"completed": 0}) == "1970-01-01 UTC"
    plot_results.require_matching_mapper(
        {"mapper_sha256": "v3"}, {"provenance": {"mapper_sha256": "v3"}}
    )
    with pytest.raises(ValueError, match="different mapper"):
        plot_results.require_matching_mapper(
            {"mapper_sha256": "v4"}, {"provenance": {"mapper_sha256": "v3"}}
        )


def test_category_labels_are_short_and_unknown_categories_remain_readable() -> None:
    assert plot_results.category_label("exact_identifier_copy") == "Identifier"
    assert plot_results.category_label("service_owner_lookup") == "Owner"
    assert plot_results.category_label("two_hop_route_to_runbook") == (
        "Route → runbook"
    )
    assert plot_results.category_label("grounded_capacity_arithmetic") == (
        "Capacity addition"
    )
    assert plot_results.category_label("new_task") == "New Task"
