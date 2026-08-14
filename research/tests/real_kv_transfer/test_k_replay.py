from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from router.research.real_kv_transfer.k_replay import (
    CandidateReplayRecord,
    ReplayMetrics,
    ReplaySampleRef,
    aggregate_records,
    completed_sample_count,
    main,
    progress_payload,
    run_replay,
    sample_hash,
    select_k,
)


def _record(k: int, index: int, multistep_kl: float, *, split: str = "selection_replay") -> CandidateReplayRecord:
    return CandidateReplayRecord(
        k=k,
        sample=ReplaySampleRef(index, split, f"sample-{index}", f"hash-{index}"),
        metrics=ReplayMetrics(
            next_token_kl=multistep_kl + 0.01,
            next_token_top1_agreement=1.0 if k > 1 else 0.5,
            oracle_forced_checkpoint_kl=(multistep_kl - 0.01, multistep_kl + 0.01),
            continuation_nll=multistep_kl + 1.0,
            continuation_perplexity=2.0 + multistep_kl,
            attention_cosine=0.90 + 0.01 * k,
            mapping_time_s=0.001 * k,
            common_prefix_token_agreement=0.95,
            multistep_kl=multistep_kl,
        ),
    )


def test_aggregate_records_includes_required_metrics_and_paired_baseline() -> None:
    records = [
        _record(1, 0, 0.50),
        _record(1, 1, 0.70),
        _record(2, 0, 0.40),
        _record(2, 1, 0.60),
        _record(4, 0, 0.39),
        _record(4, 1, 0.59),
    ]

    aggregate = aggregate_records(records, baseline_k=1)

    assert aggregate["schema_version"] == "kv-transfer-k-replay/v1"
    assert aggregate["sample_ids"] == [
        {"sample_index": 0, "token_hash": "hash-0"},
        {"sample_index": 1, "token_hash": "hash-1"},
    ]
    by_k = {candidate["k"]: candidate for candidate in aggregate["candidates"]}
    assert by_k[2]["primary_mean"] == pytest.approx(0.50)
    assert by_k[2]["paired_delta_to_baseline_mean"] == pytest.approx(-0.10)
    assert by_k[2]["metrics"]["next_token_kl"]["mean"] == pytest.approx(0.51)
    assert by_k[2]["metrics"]["attention_cosine"]["mean"] == pytest.approx(0.92)
    assert by_k[2]["metrics"]["continuation_perplexity"]["n"] == 2


def test_aggregate_records_preserves_but_does_not_coerce_structured_metrics() -> None:
    records = [_record(1, 0, 0.50).to_dict(), _record(2, 0, 0.40).to_dict()]
    for record in records:
        record["metrics"]["oracle_forced"] = {
            "checkpoints": {"1": {"mean_kl_from_oracle": 0.1}}
        }
        record["metrics"]["structured_sequence"] = [{"value": 0.1}]

    aggregate = aggregate_records(records, baseline_k=1)

    assert records[0]["metrics"]["oracle_forced"]["checkpoints"]["1"] == {
        "mean_kl_from_oracle": 0.1
    }
    for candidate in aggregate["candidates"]:
        assert "oracle_forced" not in candidate["metrics"]
        assert "structured_sequence" not in candidate["metrics"]


def test_selects_smallest_k_within_one_se_of_best_subject_to_constraints() -> None:
    aggregate = {
        "schema_version": "kv-transfer-k-replay/v1",
        "primary_metric": "multistep_kl",
        "candidates": [
            {"k": 1, "primary_mean": 0.60, "primary_standard_error": 0.01, "metrics": {"attention_cosine": {"mean": 0.80}}},
            {"k": 2, "primary_mean": 0.51, "primary_standard_error": 0.02, "metrics": {"attention_cosine": {"mean": 0.91}}},
            {"k": 4, "primary_mean": 0.50, "primary_standard_error": 0.03, "metrics": {"attention_cosine": {"mean": 0.92}}},
        ],
    }

    selection = select_k(aggregate, constraints={"attention_cosine_min": 0.90})

    assert selection["best_k"] == 4
    assert selection["selected_k"] == 2
    assert selection["one_se_threshold"] == pytest.approx(0.53)


def test_rejects_final_test_leakage_and_misaligned_samples() -> None:
    with pytest.raises(ValueError, match="final-test"):
        aggregate_records([_record(1, 0, 0.1, split="final_test")], baseline_k=1)

    bad = [_record(1, 0, 0.1).to_dict(), _record(2, 0, 0.1).to_dict()]
    bad[1]["sample"]["token_hash"] = "other"
    with pytest.raises(ValueError, match="not aligned"):
        aggregate_records(bad, baseline_k=1)


def test_progress_resume_and_runner_write_durable_json(tmp_path: Path) -> None:
    output = tmp_path / "replay.json"
    samples: list[dict[str, Any]] = [
        {"exact_id": "sample-0", "token_ids": [1, 2], "token_hash": "hash-0"},
        {"exact_id": "sample-1", "token_ids": [3, 4], "token_hash": "hash-1"},
    ]
    calls: list[tuple[int, str]] = []

    def evaluator(k: int, sample: Mapping[str, Any]) -> dict[str, Any]:
        calls.append((k, str(sample["exact_id"])))
        offset = 0.0 if sample["exact_id"] == "sample-0" else 0.1
        value = {1: 0.6, 2: 0.5}[k] + offset
        return {
            "next_token_kl": value,
            "next_token_top1_agreement": 1.0,
            "oracle_forced_checkpoint_kl": [value],
            "continuation_nll": value + 1,
            "continuation_perplexity": 3.0,
            "attention_cosine": 0.95,
            "common_prefix_token_agreement": 1.0,
        }

    partial = progress_payload(
        status="in_progress",
        candidate_ks=[1, 2],
        baseline_k=1,
        split="selection_replay",
        completed_samples=1,
        expected_samples=2,
        sample_ids=[
            {"sample_index": 0, "exact_id": "sample-0", "token_hash": "hash-0"},
            {"sample_index": 1, "exact_id": "sample-1", "token_hash": "hash-1"},
        ],
        records=[
            _record(1, 0, 0.6).to_dict(),
            _record(2, 0, 0.5).to_dict(),
        ],
    )
    output.write_text(json.dumps(partial), encoding="utf-8")
    assert completed_sample_count(partial) == 1

    result = run_replay(samples, [1, 2], 1, output, evaluator)

    assert calls == [(1, "sample-1"), (2, "sample-1")]
    assert result["status"] == "complete"
    assert result["selection"]["selected_k"] == 2
    assert output.with_name("replay.json.sha256").exists()
    saved = json.loads(output.read_text(encoding="utf-8"))
    assert saved["aggregate"]["sample_count"] == 2


def test_run_replay_ignores_empty_optional_checkpoint_metric(tmp_path: Path) -> None:
    samples = [{"exact_id": "validation-0", "token_hash": "hash-0"}]

    def evaluator(k: int, sample: Mapping[str, Any]) -> ReplayMetrics:
        return ReplayMetrics(
            next_token_kl=float(k),
            next_token_top1_agreement=1.0,
            oracle_forced_checkpoint_kl=(),
            multistep_kl=float(k),
        )

    result = run_replay(
        samples,
        (1, 2),
        2,
        tmp_path / "replay.json",
        evaluator,
        split="diagnostic_validation",
    )

    assert result["selection"]["selected_k"] == 1
    assert (
        "oracle_forced_checkpoint_kl"
        not in result["aggregate"]["candidates"][0]["metrics"]
    )


def test_complete_resume_is_idempotent_without_evaluator_calls(tmp_path: Path) -> None:
    output = tmp_path / "replay.json"
    samples = [
        {"exact_id": "sample-0", "token_ids": [1, 2], "token_hash": "hash-0"},
        {"exact_id": "sample-1", "token_ids": [3, 4], "token_hash": "hash-1"},
    ]

    first = run_replay(
        samples,
        [1, 2],
        1,
        output,
        lambda k, sample: {
            "next_token_kl": 0.7 if k == 1 else 0.5,
            "next_token_top1_agreement": 1.0,
            "oracle_forced_checkpoint_kl": [0.7 if k == 1 else 0.5],
        },
    )

    def fail_evaluator(k: int, sample: Mapping[str, Any]) -> dict[str, Any]:
        raise AssertionError("complete resume should not call evaluator")

    second = run_replay(samples, [1, 2], 1, output, fail_evaluator)

    assert second == first
    assert second["candidate_ks"] == [1, 2]
    assert second["completed_samples"] == 2
    assert second["expected_samples"] == 2
    assert second["sample_ids"] == [
        {"sample_index": 0, "exact_id": "sample-0", "token_hash": "hash-0"},
        {"sample_index": 1, "exact_id": "sample-1", "token_hash": "hash-1"},
    ]


def test_resume_rejects_config_and_sample_mismatches(tmp_path: Path) -> None:
    output = tmp_path / "replay.json"
    samples = [{"exact_id": "sample-0", "token_ids": [1, 2], "token_hash": "hash-0"}]
    run_replay(
        samples,
        [1, 2],
        1,
        output,
        lambda k, sample: {
            "next_token_kl": 0.7 if k == 1 else 0.5,
            "next_token_top1_agreement": 1.0,
            "oracle_forced_checkpoint_kl": [0.7 if k == 1 else 0.5],
        },
    )

    with pytest.raises(ValueError, match="incompatible-resume: candidate_ks mismatch"):
        run_replay(samples, [2, 1], 1, output, lambda k, sample: {})
    with pytest.raises(ValueError, match="incompatible-resume: baseline_k mismatch"):
        run_replay(samples, [1, 2], 2, output, lambda k, sample: {})
    with pytest.raises(ValueError, match="incompatible-resume: split mismatch"):
        run_replay(samples, [1, 2], 1, output, lambda k, sample: {}, split="other")
    changed_samples = [{"exact_id": "sample-0", "token_ids": [1, 2], "token_hash": "changed"}]
    with pytest.raises(ValueError, match="incompatible-resume: sample identity/hash mismatch"):
        run_replay(changed_samples, [1, 2], 1, output, lambda k, sample: {})


def test_partial_resume_rejects_bad_record_count_and_order(tmp_path: Path) -> None:
    output = tmp_path / "replay.json"
    sample_ids = [
        {"sample_index": 0, "exact_id": "sample-0", "token_hash": "hash-0"},
        {"sample_index": 1, "exact_id": "sample-1", "token_hash": "hash-1"},
    ]
    partial = progress_payload(
        status="in_progress",
        candidate_ks=[1, 2],
        baseline_k=1,
        split="selection_replay",
        completed_samples=1,
        expected_samples=2,
        sample_ids=sample_ids,
        records=[_record(1, 0, 0.6).to_dict()],
    )
    output.write_text(json.dumps(partial), encoding="utf-8")
    samples = [
        {"exact_id": "sample-0", "token_ids": [1, 2], "token_hash": "hash-0"},
        {"exact_id": "sample-1", "token_ids": [3, 4], "token_hash": "hash-1"},
    ]
    with pytest.raises(ValueError, match="record count"):
        run_replay(samples, [1, 2], 1, output, lambda k, sample: {})

    partial["records"] = [_record(2, 0, 0.5).to_dict(), _record(1, 0, 0.6).to_dict()]
    output.write_text(json.dumps(partial), encoding="utf-8")
    with pytest.raises(ValueError, match="record k/order mismatch"):
        run_replay(samples, [1, 2], 1, output, lambda k, sample: {})


def test_sample_hash_is_deterministic_and_cli_aggregates(tmp_path: Path) -> None:
    assert sample_hash({"b": 2, "a": 1}) == sample_hash({"a": 1, "b": 2})
    records = [_record(1, 0, 0.3).to_dict(), _record(2, 0, 0.2).to_dict()]
    records_path = tmp_path / "records.json"
    output_path = tmp_path / "selection.json"
    records_path.write_text(json.dumps({"records": records}), encoding="utf-8")

    main(["--records", str(records_path), "--output", str(output_path), "--baseline-k", "1"])

    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["selection"]["selected_k"] == 2
