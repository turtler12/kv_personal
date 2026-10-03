from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

import compare_results as subject


def _row(index: int, bucket: str, *, selected: bool, nll_degradation: float = 0.0) -> dict[str, Any]:
    baseline_kl = 0.4
    mapped_kl = 0.2 if selected else baseline_kl
    mapped_nll = 0.01 + nll_degradation if selected else 0.01
    metrics = {
        "native_cached": {"kl": 0.0, "nll_delta": 0.0},
        "mapped_correct_source": {"kl": mapped_kl, "nll_delta": mapped_nll},
        "physical_source_zero": {"kl": 1.0, "nll_delta": 1.0},
        "shuffled_source": {"kl": 1.1, "nll_delta": 1.1},
        "frozen_untrained_mapper": {"kl": 1.2, "nll_delta": 1.2},
    }
    return {
        "case_id": f"{bucket}-{index}",
        "bucket": bucket,
        "target_ids": list(range(64)),
        "native_logits_sha256": f"{index:064x}",
        "parity": {"passed": True},
        "arms": metrics,
    }


def _rows(*, gain: bool = True, nll_degradation: float = 0.0) -> dict[str, list[dict[str, Any]]]:
    baseline, selected = [], []
    for bucket in subject.BUCKETS:
        for index in range(32):
            baseline.append(_row(index, bucket, selected=False))
            selected.append(
                _row(
                    index,
                    bucket,
                    selected=gain,
                    nll_degradation=nll_degradation,
                )
            )
    return {"normalized_depth": baseline, "primary_monotone": selected}


def test_supported_classification_requires_every_relative_gate_in_both_buckets() -> None:
    result = subject.summarize(_rows())
    assert result["classification"] == "SELECTED_LAYER_RECEIVER_QUALITY_SUPPORTED"
    assert all(value["all_gates_passed"] for value in result["buckets"].values())
    assert result["absolute_references_descriptive_only"] is True
    assert all(result[key] is False for key in subject.NON_QUALIFYING)


def test_harmful_tradeoff_requires_kl_success_and_nll_failure() -> None:
    result = subject.summarize(_rows(nll_degradation=0.11))
    assert result["classification"] == "SELECTED_LAYER_HARMFUL_TRADEOFF"
    assert all(bucket["gates"]["mean_kl_gain"] for bucket in result["buckets"].values())
    assert all(not bucket["gates"]["mean_nll_preservation"] for bucket in result["buckets"].values())


def test_no_kl_gain_is_not_supported() -> None:
    result = subject.summarize(_rows(gain=False))
    assert result["classification"] == "SELECTED_LAYER_RECEIVER_QUALITY_NOT_SUPPORTED"


def test_missing_publication_flag_fails_closed() -> None:
    value = dict(subject.NON_QUALIFYING)
    value.pop("winner_selected")
    with pytest.raises(subject.ComparisonError, match="publication flags"):
        subject._nonqualifying(value, "hostile")


def _manifest() -> dict[str, Any]:
    body = {
        "finite": True,
        "tensor_count": 1,
        "tensors": [
            {
                "name": "encoder",
                "shape": [40, 12288, 256],
                "dtype": "torch.float32",
                "device": "cuda",
                "count": 1,
                "finite": True,
                "native_sha256": "a" * 64,
            }
        ],
    }
    return {**body, "manifest_sha256": subject.canonical(body)}


def test_initialization_replay_binds_map_seed_bf16_and_all_layers(tmp_path: Path) -> None:
    label = "primary_monotone"
    mapping = [2,4,6,6,7,7,8,10,10,10,12,13,13,16,17,17,17,17,17,17,
               18,18,18,21,21,21,21,21,21,21,21,21,21,21,21,21,22,22,22,29]
    parameters = [
        {"name": "encoder", "shape": [1], "dtype": "torch.float32",
         "requires_grad": True, "sha256": "b" * 64}
    ]
    precision_rows = [
        {"load_dtype": "torch.bfloat16", "execution_dtype": "torch.float32",
         "load_nonzero": 1, "execution_nonzero": 1,
         "exact_load_value_preservation": True}
        for _ in range(12)
    ]
    report = {
        "arm": label,
        "seed": 2026100103,
        "initialization_case_ids": [f"case-{i}" for i in range(16)],
        "initialization_case_ids_sha256": subject.canonical([f"case-{i}" for i in range(16)]),
        "mapping": mapping,
        "mapping_sha256": subject.canonical(mapping),
        "evidence_rows": 40,
        "load_precision_evidence": {
            "requested_load_dtype": "torch.bfloat16",
            "execution_dtype": "torch.float32",
            "all_implicated_values_preserved_exactly": True,
            "implicated_coefficients": precision_rows,
        },
        "pre_initialize_parameters": parameters,
        "post_initialize_parameters": parameters,
        "adapter_manifest": _manifest(),
        **subject.NON_QUALIFYING,
    }
    (tmp_path / "initialization-report.json").write_text(json.dumps(report))
    rows = [
        {"arm": label, "layer": layer, "source_layer": source,
         "mapping_sha256": subject.canonical(mapping), "ridge": 0.01,
         "finite": True, "objective_no_worse_than_zero_with_1e_10_tolerance": True,
         "backward_error": 1e-13}
        for layer, source in enumerate(mapping)
    ]
    (tmp_path / "initialization-layers.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )
    protocol = {"mappings": {label: mapping}}
    payload = {"initialization_ids": report["initialization_case_ids"]}
    evidence = subject._initialization(tmp_path, protocol, payload, label)
    assert evidence["manifest_sha256"] == report["adapter_manifest"]["manifest_sha256"]
    rows[9]["source_layer"] = 9
    (tmp_path / "initialization-layers.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )
    with pytest.raises(subject.ComparisonError, match="initializer evidence"):
        subject._initialization(tmp_path, protocol, payload, label)


def test_progress_requires_freeze_before_dev_and_every_memory_barrier() -> None:
    barrier = {
        "sequence": ["gc.collect", "cuda.synchronize", "cuda.empty_cache", "cuda.synchronize"],
        "before": {"allocated": 2, "reserved": 3},
        "after": {"allocated": 1, "reserved": 2},
        "observed_peak_allocated": 3,
        "observed_peak_reserved": 4,
    }
    assert subject._valid_barrier(barrier)
    barrier["after"]["allocated"] = 3
    assert not subject._valid_barrier(barrier)


def test_protocol_science_threshold_mutations_fail_before_evidence_replay(
    tmp_path: Path,
) -> None:
    value = {
        "schema": subject.PROTOCOL_SCHEMA,
        "worker_id": "h100", "seed": 2026100111, "case_count": 2112,
        "train_cases": 2048, "dev_cases": 64, "initialization_cases": 16,
        "updates_per_arm": 2048, "training_arms": list(subject.CANDIDATES),
        "evaluation_candidates": list(subject.CANDIDATES),
        "measurement_arms": [
            "native_cached", "mapped_correct_source", "physical_source_zero",
            "shuffled_source", "frozen_untrained_mapper",
        ],
        "source_alias": "phi3", "target_alias": "granite",
        "source_load_dtype": "float16", "target_load_dtype": "bfloat16",
        "target_execution_dtype": "float32",
        "selected_target_execution_domain": "bf16_load_fp32_execution",
        "attention": "eager", "scored_tokens": 64,
        "initialization": {"seed": 2026100103, "ridge": 0.01, "maximum_tokens": 16384},
        "optimizer": {"name": "AdamW", "lr": 1e-5, "eps": 1e-6,
                      "weight_decay": 0.01, "foreach": False, "clip_norm": 1.0},
        "objective": "pure_kl", "checkpoint_steps": [2048], "endpoint_step": 2048,
        "evaluation_before_endpoints_frozen": False, "training_authorized": True,
        "parity": subject.PARITY, "comparison_gates": subject.GATES,
        "absolute_references": subject.ABSOLUTE_REFERENCES,
        "mappings": {
            "normalized_depth": [round(index * 31 / 39) for index in range(40)],
            "primary_monotone": [2,4,6,6,7,7,8,10,10,10,12,13,13,16,17,17,
                                 17,17,17,17,18,18,18,21,21,21,21,21,21,21,
                                 21,21,21,21,21,21,22,22,22,29],
        },
        **subject.NON_QUALIFYING,
    }
    for field, key in (
        ("parity", "kl_tolerance"),
        ("comparison_gates", "minimum_mean_kl_gain"),
        ("absolute_references", "maximum_mean_native_kl"),
    ):
        hostile = json.loads(json.dumps(value))
        hostile[field][key] = 9
        with pytest.raises(subject.ComparisonError, match="scientific contract"):
            subject._protocol(hostile, tmp_path / "protocol.json", {})

    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(json.dumps(value))
    (tmp_path / "cases-v1.json").write_text("{}\n")
    process = subprocess.run(
        [
            sys.executable, str(Path(subject.__file__).resolve()),
            "--run", str(tmp_path / "run"), "--protocol", str(protocol_path),
            "--protocol-sha256", subject.sha(protocol_path),
            "--output", str(tmp_path / "comparison.json"),
        ],
        text=True, capture_output=True, check=False,
    )
    assert process.returncode != 0
    assert "NameError" not in process.stderr
    assert "binding changed" in process.stderr


def test_terminal_requires_exact_recipient_crosslink_and_keysets(tmp_path: Path) -> None:
    recipient = {
        "schema": subject.RESULT_SCHEMA, "models_frozen": True,
        "source_files_unchanged": True, "source_files_after": {},
        "updates_per_arm": 2048, "training_arms": 2, "training_cases": 2048,
        "evaluation_candidates": 2, "evaluation_rows": 128,
        "initialization_cases_per_arm": 16, "fresh_optimizer_per_arm": True,
        "optimizer_state_resumed": False, "training_endpoints": {}, "results": {},
        "representation_probe_is_separate": True, **subject.NON_QUALIFYING,
    }
    protocol_sha = "a" * 64
    result = {**recipient, "protocol_sha256": protocol_sha}
    (tmp_path / "result.json").write_text(json.dumps(result))
    work = {
        "unix": 1.0, "pid": 7, "protocol_sha256": protocol_sha,
        "result_sha256": subject.sha(tmp_path / "result.json"),
        **subject.NON_QUALIFYING,
    }
    subject._terminal(tmp_path, result, recipient, work, protocol_sha)
    hostile = dict(result)
    hostile["unexpected"] = True
    with pytest.raises(subject.ComparisonError, match="terminal result"):
        subject._terminal(tmp_path, hostile, recipient, work, protocol_sha)
    hostile = dict(result)
    hostile["training_endpoints"] = {"foreign": {}}
    with pytest.raises(subject.ComparisonError, match="terminal result"):
        subject._terminal(tmp_path, hostile, recipient, work, protocol_sha)
