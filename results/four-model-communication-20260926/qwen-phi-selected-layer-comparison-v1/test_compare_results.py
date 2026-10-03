from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import compare_results as subject


def _row(index: int, bucket: str, *, selected: bool, nll: float = 0.01) -> dict[str, Any]:
    return {
        "case_id": f"{bucket}-{index}", "bucket": bucket,
        "target_ids": list(range(64)), "native_logits_sha256": f"{index:064x}",
        "parity": {"passed": True},
        "arms": {
            "native_cached": {"kl": 0.0, "nll_delta": 0.0},
            "mapped_correct_source": {"kl": 0.2 if selected else 0.4, "nll_delta": nll},
            "physical_source_zero": {"kl": 1.0, "nll_delta": 1.0},
            "shuffled_source": {"kl": 1.1, "nll_delta": 1.1},
            "frozen_untrained_mapper": {"kl": 1.2, "nll_delta": 1.2},
        },
    }


def _rows(*, gain: bool = True, nll: float = 0.01) -> dict[str, list[dict[str, Any]]]:
    baseline, selected = [], []
    for bucket in subject.BUCKETS:
        for index in range(32):
            baseline.append(_row(index, bucket, selected=False))
            selected.append(_row(index, bucket, selected=gain, nll=nll))
    return {"normalized_depth": baseline, "primary_monotone": selected}


def test_supported_requires_both_bucket_gates_and_stays_nonqualifying() -> None:
    result = subject.summarize(_rows())
    assert result["classification"] == "SELECTED_LAYER_RECEIVER_QUALITY_SUPPORTED"
    assert all(row["all_gates_passed"] for row in result["buckets"].values())
    assert all(result[key] is False for key in subject.NON_QUALIFYING)


def test_harmful_tradeoff_and_no_gain_are_distinct() -> None:
    assert subject.summarize(_rows(nll=0.11))["classification"] == "SELECTED_LAYER_HARMFUL_TRADEOFF"
    assert subject.summarize(_rows(gain=False))["classification"] == "SELECTED_LAYER_RECEIVER_QUALITY_NOT_SUPPORTED"
    invalid = _rows(nll=0.11)
    invalid["primary_monotone"][0]["parity"]["passed"] = False
    assert subject.summarize(invalid)["classification"] == "SELECTED_LAYER_RECEIVER_QUALITY_NOT_SUPPORTED"


def test_same_case_control_count_cannot_hide_worse_control_means() -> None:
    rows = _rows()
    for bucket in subject.BUCKETS:
        selected = [row for row in rows["primary_monotone"] if row["bucket"] == bucket]
        for index, row in enumerate(selected):
            for control in subject.CONTROLS:
                row["arms"][control]["kl"] = 1.0 if index < 20 else -10.0
                row["arms"][control]["nll_delta"] = 1.0 if index < 20 else -10.0
    result = subject.summarize(rows)
    assert result["classification"] == "SELECTED_LAYER_RECEIVER_QUALITY_NOT_SUPPORTED"
    assert all(bucket["cases_beating_all_controls"] == 20 for bucket in result["buckets"].values())
    assert all(not bucket["gates"]["beats_each_source_control_mean"]
               for bucket in result["buckets"].values())


def test_initialization_replay_binds_exact_map_seed_and_32_layers(tmp_path: Path) -> None:
    label = "primary_monotone"
    mapping = [1,1,2,2,7,7,8,8,9,9,9,22,22,22,22,23,23,23,23,26,26,27,27,27,30,30,30,30,30,35,35,35]
    ids = [f"case-{i}" for i in range(16)]
    params = [{"name": "encoder", "shape": [1], "dtype": "torch.float32",
               "requires_grad": True, "sha256": "b" * 64}]
    manifest_body = {"finite": True, "tensor_count": 1, "tensors": [
        {"name": "encoder", "shape": [1], "dtype": "torch.float32",
         "native_sha256": "b" * 64, "finite": True}
    ]}
    cases, captures, pairs, input_rows, declarations = [], {}, [], [], []
    for i, case_id in enumerate(ids):
        article = f"{i + 1:064x}"
        capture_sha = f"{i + 101:064x}"
        source_ids, target_ids = [1, 2, 3, 4, 5], [6, 7, 8, 9, 10]
        source_geometry, target_geometry = {"tokens": 5}, {"tokens": 5}
        source_render = subject.canonical(
            {"prefix_ids": source_ids, "geometry": source_geometry}
        )
        target_render = subject.canonical(
            {"prefix_ids": target_ids, "geometry": target_geometry}
        )
        cases.append({"id": case_id, "article_sha256": article, "render_checks": {
            "qwen3": {"prefix_tokens": 5, "prefix_ids": {
                "count": 5, "sha256": subject.canonical(source_ids)}},
            "phi3": {"prefix_tokens": 5, "prefix_ids": {
                "count": 5, "sha256": subject.canonical(target_ids)}},
        }})
        captures[case_id] = {"file": {"sha256": capture_sha},
                             "prefill_proof": {"consumed_input_ids": source_ids}}
        declaration = {
            "case_id": case_id, "article_sha256": article,
            "source_capture_sha256": capture_sha,
            "source_tensor_sha256": "1" * 64, "source_render_sha256": source_render,
            "target_render_sha256": target_render,
        }
        declarations.append(declaration)
        pairs.append({**declaration, "source_tokens": 5,
                      "target_tokens": 5, "alignment_edges": 5})
        input_rows.append({
            **declaration, "study_split": "training",
            "source_geometry": source_geometry, "target_geometry": target_geometry,
            "source_prefix_ids": source_ids, "target_prefix_ids": target_ids,
            "target_native_prefix_proof": {
                "input_tokens": 5, "consumed_input_ids": target_ids,
                "input_ids_sha256": subject.canonical([target_ids]),
                "resulting_cache_tokens": 5,
            },
        })
    expected_rows = 80
    evidence = [
        {"arm": label, "layer": layer, "source_layer": source,
         "mapping_sha256": subject.canonical(mapping), "rows": expected_rows,
         "ridge": 0.01, "ridge_diagonal": 0.8,
         "gram_float32_sha256": "4" * 64, "rhs_float32_sha256": "5" * 64,
         "coefficient_float32_sha256": "6" * 64, "backward_error": 0.0,
         "backward_error_maximum": 1e-10, "postcast_normalized_mse": 0.25,
         "regularized_training_objective": 10.0,
         "zero_coefficient_training_objective": 11.0,
         "finite": True, "objective_no_worse_than_zero_with_1e_10_tolerance": True}
        for layer, source in enumerate(mapping)
    ]
    evidence_path = tmp_path / "initialization-layers.jsonl"
    evidence_path.write_text("".join(json.dumps(row) + "\n" for row in evidence))
    (tmp_path / "initialization-inputs.json").write_text(json.dumps({
        "arm": label, "rows": input_rows, "declarations": declarations,
        "initialization_case_ids_sha256": subject.canonical(ids),
        **subject.NON_QUALIFYING,
    }))
    proof = {
        "schema": "qwen-phi-fresh-adapter-initialization/v1", "case_ids": ids,
        "cases": 16, "training_only": True, "seed": 2026100112,
        "dimensions": {"source_layers": 36, "source_width": 2048,
                       "target_layers": 32, "target_width": 6144,
                       "rank": 256, "residual_rank": 64},
        "parameters": 97_337_344, "ridge": 0.01, "maximum_tokens": 16_384,
        "pairs": pairs,
        "reports": [{"layer": i, "rows": expected_rows, "normalized_mse": 0.25}
                    for i in range(32)],
        "runtime_io_performed": False, "quality_certified": False,
        "promotion_allowed": False,
    }
    report = {
        "arm": label, "seed": 2026100112, "initialization_case_ids": ids,
        "initialization_case_ids_sha256": subject.canonical(ids), "mapping": mapping,
        "mapping_sha256": subject.canonical(mapping), "evidence_rows": 32,
        "evidence_sha256": subject.sha(evidence_path), "proof": proof,
        "load_precision_evidence": {"domain": "fp16_load_fp32_execution"},
        "pre_initialize_parameters": params, "post_initialize_parameters": params,
        "adapter_manifest": {**manifest_body, "manifest_sha256": subject.canonical(manifest_body)},
        **subject.NON_QUALIFYING,
    }
    (tmp_path / "initialization-report.json").write_text(json.dumps(report))
    result = subject._initialization(
        tmp_path, {"mappings": {label: mapping}},
        {"initialization_ids": ids, "cases": cases}, captures, label
    )
    assert result["manifest_sha256"] == report["adapter_manifest"]["manifest_sha256"]
    changed_inputs = json.loads((tmp_path / "initialization-inputs.json").read_text())
    changed_inputs["rows"][0]["source_tensor_sha256"] = "9" * 64
    (tmp_path / "initialization-inputs.json").write_text(json.dumps(changed_inputs))
    with pytest.raises(subject.ComparisonError, match="pair proof"):
        subject._initialization(
            tmp_path, {"mappings": {label: mapping}},
            {"initialization_ids": ids, "cases": cases}, captures, label
        )
    changed_inputs["rows"][0]["source_tensor_sha256"] = "1" * 64
    (tmp_path / "initialization-inputs.json").write_text(json.dumps(changed_inputs))
    changed_report = json.loads((tmp_path / "initialization-report.json").read_text())
    changed_report["post_initialize_parameters"][0]["sha256"] = "9" * 64
    (tmp_path / "initialization-report.json").write_text(json.dumps(changed_report))
    with pytest.raises(subject.ComparisonError, match="adapter manifest"):
        subject._initialization(
            tmp_path, {"mappings": {label: mapping}},
            {"initialization_ids": ids, "cases": cases}, captures, label
        )
    (tmp_path / "initialization-report.json").write_text(json.dumps(report))
    evidence.pop()
    (tmp_path / "initialization-layers.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in evidence)
    )
    with pytest.raises(subject.ComparisonError, match="inventory"):
        subject._initialization(
            tmp_path, {"mappings": {label: mapping}},
            {"initialization_ids": ids, "cases": cases}, captures, label
        )


def test_terminal_replays_pid_protocol_and_clean_outer_exit(tmp_path: Path) -> None:
    run = tmp_path / "run-v1"
    run.mkdir()
    protocol_sha = "a" * 64
    pid, monitor_pid = 123, 456
    protocol = {"cuda": {
        "gpu_uuid": "GPU-test", "process_ceiling_bytes": 100,
        "disk_reserve_bytes": 1, "process_rss_ceiling_bytes": 1000,
        "protected_pid": 999,
    }}
    admission = {
        "unix": 3.0, "gpu": {"uuid": "GPU-test"},
        "host_memory": {"process_rss_bytes": 10}, "processes": [],
        "own_bytes": 0, "free_disk_bytes": 10,
    }
    recipient = {
        "schema": subject.RESULT_SCHEMA, "models_frozen": True,
        "source_files_unchanged": True, "source_files_after": {},
        "updates_per_arm": 2048, "training_arms": 2, "training_cases": 2048,
        "evaluation_candidates": 2, "evaluation_rows": 128,
        "initialization_cases_per_arm": 16, "fresh_optimizer_per_arm": True,
        "optimizer_state_resumed": False, "training_endpoints": {}, "results": {},
        "representation_probe_is_separate": True, **subject.NON_QUALIFYING,
    }
    result = {**recipient, "protocol_sha256": protocol_sha}
    (run / "result.json").write_text(json.dumps(result))
    work = {"unix": 5.0, "pid": pid, "protocol_sha256": protocol_sha,
            "result_sha256": subject.sha(run / "result.json"), **subject.NON_QUALIFYING}
    (run / "RUN.json").write_text(json.dumps({
        "pid": pid, "unix": 4.0, "protocol_sha256": protocol_sha,
        "admission": admission, **subject.NON_QUALIFYING,
    }))
    (run / "WORK-COMPLETE.json").write_text(json.dumps(work))
    (tmp_path / "monitor-launch.json").write_text(json.dumps({
        "monitor_pid": monitor_pid, "unix": 1.0, "output": "/remote/run-v1",
        **subject.NON_QUALIFYING,
    }))
    (tmp_path / "launch.json").write_text(json.dumps({
        "pid": pid, "monitor_pid": monitor_pid, "started_unix": 2.0,
        **subject.NON_QUALIFYING,
    }))
    exit_record = {"unix": 6.0, "returncode": 0, "timed_out": False, "pid": pid,
                   "signals_received": [], "error": None, **subject.NON_QUALIFYING}
    (tmp_path / "exit.json").write_text(json.dumps(exit_record))
    assert subject._terminal(run, result, recipient, work, protocol_sha, protocol)["outer_exit"]
    exit_record["returncode"] = 1
    (tmp_path / "exit.json").write_text(json.dumps(exit_record))
    with pytest.raises(subject.ComparisonError, match="terminal"):
        subject._terminal(run, result, recipient, work, protocol_sha, protocol)
