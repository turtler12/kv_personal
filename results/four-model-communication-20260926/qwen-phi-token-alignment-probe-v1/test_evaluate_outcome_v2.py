from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import pytest
import torch


ROOT = Path(__file__).resolve().parent


def load_module(filename: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / filename)
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    spec.loader.exec_module(value)
    return value


consumer = load_module("evaluate_outcome_v2.py", "alignment_outcome_consumer_v2")
stats = load_module("alignment_stats.py", "alignment_outcome_test_stats")
features = load_module("alignment_features.py", "alignment_outcome_test_features")
FLAGS = consumer.FLAGS


def score(documents: int, value: float) -> dict[str, object]:
    return {
        "documents": documents,
        "samples_per_document": 8,
        "sse": 1.0,
        "total": 2.0,
        "pooled_r2": 0.5,
        "document_r2": [value] * documents,
        "article_macro_r2": value,
    }


def ridge(
    fit_samples: int, documents: int, value: float, blocks: int
) -> dict[str, object]:
    eigenvalues = [1.0] * fit_samples
    channel = score(documents, value)
    fit_channel = score(fit_samples // 8, value)
    return {
        "fit_samples": fit_samples,
        "eval_samples": documents * 8,
        "target_width": 3072,
        "target_fit_mean_finite": True,
        "kernel": {
            "samples": fit_samples,
            "trace": float(fit_samples),
            "mean_diagonal": 1.0,
            "eigenvalues": eigenvalues,
            "numerical_rank": fit_samples,
            "effective_rank": float(fit_samples),
            "ridge_effective_degrees_of_freedom": fit_samples / 2,
            "regularized_condition_number": 1.0,
            "ridge_lambda": 0.01,
            "ridge_fraction": 0.01,
        },
        "fit": {"k": fit_channel, "v": fit_channel},
        "eval": {"k": channel, "v": channel},
        "features": {
            "blocks": blocks,
            "block_widths": [2048] * blocks,
            "combined_width": 2048 * blocks,
            "projected_width": None,
            "scale_floor": 1e-6,
            "fit_only_normalization": True,
            "minimum_scales": [1.0] * blocks,
            "maximum_scales": [1.0] * blocks,
        },
    }


def layer(fit_samples: int, documents: int, gain: float) -> dict[str, object]:
    control = {
        "document_r2": [0.0] * documents,
        "article_macro_r2": 0.0,
        "pooled_r2": 0.0,
        "sse": 1.0,
        "total": 1.0,
    }
    return {
        "baseline": ridge(fit_samples, documents, 0.1, 2),
        "treatment": ridge(fit_samples, documents, 0.1 + gain, 2),
        "anchor": ridge(fit_samples, documents, 0.0, 1),
        "within_document_rotation": ridge(fit_samples, documents, -0.1, 2),
        "fit_mean_control": {"k": control, "v": control},
    }


def result_fixture(gain: float = 0.03) -> dict[str, Any]:
    selection = [layer(256, 32, gain) for _ in range(32)]
    outer = [layer(512, 64, gain) for _ in range(32)]
    selection_summary = stats.summarize_split(
        [row["baseline"] for row in selection],
        [row["treatment"] for row in selection],
        torch,
        split="selection",
        expected_documents=32,
    )
    outer_summary = stats.summarize_split(
        [row["baseline"] for row in outer],
        [row["treatment"] for row in outer],
        torch,
        split="outer",
        expected_documents=64,
    )
    return {
        "selection_layers": selection,
        "outer_layers": outer,
        "selection": selection_summary,
        "outer": outer_summary,
        "classification": stats.classify_signal(selection_summary, outer_summary),
    }


def geometry() -> dict[str, object]:
    return {
        "schema_version": "mesh-render-geometry/v1",
        "token_count": 8,
        "character_count": 8,
        "region_count": 1,
        "regions": [
            {
                "name": "document",
                "kind": "semantic",
                "char_start": 0,
                "char_end": 8,
                "added_points": [],
                "token_pieces": [
                    {"token": index, "start": index, "end": index + 1}
                    for index in range(8)
                ],
            }
        ],
    }


def test_raw_layers_independently_replay_and_mutation_fails() -> None:
    result = result_fixture()
    replay = consumer._replay(result, stats, torch)
    assert replay["classification"] == "TOKEN_ENDPOINT_ALIGNMENT_LINEAR_SIGNAL"
    result["selection_layers"][0]["treatment"]["eval"]["k"]["document_r2"][0] += 0.1  # type: ignore[index]
    result["selection_layers"][0]["treatment"]["eval"]["k"]["article_macro_r2"] += (
        0.1 / 32
    )  # type: ignore[index]
    with pytest.raises(ValueError, match="does not replay"):
        consumer._replay(result, stats, torch)
    result = result_fixture()
    result["outer_layers"][0]["baseline"]["eval"]["k"]["pooled_r2"] = 0.4  # type: ignore[index]
    with pytest.raises(ValueError, match="pooled score arithmetic"):
        consumer._replay(result, stats, torch)


def test_actual_built_protocol_aliases_and_hashes_resolve() -> None:
    path = ROOT / "protocol-gh200-v1.json"
    value = consumer.protocol(path, consumer.digest(path))
    assert set(value["inputs"]) == set(consumer.INPUT_ALIASES)


def test_target_blind_choices_recompute_and_changed_row_proof_closes(
    tmp_path: Path,
) -> None:
    case = {
        "case_id": "case",
        "audit_split": "fit",
        "probe_positions": list(range(8)),
        "source_render": {"geometry": geometry()},
        "target_render": {"geometry": geometry()},
    }
    cases = [{**case, "case_id": f"case-{index}"} for index in range(128)]
    declared = []
    extracted = []
    for item in cases:
        receipt = features.shared_endpoint_indices(
            item["source_render"]["geometry"],
            item["target_render"]["geometry"],
            item["probe_positions"],
        )
        declared.append({"case_id": item["case_id"], "audit_split": "fit", **receipt})
        extracted.append(
            {
                "case_id": item["case_id"],
                **receipt,
                "overlap_single_source_indices": list(range(8)),
                "unchanged_rows": [True] * 8,
                "changed_rows": 0,
            }
        )
    path = tmp_path / "alignment-choices.json"
    path.write_text(
        json.dumps(
            {
                "schema": "qwen-phi-token-alignment-choices/v1",
                "created_before_target_load": True,
                "mapping": list(range(32)),
                "cases": declared,
                **FLAGS,
            }
        )
    )
    result = {
        "alignment_choices": consumer.binding(path),
        "extraction_alignment_evidence": extracted,
    }
    consumer._choices(result, tmp_path, cases, features, list(range(32)))
    extracted[0]["source_indices"][0] = 7
    with pytest.raises(ValueError, match="does not independently replay"):
        consumer._choices(result, tmp_path, cases, features, list(range(32)))


def write_json(path: Path, value: dict[str, object]) -> None:
    path.write_text(json.dumps(value))


def test_lifecycle_binds_pid_result_cleanup_and_progress(tmp_path: Path) -> None:
    parent, run = tmp_path, tmp_path / "run-v1"
    run.mkdir()
    protocol_sha = "a" * 64
    result_path = run / "result.json"
    write_json(result_path, {"ok": True})
    write_json(
        run / "cleanup.json",
        {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True},
    )
    write_json(
        run / "RUN.json",
        {
            "schema": consumer.RESULT_SCHEMA,
            "protocol_sha256": protocol_sha,
            "pid": 17,
            **FLAGS,
        },
    )
    write_json(
        run / "WORK-COMPLETE.json",
        {
            "schema": consumer.RESULT_SCHEMA,
            "protocol_sha256": protocol_sha,
            "result": consumer.binding(result_path),
            "cleanup": consumer.binding(run / "cleanup.json"),
            "exit_status": 0,
            **FLAGS,
        },
    )
    write_json(
        parent / "dispatch.json",
        {
            "unix": 1,
            "protocol_sha256": protocol_sha,
            "cublas_workspace_config": ":4096:8",
            **FLAGS,
        },
    )
    write_json(
        parent / "monitor-launch.json",
        {
            "monitor_pid": 16,
            "unix": 1,
            "output": str(run),
            "cublas_workspace_config": ":4096:8",
            **FLAGS,
        },
    )
    write_json(
        parent / "launch.json",
        {
            "pid": 17,
            "monitor_pid": 16,
            "started_unix": 1,
            "cublas_workspace_config": ":4096:8",
            **FLAGS,
        },
    )
    write_json(
        parent / "exit.json",
        {
            "unix": 2,
            "returncode": 0,
            "timed_out": False,
            "pid": 17,
            "signals_received": [],
            "error": None,
            "cublas_workspace_config": ":4096:8",
            **FLAGS,
        },
    )
    (run / "progress.jsonl").write_text(
        "".join(
            json.dumps({"stage": "extraction", "completed": index, "total": 128}) + "\n"
            for index in range(1, 129)
        )
    )
    consumer._lifecycle(run, result_path, protocol_sha, run)
    exit_receipt = json.loads((parent / "exit.json").read_text())
    exit_receipt["returncode"] = 1
    write_json(parent / "exit.json", exit_receipt)
    with pytest.raises(ValueError, match="lifecycle"):
        consumer._lifecycle(run, result_path, protocol_sha, run)


def test_admission_is_bound_and_requires_protected_only_capacity(
    tmp_path: Path,
) -> None:
    path = tmp_path / "admission.json"
    write_json(
        path,
        {
            "owners": [{"gpu_uuid": "GPU", "pid": 25, "memory_mib": 1}],
            "free_bytes": 12,
            "host_available_bytes": 32,
            **FLAGS,
        },
    )
    result = {"admission": consumer.binding(path)}
    protocol = {
        "cuda": {
            "gpu_uuid": "GPU",
            "protected_pid": 25,
            "minimum_free_bytes": 12,
            "host_rss_ceiling_bytes": 32,
        }
    }
    consumer._admission(result, tmp_path, protocol)
    value = json.loads(path.read_text())
    value["owners"].append({"gpu_uuid": "GPU", "pid": 26, "memory_mib": 1})
    write_json(path, value)
    result["admission"] = consumer.binding(path)
    with pytest.raises(ValueError, match="admission evidence"):
        consumer._admission(result, tmp_path, protocol)


def test_actual_retrieved_run_uses_exact_protocol_remote_output() -> None:
    protocol_path = ROOT / "protocol-gh200-v1.json"
    run = ROOT / "retrieved-v1" / "gh200" / "run-v1"
    protocol_sha = consumer.digest(protocol_path)
    result = consumer.evaluate(run, protocol_path, protocol_sha)
    assert result["independent_replay"]["classification"] == (
        "TOKEN_ENDPOINT_ALIGNMENT_LINEAR_SIGNAL_NOT_SUPPORTED"
    )
    expected_remote = Path(json.loads(protocol_path.read_text())["output_root"]) / "run-v1"
    consumer._lifecycle(run, run / "result.json", protocol_sha, expected_remote)
    with pytest.raises(ValueError, match="lifecycle"):
        consumer._lifecycle(
            run,
            run / "result.json",
            protocol_sha,
            expected_remote.parent / "wrong-run",
        )
