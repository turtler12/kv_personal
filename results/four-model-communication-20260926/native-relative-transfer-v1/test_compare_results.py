from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("compare_results", HERE / "compare_results.py")
assert SPEC is not None and SPEC.loader is not None
compare_results = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(compare_results)


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def manifest(label: str) -> dict[str, Any]:
    body = {
        "tensor_count": 1,
        "finite": True,
        "tensors": [
            {
                "name": "weight",
                "shape": [2, 2],
                "count": 4,
                "dtype": "torch.float32",
                "device": "cuda",
                "native_sha256": label * 64,
                "finite": True,
            }
        ],
    }
    return {**body, "manifest_sha256": compare_results._canonical(body)}


def synthetic_payload() -> dict[str, Any]:
    cases = []
    aliases = ("qwen3", "phi3", "granite", "olmo2")
    for index in range(32):
        prefix = [1000 + index, 2000 + index]
        targets = [(index + token) % 7 for token in range(64)]
        checks = {
            alias: {
                "prefix_ids": {"count": 2, "sha256": compare_results._canonical(prefix)},
                "continuation_ids": {"count": 65, "sha256": "c" * 64},
                "target_ids": {"count": 64, "sha256": compare_results._canonical(targets)},
            }
            for alias in aliases
        }
        cases.append(
            {
                "id": f"case-{index:02d}",
                "article_sha256": f"{index:064x}",
                "document_sha256": f"{index + 100:064x}",
                "prefix_bucket": "approximately-256" if index < 16 else "approximately-512",
                "render_checks": checks,
                "_prefix": prefix,
                "_targets": targets,
            }
        )
    wrong = {
        case["id"]: cases[(index // 16) * 16 + ((index % 16 + 1) % 16)]["id"]
        for index, case in enumerate(cases)
    }
    by_id = {case["id"]: case for case in cases}
    evidence = [
        {
            "case_id": case["id"],
            "case_article_sha256": case["article_sha256"],
            "case_document_sha256": case["document_sha256"],
            "donor_case_id": wrong[case["id"]],
            "donor_article_sha256": by_id[wrong[case["id"]]]["article_sha256"],
            "donor_document_sha256": by_id[wrong[case["id"]]]["document_sha256"],
        }
        for case in cases
    ]
    return {"cases": cases, "wrong_source_ids": wrong, "wrong_source_evidence": evidence}


def trace(alias: str, purpose: str, prefix: list[int], suffix: list[int]) -> list[dict[str, Any]]:
    native = purpose in {"native_full", "native_prefix"}
    consumed = prefix + suffix if purpose == "native_full" else prefix if purpose == "native_prefix" else suffix
    return [
        {
            "model_id": alias,
            "purpose": purpose,
            "input_tokens": len(consumed),
            "input_ids_sha256": compare_results._canonical([consumed]),
            "cache_present": not native,
            "cache_seq_length": 0 if native else len(prefix),
            "prefix_tokens_forwarded": len(prefix) if native else 0,
            "used_native_prefix": native,
            "generated_native_prefix": native,
        }
    ]


def metrics(native: float, arm: float, kl: float, targets: list[int]) -> dict[str, Any]:
    return {
        "native_nll": native,
        "arm_nll": arm,
        "nll_delta": arm - native,
        "kl_native_to_arm": kl,
        "scored_tokens": 64,
        "vocab_size": 20,
        "target_ids_sha256": compare_results._canonical([targets]),
    }


def measurement(
    case: dict[str, Any], alias: str, host: str, payload: dict[str, Any]
) -> dict[str, Any]:
    prefix, targets = case["_prefix"], case["_targets"]
    suffix = [19] + targets[:-1]
    consumed = prefix + suffix
    native_nll = 1.0 + int(case["id"][-2:]) / 1000
    row: dict[str, Any] = {
        "case_id": case["id"],
        "article_sha256": case["article_sha256"],
        "prefix_bucket": case["prefix_bucket"],
        "model": alias,
        "prefix_tokens": 2,
        "scored_tokens": 64,
        "target_ids": targets,
        "target_ids_sha256": compare_results._canonical(targets),
        "native_logits_sha256": "d" * 64,
        "native_argmax": [[token % 7 for token in range(64)]],
        "native_nll": native_nll,
        "native_trace": trace(alias, "native_full", prefix, suffix),
        "native_prefix_trace": trace(alias, "native_prefix", prefix, suffix),
        "native_proof": {
            "execution_kind": "native_full",
            "prefix_tokens": 2,
            "cache_tokens_consumed": 0,
            "input_tokens": 66,
            "consumed_input_ids": consumed,
            "input_ids_sha256": compare_results._canonical([consumed]),
            "target_ids": targets,
            "target_ids_sha256": compare_results._canonical([targets]),
            "scored_tokens": 64,
        },
        "arms": {},
        "quality_certified": False,
    }
    cached_metrics = metrics(native_nll, native_nll, 0.0, targets)
    row["arms"]["native_cached"] = {
        "metrics": cached_metrics,
        "trace": trace(alias, "native_cached", prefix, suffix),
        "parity": {
            "maximum_abs_logit_delta": 0.0,
            "exact_argmax": True,
            "maximum_abs_nll_delta": 0.0,
            "kl": 0.0,
            "passed": True,
        },
    }
    if host == "h100":
        return row
    evidence = next(item for item in payload["wrong_source_evidence"] if item["case_id"] == case["id"])
    for arm, arm_nll, kl in (
        ("mapped_correct_source", native_nll + 0.01, 0.01),
        ("physical_source_zero", native_nll + 0.20, 0.20),
        ("shuffled_source", native_nll + 0.18, 0.18),
        ("frozen_untrained_mapper", native_nll + 0.22, 0.22),
    ):
        control: dict[str, Any] = {
            "source_case_id": case["id"],
            "source_file": {"path": f"/remote/{case['id']}.pt", "bytes": 1, "sha256": "a" * 64},
        }
        if arm == "physical_source_zero":
            control.update(
                {
                    "control": "physical_pre_adapter_source_zero",
                    "nonzero_values": 0,
                    "applied_before_adapter": True,
                    "dtype": "float32",
                    "input_mutated": False,
                }
            )
        if arm == "shuffled_source":
            donor = evidence["donor_case_id"]
            control.update(
                {
                    "control": "mismatched_shuffled_source",
                    "source_case_id": donor,
                    "source_file": {"path": f"/remote/{donor}.pt", "bytes": 1, "sha256": "a" * 64},
                    "binding": evidence,
                    "source_tokens": 2,
                    "target_source_tokens": 2,
                    "alignment_geometry": "correct-source geometry after donor token-axis resampling",
                    "input_mutated": False,
                }
            )
        row["arms"][arm] = {
            "metrics": metrics(native_nll, arm_nll, kl, targets),
            "trace": trace(alias, arm, prefix, suffix),
            "suffix_only_proof": {
                "execution_kind": "cached_suffix",
                "prefix_tokens": 2,
                "cache_tokens_consumed": 2,
                "input_tokens": 64,
                "consumed_input_ids": suffix,
                "input_ids_sha256": compare_results._canonical([suffix]),
                "target_ids": targets,
                "target_ids_sha256": compare_results._canonical([targets]),
                "scored_tokens": 64,
            },
            "control": control,
            "alignment_and_adapter_frozen": True,
            "map_and_cache_seconds": 0.01,
        }
    return row


def make_host(root: Path, host: str, payload: dict[str, Any]) -> None:
    root.mkdir(parents=True)
    write(root / "RUN.json", {"protocol_sha256": compare_results.PROTOCOL_SHA256[host]})
    write(root / "runtime-controls.json", {"deterministic": True})
    (root / "resource-observations.jsonl").write_text("{}\n")
    models = {}
    phi_manifest = manifest("1")
    for alias in compare_results.ALIASES[host]:
        destination = root / alias
        destination.mkdir()
        parameter = phi_manifest if alias == "phi3" else manifest("2" if alias == "granite" else "3")
        write(destination / "parameter-before.json", parameter)
        write(destination / "parameter-after.json", parameter)
        write(destination / "cleanup.json", {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True})
        rows = [measurement(case, alias, host, payload) for case in payload["cases"]]
        measurements = destination / "measurements.jsonl"
        measurements.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
        models[alias] = {
            "rows": 32,
            "measurements": compare_results._binding(measurements),
            "frozen": True,
            "quality_certified": False,
        }
        if host == "gh200":
            adapters = [manifest("4"), manifest("5")]
            write(destination / "adapter-before.json", adapters)
            write(destination / "adapter-after.json", adapters)
            write(
                destination / "untrained-control.json",
                {
                    "control": "frozen_untrained_mapper",
                    "endpoint_parameters_copied": False,
                    "buffer_storage_aliased": False,
                    "parameter_storage_aliased": False,
                    "training": False,
                    "all_parameters_frozen": True,
                    "seed": 2026093004,
                },
            )
    if host == "gh200":
        source = root / "source"
        source.mkdir()
        source_manifest = manifest("6")
        write(source / "parameter-before.json", source_manifest)
        write(source / "parameter-after.json", source_manifest)
        write(source / "cleanup.json", {"allocated_bytes": 0, "reserved_bytes": 0, "strict_zero": True})
        captures = {}
        for case in payload["cases"]:
            prefix = case["_prefix"]
            captures[case["id"]] = {
                "file": {"path": f"/remote/{case['id']}.pt", "bytes": 1, "sha256": "a" * 64},
                "shape": [36, 2, 4096],
                "article_sha256": case["article_sha256"],
                "prefill_proof": {
                    "resulting_cache_tokens": 2,
                    "consumed_input_ids": prefix,
                    "input_ids_sha256": compare_results._canonical([prefix]),
                },
            }
        write(source / "captures.json", captures)
    result = {
        "worker_id": host,
        "models": models,
        "protocol_sha256": compare_results.PROTOCOL_SHA256[host],
        "training_performed": False,
        "quality_certified": False,
        "promotion_allowed": False,
    }
    write(root / "result.json", result)
    write(root / "DONE.json", {"result_sha256": compare_results._sha256(root / "result.json"), "quality_certified": False})


@pytest.fixture
def completed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    payload = synthetic_payload()
    monkeypatch.setattr(
        compare_results,
        "_load_frozen_inputs",
        lambda: ({"gh200": {}, "h100": {}}, payload),
    )
    gh, h100 = tmp_path / "gh" / "run-v1", tmp_path / "h100" / "run-v1"
    make_host(gh, "gh200", payload)
    make_host(h100, "h100", payload)
    return gh, h100, payload


def refresh_model_result(root: Path, alias: str) -> None:
    result = json.loads((root / "result.json").read_text())
    measurements = root / alias / "measurements.jsonl"
    result["models"][alias]["measurements"] = compare_results._binding(measurements)
    write(root / "result.json", result)
    write(root / "DONE.json", {"result_sha256": compare_results._sha256(root / "result.json"), "quality_certified": False})


def test_valid_complete_results_support_diagnostic(completed) -> None:
    gh, h100, _payload = completed
    result = compare_results.compare(gh, h100)
    assert result["classification"] == "VALID_DIAGNOSTIC_SUPPORT"
    assert result["failed_checks"] == []
    assert result["quality_certified"] is False
    assert result["promotion_allowed"] is False
    assert result["routes_promoted"] == 0
    assert result["cross_host_phi"]["passed"] is True
    for bucket in compare_results.BUCKETS:
        assert result["per_bucket"][bucket]["cases"] == 16
        assert result["per_bucket"][bucket]["fidelity"] == {
            "mapped_nll_delta_at_most_0_02": True,
            "mapped_kl_at_most_0_02": True,
        }
        assert all(
            control["passed"]
            for control in result["per_bucket"][bucket]["source_dependence"].values()
        )


def test_valid_outcome_can_fail_prospective_scientific_gates(completed) -> None:
    gh, h100, _payload = completed
    path = gh / "phi3" / "measurements.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows[:16]:
        mapped = row["arms"]["mapped_correct_source"]["metrics"]
        mapped["arm_nll"] = mapped["native_nll"] + 0.05
        mapped["nll_delta"] = 0.05
        mapped["kl_native_to_arm"] = 0.05
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
    refresh_model_result(gh, "phi3")
    result = compare_results.compare(gh, h100)
    assert result["classification"] == "VALID_DIAGNOSTIC_NOT_SUPPORTED"
    assert "approximately-256:mapped_nll_delta" in result["failed_checks"]
    assert "approximately-256:mapped_kl" in result["failed_checks"]
    assert result["quality_certified"] is False


@pytest.mark.parametrize(
    "mutation, match",
    [
        ("missing_row", "case inventory"),
        ("bad_target", "target IDs"),
        ("bad_zero", "physical source-zero"),
        ("bad_trace", "suffix-only trace"),
        ("failed_file", "missing or failed"),
    ],
)
def test_execution_evidence_mutations_fail_closed(completed, mutation: str, match: str) -> None:
    gh, h100, _payload = completed
    path = gh / "phi3" / "measurements.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if mutation == "missing_row":
        rows.pop()
    elif mutation == "bad_target":
        rows[0]["target_ids"][0] += 1
    elif mutation == "bad_zero":
        rows[0]["arms"]["physical_source_zero"]["control"]["nonzero_values"] = 1
    elif mutation == "bad_trace":
        rows[0]["arms"]["mapped_correct_source"]["trace"][0]["prefix_tokens_forwarded"] = 2
    else:
        write(gh / "FAILED.json", {"error": "injected"})
    if mutation != "failed_file":
        path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
        refresh_model_result(gh, "phi3")
    with pytest.raises(compare_results.ComparisonError, match=match):
        compare_results.compare(gh, h100)


def test_cross_host_phi_lineage_and_nll_gate_fail_closed(completed) -> None:
    gh, h100, _payload = completed
    path = h100 / "phi3" / "measurements.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["native_nll"] += 0.002
    for arm in rows[0]["arms"].values():
        arm["metrics"]["native_nll"] += 0.002
        arm["metrics"]["arm_nll"] += 0.002
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
    refresh_model_result(h100, "phi3")
    with pytest.raises(compare_results.ComparisonError, match="exceeds 0.001"):
        compare_results.compare(gh, h100)
