from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent


def load(name: str = "repeat_eval_test") -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, HERE / "evaluate_phase.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fixed_contract_and_keyset() -> None:
    module = load()
    assert module.LABELS == (
        "accepted_endpoint_01536",
        "repeat_pass_endpoint_02496",
    )
    assert module.TIMEOUT == 2400 and module.INNER_TIMEOUT == 2280
    assert module.DIMENSIONS == {
        "source_layers": 36,
        "source_width": 2048,
        "target_layers": 40,
        "target_width": 2048,
        "rank": 256,
        "residual_rank": 64,
    }
    required = {
        "fresh_dev_cases",
        "dev_source_manifest",
        "train_fit_selection",
        "train_fit_source_manifest",
        "train_native_references",
        "accepted_endpoint_01536_checkpoint",
        "repeat_pass_endpoint_02496_checkpoint",
        "comparator",
        "prospective_inputs",
    }
    assert required <= module.TOP_KEYS
    assert {"driver", "launcher", "collector"} == {"driver", "launcher", "collector"}


def test_real_accepted_1536_checkpoint_metadata_validates() -> None:
    module = load("repeat_eval_real_checkpoint")
    prospective = json.loads((HERE.parent / "prospective-inputs-v1.json").read_bytes())
    binding = dict(
        prospective["accepted_evidence_bindings"]["coverage_960_endpoint_metadata"]
    )
    binding["path"] = str(Path(binding["path"]).resolve())
    metadata = json.loads(Path(binding["path"]).read_bytes())
    config = {
        "accepted_endpoint_01536_metadata": binding,
        "accepted_endpoint_01536_checkpoint": metadata["checkpoint"],
    }
    observed = module.validate_checkpoint_metadata(
        config,
        "accepted_endpoint_01536_checkpoint",
        "accepted_endpoint_01536_metadata",
        "qwen-granite-coverage-960-training-checkpoint/v1",
        "endpoint-01536",
        1536,
    )
    assert observed["cumulative_updates"] == 1536


def test_real_accepted_coverage_training_closure_validates() -> None:
    module = load("repeat_eval_real_acceptance")
    prospective = json.loads((HERE.parent / "prospective-inputs-v1.json").read_bytes())
    evidence = prospective["accepted_evidence_bindings"]
    config = {}
    for target, source in (
        ("coverage_training_acceptance", "coverage_960_training_acceptance"),
        ("coverage_training_result", "coverage_960_training_result"),
        ("coverage_training_physical_closure", "coverage_960_training_physical_closure"),
    ):
        config[target] = dict(evidence[source])
        config[target]["path"] = str(Path(config[target]["path"]).resolve())
    result, physical = module.validate_acceptance(
        config,
        "coverage_training",
        "qwen-granite-coverage-960-training",
        "ACCEPT_VALID_COVERAGE_960_TRAINING_PHASE",
        "PASS_COVERAGE_960_TRAINING_PHYSICAL_CLOSURE",
    )
    assert result["cumulative_updates"] == 1536
    assert physical["new_endpoint_files_rehashed"] == 1


def raw_measurement() -> dict[str, object]:
    evidence = {
        "suffix_proof": {"execution_kind": "cached_suffix", "scored_tokens": 64},
        "suffix_trace": [{"cache_present": True, "prefix_tokens_forwarded": 0}],
    }
    arms = {
        name: {"metrics": {"kl_native_to_arm": 0.1, "nll_delta": 0.01}, **evidence}
        for name in (
            "mapped_correct_source",
            "physical_source_zero",
            "within_bucket_wrong_source",
            "seeded_untrained",
        )
    }
    arms["native_cached"] = {
        "metrics": {"kl_native_to_arm": 0.0, "nll_delta": 0.0},
        "parity": {"passed": True, "kl": 0.0, "nll_delta": 0.0, "argmax_matches": 64},
        **evidence,
    }
    return {"case_id": "case", "article_sha256": "a" * 64, "arms": arms}


def test_scope_rows_retain_accepted_shapes() -> None:
    module = load("repeat_eval_scope_rows")
    case = {
        "id": "case",
        "article_sha256": "a" * 64,
        "prefix_bucket": "approximately-256",
        "granite_prefix_quantile_stratum": "q1",
    }
    dev = module.normalized_row(raw_measurement(), case, scope="dev", selection=None)
    selection = {"case_id": "case", "wrong_source_case_id": "donor"}
    train = module.normalized_row(
        raw_measurement(), case, scope="train", selection=selection
    )
    assert set(dev) == {"case_id", "article_sha256", "bucket", "parity", "arms", *module.FLAGS}
    assert train["scope"] == "training_fit_diagnostic"
    assert train["selection"] == selection
    assert train["granite_prefix_quantile_stratum"] == "q1"
    assert "candidate" not in dev and "candidate" not in train


def test_normalized_rows_complete_frozen_comparator() -> None:
    module = load("repeat_eval_comparator_integration")
    fixture_spec = importlib.util.spec_from_file_location(
        "repeat_eval_comparator_fixture", HERE / "test_compare_repeat_pass.py"
    )
    assert fixture_spec and fixture_spec.loader
    fixture = importlib.util.module_from_spec(fixture_spec)
    fixture_spec.loader.exec_module(fixture)
    rows, cases = fixture.measured()

    normalized: dict[str, dict[str, list[dict[str, object]]]] = {
        scope: {candidate: [] for candidate in fixture.subject.CANDIDATES}
        for scope in fixture.subject.SCOPES
    }
    for scope in fixture.subject.SCOPES:
        for candidate in fixture.subject.CANDIDATES:
            for row, case in zip(rows[scope][candidate], cases[scope], strict=True):
                raw_arms = {}
                for name, arm in row["arms"].items():
                    raw_arms[name] = {
                        "metrics": {
                            "kl_native_to_arm": arm["kl"],
                            "nll_delta": arm["nll_delta"],
                        },
                        **arm["evidence"],
                    }
                raw_arms["native_cached"]["parity"] = row["parity"]
                normalized[scope][candidate].append(
                    module.normalized_row(
                        {
                            "case_id": row["case_id"],
                            "article_sha256": row["article_sha256"],
                            "arms": raw_arms,
                        },
                        case,
                        scope=scope,
                        selection=row.get("selection"),
                    )
                )

    summary = fixture.subject.summarize(normalized, cases)
    assert summary["classification"] == "REPEAT_PASS_RELATIVE_EVIDENCE_SUPPORTED"


def test_historical_native_loader_is_stat_only(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    module = load("repeat_eval_historical_native")
    path = tmp_path / "old-native.pt"
    path.write_bytes(b"historical")
    stat = module.stat_identity(path)
    record = {
        "case_id": "case",
        "file": {"path": str(path), "bytes": len(b"historical"), "sha256": "f" * 64},
        "shape": [1, 64, 49159],
        "dtype": "torch.float32",
        "target_ids_sha256": module.canonical(list(range(64))),
    }

    class Tensor:
        ndim = 3
        shape = (1, 64, 49159)
        dtype = "torch.float32"

    fake_torch = SimpleNamespace(
        load=lambda *_args, **_kwargs: {
            "case_id": "case",
            "logits": Tensor(),
            "target_ids": list(range(64)),
        },
        isfinite=lambda _value: SimpleNamespace(all=lambda: True),
    )
    monkeypatch.setattr(module, "sha256", lambda _path: (_ for _ in ()).throw(AssertionError("hashed")))
    result = module.historical_native_references(
        {
            "train_native_manifest": {"records": [record]},
            "train_native_stats": [stat],
            "scopes": {"train": {"cases": [{"id": "case"}]}},
        },
        fake_torch,
    )
    assert result["case"]["file"] == record["file"]


def test_cpu_receipt_reports_both_scopes_without_tensor_values(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    module = load("repeat_eval_cpu_receipt")
    monkeypatch.setattr(module, "validate_config", lambda *_args: {})
    monkeypatch.setattr(module, "load_helpers", lambda _config: {name: object() for name in module.HELPERS})
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(is_initialized=lambda: False)))
    config = tmp_path / "config.json"
    config.write_text("{}")
    receipt = module.validate_only(config, "a" * 64)
    assert receipt["scope_cases_verified"] == {"dev": 64, "train": 64}
    assert receipt["source_files_statted"] == 128
    assert receipt["historical_native_files_statted"] == 64
    assert receipt["tensor_values_loaded"] == 0
    assert receipt["imported_helpers"] == sorted(module.HELPERS)
    assert all(receipt[key] is False for key in module.FLAGS)
