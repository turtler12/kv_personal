from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent


def load_subject():
    spec = importlib.util.spec_from_file_location(
        "olmo_selected_initializer_tested", ROOT / "initialize_adapter.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def dump(path: Path, value: Any) -> dict[str, Any]:
    path.write_text(json.dumps(value, sort_keys=True))
    raw = path.read_bytes()
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def flags(s):
    return dict(s.FLAGS)


def bind(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def fixture(tmp_path: Path, s: Any, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    cases = []
    ids = []
    sources = []
    for i in range(16):
        cid = f"case-{i:02d}"
        ids.append(cid)
        tensor = tmp_path / f"source-{i:02d}.pt"
        tensor.write_bytes(b"source")
        st = s.stat_row(tensor)
        sources.append(
            {
                "case_id": cid,
                "initialization_order": i,
                "path": str(tensor),
                "accepted_stat": st,
                "bytes": st["bytes"],
                "shape": [32, 3, 8192],
                "dtype": "torch.float32",
                "provenance": "accepted_fit_reuse",
                "source_only": True,
            }
        )
        cases.append({"id": cid})
    monkeypatch.setattr(s, "CASE_DIGEST", s.canonical(ids))
    monkeypatch.setattr(
        s, "INITIALIZER", {**s.INITIALIZER, "case_ids_sha256": s.CASE_DIGEST}
    )
    source = {
        "schema": "olmo-granite-selected-layer-initialization-source-prerequisites/v1",
        "initialization_case_ids": ids,
        "initialization_case_ids_sha256": s.CASE_DIGEST,
        "initialization_cases": 16,
        "sources": sources,
        "source_only": True,
        "metadata_prerequisites_verified": True,
        "gpu_execution_approved": False,
        **flags(s),
    }
    source_b = dump(tmp_path / "source.json", source)
    monkeypatch.setattr(s, "SOURCE_PREREQUISITES_SHA256", source_b["sha256"])
    previous_path = PARENT / "initialization-v1/initialization-failure-closure-v1.json"
    previous_b = bind(previous_path)
    monkeypatch.setattr(s, "PREVIOUS_FAILURE_SHA256", previous_b["sha256"])
    calibration_result = json.loads(
        (
            PARENT / "calibration-v1/retrieved-calibration-v1/run-v1/result.json"
        ).read_text()
    )
    result_b = dump(tmp_path / "calibration-result.json", calibration_result)
    closure_b = dump(
        tmp_path / "calibration-closure.json",
        {
            "schema": "olmo-granite-selected-layer-calibration-physical-closure/v1",
            "verdict": "PASS_SELECTED_LAYER_CALIBRATION_PHYSICAL_CLOSURE",
            "result": result_b,
            "strict_zero_cleanup": True,
            "contains_tensors": False,
            **flags(s),
        },
    )
    acceptance = {
        "schema": "olmo-granite-selected-layer-calibration-independent-acceptance/v1",
        "verdict": "ACCEPT_VALID_TRAIN_ONLY_LAYER_CALIBRATION",
        "approved": True,
        "result": result_b,
        "physical_closure": closure_b,
        **flags(s),
    }
    acceptance_b = dump(tmp_path / "calibration-acceptance.json", acceptance)
    fresh_ids = [f"dev-{i}" for i in range(64)]
    fresh_cases_b = dump(tmp_path / "fresh.json", {"case_ids": fresh_ids})
    fresh = {
        "schema": "olmo-granite-selected-layer-fresh-dev-independent-acceptance/v1",
        "verdict": "ACCEPT_FROZEN_FRESH_DEV_COHORT",
        "approved": True,
        "final_dev_frozen": True,
        "cases": 64,
        "candidate": fresh_cases_b,
        "ordered_case_ids_sha256": s.canonical(fresh_ids),
        **flags(s),
    }
    fresh_b = dump(tmp_path / "fresh-acceptance.json", fresh)
    manifest_b = dump(
        tmp_path / "manifest.json", {"models": {"granite": {"identity": "target"}}}
    )
    plan_path = tmp_path / "PLAN.md"
    plan_path.write_text("# prospective test plan\n")
    plan_b = {
        "path": str(plan_path),
        "bytes": plan_path.stat().st_size,
        "sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
    }
    inputs_b = dump(
        tmp_path / "inputs.json",
        {
            "schema": "olmo-granite-selected-layer-comparison-prospective-inputs/v1",
            "state": "PROSPECTIVE_UNFROZEN_EXECUTION_BLOCKED",
            **flags(s),
        },
    )
    approval_b = dump(
        tmp_path / "approval.json",
        {
            "schema": "olmo-granite-selected-layer-prospective-plan-review/v1",
            "verdict": "APPROVE_FIXED_SELECTED_LAYER_STUDY_PLAN",
            "approved": True,
            "plan": plan_b,
            "prospective_inputs": inputs_b,
            **flags(s),
        },
    )
    target_b = dump(tmp_path / "target.json", {})
    cases_b = dump(tmp_path / "cases.json", {"training_cases": cases})
    helper_dir = tmp_path / "helpers"
    helper_dir.mkdir()
    helpers = {}
    for name in s.HELPERS:
        path = helper_dir / f"{name}.py"
        if name == "selected_layer_training":
            path.write_bytes((PARENT / "selected_layer_training.py").read_bytes())
        else:
            path.write_text("VALUE = 1\n")
        raw = path.read_bytes()
        helpers[name] = {
            "path": str(path),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    code = {
        name: dump(tmp_path / f"{name}.json", {})
        for name in ("driver", "launcher", "collector")
    }
    config = {
        "schema": s.SCHEMA,
        "worker_id": "h100",
        "seed": s.SEED,
        "plan": plan_b,
        "prospective_inputs": inputs_b,
        "plan_approval": approval_b,
        "calibration_acceptance": acceptance_b,
        "calibration_result": result_b,
        "calibration_physical_closure": closure_b,
        "fresh_dev_acceptance": fresh_b,
        "fresh_dev_cases": fresh_cases_b,
        "source_prerequisites": source_b,
        "previous_failure": previous_b,
        "cases": cases_b,
        "accepted_target_model_manifest": target_b,
        "models": {},
        "manifest": manifest_b,
        "helpers": helpers,
        "code": code,
        "cuda": s.CUDA,
        "lock": s.LOCK,
        "output_root": s.OUTPUT_ROOT,
        "timeout_seconds": 1800,
        "inner_timeout_seconds": 1680,
        "dimensions": s.DIMENSIONS,
        "initializer": s.INITIALIZER,
        "flags": s.FLAGS,
    }
    return config


def test_validate_config_accepts_frozen_map_sources_and_fresh_dev(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = load_subject()
    config = fixture(tmp_path, s, monkeypatch)
    validated = s.validate_config(config)
    assert len(validated["source"]["sources"]) == 16
    assert validated["mapping"] == [
        1,
        3,
        3,
        5,
        6,
        6,
        6,
        7,
        8,
        8,
        10,
        10,
        10,
        10,
        12,
        16,
        16,
        16,
        16,
        16,
        18,
        18,
        20,
        22,
        22,
        22,
        22,
        22,
        22,
        22,
        22,
        22,
        22,
        22,
        22,
        22,
        23,
        23,
        28,
        30,
    ]


def test_actual_accepted_metadata_and_all_helpers_validate_cpu_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = load_subject()
    config = fixture(tmp_path, s, monkeypatch)
    accepted_case_digest = (
        "5ee5681611b3b5058a1c50acd8d6b5a6217dc0446776948017bd0866a6dc9b74"
    )
    monkeypatch.setattr(s, "CASE_DIGEST", accepted_case_digest)
    monkeypatch.setattr(
        s,
        "SOURCE_PREREQUISITES_SHA256",
        "444e2743e2002081f47eaf9c3a999b0243de1ec1f21941c9bc517b79d60fd925",
    )
    accepted_initializer = {
        **s.INITIALIZER,
        "case_ids_sha256": accepted_case_digest,
    }
    monkeypatch.setattr(s, "INITIALIZER", accepted_initializer)
    config["initializer"] = accepted_initializer
    results = PARENT.parent
    calibration = PARENT / "calibration-v1"
    training = results / "olmo-granite-route-v1/training-admission-retry-v1"
    training_config = json.loads((training / "protocol-h100-v1.json").read_text())
    training_result = json.loads(
        (training / "retrieved-training-v1/run-v1/result.json").read_text()
    )
    config.update(
        {
            "plan": bind(PARENT / "PLAN.md"),
            "prospective_inputs": bind(PARENT / "prospective-inputs-v1.json"),
            "plan_approval": bind(PARENT / "prospective-plan-review-v1.json"),
            "calibration_acceptance": bind(
                calibration / "calibration-independent-acceptance-v1.json"
            ),
            "calibration_result": bind(
                calibration / "retrieved-calibration-v1/run-v1/result.json"
            ),
            "calibration_physical_closure": bind(
                calibration / "calibration-physical-closure-v1.json"
            ),
            "source_prerequisites": bind(
                PARENT / "initialization-source-prerequisites-v1.json"
            ),
            "cases": bind(results / "olmo-granite-route-v1/data-v1/cases-v1.json"),
            "accepted_target_model_manifest": bind(
                training / "retrieved-training-v1/run-v1/model-before.json"
            ),
            "manifest": bind(
                results / "native-relative-transfer-v1/roster-manifest-v1.json"
            ),
            "models": training_config["models"],
        }
    )
    assert (
        training_result["model_before"]["sha256"]
        == config["accepted_target_model_manifest"]["sha256"]
    )
    helper_bindings: dict[str, dict[str, Any]] = {}
    for name in sorted(s.HELPERS - {"selected_layer_training"}):
        expected = training_config["helpers"][name]
        matches = [
            path
            for path in results.rglob(f"{name}.py")
            if path.stat().st_size == expected["bytes"]
            and hashlib.sha256(path.read_bytes()).hexdigest() == expected["sha256"]
        ]
        assert matches, f"missing accepted helper: {name}"
        helper_bindings[name] = bind(matches[0])
    helper_bindings["selected_layer_training"] = bind(
        PARENT / "selected_layer_training.py"
    )
    config["helpers"] = helper_bindings
    validated = s.validate_config(config, stat_sources=False)
    modules = s.load_helpers(config)
    assert len(validated["source"]["sources"]) == 16
    assert sorted(modules) == sorted(s.HELPERS)
    torch = pytest.importorskip("torch")
    assert torch.cuda.is_initialized() is False


@pytest.mark.parametrize(
    "mutation",
    ["fresh_missing", "fresh_digest", "source_stat", "source_order", "mapping"],
)
def test_validate_config_fails_closed_on_lineage_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str
) -> None:
    s = load_subject()
    config = fixture(tmp_path, s, monkeypatch)
    if mutation.startswith("fresh"):
        value = json.loads(Path(config["fresh_dev_acceptance"]["path"]).read_text())
        if mutation == "fresh_missing":
            value["final_dev_frozen"] = False
        else:
            value["ordered_case_ids_sha256"] = "0" * 64
        config["fresh_dev_acceptance"] = dump(
            Path(config["fresh_dev_acceptance"]["path"]), value
        )
    elif mutation == "source_stat":
        Path(config["source_prerequisites"]["path"]).parent.joinpath(
            "source-00.pt"
        ).write_bytes(b"changed")
    elif mutation == "source_order":
        value = json.loads(Path(config["source_prerequisites"]["path"]).read_text())
        value["sources"][0]["initialization_order"] = 1
        config["source_prerequisites"] = dump(
            Path(config["source_prerequisites"]["path"]), value
        )
        monkeypatch.setattr(
            s, "SOURCE_PREREQUISITES_SHA256", config["source_prerequisites"]["sha256"]
        )
    else:
        value = json.loads(Path(config["calibration_result"]["path"]).read_text())
        value["mapping"]["source_by_target"][0] = 0
        config["calibration_result"] = dump(
            Path(config["calibration_result"]["path"]), value
        )
        acceptance = json.loads(
            Path(config["calibration_acceptance"]["path"]).read_text()
        )
        acceptance["result"] = config["calibration_result"]
        config["calibration_acceptance"] = dump(
            Path(config["calibration_acceptance"]["path"]), acceptance
        )
    with pytest.raises(s.InitializationError):
        s.validate_config(config)


def test_helper_import_uses_exact_reviewed_selected_helper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = load_subject()
    config = fixture(tmp_path, s, monkeypatch)
    modules = s.load_helpers(config)
    assert modules["selected_layer_training"].mapping_for("primary_monotone")[0] == 1
    config["helpers"]["selected_layer_training"]["sha256"] = "0" * 64
    with pytest.raises(s.InitializationError, match="helper changed"):
        s.load_helpers(config)


def test_seeded_control_requires_equal_nonaliased_primary_map() -> None:
    torch = pytest.importorskip("torch")
    s = load_subject()

    class Selected:
        @staticmethod
        def mapping_for(_label):
            return (1, 3)

    parent = torch.nn.Linear(3, 2)
    control = torch.nn.Linear(3, 2)
    control.load_state_dict(parent.state_dict())
    proof = s.seeded_control_proof(parent, control, torch, Selected)
    assert (
        proof["pre_initialization_state_equal"] is True
        and proof["storage_aliased"] is False
    )
    control.weight.data.add_(1)
    with pytest.raises(s.InitializationError):
        s.seeded_control_proof(parent, control, torch, Selected)


def test_schema_less_accepted_fit_source_payload_boundary(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    s = load_subject()
    prefix_ids = [1, 2, 3]
    path = tmp_path / "source.pt"
    payload = {
        "source": torch.zeros(32, 3, 8192, dtype=torch.float32),
        "case_id": "case",
        "article_sha256": "a" * 64,
        "source_geometry": {"token_count": 3},
        "prefix_ids": prefix_ids,
        "prefix_sha256": "b" * 64,
        "source_only_trace": [],
        "prefill_proof": {"prefix_tokens_forwarded": 3},
    }
    torch.save(payload, path)
    row = {
        "path": str(path),
        "accepted_stat": s.stat_row(path),
        "case_id": "case",
        "shape": [32, 3, 8192],
        "prefix_ids_sha256": s.canonical(prefix_ids),
    }
    loaded = s.load_source(row, torch)
    assert loaded["source"].shape == (32, 3, 8192)
    payload["unexpected"] = True
    torch.save(payload, path)
    row["accepted_stat"] = s.stat_row(path)
    with pytest.raises(s.InitializationError, match="payload changed"):
        s.load_source(row, torch)


def test_source_load_rejects_stat_change_during_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    s = load_subject()
    path = tmp_path / "source.pt"
    prefix_ids = [1, 2, 3]
    payload = {
        "source": torch.zeros(32, 3, 8192, dtype=torch.float32),
        "case_id": "case",
        "article_sha256": "a" * 64,
        "source_geometry": {"token_count": 3},
        "prefix_ids": prefix_ids,
        "prefix_sha256": "b" * 64,
        "source_only_trace": [],
        "prefill_proof": {"prefix_tokens_forwarded": 3},
    }
    torch.save(payload, path)
    row = {
        "path": str(path),
        "accepted_stat": s.stat_row(path),
        "case_id": "case",
        "shape": [32, 3, 8192],
        "prefix_ids_sha256": s.canonical(prefix_ids),
    }
    original_load = torch.load

    def changing_load(*args: Any, **kwargs: Any) -> Any:
        loaded = original_load(*args, **kwargs)
        path.write_bytes(path.read_bytes() + b"changed")
        return loaded

    monkeypatch.setattr(torch, "load", changing_load)
    with pytest.raises(s.InitializationError, match="changed during load"):
        s.load_source(row, torch)


def test_declaration_binds_flat_render_and_hook_batch_domains() -> None:
    s = load_subject()
    prefix_ids = [11, 12, 13]
    source = SimpleNamespace(shape=(32, 5, 8192))
    target = SimpleNamespace(shape=(40, 3, 2048))
    plan = SimpleNamespace(weight=SimpleNamespace(numel=lambda: 7))
    row = {"case_id": "case", "accepted_stat": {"bytes": 1}}
    declaration = s.source_declaration(
        row, source, target, plan, {"prefix_ids": prefix_ids}
    )
    trace = {"input_ids_sha256": s.canonical([prefix_ids])}
    render_checks = {
        "prefix_ids": {"count": len(prefix_ids), "sha256": s.canonical(prefix_ids)}
    }
    assert declaration["target_tokens"] == render_checks["prefix_ids"]["count"]
    assert declaration["prefix_ids_sha256"] == render_checks["prefix_ids"]["sha256"]
    assert declaration["target_batch_ids_sha256"] == trace["input_ids_sha256"]
    assert declaration["prefix_ids_sha256"] != declaration["target_batch_ids_sha256"]


def test_runtime_trace_is_exactly_sixteen_prefix_only_forwards() -> None:
    s = load_subject()
    rows = [
        {
            "purpose": "selected_layer_initialization_prefix",
            "cache_present": False,
            "input_ids_sha256": f"{index:064x}",
        }
        for index in range(16)
    ]
    receipt = s.runtime_trace_receipt(rows)
    assert receipt["prefix_forwards"] == 16
    assert receipt["suffix_forwards"] == 0
    assert receipt["rows"] == rows
    rows[-1]["cache_present"] = True
    with pytest.raises(s.InitializationError, match="forward trace changed"):
        s.runtime_trace_receipt(rows)


def test_trace_accumulator_survives_prefix_helper_trace_resets() -> None:
    s = load_subject()
    accumulated: list[dict[str, Any]] = []
    runtime = SimpleNamespace(trace=[])
    for index in range(16):
        runtime.trace.clear()
        runtime.trace.append(
            {
                "purpose": "selected_layer_initialization_prefix",
                "cache_present": False,
                "input_ids_sha256": f"{index:064x}",
            }
        )
        s.accumulate_runtime_trace(accumulated, runtime.trace)
    assert len(runtime.trace) == 1
    receipt = s.runtime_trace_receipt(accumulated)
    assert receipt["prefix_forwards"] == 16
    assert [row["input_ids_sha256"] for row in receipt["rows"]] == [
        f"{index:064x}" for index in range(16)
    ]


def test_pinned_prefix_helper_replaces_trace_with_one_current_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    s = load_subject()
    helper_path = PARENT.parent / "layer-correspondence-audit-v1/transfer_runtime.py"
    assert hashlib.sha256(helper_path.read_bytes()).hexdigest() == (
        "050f4420748e76afcf77503c95a4bab7731e8293df906ca79d1149295754072e"
    )
    for name in (
        "transfer_runtime",
        "roster_runtime",
        "mesh_architectures",
        "mesh_rendering",
    ):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.syspath_prepend(str(helper_path.parent))
    helper = importlib.import_module("transfer_runtime")

    class Cache:
        def get_seq_length(self) -> int:
            return 3

    runtime = SimpleNamespace(
        torch=torch,
        device=torch.device("cpu"),
        trace=[{"stale": True}],
        _native_prefix_length=0,
        _forward_purpose=None,
    )

    class Model:
        def __call__(self, *, input_ids: Any, **_kwargs: Any) -> Any:
            runtime.trace.append(
                {
                    "purpose": runtime._forward_purpose,
                    "input_tokens": int(input_ids.shape[-1]),
                    "cache_present": False,
                    "cache_seq_length": 0,
                    "prefix_tokens_forwarded": runtime._native_prefix_length,
                    "used_native_prefix": True,
                    "generated_native_prefix": True,
                }
            )
            return SimpleNamespace(past_key_values=Cache())

    runtime.model = Model()
    rendered = {
        "prefix_ids": [1, 2, 3],
        "continuation_ids": list(range(65)),
        "target_ids": list(range(1, 65)),
        "decoder_seed_id": 0,
    }
    helper.prefix_cache(runtime, rendered, "selected_layer_initialization_prefix")
    assert runtime.trace == [
        {
            "purpose": "selected_layer_initialization_prefix",
            "input_tokens": 3,
            "cache_present": False,
            "cache_seq_length": 0,
            "prefix_tokens_forwarded": 3,
            "used_native_prefix": True,
            "generated_native_prefix": True,
        }
    ]
    accumulated: list[dict[str, Any]] = []
    s.accumulate_runtime_trace(accumulated, runtime.trace)
    assert accumulated == runtime.trace


def test_raw_trace_is_durable_before_aggregate_rejection(tmp_path: Path) -> None:
    s = load_subject()
    invalid = [
        {
            "purpose": "selected_layer_initialization_prefix",
            "cache_present": False,
        }
    ]
    with pytest.raises(s.InitializationError, match="forward trace changed"):
        s.write_runtime_trace_evidence(tmp_path, invalid)
    raw = json.loads((tmp_path / "runtime-trace-raw.json").read_text())
    assert raw["rows_observed"] == 1 and raw["rows"] == invalid
    assert not (tmp_path / "runtime-trace.json").exists()


def test_previous_failure_is_required_and_exact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = load_subject()
    config = fixture(tmp_path, s, monkeypatch)
    changed = json.loads(Path(config["previous_failure"]["path"]).read_text())
    changed["verdict"] = "OTHER"
    changed_binding = dump(tmp_path / "changed-failure.json", changed)
    config["previous_failure"] = changed_binding
    monkeypatch.setattr(s, "PREVIOUS_FAILURE_SHA256", changed_binding["sha256"])
    with pytest.raises(s.InitializationError, match="predecessor failure"):
        s.validate_config(config)


def test_validate_only_stats_sources_before_any_tensor_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = load_subject()
    config = fixture(tmp_path, s, monkeypatch)
    monkeypatch.setattr(
        s, "load_helpers", lambda _config: {name: object() for name in s.HELPERS}
    )
    receipt = s.validate_only(config)
    assert (
        receipt["source_files_statted"] == 16
        and receipt["tensor_values_loaded"] == 0
        and receipt["fresh_dev_frozen"] is True
    )
