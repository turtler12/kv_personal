from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "qwen_granite_fit_probe_tested", HERE / "fit_probe.py"
)
assert SPEC is not None and SPEC.loader is not None
subject = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(subject)


def test_qwen_geometry_parameter_and_checkpoint_arithmetic_is_exact() -> None:
    width = 2 * subject.DIMENSIONS["source_width"]
    target_layers = subject.DIMENSIONS["target_layers"]
    target_width = subject.DIMENSIONS["target_width"]
    rank = subject.DIMENSIONS["rank"]
    residual_rank = subject.DIMENSIONS["residual_rank"]
    position_features = 8
    parameters = target_layers * (
        width * rank
        + rank * target_width
        + target_width
        + rank * residual_rank
        + residual_rank * target_width
        + 2 * position_features * rank
        + 2 * rank
    )
    assert subject.DIMENSIONS == {
        "source_layers": 36,
        "source_width": 2048,
        "target_layers": 40,
        "target_width": 2048,
        "rank": 256,
        "residual_rank": 64,
    }
    assert parameters == subject.PARAMETERS == 69_079_040
    float_buffer_elements = target_layers * (2 * width + 2 * target_width)
    selected_int64_bytes = target_layers * 8
    assert parameters * 4 + float_buffer_elements * 4 + selected_int64_bytes == 278_282_560


def test_actual_mapped_adapter_installs_exact_36_to_40_normalized_depth_map() -> None:
    helper_root = (
        HERE.parent
        / "phi-granite-selected-layer-comparison-v1/admission-retry-v1/upload-v1"
    )
    subject.load_module("mesh_rendering", helper_root / "mesh_rendering.py")
    mesh = subject.load_module("retry_mesh_adapter", helper_root / "mesh_adapter.py")
    selected = subject.load_module(
        "retry_selected_layer_training", HERE / "selected_layer_training.py"
    )
    expected = tuple(round(i * 35 / 39) for i in range(40))
    adapter_class = selected.mapped_adapter_class(
        mesh.PositionAwareAdapter, "normalized_depth", torch
    )
    adapter = adapter_class(
        source_layers=36,
        source_width=8,
        target_layers=40,
        target_width=8,
        rank=4,
        residual_rank=2,
    )
    assert tuple(adapter.selected.tolist()) == expected
    assert selected.mapping_for("normalized_depth") == expected
    assert expected[0] == 0 and expected[-1] == 35
    assert set(expected) == set(range(36))
    assert adapter._selected_layer_sha256 == selected.canonical(list(expected))
    assert subject.validate_layer_mapping(
        {"selected_layer_training": selected}
    ) == expected
    stale = SimpleNamespace(
        DIMENSIONS={**subject.DIMENSIONS, "source_layers": 32},
        mapping_for=lambda _label: expected,
    )
    with pytest.raises(subject.FitProbeError, match="helper geometry"):
        subject.validate_layer_mapping({"selected_layer_training": stale})


def test_fit_gate_exact_plan_classifications_and_negative_guard() -> None:
    improved = subject.fit_gate([1.0, 1.0, 1.0, 1.0], [0.8, 0.8, 0.8, 1.0])
    assert improved["classification"] == "FIT_IMPROVED"
    assert improved["positive_cases"] == 3
    floor = subject.fit_gate([1e-8, -1e-8, 0.0, 1e-7], [0.0, 1e-8, -1e-8, 1e-7])
    assert floor["classification"] == "FIT_AT_NUMERICAL_FLOOR"
    assert (
        subject.fit_gate([1.0] * 4, [0.95] * 4)["classification"]
        == "FIT_NOT_DEMONSTRATED"
    )
    with pytest.raises(subject.FitProbeError, match="roundoff tolerance"):
        subject.fit_gate([-1.1e-5, 0.0, 0.0, 0.0], [0.0] * 4)


def test_training_schedule_is_exact_four_case_cycle() -> None:
    rows = subject.training_schedule(["a", "b", "c", "d"])
    assert len(rows) == 64
    assert rows[:5] == [
        {"step": 1, "epoch": 1, "case_id": "a"},
        {"step": 2, "epoch": 1, "case_id": "b"},
        {"step": 3, "epoch": 1, "case_id": "c"},
        {"step": 4, "epoch": 1, "case_id": "d"},
        {"step": 5, "epoch": 2, "case_id": "a"},
    ]
    assert rows[-1] == {"step": 64, "epoch": 16, "case_id": "d"}


def test_optimizer_state_proof_replays_real_adamw_and_rejects_missing_state() -> None:
    module = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(
        module.parameters(), lr=1e-5, eps=1e-6, weight_decay=0.01, foreach=False
    )
    module(torch.ones(1, 3)).sum().backward()
    optimizer.step()
    proof = subject.optimizer_state_proof(optimizer, module, torch)
    assert proof["step"] == 1
    assert proof["state_entries"] == len(list(module.parameters()))
    optimizer.state.pop(next(iter(module.parameters())))
    with pytest.raises(subject.FitProbeError, match="state inventory"):
        subject.optimizer_state_proof(optimizer, module, torch)


def test_seeded_control_proof_requires_equal_nonaliased_state() -> None:
    torch.manual_seed(7)
    parent = torch.nn.Linear(4, 3)
    torch.manual_seed(7)
    control = torch.nn.Linear(4, 3)
    proof = subject._seeded_control_proof(parent, control, torch)
    assert proof["pre_initialization_state_equal"] is True
    assert proof["storage_aliased"] is False
    with torch.no_grad():
        control.weight.add_(1)
    with pytest.raises(subject.FitProbeError, match="differs from or aliases"):
        subject._seeded_control_proof(parent, control, torch)


def test_capture_sources_sets_native_geometry_and_persists_trace_proof(
    tmp_path: Path,
) -> None:
    class Runtime:
        def __init__(
            self,
            torch_mod: Any,
            _transformers: Any,
            _rendering: Any,
            _manifest: Any,
            alias: str,
            _device: str,
        ) -> None:
            self.torch = torch_mod
            self.alias = alias
            self.identity = subject.SOURCE_IDENTITY
            self.model_artifacts_sha256 = subject.SOURCE_ARTIFACT
            self.model = SimpleNamespace()
            self.tokenizer = SimpleNamespace()
            self.trace: list[dict[str, Any]] = []

    class Rendering:
        @staticmethod
        def render_natural(
            _tokenizer: Any, case: dict[str, Any], scored_tokens: int
        ) -> dict[str, Any]:
            assert scored_tokens == 64
            return case["rendered"]

    class Architectures:
        @staticmethod
        def geometry(_model: Any) -> Any:
            return SimpleNamespace(layers=36, kv_heads=8, head_dim=128)

    class RuntimeAPI:
        @staticmethod
        def capture_source(runtime: Any, rendered: dict[str, Any]) -> Any:
            assert runtime.geometry.layers == 36
            runtime.trace = [{"purpose": "source-prefix-capture"}]
            return torch.zeros(36, len(rendered["prefix_ids"]), 2048)

    class Scoring:
        @staticmethod
        def validate_prefill(trace: Any, prefix: Any, **kwargs: Any) -> dict[str, Any]:
            assert trace == [{"purpose": "source-prefix-capture"}]
            assert kwargs == {"model_id": "qwen3", "purpose": "source-prefix-capture"}
            return {"input_tokens": len(prefix), "validated": True}

    class Roster:
        NativeRuntime = Runtime

        @staticmethod
        def _validate_execution_domain(_torch: Any, _model: Any) -> None:
            return None

        @staticmethod
        def parameter_manifest(_torch: Any, _model: Any) -> dict[str, Any]:
            return {"frozen": True}

        @staticmethod
        def _final_cleanup(_torch: Any, _runtime: Any) -> dict[str, Any]:
            return {"strict_zero": True}

    prefix = [1, 2]
    continuation = list(range(65))
    target = continuation[1:]
    rendered = {
        "prefix_ids": prefix,
        "continuation_ids": continuation,
        "target_ids": target,
        "prefix_sha256": "prefix",
        "geometry": {"pieces": []},
    }
    checks = {
        "prefix_ids": {"count": 2, "sha256": subject.canonical(prefix)},
        "continuation_ids": {"count": 65, "sha256": subject.canonical(continuation)},
        "target_ids": {"count": 64, "sha256": subject.canonical(target)},
    }
    cases = []
    ids = []
    for i in range(20):
        case_id = f"case-{i}"
        ids.append(case_id)
        cases.append(
            {
                "id": case_id,
                "article_sha256": f"{i:064x}",
                "render_checks": {"qwen3": checks},
                "rendered": rendered,
            }
        )
    payload = {"cases": cases, "_fit_selection": {"ordered_union_ids": ids}}
    out = tmp_path / "source"
    out.mkdir()
    captures = subject.capture_sources(
        {"tensor_budget": {"disk_reserve_bytes": 0}},
        payload,
        {},
        out,
        {
            "roster_runtime": Roster,
            "mesh_rendering": Rendering,
            "transfer_runtime": RuntimeAPI,
            "mesh_architectures": Architectures,
            "continuation_scoring": Scoring,
        },
        torch,
        SimpleNamespace(),
    )
    assert len(captures) == 20
    assert captures[ids[0]]["prefill_proof"]["validated"] is True
    saved = torch.load(captures[ids[0]]["file"]["path"], weights_only=True)
    assert saved["source"].dtype == torch.float32
    assert saved["prefix_ids"] == prefix
    assert (out / "cleanup.json").is_file()


def test_evaluate_signature_requires_frozen_native_references() -> None:
    import inspect

    names = list(inspect.signature(subject._evaluate).parameters)
    assert names[names.index("loaded") + 1] == "native_refs"


def test_actual_builder_protocol_roundtrips_current_validator(tmp_path: Path) -> None:
    builder_spec = importlib.util.spec_from_file_location(
        "qwen_fit_builder_tested", HERE / "build_bundle.py"
    )
    assert builder_spec is not None and builder_spec.loader is not None
    builder = importlib.util.module_from_spec(builder_spec)
    builder_spec.loader.exec_module(builder)
    config = builder.protocol()
    helper_root = (
        HERE.parent
        / "phi-granite-selected-layer-comparison-v1/admission-retry-v1/upload-v1"
    )
    local_by_name = {
        "cases-v1.json": HERE / "cases-v1.json",
        "roster-manifest-v1.json": helper_root / "roster-manifest-v1.json",
        **{name: HERE / name for name in builder.EVIDENCE},
        "fit_probe.py": HERE / "fit_probe.py",
        "launch_probe.py": HERE / "launch_probe.py",
        **{path.name: path for path in helper_root.glob("*.py")},
        "selected_layer_training.py": HERE / "selected_layer_training.py",
    }
    for record in [
        *config["helpers"].values(),
        *config["code"].values(),
        config["data"],
        config["manifest"],
        config["selection"],
        config["storage_plan"],
        config["plan"],
        config["plan_approval"],
        config["source_feasibility_acceptance"],
        config["precision_acceptance"],
    ]:
        local = local_by_name[Path(record["path"]).name]
        assert subject.sha256(local) == record["sha256"]
        record["path"] = str(local.resolve())
    path = tmp_path / "protocol.json"
    path.write_text(__import__("json").dumps(config))
    payload = subject.validate_config(config, path, subject.sha256(path))
    assert payload["_fit_selection"]["schedule"] == [
        payload["_fit_selection"]["fit_ids"][i % 4] for i in range(64)
    ]


def test_mid_train_failure_releases_source_and_plan(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import gc
    import weakref

    refs: dict[str, Any] = {}

    class Token:
        pass

    class Source:
        def to(self, _device: str) -> Any:
            value = Token()
            refs["source"] = weakref.ref(value)
            return value

    class Rendering:
        @staticmethod
        def alignment_plan(*_args: Any, **_kwargs: Any) -> Any:
            value = Token()
            refs["plan"] = weakref.ref(value)
            return value

    class Train:
        @staticmethod
        def train_step(*_args: Any) -> Any:
            raise RuntimeError("mid-train-primary")

    class Cuda:
        @staticmethod
        def synchronize() -> None:
            return None

        @staticmethod
        def empty_cache() -> None:
            return None

    fake_torch = SimpleNamespace(cuda=Cuda())
    monkeypatch.setattr(subject, "_render", lambda *_args: {"geometry": {}})
    with pytest.raises(RuntimeError, match="mid-train-primary"):
        subject._train_one_update(
            {"step": 1},
            {},
            {"source": Source(), "source_geometry": {}},
            object(),
            object(),
            object(),
            {},
            tmp_path / "resources.jsonl",
            {
                "mesh_rendering": Rendering,
                "train_core": Train,
                "resource_guard": object(),
            },
            fake_torch,
        )
    gc.collect()
    assert refs["source"]() is None
    assert refs["plan"]() is None


def _initialization_failure_fixture(
    tmp_path: Path, *, target_failure: bool
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    import weakref

    refs: dict[str, Any] = {}
    cleanup: dict[str, Any] = {}

    class Token:
        pass

    class Runtime:
        alias = "granite"
        identity = subject.TARGET_IDENTITY
        model_artifacts_sha256 = subject.TARGET_ARTIFACT
        load_precision_evidence = {"domain": "bfloat16_load_fp32_execution"}

        def __init__(self) -> None:
            self.model = SimpleNamespace()
            self.tokenizer = SimpleNamespace()
            self.trace: list[dict[str, Any]] = []

    runtime = Runtime()

    class Roster:
        @staticmethod
        def _validate_execution_domain(*_args: Any) -> None:
            return None

        @staticmethod
        def parameter_manifest(_torch: Any, _model: Any) -> dict[str, Any]:
            return {"manifest_sha256": "m", "finite": True, "tensors": []}

        @staticmethod
        def _final_cleanup(_torch: Any, value: Any) -> dict[str, Any]:
            cleanup["called"] = True
            value.trace.clear()
            del value.model
            return {"strict_zero": True, "allocated_bytes": 0, "reserved_bytes": 0}

    class Selected:
        @staticmethod
        def build_bf16_runtime(*_args: Any, **_kwargs: Any) -> Any:
            return runtime

    class Rendering:
        @staticmethod
        def render_natural(
            _tokenizer: Any, case: dict[str, Any], scored_tokens: int
        ) -> Any:
            assert scored_tokens == 64
            return case["rendered"]

        @staticmethod
        def alignment_plan(*_args: Any, **_kwargs: Any) -> Any:
            return SimpleNamespace(
                to_dense=lambda: torch.ones(1, 1), weight=torch.ones(1)
            )

    class Transfer:
        @staticmethod
        def prefix_cache(value: Any, _rendered: Any, _purpose: str) -> Any:
            token = Token()
            refs["target"] = weakref.ref(token)
            value.trace = [{"purpose": "initialization_native_prefix"}]
            return token

        @staticmethod
        def continuation_logits(value: Any, _rendered: Any, purpose: str) -> Any:
            token = Token()
            refs["native"] = weakref.ref(token)
            value.trace = [{"purpose": purpose}]
            return token

    class Architectures:
        @staticmethod
        def cache_to_content(*_args: Any) -> Any:
            raise RuntimeError("mid-target-primary")

    class Scoring:
        @staticmethod
        def validate_prefill(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
            return {"valid": True}

        @staticmethod
        def validate_execution(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
            raise RuntimeError("mid-native-primary")

    prefix = [1]
    continuation = list(range(65))
    target_ids = continuation[1:]
    rendered = {
        "prefix_ids": prefix,
        "continuation_ids": continuation,
        "target_ids": target_ids,
        "geometry": {},
    }
    checks = {
        "prefix_ids": {"count": 1, "sha256": subject.canonical(prefix)},
        "continuation_ids": {"count": 65, "sha256": subject.canonical(continuation)},
        "target_ids": {"count": 64, "sha256": subject.canonical(target_ids)},
    }
    case = {
        "id": "case",
        "article_sha256": "a" * 64,
        "render_checks": {"granite": checks},
        "rendered": rendered,
    }
    payload = {
        "cases": [case],
        "_fit_selection": {
            "initialization_ids": ["case"] if target_failure else [],
            "fit_ids": [] if target_failure else ["case"],
        },
    }
    loaded = {"case": {"source": torch.ones(1, 1, 1), "source_geometry": {}}}
    mods = {
        "roster_runtime": Roster,
        "mesh_rendering": Rendering,
        "mesh_architectures": Architectures,
        "selected_layer_training": Selected,
        "mesh_adapter": SimpleNamespace(),
        "transfer_runtime": Transfer,
        "continuation_scoring": Scoring,
    }
    config = {"seed": 2026100222, "tensor_budget": {"disk_reserve_bytes": 0}}
    return config, payload, loaded, {"mods": mods, "refs": refs, "cleanup": cleanup}


@pytest.mark.parametrize(
    ("target_failure", "message", "ref_name"),
    [(True, "mid-target-primary", "target"), (False, "mid-native-primary", "native")],
)
def test_initialization_capture_failure_releases_transient_and_preserves_primary(
    tmp_path: Path, target_failure: bool, message: str, ref_name: str
) -> None:
    import gc

    config, payload, loaded, context = _initialization_failure_fixture(
        tmp_path, target_failure=target_failure
    )
    out = tmp_path / "initialization"
    training = tmp_path / "training"
    out.mkdir()
    training.mkdir()
    with pytest.raises(RuntimeError, match=message):
        subject._adapter_and_initialization(
            config,
            payload,
            {"models": {"granite": {}}},
            {},
            loaded,
            out,
            training,
            context["mods"],
            torch,
            SimpleNamespace(),
        )
    gc.collect()
    assert context["refs"][ref_name]() is None
    assert context["cleanup"]["called"] is True
    assert (
        __import__("json").loads((out / "stage-error.json").read_text())[
            "error_message"
        ]
        == message
    )


def test_initialization_cleanup_secondary_does_not_replace_primary(
    tmp_path: Path,
) -> None:
    import gc

    config, payload, loaded, context = _initialization_failure_fixture(
        tmp_path, target_failure=True
    )

    def cleanup_failure(*_args: Any) -> Any:
        raise RuntimeError("cleanup-secondary")

    context["mods"]["roster_runtime"]._final_cleanup = cleanup_failure
    out = tmp_path / "initialization"
    training = tmp_path / "training"
    out.mkdir()
    training.mkdir()
    with pytest.raises(RuntimeError, match="mid-target-primary"):
        subject._adapter_and_initialization(
            config,
            payload,
            {"models": {"granite": {}}},
            {},
            loaded,
            out,
            training,
            context["mods"],
            torch,
            SimpleNamespace(),
        )
    gc.collect()
    assert context["refs"]["target"]() is None
    assert "cleanup-secondary" in (out / "cleanup-error.json").read_text()
    assert "mid-target-primary" in (out / "stage-error.json").read_text()
