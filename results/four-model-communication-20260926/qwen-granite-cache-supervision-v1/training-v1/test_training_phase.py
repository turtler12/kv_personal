from __future__ import annotations

import ast
import importlib.util
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any
import zipfile

import pytest
import torch

HERE = Path(__file__).resolve().parent
PHASE_PATH = HERE / "training_phase.py"
ROOT = HERE.parent.parent


def load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


phase = load(PHASE_PATH, "cache_supervision_training_phase_test")
objective = load(
    HERE.parent / "feasibility-v1/objective_switch.py", "cache_objective_test"
)


def test_fixed_scientific_contract_is_paired_same_architecture() -> None:
    assert (
        phase.CONFIG_SCHEMA
        == "qwen-granite-cache-supervision-paired-training-config/v1"
    )
    assert (
        phase.RESULT_SCHEMA
        == "qwen-granite-cache-supervision-paired-training-result/v1"
    )
    assert phase.ARMS == ("pure_kl_control", "kl_cache_0p02_treatment")
    assert (phase.UPDATES, phase.PRIOR_UPDATES, phase.CUMULATIVE_UPDATES) == (
        960,
        2496,
        3456,
    )
    assert (
        phase.SCHEDULE_SHA256
        == "c9c899cd0872f565dcf19badf05bf237f10f325ad7550ddb5584741501c77a32"
    )
    assert phase.BASE_PARAMETERS == phase.TREATMENT_PARAMETERS == 69_079_040
    assert phase.BASE_STATE_NAMES == phase.TREATMENT_STATE_NAMES
    assert phase.BASE_STATE_NAMES == phase.TREATMENT_SERIALIZATION_NAMES
    assert "capacity_adapter" not in phase.HELPERS
    assert {
        "objective_switch",
        "objective_review",
        "feasibility_acceptance",
        "cache_capture_acceptance",
    } <= phase.TOP_KEYS


def test_schedule_is_exact_and_permutation_sensitive() -> None:
    data = json.loads(
        (
            ROOT / "qwen-granite-matched-fresh-coverage-v1/data-v1/cases-v1.json"
        ).read_text()
    )
    rows = phase.schedule(data["training_order"])
    assert len(rows) == 960
    assert phase.canonical(rows) == phase.SCHEDULE_SHA256
    changed = list(data["training_order"])
    changed[0], changed[1] = changed[1], changed[0]
    with pytest.raises(phase.TrainingPhaseError, match="schedule"):
        phase.schedule(changed)


def test_both_arms_have_identical_state_geometry_and_no_added_tensors() -> None:
    assert phase.state_specs(phase.DIMENSIONS, phase.CONTROL) == phase.state_specs(
        phase.DIMENSIONS, phase.TREATMENT
    )

    def manifest(changed: bool) -> dict[str, Any]:
        rows = [
            {
                "name": name,
                "shape": shape,
                "dtype": dtype,
                "count": math.prod(shape),
                "native_sha256": f"{'b' if changed else 'a'}-{name}",
            }
            for name, (shape, dtype) in sorted(
                phase.state_specs(phase.DIMENSIONS, phase.CONTROL).items()
            )
            if dtype == "torch.float32"
        ]
        return {"tensors": rows, "manifest_sha256": "end" if changed else "start"}

    start = manifest(False)
    for arm in phase.ARMS:
        proof = phase.endpoint_change_proof(start, manifest(True), arm)
        assert proof["added_tensors"] == 0
        assert proof["base_tensors"] == 13
        assert proof["changed_base_tensors"] == 13


def test_plain_cpu_state_is_identical_fourteen_storage_inventory_for_both_arms() -> (
    None
):
    dimensions = {
        "source_layers": 2,
        "source_width": 4,
        "target_layers": 3,
        "target_width": 5,
        "rank": 2,
        "residual_rank": 2,
    }

    class TinyStateAdapter(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            specs = phase.state_specs(dimensions, phase.CONTROL)
            for name in phase.BASE_STATE_NAMES[:9]:
                shape, _ = specs[name]
                self.register_parameter(name, torch.nn.Parameter(torch.zeros(shape)))
            selected_shape, _ = specs["selected"]
            self.register_buffer(
                "selected", torch.zeros(selected_shape, dtype=torch.int64)
            )
            for name in phase.BASE_STATE_NAMES[10:]:
                shape, _ = specs[name]
                self.register_buffer(name, torch.zeros(shape))

    adapter = TinyStateAdapter()
    assert tuple(adapter.state_dict()) == phase.BASE_STATE_NAMES
    for arm in phase.ARMS:
        state = phase._plain_cpu_state(adapter, torch, arm, dimensions)
        assert tuple(state) == phase.BASE_STATE_NAMES
        assert len(state) == 14
        assert len({item.untyped_storage().data_ptr() for item in state.values()}) == 14


def test_objective_is_the_only_arm_delta_and_arithmetic_is_exact() -> None:
    ce = torch.tensor(9.0, requires_grad=True)
    kl = torch.tensor(0.3, requires_grad=True)
    mse = torch.tensor(2.0, requires_grad=True)
    control = objective.combine(phase.CONTROL, ce, kl, mse)
    treatment = objective.combine(phase.TREATMENT, ce, kl, mse)
    assert torch.equal(control, 0.0 * ce + kl + 0.0 * mse)
    assert torch.equal(treatment, 0.0 * ce + kl + 0.02 * mse)
    assert treatment.item() - control.item() == pytest.approx(0.04)
    assert (
        objective.specification(phase.CONTROL)["normalized_prefix_cache_mse_weight"]
        == 0.0
    )
    assert (
        objective.specification(phase.TREATMENT)["normalized_prefix_cache_mse_weight"]
        == 0.02
    )


class TinyAdapter(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.base = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
        self.register_buffer("y_scale", torch.ones(1))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.base * value


@pytest.mark.parametrize("arm", phase.ARMS)
def test_forward_backward_executes_fixed_objective_and_real_cache_gradient(
    arm: str,
) -> None:
    class Output:
        def __init__(self, logits: torch.Tensor, past_key_values: torch.Tensor) -> None:
            self.logits = logits
            self.past_key_values = past_key_values

    class Recipient(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.ones(1), requires_grad=False)

        def forward(
            self,
            *,
            input_ids: torch.Tensor,
            past_key_values: torch.Tensor | None = None,
            use_cache: bool,
            logits_to_keep: int,
        ) -> Output:
            del input_ids, use_cache
            if past_key_values is None:
                return Output(torch.zeros(1, logits_to_keep, 7), torch.zeros(1, 2, 2))
            scalar = past_key_values.sum()
            basis = torch.arange(7, dtype=scalar.dtype)
            logits = (scalar * basis).reshape(1, 1, 7).expand(1, logits_to_keep, 7)
            return Output(logits, past_key_values)

    class Runtime:
        def __init__(self) -> None:
            self.model = Recipient().eval()
            self.trace: list[dict[str, Any]] = []
            self.alias = "granite"
            self._native_prefix_length = 0
            self._forward_purpose: str | None = None

        def ids(self, values: list[int]) -> torch.Tensor:
            self.trace.append({"purpose": self._forward_purpose})
            return torch.tensor([values], dtype=torch.long)

    class MeshAdapter:
        @staticmethod
        def map_content(
            adapter: TinyAdapter, source: torch.Tensor, plan: object
        ) -> torch.Tensor:
            del plan
            return adapter(source)

    class Architectures:
        @staticmethod
        def cache_to_content(value: torch.Tensor, model: Recipient) -> torch.Tensor:
            del model
            return value

        @staticmethod
        def content_to_cache(value: torch.Tensor, model: Recipient) -> torch.Tensor:
            del model
            return value

        @staticmethod
        def cache_pairs(value: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
            return [(value, value)]

    class Scoring:
        @staticmethod
        def validate_execution(*args: Any, **kwargs: Any) -> dict[str, Any]:
            del args, kwargs
            return {"validated": True}

    class TrainCore:
        @staticmethod
        def _normalized_cache_mse(
            predicted: torch.Tensor,
            teacher: torch.Tensor,
            scale: torch.Tensor,
            torch_module: Any,
        ) -> torch.Tensor:
            del torch_module
            return ((predicted - teacher) / scale).square().mean()

    adapter = TinyAdapter()
    runtime = Runtime()
    modules = {
        "mesh_adapter": MeshAdapter,
        "mesh_architectures": Architectures,
        "continuation_scoring": Scoring,
        "train_core": TrainCore,
        "objective_switch": objective,
    }
    rendered = {
        "prefix_ids": [1, 2],
        "continuation_ids": [1] + [index % 7 for index in range(64)],
        "target_ids": [index % 7 for index in range(64)],
    }
    measured = phase.forward_backward(
        runtime,
        adapter,
        torch.tensor([[[2.0], [3.0]]]),
        object(),
        rendered,
        modules,
        torch,
        arm=arm,
        pass_index=1,
    )
    measured.pop("_keepalive").clear()
    assert measured["objective"] == objective.specification(arm)
    assert measured["objective_arithmetic_raw_equal"] is True
    assert measured["input_cache_gradient_norm"] > 0
    assert (
        measured["cache_supervision_contribution"] > 0
        if arm == phase.TREATMENT
        else measured["cache_supervision_contribution"] == 0
    )
    assert measured["gradients"]["parameters"] == 1


def test_serializer_contract_has_identical_fourteen_storage_endpoints() -> None:
    source = PHASE_PATH.read_text()
    assert "pickle_protocol=2" in source
    assert "278_282_560" in source
    assert "341_197_120" not in source
    assert "374_751_552" not in source
    assert "686_588_544" not in source
    assert '"added_tensors": 0' in source
    assert "upgrade_capacity_adapter" not in source
    assert "map_capacity_content" not in source


def test_archive_inventory_validator_executes(tmp_path: Path) -> None:
    path = tmp_path / "endpoint.pt"
    records = {
        "data.pkl",
        ".format_version",
        ".storage_alignment",
        "byteorder",
        "version",
        ".data/serialization_id",
        *{f"data/{index}" for index in range(14)},
    }
    with zipfile.ZipFile(path, "w") as archive:
        for name in sorted(records):
            archive.writestr(f"endpoint/{name}", b"x")
    phase._validate_archive(path, 14)
    with zipfile.ZipFile(path, "a") as archive:
        archive.writestr("endpoint/extra", b"x")
    with pytest.raises(phase.TrainingPhaseError, match="archive"):
        phase._validate_archive(path, 14)


def test_actual_writer_fsyncs_validates_and_removes_rejected_file(
    tmp_path: Path,
) -> None:
    reviewed_torch = SimpleNamespace(__version__="2.7.0", save=torch.save)
    path = tmp_path / "written.pt"
    size = phase._write_checkpoint(
        path,
        {"state_dict": {"value": torch.zeros(1)}},
        reviewed_torch,
        storage_count=1,
        tensor_bytes=4,
        maximum=1 << 20,
    )
    assert path.stat().st_size == size
    rejected = tmp_path / "rejected.pt"
    with pytest.raises(phase.TrainingPhaseError, match="bound"):
        phase._write_checkpoint(
            rejected,
            {"state_dict": {"value": torch.zeros(1)}},
            reviewed_torch,
            storage_count=1,
            tensor_bytes=4,
            maximum=8,
        )
    assert not rejected.exists()


def test_metadata_writer_completes_partial_writes_and_rejects_zero_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_write = phase.os.write
    calls = 0

    def partial(descriptor: int, raw: memoryview) -> int:
        nonlocal calls
        calls += 1
        return real_write(descriptor, raw[: max(1, len(raw) // 4)])

    monkeypatch.setattr(phase.os, "write", partial)
    path = tmp_path / "complete.json"
    phase.write(path, {"complete": True})
    assert calls > 1
    assert json.loads(path.read_bytes()) == {"complete": True}

    monkeypatch.setattr(phase.os, "write", lambda _descriptor, _raw: 0)
    with pytest.raises(phase.TrainingPhaseError, match="no progress"):
        phase.write(tmp_path / "incomplete.json", {"complete": False})


def test_execution_keeps_full_graph_through_optimizer_step_and_preserves_endpoints() -> (
    None
):
    tree = ast.parse(PHASE_PATH.read_text())
    execute = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "execute"
    )
    text = ast.unparse(execute)
    window = text[text.index("keepalive = measured.pop") :]
    assert (
        window.index("keepalive = measured.pop")
        < window.index("optimizer.step()")
        < window.index("keepalive = pre_clip = None")
    )
    assert "cleanup_partial_endpoints" not in text
    assert "overall_started" in text
    assert "dev_source_values_loaded" in text and "dev_evaluation_performed" in text


def test_cpu_and_failure_schemas_are_study_specific() -> None:
    source = PHASE_PATH.read_text()
    assert "qwen-granite-cache-supervision-paired-training-cpu-validation/v1" in source
    assert "qwen-granite-cache-supervision-paired-training-failed/v1" in source
    assert '"dev_source_tensors_loaded": 0' in source
    assert '"historical_tensor_files_hashed": 0' in source
    assert '"new_endpoint_files_hashed": 2' in source


def test_actual_feasibility_v2_physical_contract_is_accepted() -> None:
    path = (
        HERE.parent
        / "feasibility-objective-contract-v2"
        / "feasibility-objective-contract-v2-physical-closure-v1.json"
    )
    actual = json.loads(path.read_bytes())
    phase.validate_feasibility_physical_contract(actual)
    changed = dict(actual)
    changed["schema"] = "qwen-granite-cache-supervision-feasibility-physical-closure/v1"
    with pytest.raises(
        phase.TrainingPhaseError, match="feasibility physical closure changed"
    ):
        phase.validate_feasibility_physical_contract(changed)
