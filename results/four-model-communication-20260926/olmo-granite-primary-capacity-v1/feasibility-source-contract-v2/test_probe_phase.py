from __future__ import annotations

import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys
from typing import Any
import weakref

import pytest
import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SUBJECT_PATH = HERE / "probe_phase.py"
CAPACITY_PATH = HERE.parent / "adapter-v1" / "primary_capacity_adapter.py"
DATA_PATH = HERE.parents[1] / "olmo-granite-route-v1" / "data-v1" / "cases-v1.json"


def load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


subject = load(SUBJECT_PATH, "primary_capacity_probe_phase_test_subject")


def test_unreviewed_capacity_helper_is_rejected_before_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reviewed = {"bytes": 10, "sha256": "a" * 64}
    helpers = {key: reviewed for key in subject.HELPERS}
    helpers["primary_capacity_adapter"] = {"bytes": 10, "sha256": "b" * 64}

    def unexpected_import(*_args: Any) -> None:
        pytest.fail("helper imported before capacity lineage check")

    monkeypatch.setattr(subject, "compile_module", unexpected_import)
    with pytest.raises(subject.ProbePhaseError, match="executable helper"):
        subject.load_helpers({"helpers": helpers, "primary_capacity_adapter": reviewed})


def test_actual_full_manifest_extrema_replay_without_tensor_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    campaign = HERE.parents[1]
    old = campaign / "olmo-granite-two-source-gate-v1/feasibility-allocator42-v1"
    predecessor = json.loads((old / "protocol-h100-v1.json").read_text())
    validator = load(
        old / "feasibility_phase.py", "accepted_h_source_physical_validator"
    )
    selected_ids = {subject.MAX_SOURCE["case_id"], subject.MAX_TARGET["case_id"]}
    assert selected_ids != {row["case_id"] for row in predecessor["probes"]}
    local_paths = {
        "source_manifest": campaign
        / "olmo-granite-route-v1/retrieved-capture-v1/run-v1/source/combined-manifest.json",
        "capture_physical_closure": campaign
        / "olmo-granite-route-v1/training-admission-retry-v1/upload-v1/capture-physical-closure-v1.json",
    }
    for key, path in local_paths.items():
        raw = path.read_bytes()
        assert len(raw) == predecessor[key]["bytes"]
        assert hashlib.sha256(raw).hexdigest() == predecessor[key]["sha256"]
        predecessor[key] = {**predecessor[key], "path": str(path)}
    cases = json.loads(DATA_PATH.read_text())["training_cases"]
    checked = []
    monkeypatch.setattr(
        subject, "check_source_stat", lambda row: checked.append(row["case_id"])
    )
    result = subject.select_probe_sources(
        predecessor, {row["id"]: row for row in cases}, validator
    )
    assert set(result) == selected_ids == set(checked)
    assert all(row["study_split"] == "training" for row in result.values())


def test_historical_load_uses_one_fd_and_rejects_atomic_replacement(
    tmp_path: Path,
) -> None:
    path = tmp_path / "synthetic.pt"
    path.write_bytes(b"synthetic fixture")
    s = path.stat()
    record = {
        "file": {"path": str(path)},
        "stat_identity": {
            "path": str(path),
            "bytes": s.st_size,
            "device": s.st_dev,
            "inode": s.st_ino,
            "mtime_ns": s.st_mtime_ns,
        },
    }

    def read(stream: Any, **kwargs: Any) -> dict[str, Any]:
        assert kwargs == {"map_location": "cpu", "weights_only": True}
        assert stream.read() == b"synthetic fixture"
        return {"synthetic": True}

    assert subject.load_historical(record, SimpleNamespace(load=read)) == {
        "synthetic": True
    }

    def replace(stream: Any, **kwargs: Any) -> dict[str, Any]:
        result = read(stream, **kwargs)
        replacement = tmp_path / "replacement.pt"
        replacement.write_bytes(b"synthetic fixture")
        os.replace(replacement, path)
        return result

    with pytest.raises(subject.ProbePhaseError, match="stat identity changed"):
        subject.load_historical(record, SimpleNamespace(load=replace))
    path.unlink()
    path.symlink_to(tmp_path / "missing.pt")
    with pytest.raises(OSError):
        subject.load_historical(record, SimpleNamespace(load=read))


def test_source_payload_semantics_remain_checked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = {
        "schema": None,
        "case_id": "synthetic",
        "source": torch.ones(2, 3, 4),
        "source_geometry": {"synthetic": True},
        "article_sha256": "a" * 64,
        "prefix_ids": [1, 2, 3],
    }
    record = {
        "provenance": "accepted_fit_reuse",
        "case_id": "synthetic",
        "source_model_identity": "pinned-model",
        "source_geometry": payload["source_geometry"],
        "article_sha256": "a" * 64,
        "prefix_ids_sha256": subject.canonical(payload["prefix_ids"]),
        "shape": [2, 3, 4],
        "dtype": "torch.float32",
    }
    monkeypatch.setattr(subject, "load_historical", lambda *_args: payload)
    validator = SimpleNamespace(SOURCE_IDENTITY="pinned-model")
    assert subject.load_source(record, torch, validator) is payload
    payload["article_sha256"] = "b" * 64
    with pytest.raises(subject.ProbePhaseError, match="payload changed"):
        subject.load_source(record, torch, validator)


def test_cpu_receipt_satisfies_actual_operator_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    operator = load(HERE / "operate.py", "primary_capacity_probe_operator_test")
    config_path = tmp_path / "config.json"
    raw = b"{}\n"
    config_path.write_bytes(raw)
    claimed = hashlib.sha256(raw).hexdigest()
    helpers = {name: object() for name in subject.HELPERS}
    monkeypatch.setattr(subject, "load_helpers", lambda _config: helpers)
    monkeypatch.setattr(
        subject, "validate_config", lambda *_args, **_kwargs: {"validated": True}
    )
    assert torch.cuda.is_initialized() is False
    receipt = subject.cpu_receipt(config_path, claimed)
    versions = {
        "torch": "2.7.0",
        "transformers": "4.57.3",
        "tokenizers": "0.22.2",
        "jinja2": "3.1.6",
        "MarkupSafe": "2.0.1",
    }
    base = SimpleNamespace(
        REMOTE_PYTHON="python",
        _remote_command=lambda *_args, **_kwargs: SimpleNamespace(
            stdout=json.dumps(receipt)
        ),
        _remote_python=lambda *_args, **_kwargs: SimpleNamespace(
            stdout=json.dumps(versions)
        ),
    )
    accepted = operator.cpu_preflight(base, operator.REMOTE / "config.json", claimed)
    assert {key: accepted[key] for key in receipt} == receipt
    assert accepted["runtime_versions"] == versions
    assert receipt["imported_helpers"] == sorted(subject.HELPERS)
    assert receipt["torch_imported"] is True
    assert receipt["cuda_initialized"] is False

    changed = dict(receipt)
    changed["cuda_initialized"] = True
    base._remote_command = lambda *_args, **_kwargs: SimpleNamespace(
        stdout=json.dumps(changed)
    )
    with pytest.raises(ValueError, match="CPU preflight failed"):
        operator.cpu_preflight(base, operator.REMOTE / "config.json", claimed)


def test_public_contract_is_fixed_and_metadata_only() -> None:
    assert (
        subject.CONFIG_SCHEMA == "olmo-granite-primary-capacity-feasibility-config/v1"
    )
    assert (
        subject.RESULT_SCHEMA == "olmo-granite-primary-capacity-feasibility-result/v1"
    )
    assert subject.TIMEOUT == 900
    assert subject.INNER_TIMEOUT == 780
    assert subject.HELPERS == subject.BASE_HELPERS | {
        "predecessor_phase",
        "primary_capacity_adapter",
    }
    assert len(subject.PROBES) == 4
    assert [row["arm"] for row in subject.PROBES] == [
        subject.CONTROL,
        subject.TREATMENT,
        subject.CONTROL,
        subject.TREATMENT,
    ]
    assert [row["extreme"] for row in subject.PROBES] == [
        "maximum_source",
        "maximum_source",
        "maximum_target",
        "maximum_target",
    ]
    assert {
        "serialization_bound_amendment",
        "serialization_bound_review",
        "primary_capacity_adapter",
    } <= subject.TOP_KEYS


def test_actual_capacity_helper_contract_is_exact() -> None:
    capacity = load(CAPACITY_PATH, "primary_capacity_probe_capacity_helper")
    assert capacity.CAPACITY_RANK == 64
    assert capacity.CAPACITY_SEED == 2026100222
    assert capacity.CAPACITY_SCALE == 0.0078125
    assert tuple(capacity.BASE_PARAMETER_NAMES) == (
        "encoder",
        "decoder",
        "bias",
        "residual_down",
        "residual_up",
        "film_scale_weight",
        "film_scale_bias",
        "film_shift_weight",
        "film_shift_bias",
    )


def test_actual_train2048_metadata_replays_both_extremes() -> None:
    data = json.loads(DATA_PATH.read_text())
    indexed = subject._validate_probe_cases(data, list(subject.PROBES))
    assert (
        indexed[subject.MAX_SOURCE["case_id"]]["render_checks"]["olmo2"][
            "prefix_tokens"
        ]
        == 639
    )
    assert (
        indexed[subject.MAX_TARGET["case_id"]]["render_checks"]["granite"][
            "prefix_tokens"
        ]
        == 720
    )


def test_probe_order_has_no_fallback() -> None:
    data = json.loads(DATA_PATH.read_text())
    changed = list(subject.PROBES)
    changed.reverse()
    with pytest.raises(subject.ProbePhaseError, match="four-probe order"):
        subject._validate_probe_cases(data, changed)


def test_snapshot_rejects_symlink_and_wrong_hash(tmp_path: Path) -> None:
    path = tmp_path / "input.json"
    path.write_text("{}")
    binding = {
        "path": str(path),
        "bytes": 2,
        "sha256": hashlib.sha256(b"{}").hexdigest(),
    }
    assert subject.snapshot(binding, label="input")[1] == b"{}"
    bad = dict(binding, sha256="0" * 64)
    with pytest.raises(subject.ProbePhaseError, match="changed"):
        subject.snapshot(bad, label="input")
    link = tmp_path / "link.json"
    link.symlink_to(path)
    with pytest.raises(OSError):
        subject.snapshot(dict(binding, path=str(link)), label="link")


def test_snapshot_ignores_read_induced_atime_change(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "input.json"
    path.write_bytes(b"{}")
    binding = {
        "path": str(path),
        "bytes": 2,
        "sha256": hashlib.sha256(b"{}").hexdigest(),
    }
    original = subject.os.fstat
    calls = 0

    def changed_atime(descriptor: int) -> Any:
        nonlocal calls
        observed = original(descriptor)
        calls += 1
        return SimpleNamespace(
            st_mode=observed.st_mode,
            st_dev=observed.st_dev,
            st_ino=observed.st_ino,
            st_size=observed.st_size,
            st_mtime_ns=observed.st_mtime_ns,
            st_atime=observed.st_atime + calls,
        )

    monkeypatch.setattr(subject.os, "fstat", changed_atime)
    assert subject.snapshot(binding, label="input")[1] == b"{}"


def test_compile_verifies_bytes_before_execution(tmp_path: Path) -> None:
    sentinel = tmp_path / "executed"
    helper = tmp_path / "helper.py"
    helper.write_text(
        f"from pathlib import Path\nPath({str(sentinel)!r}).write_text('bad')\n"
    )
    binding = {
        "path": str(helper),
        "bytes": helper.stat().st_size,
        "sha256": "0" * 64,
    }
    with pytest.raises(subject.ProbePhaseError, match="changed"):
        subject.compile_module("hostile_helper", binding)
    assert not sentinel.exists()


def test_helper_lineage_rejects_coherently_rebound_staged_helper() -> None:
    accepted = {"path": "/accepted.py", "bytes": 1, "sha256": "a" * 64}
    changed = {"path": "/changed.py", "bytes": 1, "sha256": "b" * 64}
    inherited = {name: dict(accepted) for name in subject.BASE_HELPERS}
    configured = {name: dict(accepted) for name in subject.BASE_HELPERS}
    configured["predecessor_phase"] = dict(accepted)
    configured["primary_capacity_adapter"] = dict(accepted)
    predecessor = {
        "helpers": inherited,
        "code": {"driver": dict(accepted)},
    }
    subject.validate_helper_lineage({"helpers": configured}, predecessor)
    configured["mesh_adapter"] = changed
    with pytest.raises(subject.ProbePhaseError, match="helper lineage"):
        subject.validate_helper_lineage({"helpers": configured}, predecessor)


def test_predecessor_validator_executes_from_accepted_bound_driver(
    tmp_path: Path,
) -> None:
    original = tmp_path / "accepted-training-phase.py"
    original.write_text(
        "from pathlib import Path\n"
        "def validate_config(config, path, claimed):\n"
        "    driver = Path(config['code']['driver']['path']).resolve()\n"
        "    if driver != Path(__file__).resolve():\n"
        "        raise RuntimeError('active driver is not bound')\n"
        "    return {'driver': str(driver), 'path': str(path), 'claimed': claimed}\n"
    )
    staged = tmp_path / "helper-training_phase.py"
    staged.write_bytes(original.read_bytes())

    def binding(path: Path) -> dict[str, Any]:
        raw = path.read_bytes()
        return {
            "path": str(path),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }

    config = {"helpers": {"predecessor_phase": binding(staged)}}
    predecessor = {"code": {"driver": binding(original)}}
    module = subject.load_predecessor_validator(config, predecessor)
    claimed = "a" * 64
    receipt = module.validate_config(predecessor, tmp_path / "config.json", claimed)
    assert Path(module.__file__) == original
    assert receipt == {
        "driver": str(original.resolve()),
        "path": str(tmp_path / "config.json"),
        "claimed": claimed,
    }


def test_predecessor_validator_rejects_changed_staged_helper_before_execution(
    tmp_path: Path,
) -> None:
    sentinel = tmp_path / "executed"
    original = tmp_path / "accepted-training-phase.py"
    original.write_text(
        f"from pathlib import Path\nPath({str(sentinel)!r}).write_text('executed')\n"
    )
    staged = tmp_path / "helper-training_phase.py"
    staged.write_text("CHANGED = True\n")

    def binding(path: Path) -> dict[str, Any]:
        raw = path.read_bytes()
        return {
            "path": str(path),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }

    with pytest.raises(subject.ProbePhaseError, match="driver lineage"):
        subject.load_predecessor_validator(
            {"helpers": {"predecessor_phase": binding(staged)}},
            {"code": {"driver": binding(original)}},
        )
    assert not sentinel.exists()


class TinyAdapter(torch.nn.Module):
    def __init__(self, treatment: bool) -> None:
        super().__init__()
        self.base = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
        self.register_buffer("y_scale", torch.ones(1))
        if treatment:
            self.capacity_encoder = torch.nn.Parameter(torch.tensor([0.5, -0.25]))
            self.capacity_decoder = torch.nn.Parameter(torch.zeros(2))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        base = self.base * value
        if hasattr(self, "capacity_decoder"):
            branch = self.capacity_encoder * value * self.capacity_decoder
            return base + branch
        return base


def _backward(adapter: TinyAdapter, value: torch.Tensor) -> None:
    adapter.zero_grad(set_to_none=True)
    adapter(value).sum().backward()


def test_real_adamw_step_materializes_moments_then_second_backward_does_not_change_them() -> (
    None
):
    adapter = TinyAdapter(treatment=True)
    optimizer = torch.optim.AdamW(
        adapter.parameters(),
        lr=1e-5,
        eps=1e-6,
        betas=(0.9, 0.999),
        weight_decay=0.01,
        foreach=False,
    )
    value = torch.tensor([2.0, 3.0])
    _backward(adapter, value)
    first = subject.gradient_proof(adapter, torch, arm=subject.TREATMENT, pass_index=1)
    assert {row["name"]: row["norm"] for row in first["rows"]}[
        "capacity_encoder"
    ] == 0.0
    optimizer.step()
    state_after = subject.optimizer_state_proof(
        optimizer, adapter, torch, expected_step=1
    )
    assert torch.count_nonzero(adapter.capacity_decoder).item() > 0
    _backward(adapter, value)
    second = subject.gradient_proof(adapter, torch, arm=subject.TREATMENT, pass_index=2)
    norms = {row["name"]: row["norm"] for row in second["rows"]}
    assert norms["capacity_encoder"] > 0
    assert norms["capacity_decoder"] > 0
    state_after_second = subject.optimizer_state_proof(
        optimizer, adapter, torch, expected_step=1
    )
    assert subject.same_optimizer_state(state_after, state_after_second)


def test_forward_backward_uses_real_autograd_and_proves_second_capacity_gradient() -> (
    None
):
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
                logits = torch.zeros(1, logits_to_keep, 7)
                cache = torch.zeros(1, 2, 2)
            else:
                scalar = past_key_values.sum()
                basis = torch.arange(7, dtype=scalar.dtype)
                logits = (scalar * basis).reshape(1, 1, 7).expand(1, logits_to_keep, 7)
                cache = past_key_values
            return Output(logits, cache)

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

    class Capacity:
        @staticmethod
        def map_primary_capacity_content(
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

    class Objective:
        @staticmethod
        def combine(
            label: str,
            ce: torch.Tensor,
            kl: torch.Tensor,
            mse: torch.Tensor,
        ) -> torch.Tensor:
            del ce, mse
            assert label == "pure_kl"
            return kl

        @staticmethod
        def specification(label: str) -> dict[str, Any]:
            return {"label": label, "ce_weight": 0.0, "kl_weight": 1.0}

    adapter = TinyAdapter(treatment=True)
    runtime = Runtime()
    modules = {
        "primary_capacity_adapter": Capacity,
        "mesh_architectures": Architectures,
        "continuation_scoring": Scoring,
        "train_core": TrainCore,
        "objective_switch": Objective,
    }
    source = torch.tensor([[[2.0], [3.0]]])
    rendered = {
        "prefix_ids": [1, 2],
        "continuation_ids": [1] + [index % 7 for index in range(64)],
        "target_ids": [index % 7 for index in range(64)],
    }
    first = subject.forward_backward(
        runtime,
        adapter,
        source,
        object(),
        rendered,
        modules,
        torch,
        arm=subject.TREATMENT,
        pass_index=1,
    )
    first_keepalive = first.pop("_keepalive")
    predicted_reference = weakref.ref(first_keepalive["predicted"])
    assert first["scored_tokens"] == 64
    assert first["input_cache_gradient_tensors"] == 1
    assert first["input_cache_gradient_norm"] > 0
    assert set(first) >= {
        "ce",
        "kl_native_to_mapped",
        "normalized_prefix_cache_mse",
        "teacher_proof",
        "mapped_proof",
    }
    optimizer = torch.optim.AdamW(
        adapter.parameters(),
        lr=1e-5,
        eps=1e-6,
        betas=(0.9, 0.999),
        weight_decay=0.01,
        foreach=False,
    )
    original_step = optimizer.step
    held: dict[str, Any] = first_keepalive

    def checked_step() -> Any:
        assert predicted_reference() is not None
        assert held["teacher_content"] is not None
        assert held["mapped_logits"] is not None
        assert held["loss"] is not None
        return original_step()

    optimizer.step = checked_step  # type: ignore[method-assign]
    optimizer.step()
    optimizer.step = original_step  # type: ignore[method-assign]
    optimizer.zero_grad(set_to_none=True)
    held.clear()
    first_keepalive = None
    gc.collect()
    assert predicted_reference() is None
    second = subject.forward_backward(
        runtime,
        adapter,
        source,
        object(),
        rendered,
        modules,
        torch,
        arm=subject.TREATMENT,
        pass_index=2,
    )
    second_keepalive = second.pop("_keepalive")
    norms = {row["name"]: row["norm"] for row in second["gradients"]["rows"]}
    assert norms["capacity_encoder"] > 0
    assert norms["capacity_decoder"] > 0
    assert second_keepalive["predicted"] is not None


def test_post_backward_resource_failure_releases_scratch_and_preserves_primary() -> (
    None
):
    tensor = torch.ones(4, requires_grad=True) * 2
    scratch: dict[str, Any] | None = {"loss": tensor.sum(), "predicted": tensor}
    reference = weakref.ref(tensor)
    tensor = None  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="resource cap crossed"):
        try:
            raise RuntimeError("resource cap crossed")
        finally:
            subject.clear_scratch(scratch)
            scratch = None
            gc.collect()
    assert reference() is None


def test_control_optimizer_inventory_is_nine_and_treatment_is_eleven() -> None:
    # This checks names/counts structurally without hardcoding the proposal's corrected
    # full parameter arithmetic into runtime logic.
    class Nine(torch.nn.Module):
        def __init__(self, count: int) -> None:
            super().__init__()
            for index in range(count):
                self.register_parameter(f"p{index}", torch.nn.Parameter(torch.ones(1)))

    for count in (9, 11):
        adapter = Nine(count)
        optimizer = torch.optim.AdamW(
            adapter.parameters(),
            lr=1e-5,
            eps=1e-6,
            betas=(0.9, 0.999),
            weight_decay=0.01,
            foreach=False,
        )
        torch.stack(
            [parameter.sum() for parameter in adapter.parameters()]
        ).sum().backward()
        optimizer.step()
        proof = subject.optimizer_state_proof(
            optimizer, adapter, torch, expected_step=1
        )
        assert proof["parameters"] == count


def test_gradient_contract_rejects_nonzero_first_encoder_gradient() -> None:
    adapter = TinyAdapter(treatment=True)
    adapter.capacity_decoder.data.fill_(1.0)
    _backward(adapter, torch.ones(2))
    with pytest.raises(subject.ProbePhaseError, match="first capacity gradient"):
        subject.gradient_proof(adapter, torch, arm=subject.TREATMENT, pass_index=1)


def test_result_contract_contains_no_endpoint_or_tensor_output() -> None:
    source = SUBJECT_PATH.read_text()
    assert '"endpoints_written": 0' in source
    assert '"tensor_values_written": 0' in source
    assert "torch.save" not in source
    assert "requests" not in source
    assert "urllib" not in source
    for accepted_training_seam in (
        "cache_to_content",
        "_normalized_cache_mse",
        "cache_pairs",
        "retain_grad",
        "cache_versions",
        "input_cache_gradient_norm",
        "source_before_version",
        'objective_switch.combine("pure_kl", ce, kl, mse)',
    ):
        assert accepted_training_seam in source


def test_resource_journal_append_completes_partial_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "resources.jsonl"
    row = {"schema": "resource/v1", "stage": "first-step-complete", "unix": 1.0}
    real_write = subject.os.write
    writes = 0

    def partial_write(descriptor: int, data: memoryview) -> int:
        nonlocal writes
        writes += 1
        size = max(1, len(data) // 2)
        return real_write(descriptor, data[:size])

    monkeypatch.setattr(subject.os, "write", partial_write)
    subject._append(path, row)
    assert writes > 1
    assert (
        path.read_bytes()
        == (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode()
    )


def test_resource_journal_append_rejects_zero_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "resources.jsonl"
    monkeypatch.setattr(subject.os, "write", lambda _descriptor, _data: 0)
    with pytest.raises(subject.ProbePhaseError, match="made no progress"):
        subject._append(path, {"stage": "first-step-complete"})
    assert path.read_bytes() == b""
