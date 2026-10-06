from __future__ import annotations

import gc
import hashlib
import importlib.util
import json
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
DATA_PATH = (
    HERE.parents[1]
    / "qwen-granite-matched-fresh-coverage-v1"
    / "data-v1"
    / "cases-v1.json"
)
V1_OBJECTIVE_REVIEW = HERE.parent / "feasibility-v1" / "objective-code-review-v1.json"
V2_OBJECTIVE_REVIEW = HERE / "objective-code-review-v1.json"


def load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


subject = load(SUBJECT_PATH, "cache_supervision_probe_phase_test_subject")


def test_cpu_receipt_satisfies_actual_operator_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    operator = load(HERE / "operate.py", "cache_supervision_probe_operator_test")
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
        subject.CONFIG_SCHEMA == "qwen-granite-cache-supervision-feasibility-config/v1"
    )
    assert (
        subject.RESULT_SCHEMA == "qwen-granite-cache-supervision-feasibility-result/v1"
    )
    assert subject.TIMEOUT == 600
    assert subject.INNER_TIMEOUT == 480
    assert subject.HELPERS == subject.BASE_HELPERS | {
        "training_phase",
        "objective_switch",
    }
    assert list(subject.PROBES) == [
        {**subject.MAX_SOURCE, "arm": subject.TREATMENT},
        {**subject.MAX_TARGET, "arm": subject.TREATMENT},
    ]
    assert {
        "fresh_dev_cases",
        "fresh_dev_acceptance",
        "matched_fresh_training_acceptance",
        "fresh_endpoint_checkpoint",
        "fresh_endpoint_manifest",
        "objective_switch",
        "objective_review",
    } <= subject.TOP_KEYS


def test_additive_objective_review_repairs_only_the_missing_alias() -> None:
    original = json.loads(V1_OBJECTIVE_REVIEW.read_bytes())
    repaired = json.loads(V2_OBJECTIVE_REVIEW.read_bytes())
    objective = repaired["files"]["objective_switch.py"]

    with pytest.raises(subject.ProbePhaseError, match="objective review changed"):
        subject.validate_objective_review(original, objective)

    subject.validate_objective_review(repaired, objective)
    assert repaired["schema"] == original["schema"]
    assert repaired["verdict"] == original["verdict"]
    assert repaired["objective"] == objective
    assert repaired["prior_review"] == subject.owned_binding(V1_OBJECTIVE_REVIEW)
    assert {key: repaired[key] for key in original if key != "files"} == {
        key: original[key] for key in original if key != "files"
    }

    changed = dict(repaired)
    changed["objective"] = {**objective, "sha256": "0" * 64}
    with pytest.raises(subject.ProbePhaseError, match="objective review changed"):
        subject.validate_objective_review(changed, objective)


def test_actual_train960_metadata_replays_both_extremes() -> None:
    data = json.loads(DATA_PATH.read_text())
    indexed = subject._validate_probe_cases(data, list(subject.PROBES))
    assert (
        indexed[subject.MAX_SOURCE["case_id"]]["render_checks"]["qwen3"][
            "prefix_tokens"
        ]
        == 646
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
    with pytest.raises(subject.ProbePhaseError, match="two-probe order"):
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
    objective = {"path": "/cache-objective.py", "bytes": 1, "sha256": "c" * 64}
    changed = {"path": "/changed.py", "bytes": 1, "sha256": "b" * 64}
    inherited = {name: dict(accepted) for name in subject.BASE_HELPERS}
    inherited["objective_switch"] = dict(accepted)
    configured = {name: dict(accepted) for name in subject.BASE_HELPERS}
    configured["training_phase"] = dict(accepted)
    configured["objective_switch"] = dict(objective)
    config = {"helpers": configured, "objective_switch": dict(objective)}
    predecessor = {
        "helpers": inherited,
        "code": {"driver": dict(accepted)},
    }
    subject.validate_helper_lineage(config, predecessor)
    configured["mesh_adapter"] = changed
    with pytest.raises(subject.ProbePhaseError, match="helper lineage"):
        subject.validate_helper_lineage(config, predecessor)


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

    config = {"helpers": {"training_phase": binding(staged)}}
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
            {"helpers": {"training_phase": binding(staged)}},
            {"code": {"driver": binding(original)}},
        )
    assert not sentinel.exists()


class TinyAdapter(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.base = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
        self.register_buffer("y_scale", torch.ones(1))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return self.base * value


def _backward(adapter: TinyAdapter, value: torch.Tensor) -> None:
    adapter.zero_grad(set_to_none=True)
    adapter(value).square().sum().backward()


def test_real_adamw_step_materializes_moments_then_second_backward_preserves_them() -> (
    None
):
    adapter = TinyAdapter()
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
    assert first["rows"][0]["norm"] > 0
    optimizer.step()
    state_after = subject.optimizer_state_proof(
        optimizer, adapter, torch, expected_step=1
    )
    _backward(adapter, value)
    second = subject.gradient_proof(adapter, torch, arm=subject.TREATMENT, pass_index=2)
    assert second["rows"][0]["norm"] > 0
    state_after_second = subject.optimizer_state_proof(
        optimizer, adapter, torch, expected_step=1
    )
    assert subject.same_optimizer_state(state_after, state_after_second)


def test_forward_backward_uses_cache_objective_and_real_autograd() -> None:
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

    class Objective:
        @staticmethod
        def combine(
            label: str, ce: torch.Tensor, kl: torch.Tensor, mse: torch.Tensor
        ) -> torch.Tensor:
            assert label == subject.TREATMENT
            return 0.0 * ce + 1.0 * kl + 0.02 * mse

        @staticmethod
        def specification(label: str) -> dict[str, Any]:
            return {
                "label": label,
                "ce_weight": 0.0,
                "kl_weight": 1.0,
                "normalized_prefix_cache_mse_weight": 0.02,
                "weight_sweep": False,
            }

    adapter = TinyAdapter()
    runtime = Runtime()
    modules = {
        "mesh_adapter": MeshAdapter,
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
    result = subject.forward_backward(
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
    keepalive = result.pop("_keepalive")
    predicted_reference = weakref.ref(keepalive["predicted"])
    assert result["scored_tokens"] == 64
    assert result["input_cache_gradient_norm"] > 0
    assert result["cache_supervision_contribution"] > 0
    assert result["objective_arithmetic_raw_equal"] is True
    assert result["objective"]["normalized_prefix_cache_mse_weight"] == 0.02
    keepalive.clear()
    gc.collect()
    assert predicted_reference() is None


def test_metadata_writes_retry_partial_progress_and_reject_zero_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_write = subject.os.write
    calls = 0

    def partial_write(descriptor: int, raw: memoryview) -> int:
        nonlocal calls
        calls += 1
        return real_write(descriptor, raw[: max(1, len(raw) // 3)])

    monkeypatch.setattr(subject.os, "write", partial_write)
    path = tmp_path / "complete.json"
    binding = subject._write(path, {"value": "complete"})
    assert calls > 1
    assert binding == subject.owned_binding(path)
    assert json.loads(path.read_bytes()) == {"value": "complete"}

    monkeypatch.setattr(subject.os, "write", lambda _descriptor, _raw: 0)
    with pytest.raises(subject.ProbePhaseError, match="no progress"):
        subject._write(tmp_path / "incomplete.json", {"value": "incomplete"})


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


def test_optimizer_inventory_is_exactly_nine() -> None:
    adapter = torch.nn.ParameterList(
        [torch.nn.Parameter(torch.ones(1)) for _ in range(9)]
    )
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
    assert (
        subject.optimizer_state_proof(optimizer, adapter, torch, expected_step=1)[
            "parameters"
        ]
        == 9
    )


def test_gradient_contract_requires_positive_adapter_gradient() -> None:
    adapter = TinyAdapter()
    adapter.base.grad = torch.zeros_like(adapter.base)
    with pytest.raises(subject.ProbePhaseError, match="gradient norm must be positive"):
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
        "objective_switch.combine(TREATMENT, ce, kl, mse)",
    ):
        assert accepted_training_seam in source
