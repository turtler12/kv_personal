from __future__ import annotations

import importlib.util
import gc
import math
import sys
import types
import weakref
from pathlib import Path
from typing import Any

import pytest
import torch


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("gradient_core_under_test", HERE / "gradient_core.py")
assert SPEC is not None and SPEC.loader is not None
core = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(core)
MAPPED_REFS: list[weakref.ReferenceType[torch.Tensor]] = []


class TinyAdapter(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = torch.nn.Parameter(torch.tensor([0.11, -0.07]))
        self.decoder = torch.nn.Parameter(torch.tensor([0.08, 0.03]))
        self.bias = torch.nn.Parameter(torch.tensor([0.02]))
        self.residual_down = torch.nn.Parameter(torch.tensor([0.04, -0.02]))
        self.residual_up = torch.nn.Parameter(torch.tensor([0.06]))
        self.film_scale_weight = torch.nn.Parameter(torch.tensor([0.015]))
        self.film_scale_bias = torch.nn.Parameter(torch.tensor([-0.012]))
        self.film_shift_weight = torch.nn.Parameter(torch.tensor([0.01]))
        self.film_shift_bias = torch.nn.Parameter(torch.tensor([0.02]))
        self.register_buffer("y_scale", torch.ones(2, 1, 3))
        self.calls = 0

    def forward(self, source: torch.Tensor, plan: Any) -> torch.Tensor:
        del plan
        self.calls += 1
        terms = [
            self.encoder.sum(),
            self.decoder.sum(),
            self.bias.sum(),
            self.residual_down.sum(),
            self.residual_up.sum(),
            self.film_scale_weight.sum(),
            self.film_scale_bias.sum(),
            self.film_shift_weight.sum(),
            self.film_shift_bias.sum(),
        ]
        weights = torch.arange(1, 10, dtype=source.dtype)
        scalar = torch.stack(terms).mul(weights).sum()
        pattern = torch.linspace(0.25, 1.25, source.numel()).reshape_as(source)
        return source * (1.0 + scalar) + pattern * scalar


class DeadPathAdapter(TinyAdapter):
    def forward(self, source: torch.Tensor, plan: Any) -> torch.Tensor:
        del plan
        self.calls += 1
        connected_zero = sum(parameter.sum() * 0.0 for parameter in self.parameters())
        return source + connected_zero + 0.3


class TinyModel(torch.nn.Module):
    def __init__(self, runtime: Any) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.7), requires_grad=False)
        self.cache_scale = 1.0
        self.runtime = runtime

    def forward(
        self,
        *,
        input_ids: torch.Tensor,
        use_cache: bool,
        logits_to_keep: int,
        past_key_values: torch.Tensor | None = None,
    ) -> Any:
        self.runtime.trace.append(
            {
                "purpose": self.runtime._forward_purpose,
                "native_prefix_length": self.runtime._native_prefix_length,
                "use_cache": use_cache,
                "past": past_key_values is not None,
            }
        )
        vocabulary = 11
        axis = torch.linspace(-0.8, 0.9, vocabulary)
        if past_key_values is None:
            signal = self.weight * 0.6
            prefix = self.runtime._native_prefix_length
            content = (
                torch.arange(2 * prefix * 3, dtype=torch.float32).reshape(2, prefix, 3)
                / 17.0
                + 0.4
            )
        else:
            signal = (past_key_values.mean() * self.cache_scale
                      + self.weight * (1.0 - self.cache_scale)) * self.weight
            content = None
        positions = torch.linspace(-0.2, 0.3, logits_to_keep).reshape(1, -1, 1)
        logits = axis.reshape(1, 1, -1) * signal + positions
        return types.SimpleNamespace(logits=logits, past_key_values=content)


class TinyRuntime:
    alias = "phi3"

    def __init__(self) -> None:
        self.trace: list[dict[str, Any]] = []
        self._native_prefix_length = 0
        self._forward_purpose: str | None = None
        self.model = TinyModel(self)
        self.model.eval()

    @staticmethod
    def ids(values: list[int]) -> torch.Tensor:
        return torch.tensor([values], dtype=torch.long)


@pytest.fixture(autouse=True)
def fake_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    MAPPED_REFS.clear()
    scoring = types.ModuleType("continuation_scoring")

    def validate_execution(
        trace: list[dict[str, Any]],
        prefix_tokens: int,
        continuation: list[int],
        **kwargs: Any,
    ) -> dict[str, Any]:
        assert len(trace) == 1
        assert len(continuation) == 65
        assert trace[0]["purpose"] == kwargs["purpose"]
        return {"valid": True, "prefix_tokens": prefix_tokens, "kind": kwargs["execution_kind"]}

    scoring.validate_execution = validate_execution  # type: ignore[attr-defined]
    adapter_module = types.ModuleType("mesh_adapter")

    def map_content(adapter: TinyAdapter, source: torch.Tensor, plan: Any) -> torch.Tensor:
        result = adapter(source, plan)
        MAPPED_REFS.append(weakref.ref(result))
        return result

    adapter_module.map_content = map_content  # type: ignore[attr-defined]
    architectures = types.ModuleType("mesh_architectures")
    architectures.cache_to_content = lambda cache, model: cache  # type: ignore[attr-defined]
    architectures.content_to_cache = lambda content, model: content  # type: ignore[attr-defined]
    architectures.cache_pairs = lambda cache: ((cache, cache),)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "continuation_scoring", scoring)
    monkeypatch.setitem(sys.modules, "mesh_adapter", adapter_module)
    monkeypatch.setitem(sys.modules, "mesh_architectures", architectures)


def rendered() -> dict[str, list[int]]:
    continuation = [3] + [index % 11 for index in range(64)]
    return {
        "prefix_ids": [4, 5, 6],
        "continuation_ids": continuation,
        "target_ids": continuation[1:],
    }


def test_audit_case_uses_fresh_graphs_and_replayable_float64_statistics() -> None:
    runtime = TinyRuntime()
    adapter = TinyAdapter()
    adapter.train()
    adapter.requires_grad_(False)
    source = torch.linspace(-0.4, 0.5, 18).reshape(2, 3, 3)
    before = {name: value.detach().clone() for name, value in adapter.state_dict().items()}

    row = core.audit_case(
        runtime,
        adapter,
        source,
        object(),
        rendered(),
        torch,
        case_id="case-1",
        prefix_bucket="approximately-256",
    )

    assert adapter.calls == 3
    assert row["teacher_forward_calls"] == row["mapped_forward_calls"] == 3
    assert row["source_mappings"] == 3
    assert row["optimizer_updates"] == 0
    assert row["case_identity"] == {
        "case_id": "case-1",
        "prefix_bucket": "approximately-256",
    }
    assert [item["component"] for item in row["executions"]] == ["ce", "kl", "mse"]
    references = [item["teacher_reference"] for item in row["executions"]]
    assert references[0] == references[1] == references[2]
    assert references[0]["logits_shape"] == [1, 64, 11]
    assert references[0]["prefix_content_shape"] == [2, 3, 3]
    assert row["parameter_groups"] == {
        "encoder": ["encoder"],
        "decoder_bias": ["decoder", "bias"],
        "residual": ["residual_down", "residual_up"],
        "film": [
            "film_scale_weight",
            "film_scale_bias",
            "film_shift_weight",
            "film_shift_bias",
        ],
    }
    assert adapter.training
    assert all(not parameter.requires_grad and parameter.grad is None for parameter in adapter.parameters())
    assert all(torch.equal(before[name], value) for name, value in adapter.state_dict().items())
    assert source.grad is None
    gc.collect()
    assert len(MAPPED_REFS) == 3 and all(reference() is None for reference in MAPPED_REFS)

    weighted = row["weighted"]
    assert weighted["interpretation"] == "pre_optimizer_objective_gradient_only"
    assert weighted["mse_coefficient"] == 0.02
    assert math.isclose(
        weighted["weighted_mse_to_ce_plus_kl_ratio"],
        weighted["weighted_mse_parameter_norm"] / weighted["ce_plus_kl_parameter_norm"],
        rel_tol=1e-12,
    )
    assert math.isclose(
        sum(weighted["group_norm_squared"].values()),
        weighted["combined_parameter_norm_squared"],
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
    assert math.isclose(sum(weighted["group_squared_norm_fractions"].values()), 1.0)
    assert weighted["combined_pre_clip_norm"] == weighted["combined_parameter_norm"]
    assert weighted["clip_scale"] == min(1.0, 1.0 / weighted["combined_pre_clip_norm"])
    for component in ("ce", "kl", "mse"):
        assert len(row["gradients"][component]["mapped_content_layers"]) == 2
        assert row["gradients"][component]["parameter"]["norm"] > 0
        assert row["gradients"][component]["mapped_content"]["norm"] > 0
    for pair in row["pairwise"].values():
        total = pair["total"]
        assert total["cosine_defined"] is True
        replayed = total["dot_product"] / math.sqrt(
            total["left_norm_squared"] * total["right_norm_squared"]
        )
        assert math.isclose(total["cosine"], replayed, rel_tol=1e-12, abs_tol=1e-12)
    analytic = row["objective_target_analysis"]
    assert len(analytic["per_token"]) == 64
    assert analytic["equal_weight_optimum"] == "(P_native+onehot(gold))/2"
    logit = row["output_logit_gradients"]
    assert logit["ce_definition"] == "(Q-onehot(gold))/64"
    assert logit["kl_definition"] == "(Q-P_native)/64"
    assert len(logit["per_token"]) == 64


def test_zero_group_gradient_has_explicit_undefined_cosine() -> None:
    row = core._pair_record((torch.zeros(2),), (torch.ones(2),), torch)
    assert row == {
        "dot_product": 0.0,
        "left_norm_squared": 0.0,
        "right_norm_squared": 2.0,
        "cosine_defined": False,
        "cosine": None,
    }


@pytest.mark.parametrize("mutation", ["source_grad", "nonfinite", "extra_parameter"])
def test_audit_case_rejects_invalid_frozen_inputs(mutation: str) -> None:
    runtime = TinyRuntime()
    adapter = TinyAdapter()
    source = torch.ones(2, 3, 3)
    if mutation == "source_grad":
        source.requires_grad_(True)
    elif mutation == "nonfinite":
        with torch.no_grad():
            adapter.encoder[0] = float("nan")
    else:
        adapter.register_parameter("unexpected", torch.nn.Parameter(torch.tensor(1.0)))
    with pytest.raises(core.GradientAuditError):
        core.audit_case(
            runtime,
            adapter,
            source,
            object(),
            rendered(),
            torch,
            case_id="case-1",
            prefix_bucket="approximately-256",
        )


def test_failure_restores_adapter_flags_mode_and_runtime_markers() -> None:
    runtime = TinyRuntime()
    adapter = TinyAdapter()
    adapter.eval().requires_grad_(False)
    source = torch.ones(2, 3, 3)
    bad = rendered()
    bad["target_ids"] = [10] * 64

    with pytest.raises(core.GradientAuditError, match="target binding"):
        core.audit_case(
            runtime,
            adapter,
            source,
            object(),
            bad,
            torch,
            case_id="case-1",
            prefix_bucket="approximately-256",
        )

    assert not adapter.training
    assert all(not parameter.requires_grad and parameter.grad is None for parameter in adapter.parameters())
    assert runtime._native_prefix_length == 0
    assert runtime._forward_purpose is None


def test_nonfinite_component_fails_without_leaving_gradients(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = TinyRuntime()
    adapter = TinyAdapter()
    source = torch.ones(2, 3, 3)
    original = torch.nn.functional.kl_div

    def bad_kl(*args: Any, **kwargs: Any) -> torch.Tensor:
        return original(*args, **kwargs) * torch.tensor(float("nan"))

    monkeypatch.setattr(torch.nn.functional, "kl_div", bad_kl)
    with pytest.raises(core.GradientAuditError, match="objective components"):
        core.audit_case(
            runtime,
            adapter,
            source,
            object(),
            rendered(),
            torch,
            case_id="case-1",
            prefix_bucket="approximately-256",
        )
    assert all(parameter.grad is None for parameter in adapter.parameters())
    assert runtime._forward_purpose is None


def test_zero_parameter_jacobian_is_recorded_as_dead_path() -> None:
    runtime = TinyRuntime()
    adapter = DeadPathAdapter()
    source = torch.linspace(-0.4, 0.5, 18).reshape(2, 3, 3)
    row = core.audit_case(
        runtime,
        adapter,
        source,
        object(),
        rendered(),
        torch,
        case_id="dead-path",
        prefix_bucket="approximately-512",
    )
    assert row["gradients"]["mse"]["mapped_content"]["norm"] > 0
    assert row["gradients"]["mse"]["parameter"] == {"norm": 0.0, "norm_squared": 0.0}
    assert row["weighted"]["combined_pre_clip_norm"] == 0.0
    assert row["weighted"]["clip_scale"] == 1.0
    assert row["weighted"]["group_squared_norm_fractions_defined"] is False
    assert all(value is None for value in row["weighted"]["group_squared_norm_fractions"].values())
    assert row["pairwise"]["ce_kl"]["total"]["cosine_defined"] is False


def test_zero_ce_kl_mapped_gradient_is_recorded_as_dead_path() -> None:
    runtime = TinyRuntime()
    runtime.model.cache_scale = 0.0
    adapter = TinyAdapter()
    source = torch.linspace(-0.4, 0.5, 18).reshape(2, 3, 3)
    row = core.audit_case(
        runtime, adapter, source, object(), rendered(), torch,
        case_id="content-dead-path", prefix_bucket="approximately-256",
    )
    for component in ("ce", "kl"):
        assert row["gradients"][component]["mapped_content"] == {
            "norm": 0.0, "norm_squared": 0.0,
        }
    assert row["gradients"]["mse"]["mapped_content"]["norm"] > 0
    assert row["pairwise"]["ce_kl"]["mapped_content"]["cosine_defined"] is False


def test_equal_weight_target_formula_handles_zero_native_gold_probability() -> None:
    teacher = torch.zeros(1, 64, 3)
    teacher[:, :, 0] = -1000.0
    mapped = torch.zeros_like(teacher)
    labels = torch.zeros(1, 64, dtype=torch.long)
    _, target = core._logit_and_target_analysis(teacher, mapped, labels, torch)
    first = target["per_token"][0]
    assert first["native_gold_probability"] == 0.0
    assert math.isclose(first["analytic_kl_native_to_equal_weight_mixture"], math.log(2.0))
    assert math.isclose(first["ce_at_equal_weight_mixture"], math.log(2.0))
    assert math.isclose(first["ce_plus_kl_at_equal_weight_mixture"], 2.0 * math.log(2.0))


def test_equal_weight_target_formula_matches_direct_distribution_kl() -> None:
    teacher = torch.tensor([[[0.4, -0.7, 1.2]] * 64])
    mapped = torch.tensor([[[-0.2, 0.5, 0.1]] * 64])
    labels = torch.ones(1, 64, dtype=torch.long)
    _, target = core._logit_and_target_analysis(teacher, mapped, labels, torch)
    p = teacher[0, 0].double().softmax(-1)
    mixture = p.clone() / 2.0
    mixture[1] += 0.5
    direct = float((p * (p.log() - mixture.log())).sum().item())
    first = target["per_token"][0]
    assert math.isclose(
        first["analytic_kl_native_to_equal_weight_mixture"], direct, rel_tol=1e-12
    )
    assert math.isclose(
        first["native_gold_log_probability"], float(p[1].log().item()), rel_tol=1e-12
    )
