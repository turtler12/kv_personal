from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from research.router.research.real_kv_transfer.modeling import LoadedCheckpoint, PinnedCheckpoint
from research.router.research.real_kv_transfer.same_geometry_diagnostic import (
    DiagnosticOptions,
    run_same_geometry_diagnostic,
    serializable_result,
)


class FakeTokenizer:
    def __init__(self, ids: list[int]) -> None:
        self.ids = ids

    def __call__(self, prompt: str, **kwargs: object) -> dict[str, torch.Tensor]:
        del prompt, kwargs
        return {"input_ids": torch.tensor([self.ids])}


class FakeModel:
    def __init__(self, cache_bias: float) -> None:
        self.cache_bias = cache_bias
        self.calls: list[dict[str, object]] = []

    def parameters(self):
        yield torch.nn.Parameter(torch.zeros(()), requires_grad=False)

    def __call__(self, *, input_ids: torch.Tensor, past_key_values=None,
                 position_ids: torch.Tensor, cache_position: torch.Tensor,
                 use_cache: bool):
        assert use_cache
        self.calls.append({"ids": input_ids.clone(), "position_ids": position_ids.clone(),
                           "cache_position": cache_position.clone(), "past": past_key_values})
        if past_key_values is None:
            seq = input_ids.shape[1]
            k = torch.arange(seq, dtype=torch.float32).reshape(1, 1, seq, 1) + self.cache_bias
            v = k + 2 * self.cache_bias
        else:
            old_k, old_v = past_key_values[0]
            addition = input_ids.float().reshape(1, 1, 1, 1) + self.cache_bias
            k = torch.cat((old_k, addition), dim=-2)
            v = torch.cat((old_v, addition + self.cache_bias), dim=-2)
        signal = k.mean() + v.mean()
        logits = torch.stack((signal, -signal, signal * 0.5, signal * -0.5)).reshape(1, 1, 4)
        return SimpleNamespace(logits=logits, past_key_values=((k, v),))


def config(layers: int = 1) -> SimpleNamespace:
    return SimpleNamespace(
        num_hidden_layers=layers,
        num_key_value_heads=1,
        hidden_size=4,
        num_attention_heads=4,
        head_dim=1,
        rope_theta=10000.0,
        max_position_embeddings=128,
        sliding_window=None,
    )


def pin(name: str) -> PinnedCheckpoint:
    return PinnedCheckpoint(name, "1234567890abcdef")


def bundles(source_bias: float = 1.0, target_bias: float = 2.0):
    source_model, target_model = FakeModel(source_bias), FakeModel(target_bias)
    source = LoadedCheckpoint(pin("source"), FakeTokenizer([2, 3, 1]), source_model, config())
    target = LoadedCheckpoint(pin("target"), FakeTokenizer([2, 3, 1]), target_model, config())
    return source, target


def test_full_cpu_protocol_records_arms_metrics_positions_and_timing() -> None:
    source, target = bundles()
    loaded = {"source": source, "target": target}

    result = run_same_geometry_diagnostic(
        source.spec,
        target.spec,
        "hello",
        options=DiagnosticOptions(alphas=(0.5,), teacher_forced_tokens=2, greedy_tokens=3),
        loader=lambda spec, **kwargs: loaded[spec.model_id],
    )
    row = result["prompts"][0]
    assert row["token_count"] == 3
    assert set(row["arms"]) == {
        "target_native", "target_exact_clone", "source_direct",
        "k_source_v_native", "k_native_v_source", "alpha_0.5",
    }
    assert len(row["cache_metrics"]) == 1
    assert set(row["cache_metrics"][0]) == {"layer", "k_cosine", "k_nrmse", "v_cosine", "v_nrmse"}
    exact = row["arms"]["target_exact_clone"]
    assert exact["boundary"]["logit_cosine"] == pytest.approx(1.0)
    assert exact["boundary"]["kl"] == pytest.approx(0.0)
    assert exact["teacher_forced_agreement"] == 1.0
    assert exact["greedy_common_prefix"] == 3
    assert exact["greedy_exact"] is True
    assert all(key in exact for key in ("boundary_ms", "teacher_forced_ms", "greedy_ms"))

    # Initial prefill is prompt[:-1]; all calls preserve explicit positions.
    assert source.model.calls[0]["ids"].tolist() == [[2, 3]]
    assert source.model.calls[0]["position_ids"].tolist() == [[0, 1]]
    assert source.model.calls[0]["cache_position"].tolist() == [0, 1]
    assert all(call["position_ids"] is not None and call["cache_position"] is not None
               for call in target.model.calls)
    clean = serializable_result(result)
    assert "_boundary_logits" not in clean["prompts"][0]["arms"]["target_native"]


def test_rejects_tokenizer_and_geometry_mismatch() -> None:
    source, target = bundles()
    target.tokenizer.ids[-1] = 2
    with pytest.raises(ValueError, match="different prompt token IDs"):
        run_same_geometry_diagnostic(source.spec, target.spec, "x",
                                     loader=lambda spec, **kwargs: source if spec.model_id == "source" else target)

    source, target = bundles()
    target = LoadedCheckpoint(target.spec, target.tokenizer, target.model, config(layers=2))
    with pytest.raises(ValueError, match="identical cache geometry"):
        run_same_geometry_diagnostic(source.spec, target.spec, "x",
                                     loader=lambda spec, **kwargs: source if spec.model_id == "source" else target)


def test_options_and_short_prompt_validation() -> None:
    with pytest.raises(ValueError, match="alphas"):
        DiagnosticOptions(alphas=(1.1,))
    source, target = bundles()
    source = LoadedCheckpoint(source.spec, FakeTokenizer([1]), source.model, source.config)
    target = LoadedCheckpoint(target.spec, FakeTokenizer([1]), target.model, target.config)
    with pytest.raises(ValueError, match="at least two tokens"):
        run_same_geometry_diagnostic(source.spec, target.spec, "x",
                                     loader=lambda spec, **kwargs: source if spec.model_id == "source" else target)


def test_source_and_target_loader_kwargs_override_common_values() -> None:
    source, target = bundles()
    loaded = {"source": source, "target": target}
    calls: dict[str, dict[str, object]] = {}

    def loader(spec, **kwargs):
        calls[spec.model_id] = kwargs
        return loaded[spec.model_id]

    run_same_geometry_diagnostic(
        source.spec,
        target.spec,
        "hello",
        options=DiagnosticOptions(teacher_forced_tokens=0, greedy_tokens=0),
        loader=loader,
        loader_kwargs={"local_files_only": True, "torch_dtype": "bfloat16"},
        source_loader_kwargs={"device_map": {"": "cuda:0"}},
        target_loader_kwargs={"device_map": {"": "cuda:1"}},
    )

    assert calls["source"] == {
        "local_files_only": True,
        "torch_dtype": "bfloat16",
        "device_map": {"": "cuda:0"},
    }
    assert calls["target"] == {
        "local_files_only": True,
        "torch_dtype": "bfloat16",
        "device_map": {"": "cuda:1"},
    }
