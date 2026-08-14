# pyright: reportMissingImports=false, reportInvalidTypeForm=false
from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from router.research.real_kv_transfer import hidden_anchor as ha


torch = pytest.importorskip("torch")


PROTOCOL = Path("configs/kv-transfer/qwen3-1p7b-to-4b-anchor-recompute-protocol.json")


def test_loads_committed_hidden_anchor_v2_protocol() -> None:
    protocol = ha.load_protocol(PROTOCOL)

    assert protocol.source_taps == (9, 14, 19)
    assert protocol.target_boundaries == (12, 18, 24)
    assert protocol.ridge_lambdas == (0.01, 0.1, 1.0, 10.0)
    assert protocol.calibration_prompts == 128
    assert protocol.fit_prompts == 112
    assert protocol.holdout_prompts == 16
    assert protocol.capture_stride == 8
    assert protocol.pilot.split == "train"
    assert protocol.pilot.revision == "b08601e04326c79dfdd32d625aee71d232d685c3"
    assert protocol.pilot.chunk_offset == 0
    assert protocol.pilot.count == 16
    assert protocol.pilot.prefix_tokens == 1024
    assert protocol.pilot.continuation_tokens == 1024
    assert protocol.confirmation.chunk_offset == 16
    assert protocol.confirmation.count == 48
    assert protocol.thresholds["exact_suffix_logit_max_abs_error"] == pytest.approx(
        0.02
    )
    assert protocol.thresholds["pilot_ceiling_gap_recovery"] == pytest.approx(0.8)


def test_hidden_map_prediction_moves_loaded_cpu_tensors_to_input_device() -> None:
    ridge = ha.RidgeMap(
        x_mean=torch.tensor([1.0], dtype=torch.float64),
        y_mean=torch.tensor([3.0], dtype=torch.float64),
        coef=torch.tensor([[2.0]], dtype=torch.float64),
        regularization=0.01,
    )
    mapping = ha.HiddenBoundaryMap(9, 12, 0.01, ridge)
    source = torch.tensor([[[4.0], [5.0]]], dtype=torch.float32)

    predicted = mapping.predict(source)

    assert predicted.device == source.device
    assert predicted.dtype == torch.float64
    torch.testing.assert_close(
        predicted, torch.tensor([[[9.0], [11.0]]], dtype=torch.float64)
    )


def test_hidden_maps_are_moved_once_without_changing_digest() -> None:
    mapping = ha.HiddenBoundaryMap(
        9,
        12,
        0.01,
        ha.RidgeMap(
            x_mean=torch.tensor([1.0], dtype=torch.float64),
            y_mean=torch.tensor([3.0], dtype=torch.float64),
            coef=torch.tensor([[2.0]], dtype=torch.float64),
            regularization=0.01,
        ),
    )
    artifact = ha.HiddenMapArtifact(
        source_model_id="source",
        source_revision="source-revision",
        target_model_id="target",
        target_revision="target-revision",
        source_taps=(9,),
        target_boundaries=(12,),
        ridge_lambdas=(0.01,),
        maps=(mapping,),
        sample_provenance={},
        mapper_provenance={},
        metadata={},
    )

    moved = ha._hidden_maps_to_device(artifact, device="cpu")

    assert moved.digest() == artifact.digest()
    assert moved.maps[0].ridge.coef.device.type == "cpu"
    assert moved.maps[0].ridge.coef.dtype == torch.float64


def test_wikitext_chunk_offset_is_exclusive(monkeypatch: pytest.MonkeyPatch) -> None:
    phase = ha.HiddenAnchorProtocolPhase(
        dataset_id="dataset",
        dataset_name="name",
        split="train",
        revision="revision",
        text_key="text",
        chunk_offset=0,
        count=2,
        prefix_tokens=2,
        continuation_tokens=2,
        rollout_tokens=2,
    )
    monkeypatch.setitem(
        sys.modules,
        "datasets",
        SimpleNamespace(load_dataset=lambda **_kwargs: [{"text": "content"}]),
    )
    tokenizer = SimpleNamespace(
        encode=lambda _text, add_special_tokens=False: list(range(12))
    )

    samples = ha.load_wikitext_samples(
        phase, tokenizer=tokenizer, prefix_length=2, continuation_length=2
    )

    assert [sample.token_offset for sample in samples] == [4, 8]
    assert [sample.token_ids for sample in samples] == [tuple(range(4, 8)), tuple(range(8, 12))]


def test_suffix_execution_exact_oracle_equivalence_tiny_decoder() -> None:
    model = TinyModel(depth=3)
    tokens = torch.tensor([[1, 2, 3, 4]])
    hidden = model.embed(tokens)
    full_hidden = hidden.clone()
    full_cache = TinyCache(())
    for layer in model.model.layers:
        full_hidden = layer(
            full_hidden,
            attention_mask=torch.zeros(1, 1, 4, 4),
            position_ids=torch.arange(4).unsqueeze(0),
            past_key_values=full_cache,
            output_attentions=False,
            use_cache=True,
            cache_position=torch.arange(4),
            position_embeddings=None,
        )[0]
    full_logits = model.lm_head(model.model.norm(full_hidden))
    lower_cache = ((full_cache.key_cache[0], full_cache.value_cache[0]),)
    boundary_hidden = hidden + 1.0

    result = ha.execute_target_suffix_layers(
        model,
        boundary_hidden=boundary_hidden,
        lower_cache=lower_cache,
        boundary=1,
        attention_mask=torch.ones_like(tokens),
        cache_position=torch.arange(4),
        position_ids=torch.arange(4).unsqueeze(0),
        cache_factory=TinyCache,
    )

    torch.testing.assert_close(result.logits, full_logits)
    assert result.attention_mask.shape == (1, 1, 4, 4)
    assert len(result.cache) == 3
    for (actual_k, actual_v), expected_k, expected_v in zip(
        result.cache, full_cache.key_cache, full_cache.value_cache, strict=True
    ):
        torch.testing.assert_close(actual_k, expected_k)
        torch.testing.assert_close(actual_v, expected_v)


def test_selection_uses_oracle_feasible_boundary_then_candidate_kl() -> None:
    aggregates = {
        "exact": {
            "variant": "exact_target",
            "oracle_forced_32step_mean_kl_mean": 0.0,
        },
        "baseline": {
            "variant": "mapped_baseline",
            "oracle_forced_32step_mean_kl_mean": 1.0,
        },
        "ceiling-12": {
            "variant": "operational_causal_ceiling",
            "boundary": 12,
            "oracle_forced_32step_mean_kl_mean": 0.1,
        },
        "ceiling-18": {
            "variant": "operational_causal_ceiling",
            "boundary": 18,
            "oracle_forced_32step_mean_kl_mean": 0.3,
        },
        "a": {
            "variant": "hidden_anchor",
            "boundary": 12,
            "ridge_lambda": 0.1,
            "kl32_gap_recovery_mean": -1.0,
            "oracle_forced_32step_mean_kl_mean": 0.6,
        },
        "b": {
            "variant": "hidden_anchor",
            "boundary": 18,
            "ridge_lambda": 1.0,
            "kl32_gap_recovery_mean": 0.9,
            "oracle_forced_32step_mean_kl_mean": 0.1,
        },
    }

    selection = ha.select_best_hidden_anchor(
        aggregates, thresholds={"pilot_ceiling_gap_recovery": 0.8}
    )

    assert selection["selected"]["boundary"] == 12
    assert selection["selected"]["ridge_lambda"] == 0.1
    assert selection["decisions"]["a"]["passed_oracle_boundary_ceiling"] is True
    assert selection["decisions"]["b"]["passed_oracle_boundary_ceiling"] is False


class TinyCache:
    def __init__(self, layer_pairs: Any) -> None:
        self.key_cache = [key.clone() for key, _value in layer_pairs]
        self.value_cache = [value.clone() for _key, value in layer_pairs]

    def update(self, key: torch.Tensor, value: torch.Tensor, layer_idx: int) -> None:
        if layer_idx != len(self.key_cache):
            raise AssertionError(
                "sparse cache update compressed or skipped layer indices"
            )
        self.key_cache.append(key.detach().clone())
        self.value_cache.append(value.detach().clone())

    def to_legacy_cache(self) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
        return tuple(zip(self.key_cache, self.value_cache, strict=True))


class TinyLayer(torch.nn.Module):
    def __init__(self, index: int) -> None:
        super().__init__()
        self.index = index

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        past_key_values: TinyCache,
        output_attentions: bool,
        use_cache: bool,
        cache_position: torch.Tensor,
        position_embeddings: Any,
    ) -> tuple[torch.Tensor]:
        assert not output_attentions
        assert use_cache
        assert position_embeddings is None
        assert attention_mask.shape[-1] == hidden_states.shape[1]
        assert cache_position.tolist() == list(range(hidden_states.shape[1]))
        updated = hidden_states + float(self.index + 1)
        key = updated.mean(dim=-1, keepdim=True).unsqueeze(1)
        value = (updated.mean(dim=-1, keepdim=True) + 100.0).unsqueeze(1)
        past_key_values.update(key, value, self.index)
        return (updated,)


class TinyModel(torch.nn.Module):
    def __init__(self, depth: int) -> None:
        super().__init__()
        self.model = SimpleNamespace(
            layers=torch.nn.ModuleList([TinyLayer(index) for index in range(depth)]),
            norm=torch.nn.Identity(),
            rotary_emb=None,
        )
        self.lm_head = torch.nn.Linear(2, 5, bias=False)
        with torch.no_grad():
            self.lm_head.weight.copy_(
                torch.arange(10, dtype=torch.float32).reshape(5, 2) / 10.0
            )

    @staticmethod
    def embed(tokens: torch.Tensor) -> torch.Tensor:
        return torch.stack((tokens.float(), tokens.float() + 0.5), dim=-1)
