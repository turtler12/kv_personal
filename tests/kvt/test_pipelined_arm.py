from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from kvt import arm


def _cache(values: list[int], *, layers: int = 2) -> tuple:
    tensor = torch.tensor(values, dtype=torch.float32).view(1, 1, -1, 1)
    return tuple((tensor + 10 * layer, tensor + 100 + 10 * layer) for layer in range(layers))


def test_chunk_bounds_are_absolute_and_cover_tail() -> None:
    assert arm._chunk_bounds(10, 4) == ((0, 4), (4, 8), (8, 10))
    assert arm._chunk_bounds(0, 4) == ()
    with pytest.raises(ValueError, match="chunk_size"):
        arm._chunk_bounds(4, 0)


def test_assembly_restores_token_order_for_out_of_order_chunks() -> None:
    assembled = arm._assemble_cache_chunks([(4, _cache([4, 5])), (0, _cache([0, 1, 2, 3]))])
    assert len(assembled) == 2
    assert assembled[0][0].flatten().tolist() == [0, 1, 2, 3, 4, 5]
    assert assembled[1][1].flatten().tolist() == [110, 111, 112, 113, 114, 115]


def test_preallocated_chunk_store_writes_absolute_slices() -> None:
    destination = arm._store_cache_chunk(None, _cache([4, 5], layers=1), start=4, stop=6, total_length=6)
    first_storage = destination[0][0].untyped_storage().data_ptr()
    destination = arm._store_cache_chunk(
        destination, _cache([0, 1, 2, 3], layers=1), start=0, stop=4, total_length=6
    )
    assert destination[0][0].untyped_storage().data_ptr() == first_storage
    assert destination[0][0].flatten().tolist() == [0, 1, 2, 3, 4, 5]
    assert destination[0][1].flatten().tolist() == [100, 101, 102, 103, 104, 105]


def test_bridge_cache_passes_absolute_positions_to_mapper(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[list[int]] = []

    class Layer:
        def parameters(self):
            yield torch.zeros(1)

    model = SimpleNamespace(model=SimpleNamespace(layers=[Layer()]))
    artifact = SimpleNamespace(has_mlp=False, has_embedding_residual=False)
    rope = SimpleNamespace(_cos_sin=lambda *_args: None)

    monkeypatch.setattr(arm, "model_device", lambda _model: torch.device("cpu"))
    monkeypatch.setattr(arm, "fused_enabled", lambda: False)

    def mapped(_decode, _artifact, source, positions, **_kwargs):
        seen.append(positions.tolist())
        return source

    monkeypatch.setattr(arm, "_mapped_packed", mapped)
    result = arm.bridge_cache(
        model,
        model,
        artifact,
        _cache([20, 21], layers=1),
        bridge="mapped",
        source_rope=rope,
        target_rope=rope,
        positions=torch.tensor([8, 9]),
    )
    assert seen == [[8, 9]]
    assert result[0][0].flatten().tolist() == [20, 21]


def test_bridge_cache_rejects_position_length_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    class Layer:
        def parameters(self):
            yield torch.zeros(1)

    model = SimpleNamespace(model=SimpleNamespace(layers=[Layer()]))
    artifact = SimpleNamespace(has_mlp=False, has_embedding_residual=False)
    monkeypatch.setattr(arm, "model_device", lambda _model: torch.device("cpu"))
    with pytest.raises(ValueError, match="match the cache sequence length"):
        arm.bridge_cache(
            model,
            model,
            artifact,
            _cache([1, 2], layers=1),
            bridge="mapped",
            source_rope=object(),
            target_rope=object(),
            positions=torch.tensor([7]),
        )


def test_disabled_pipeline_preserves_serial_default_and_reports_timings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = _cache([1, 2, 3], layers=1)
    monkeypatch.setattr(arm, "native_prefix_cache", lambda *_args, **_kwargs: expected)
    monkeypatch.setattr(arm, "bridge_cache", lambda *_args, **_kwargs: expected)

    result = arm.pipelined_bridged_prefix_cache(
        object(),
        object(),
        object(),
        torch.tensor([[1, 2, 3]]),
        source_rope=object(),
        target_rope=object(),
        chunk_size=2,
    )
    assert result.cache is expected
    assert result.used_pipeline is False
    assert result.fallback_reason == "pipeline not enabled"
    assert set(result.timings_ms) == {
        "pipeline_total",
        "source_prefill_work",
        "mapping_work",
        "final_assembly",
    }


def test_unsupported_pipeline_can_reject_instead_of_falling_back() -> None:
    with pytest.raises(ValueError, match="mapped bridge"):
        arm.pipelined_bridged_prefix_cache(
            object(),
            object(),
            object(),
            torch.tensor([[1, 2]]),
            bridge="direct",
            source_rope=object(),
            target_rope=object(),
            chunk_size=1,
            enabled=True,
            fallback=False,
        )


def test_embedding_residual_is_pipeline_eligible(monkeypatch: pytest.MonkeyPatch) -> None:
    devices = iter((torch.device("cuda:0"), torch.device("cuda:1")))
    monkeypatch.setattr(arm, "model_device", lambda _model: next(devices))
    monkeypatch.setattr(
        arm,
        "_torch",
        lambda: SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True)),
    )
    artifact = SimpleNamespace(has_embedding_residual=True)
    assert arm._pipeline_unsupported_reason(
        object(), object(), artifact, bridge="mapped", key_renorm=False, head_norm_stats=None
    ) is None


def test_pipeline_rejects_same_device_and_key_renorm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(arm, "model_device", lambda _model: torch.device("cuda:0"))
    monkeypatch.setattr(
        arm,
        "_torch",
        lambda: SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True)),
    )
    assert "different CUDA devices" in arm._pipeline_unsupported_reason(
        object(), object(), object(), bridge="mapped", key_renorm=False, head_norm_stats=None
    )

    devices = iter((torch.device("cuda:0"), torch.device("cuda:1")))
    monkeypatch.setattr(arm, "model_device", lambda _model: next(devices))
    assert "renormalization" in arm._pipeline_unsupported_reason(
        object(), object(), object(), bridge="mapped", key_renorm=True, head_norm_stats=None
    )


def test_bridge_cache_forwards_chunk_embeddings_and_absolute_positions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from kvt.mapper import CacheLayer

    seen: dict[str, object] = {}

    class Layer:
        def parameters(self):
            yield torch.zeros(1)

    model = SimpleNamespace(model=SimpleNamespace(layers=[Layer()]))
    artifact = SimpleNamespace(has_mlp=False, has_embedding_residual=True)
    embeddings = torch.randn(1, 2, 3)
    monkeypatch.setattr(arm, "model_device", lambda _model: torch.device("cpu"))

    def mapped(source, _artifact, *, positions, source_embeddings, **_kwargs):
        seen["positions"] = positions.tolist()
        seen["embeddings"] = source_embeddings
        return tuple(CacheLayer(keys=k, values=v) for k, v in source)

    monkeypatch.setattr(arm, "map_cache", mapped)
    arm.bridge_cache(
        model,
        model,
        artifact,
        _cache([3, 4], layers=1),
        bridge="mapped",
        source_rope=object(),
        target_rope=object(),
        source_embeddings=embeddings,
        positions=torch.tensor([12, 13]),
    )
    assert seen["positions"] == [12, 13]
    assert seen["embeddings"] is embeddings


def test_pipeline_validates_bounded_queue_arguments() -> None:
    with pytest.raises(ValueError, match="max_in_flight"):
        arm.pipelined_bridged_prefix_cache(
            object(),
            object(),
            object(),
            torch.tensor([[1]]),
            source_rope=object(),
            target_rope=object(),
            chunk_size=1,
            max_in_flight=0,
        )
