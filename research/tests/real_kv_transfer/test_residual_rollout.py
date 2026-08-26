from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from router.research.real_kv_transfer import residual_rollout
from router.research.real_kv_transfer.mapper import CacheLayer
from router.research.real_kv_transfer.mapper import (
    LinearHeadMap,
    TargetLayerMap,
    TransferMapArtifact,
)
from router.research.real_kv_transfer.residual_rollout import (
    SameLayerLowRankKVResidual,
    _apply_residual_to_base,
    _base_cache,
    _cache_to_device,
    _direct_cache,
    _load_token_samples,
    _prefix_cache,
    _residual_input_dim,
    _residual_feature_cache,
    _source_cache_rope_for_device,
    _source_teacher_forced_logits,
    append_jsonl_atomic,
    apply_residual,
    average_checkpoints,
    checkpoint_with_residual_scale,
    deterministic_plot,
    learning_rate_for_step,
    load_checkpoint,
    load_residual_for_inference,
    mapper_provenance,
    oracle_forced_kl32,
    packaged_checkpoint_step,
    parse_args,
    save_checkpoint,
    source_teacher_objective_loss,
)


def test_mapper_provenance_hashes_artifact_bytes(tmp_path: Path) -> None:
    mapper = tmp_path / "mapper.safetensors"
    payload = b"mapper-bytes-including-arbitrary-dtype-storage"
    mapper.write_bytes(payload)

    assert mapper_provenance(mapper) == {
        "mapper_path": str(mapper),
        "mapper_digest": hashlib.sha256(payload).hexdigest(),
    }


def test_sample_offset_is_parsed_and_must_be_non_negative() -> None:
    parsed = parse_args(
        [
            "--config",
            "config.yaml",
            "--mapper",
            "mapper.safetensors",
            "--sample-offset",
            "2048",
        ]
    )
    assert parsed.sample_offset == 2048

    with pytest.raises(ValueError, match="sample_offset"):
        parse_args(
            [
                "--config",
                "config.yaml",
                "--mapper",
                "mapper.safetensors",
                "--sample-offset",
                "-1",
            ]
        )


def test_token_sample_offset_counts_only_usable_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [{"text": text} for text in ("", "one", "two", "three", "four")]
    monkeypatch.setattr("datasets.load_dataset", lambda *args, **kwargs: rows)

    class Tokenizer:
        def __call__(self, text: str, **kwargs: object) -> object:
            del kwargs
            values = [] if not text else [len(text), len(text) + 1]
            return type("Tokens", (), {"input_ids": torch.tensor([values])})()

    pin = type(
        "Pin",
        (),
        {
            "dataset_id": "dataset",
            "name": None,
            "split": "train",
            "revision": "revision",
            "text_key": "text",
        },
    )()
    cfg = type("Config", (), {"data": type("Data", (), {"calibration": pin})()})()

    samples = _load_token_samples(cfg, Tokenizer(), 2, 32, sample_offset=1)

    assert [int(sample[0, 0]) for sample in samples] == [3, 5]


class ScalingRope:
    def __init__(self) -> None:
        self.calls: list[tuple[torch.Tensor, int | None]] = []

    def strip_keys(
        self,
        keys: torch.Tensor,
        positions: torch.Tensor,
        layer_index: int | None = None,
    ) -> torch.Tensor:
        del positions, layer_index
        return keys

    def apply_keys(
        self,
        keys: torch.Tensor,
        positions: torch.Tensor,
        layer_index: int | None = None,
    ) -> torch.Tensor:
        self.calls.append((positions.detach().clone(), layer_index))
        return keys * 2.0


@pytest.mark.parametrize("kind", ["linear", "quadratic"])
def test_zero_output_initialization_is_exact_identity_and_uses_rope_for_key_delta(
    kind: str,
) -> None:
    torch.manual_seed(0)
    residual = SameLayerLowRankKVResidual(
        torch=torch, layers=1, heads=2, head_dim=3, rank=2, kind=kind
    )
    layer = CacheLayer(
        keys=torch.randn(1, 2, 4, 3),
        values=torch.randn(1, 2, 4, 3),
    )
    rope = ScalingRope()
    positions = torch.arange(4)

    (out,) = apply_residual(
        (layer,), residual, positions=positions, source_rope=rope, target_rope=rope
    )

    assert torch.equal(out.keys, layer.keys)
    assert torch.equal(out.values, layer.values)
    assert len(rope.calls) == 1
    called_positions, called_layer = rope.calls[0]
    assert torch.equal(called_positions, positions)
    assert called_layer == 0


def test_low_rank_identity_initialization_has_trainable_gradient_path() -> None:
    torch.manual_seed(1)
    residual = SameLayerLowRankKVResidual(
        torch=torch, layers=1, heads=1, head_dim=2, rank=1
    )
    layer = CacheLayer(keys=torch.ones(1, 1, 2, 2), values=torch.ones(1, 1, 2, 2))

    (out,) = apply_residual(
        (layer,),
        residual,
        positions=torch.arange(2),
        source_rope=None,
        target_rope=None,
    )
    loss = out.keys.sum() + out.values.sum()
    loss.backward()

    assert residual.key_b.grad is not None
    assert residual.value_b.grad is not None
    assert residual.key_b.grad.abs().sum() > 0
    assert residual.value_b.grad.abs().sum() > 0


def test_residual_scale_shrinks_delta_and_zero_recovers_base() -> None:
    residual = SameLayerLowRankKVResidual(
        torch=torch, layers=1, heads=1, head_dim=2, rank=1, scale=0.25
    )
    residual.key_a.data.fill_(1.0)
    residual.key_b.data.fill_(1.0)
    residual.value_a.data.fill_(1.0)
    residual.value_b.data.fill_(1.0)
    layer = CacheLayer(keys=torch.ones(1, 1, 1, 2), values=torch.ones(1, 1, 1, 2))

    scaled = apply_residual(
        (layer,),
        residual,
        positions=torch.arange(1),
        source_rope=None,
        target_rope=None,
    )[0]
    assert torch.equal(scaled.keys - layer.keys, torch.full_like(layer.keys, 0.5))
    residual.scale = 0.0
    identity = apply_residual(
        (layer,),
        residual,
        positions=torch.arange(1),
        source_rope=None,
        target_rope=None,
    )[0]
    assert torch.equal(identity.keys, layer.keys)
    assert torch.equal(identity.values, layer.values)


def test_residual_feature_modes_separate_labels_from_deployable_inputs() -> None:
    source = (
        CacheLayer(
            keys=torch.tensor([[[[2.0, 4.0]]]]),
            values=torch.tensor([[[[3.0, 5.0]]]]),
        ),
    )
    base = (
        CacheLayer(
            keys=torch.tensor([[[[7.0, 11.0]]]]),
            values=torch.tensor([[[[13.0, 17.0]]]]),
        ),
    )
    target = (
        CacheLayer(
            keys=torch.tensor([[[[19.0, 23.0]]]]),
            values=torch.tensor([[[[29.0, 31.0]]]]),
        ),
    )
    common = {
        "source_cache": source,
        "target_cache": target,
        "positions": torch.arange(1),
        "base_mode": "ridge",
        "source_rope": None,
        "target_rope": None,
    }

    ridge = _residual_feature_cache(base, feature_mode="base", **common)
    raw_source = _residual_feature_cache(base, feature_mode="source", **common)
    disagreement = _residual_feature_cache(
        base, feature_mode="source_minus_base", **common
    )
    combined = _residual_feature_cache(base, feature_mode="source_base", **common)
    oracle = _residual_feature_cache(base, feature_mode="oracle_residual", **common)

    assert torch.equal(ridge[0].keys, base[0].keys)
    assert torch.equal(raw_source[0].values, source[0].values)
    assert torch.equal(disagreement[0].keys, source[0].keys - base[0].keys)
    assert torch.equal(
        combined[0].values, torch.cat((source[0].values, base[0].values), dim=-1)
    )
    assert torch.equal(oracle[0].keys, target[0].keys - base[0].keys)

    without_target = dict(common)
    without_target["target_cache"] = None
    with pytest.raises(ValueError, match="exact target cache"):
        _residual_feature_cache(base, feature_mode="oracle_residual", **without_target)


def test_source_base_features_use_double_width_but_emit_head_width() -> None:
    residual = SameLayerLowRankKVResidual(
        torch=torch,
        layers=1,
        heads=1,
        head_dim=2,
        input_dim=4,
        rank=1,
    )
    residual.key_a.data.fill_(1.0)
    residual.key_b.data.fill_(1.0)
    features = torch.ones(1, 1, 1, 4)

    assert residual.delta(features, layer_index=0, cache_kind="key").shape == (
        1,
        1,
        1,
        2,
    )
    with pytest.raises(ValueError, match="feature width"):
        residual.delta(features[..., :2], layer_index=0, cache_kind="key")


def test_aligned_source_features_select_all_64_layers_by_normalized_depth() -> None:
    class RecordingStripRope:
        def __init__(self) -> None:
            self.layers: list[int | None] = []

        def strip_keys(
            self,
            keys: torch.Tensor,
            positions: torch.Tensor,
            layer_index: int | None = None,
        ) -> torch.Tensor:
            del positions
            self.layers.append(layer_index)
            return keys - 1000.0

    source = tuple(
        CacheLayer(
            keys=torch.full((1, 1, 1, 1), float(index + 1000)),
            values=torch.full((1, 1, 1, 1), float(index + 100)),
        )
        for index in range(64)
    )
    base = tuple(
        CacheLayer(keys=torch.zeros(1, 1, 1, 1), values=torch.zeros(1, 1, 1, 1))
        for _ in range(36)
    )
    rope = RecordingStripRope()

    features = _residual_feature_cache(
        base,
        source_cache=source,
        target_cache=None,
        positions=torch.arange(1),
        base_mode="ridge",
        feature_mode="aligned_source_base",
        source_rope=rope,
        target_rope=None,
    )

    selected = [round(index * 63 / 35) for index in range(36)]
    assert rope.layers == selected
    assert [int(layer.keys[..., 0].item()) for layer in features] == selected
    assert [int(layer.values[..., 0].item()) for layer in features] == [
        index + 100 for index in selected
    ]
    assert all(layer.keys.shape[-1] == 2 for layer in features)
    assert selected[0] == 0
    assert selected[-1] == 63


@pytest.mark.parametrize("feature_mode", ["source", "source_minus_base", "source_base"])
def test_legacy_source_modes_keep_first_n_layer_semantics(feature_mode: str) -> None:
    source = tuple(
        CacheLayer(
            keys=torch.full((1, 1, 1, 1), float(index)),
            values=torch.full((1, 1, 1, 1), float(index)),
        )
        for index in range(64)
    )
    base = tuple(
        CacheLayer(keys=torch.zeros(1, 1, 1, 1), values=torch.zeros(1, 1, 1, 1))
        for _ in range(36)
    )

    features = _residual_feature_cache(
        base,
        source_cache=source,
        target_cache=None,
        positions=torch.arange(1),
        base_mode="ridge",
        feature_mode=feature_mode,  # type: ignore[arg-type]
        source_rope=None,
        target_rope=None,
    )

    assert [int(layer.keys[..., 0].item()) for layer in features] == list(range(36))


def test_mapper_source_base_uses_selected_content_layers_plus_ridge() -> None:
    class StripRope:
        def __init__(self) -> None:
            self.layers: list[int | None] = []

        def strip_keys(
            self,
            keys: torch.Tensor,
            positions: torch.Tensor,
            layer_index: int | None = None,
        ) -> torch.Tensor:
            del positions
            self.layers.append(layer_index)
            return keys - 100.0

    artifact = TransferMapArtifact(
        source_model_id="source",
        source_revision="source-rev",
        target_model_id="target",
        target_revision="target-rev",
        layer_maps=(
            TargetLayerMap(
                target_layer=0,
                source_layers=(3, 1),
                key_maps=(),
                value_maps=(),
            ),
        ),
        source_kv_heads=1,
        head_dim=1,
    )
    source = tuple(
        CacheLayer(
            keys=torch.full((1, 1, 1, 1), float(index + 100)),
            values=torch.full((1, 1, 1, 1), float(index + 10)),
        )
        for index in range(4)
    )
    base = (
        CacheLayer(
            keys=torch.full((1, 1, 1, 1), 7.0),
            values=torch.full((1, 1, 1, 1), 8.0),
        ),
    )
    rope = StripRope()

    (features,) = _residual_feature_cache(
        base,
        source_cache=source,
        target_cache=None,
        positions=torch.arange(1),
        base_mode="ridge",
        feature_mode="mapper_source_base",
        source_rope=rope,
        target_rope=None,
        artifact=artifact,
    )

    assert rope.layers == [3, 1]
    assert torch.equal(features.keys, torch.tensor([[[[3.0, 1.0, 7.0]]]]))
    assert torch.equal(features.values, torch.tensor([[[[13.0, 11.0, 8.0]]]]))
    assert _residual_input_dim(artifact, "mapper_source_base") == 3
    with pytest.raises(ValueError, match="mapper artifact"):
        _residual_feature_cache(
            base,
            source_cache=source,
            target_cache=None,
            positions=torch.arange(1),
            base_mode="ridge",
            feature_mode="mapper_source_base",
            source_rope=rope,
            target_rope=None,
        )


def test_separate_key_value_capacity_and_gated_ridge_identity() -> None:
    residual = SameLayerLowRankKVResidual(
        torch=torch,
        layers=1,
        heads=1,
        head_dim=2,
        input_dim=4,
        rank=3,
        key_rank=1,
        value_rank=2,
        kind="gated",
    )
    assert residual.key_a.shape == (1, 1, 4, 1)
    assert residual.value_a.shape == (1, 1, 4, 2)
    assert residual.key_b.shape == (1, 1, 1, 2)
    assert residual.value_b.shape == (1, 1, 2, 2)

    residual.key_a.data.fill_(1.0)
    residual.key_b.data.fill_(1.0)
    residual.value_a.data.fill_(1.0)
    residual.value_b.data.fill_(1.0)
    ridge = CacheLayer(
        keys=torch.tensor([[[[2.0, 3.0]]]]),
        values=torch.tensor([[[[5.0, 7.0]]]]),
    )
    source_condition = CacheLayer(
        keys=torch.tensor([[[[11.0, 13.0, 2.0, 3.0]]]]),
        values=torch.tensor([[[[17.0, 19.0, 5.0, 7.0]]]]),
    )

    (initial,) = apply_residual(
        (ridge,),
        residual,
        positions=torch.arange(1),
        source_rope=None,
        target_rope=None,
        feature_cache=(source_condition,),
    )
    assert torch.equal(initial.keys, ridge.keys)
    assert torch.equal(initial.values, ridge.values)
    assert torch.count_nonzero(
        residual.gate(source_condition.keys, layer_index=0, cache_kind="key")
    ) == 0

    (initial.keys.sum() + initial.values.sum()).backward()
    assert residual.key_gate.grad is not None
    assert residual.key_gate.grad.abs().sum() > 0
    assert residual.value_gate.grad is not None
    assert residual.value_gate.grad.abs().sum() > 0

    residual.key_gate.data.fill_(1000.0)
    gate = residual.gate(source_condition.keys, layer_index=0, cache_kind="key")
    assert torch.all(gate <= 1.0)
    assert torch.all(gate >= -1.0)


def test_prefix_cache_removes_only_boundary_position() -> None:
    layer = CacheLayer(
        keys=torch.arange(12).reshape(1, 1, 3, 4),
        values=torch.arange(12, 24).reshape(1, 1, 3, 4),
    )

    (prefix,) = _prefix_cache((layer,), 2)

    assert torch.equal(prefix.keys, layer.keys[:, :, :2, :])
    assert torch.equal(prefix.values, layer.values[:, :, :2, :])


def test_learning_rate_schedule_warmup_and_cosine_endpoints() -> None:
    values = [
        learning_rate_for_step(
            step=step,
            total_steps=10,
            lr=1e-3,
            min_lr=1e-4,
            warmup_steps=2,
            schedule="cosine",
        )
        for step in range(1, 11)
    ]
    assert values[0] == pytest.approx(5e-4)
    assert values[1] == pytest.approx(1e-3)
    assert values[-1] == pytest.approx(1e-4)
    assert values[2:] == sorted(values[2:], reverse=True)
    assert learning_rate_for_step(
        step=7,
        total_steps=10,
        lr=1e-3,
        min_lr=0.0,
        warmup_steps=0,
        schedule="constant",
    ) == pytest.approx(1e-3)


def test_quadratic_residual_has_pairwise_interaction_and_gradient_path() -> None:
    residual = SameLayerLowRankKVResidual(
        torch=torch,
        layers=1,
        heads=1,
        head_dim=2,
        rank=1,
        kind="quadratic",
    )
    residual.key_a.data.copy_(torch.tensor([[[[1.0], [0.0]]]]))
    residual.key_b.data.copy_(torch.tensor([[[[0.0], [1.0]]]]))
    residual.key_out.data.copy_(torch.tensor([[[[1.0, 0.0]]]]))

    one = CacheLayer(
        keys=torch.tensor([[[[2.0, 3.0]]]]),
        values=torch.zeros(1, 1, 1, 2),
    )
    two = CacheLayer(
        keys=2 * one.keys,
        values=one.values,
    )
    (out_one,) = apply_residual(
        (one,),
        residual,
        positions=torch.arange(1),
        source_rope=None,
        target_rope=None,
    )
    (out_two,) = apply_residual(
        (two,),
        residual,
        positions=torch.arange(1),
        source_rope=None,
        target_rope=None,
    )

    delta_one = out_one.keys - one.keys
    delta_two = out_two.keys - two.keys
    assert torch.equal(delta_one, torch.tensor([[[[6.0, 0.0]]]]))
    assert torch.equal(delta_two, 4 * delta_one)

    residual.key_out.data.zero_()
    residual.value_out.data.zero_()
    identity_out = apply_residual(
        (one,),
        residual,
        positions=torch.arange(1),
        source_rope=None,
        target_rope=None,
    )[0]
    (identity_out.keys.sum() + identity_out.values.sum()).backward()
    assert residual.key_out.grad is not None
    assert residual.key_out.grad.abs().sum() > 0


def test_oracle_forced_kl32_zero_for_identical_logits() -> None:
    logits = torch.randn(2, 32, 11)
    assert oracle_forced_kl32(logits, logits).item() == pytest.approx(0.0, abs=1e-7)


def test_deterministic_plot_supports_evaluation_only_output(tmp_path: Path) -> None:
    (tmp_path / "final_summary.json").write_text(
        json.dumps(
            {
                "direct_kl32": 0.03,
                "ridge_kl32": 0.02,
                "residual_kl32": 0.01,
                "direct_kl32_se": 0.003,
                "ridge_kl32_se": 0.002,
                "residual_kl32_se": 0.001,
            }
        )
    )

    deterministic_plot(tmp_path)

    assert (tmp_path / "final-kl32.png").is_file()
    assert not (tmp_path / "curves.png").exists()


def test_checkpoint_round_trip_and_jsonl(tmp_path: Path) -> None:
    torch.manual_seed(2)
    residual = SameLayerLowRankKVResidual(
        torch=torch, layers=1, heads=1, head_dim=2, rank=1
    )
    optimizer = torch.optim.AdamW(residual.parameters(), lr=0.01)
    residual.key_b.data.fill_(3.0)

    checkpoint = tmp_path / "checkpoint.pt"
    save_checkpoint(
        checkpoint, torch=torch, residual=residual, optimizer=optimizer, step=7
    )
    residual.key_b.data.zero_()
    step = load_checkpoint(
        checkpoint, torch=torch, residual=residual, optimizer=optimizer
    )

    assert step == 7
    assert torch.equal(residual.key_b, torch.full_like(residual.key_b, 3.0))

    metrics = tmp_path / "metrics.jsonl"
    append_jsonl_atomic(metrics, {"step": 1, "kl32": 0.5})
    append_jsonl_atomic(metrics, {"step": 2, "kl32": 0.25})
    assert metrics.read_text().count("\n") == 2


def test_average_checkpoints_preserves_compatibility_and_means_weights(
    tmp_path: Path,
) -> None:
    residual = SameLayerLowRankKVResidual(
        torch=torch, layers=1, heads=1, head_dim=2, rank=1
    )
    optimizer = torch.optim.AdamW(residual.parameters(), lr=0.01)
    paths = []
    for step, value in ((10, 1.0), (20, 3.0), (30, 5.0)):
        residual.key_b.data.fill_(value)
        path = tmp_path / f"checkpoint-{step}.pt"
        save_checkpoint(
            path,
            torch=torch,
            residual=residual,
            optimizer=optimizer,
            step=step,
            base_mode="ridge",
            mapper_digest="a" * 64,
        )
        paths.append(path)

    output = tmp_path / "averaged.pt"
    metadata = average_checkpoints(paths, output, torch=torch)
    payload = torch.load(output, map_location="cpu")

    assert metadata["steps"] == [10, 20, 30]
    assert metadata["count"] == 3
    assert payload["resume_supported"] is False
    assert torch.equal(payload["model"]["key_b"], torch.full_like(residual.key_b, 3.0))

    scaled = tmp_path / "averaged-scaled.pt"
    scale_metadata = checkpoint_with_residual_scale(
        output, scaled, scale=0.25, torch=torch
    )
    scaled_residual, loaded_metadata = load_residual_for_inference(
        scaled, torch=torch, device="cpu", dtype=torch.float32
    )
    assert scale_metadata["residual_scale"] == pytest.approx(0.25)
    assert loaded_metadata["residual_scale"] == pytest.approx(0.25)
    assert scaled_residual.scale == pytest.approx(0.25)


def test_load_residual_for_inference_enforces_ridge_mapper(tmp_path: Path) -> None:
    residual = SameLayerLowRankKVResidual(
        torch=torch, layers=1, heads=1, head_dim=2, rank=1, scale=0.4
    )
    residual.key_b.data.fill_(3.0)
    optimizer = torch.optim.AdamW(residual.parameters(), lr=0.01)
    checkpoint = tmp_path / "checkpoint.pt"
    save_checkpoint(
        checkpoint,
        torch=torch,
        residual=residual,
        optimizer=optimizer,
        step=80,
        base_mode="ridge",
        mapper_digest="a" * 64,
    )

    loaded, metadata = load_residual_for_inference(
        checkpoint,
        torch=torch,
        device="cpu",
        dtype=torch.float32,
        base_mode="ridge",
        mapper_digest="a" * 64,
    )

    assert metadata["step"] == 80
    assert metadata["base_mode"] == "ridge"
    assert metadata["residual_scale"] == pytest.approx(0.4)
    assert loaded.scale == pytest.approx(0.4)
    assert torch.equal(loaded.key_b, torch.full_like(loaded.key_b, 3.0))
    with pytest.raises(ValueError, match="mapper_digest"):
        load_residual_for_inference(
            checkpoint,
            torch=torch,
            device="cpu",
            dtype=torch.float32,
            base_mode="ridge",
            mapper_digest="b" * 64,
        )


def test_legacy_checkpoint_defaults_separate_capacities_to_rank(tmp_path: Path) -> None:
    residual = SameLayerLowRankKVResidual(
        torch=torch, layers=1, heads=1, head_dim=2, rank=2
    )
    optimizer = torch.optim.AdamW(residual.parameters(), lr=0.01)
    checkpoint = tmp_path / "legacy-v4.pt"
    save_checkpoint(
        checkpoint,
        torch=torch,
        residual=residual,
        optimizer=optimizer,
        step=4,
        base_mode="ridge",
    )
    payload = torch.load(checkpoint, map_location="cpu")
    payload["format_version"] = "real-kv-residual-rollout-checkpoint-v4"
    payload["architecture"].pop("key_rank")
    payload["architecture"].pop("value_rank")
    torch.save(payload, checkpoint)

    loaded, metadata = load_residual_for_inference(
        checkpoint, torch=torch, device="cpu", dtype=torch.float32
    )

    assert loaded.key_rank == 2
    assert loaded.value_rank == 2
    assert metadata["architecture"] == payload["architecture"]


def test_mapper_source_checkpoint_preserves_feature_provenance(tmp_path: Path) -> None:
    residual = SameLayerLowRankKVResidual(
        torch=torch, layers=1, heads=1, head_dim=1, input_dim=3, rank=1
    )
    optimizer = torch.optim.AdamW(residual.parameters(), lr=0.01)
    checkpoint = tmp_path / "mapper-source.pt"
    training_config = {
        "source_layer_selection": "mapper",
        "source_layers_per_target": [[3, 1]],
    }
    save_checkpoint(
        checkpoint,
        torch=torch,
        residual=residual,
        optimizer=optimizer,
        step=5,
        base_mode="ridge",
        feature_mode="mapper_source_base",
        mapper_digest="a" * 64,
        training_config=training_config,
    )

    loaded, metadata = load_residual_for_inference(
        checkpoint, torch=torch, device="cpu", dtype=torch.float32
    )

    assert loaded.input_dim == 3
    assert metadata["feature_mode"] == "mapper_source_base"
    assert metadata["mapper_digest"] == "a" * 64
    assert metadata["training_config"] == training_config


def test_packaged_checkpoint_is_detected_for_final_evaluation(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save(
        {"resume_supported": False, "step": 70, "model": {}, "optimizer": {}},
        checkpoint,
    )

    assert packaged_checkpoint_step(checkpoint, torch=torch) == 70

    ordinary = tmp_path / "ordinary.pt"
    torch.save({"step": 70}, ordinary)
    assert packaged_checkpoint_step(ordinary, torch=torch) is None
    assert packaged_checkpoint_step(tmp_path / "missing.pt", torch=torch) is None


def test_checkpoint_rejects_different_residual_architecture(tmp_path: Path) -> None:
    linear = SameLayerLowRankKVResidual(
        torch=torch, layers=1, heads=1, head_dim=2, rank=1, kind="linear"
    )
    linear_optimizer = torch.optim.AdamW(linear.parameters(), lr=0.01)
    checkpoint = tmp_path / "checkpoint.pt"
    save_checkpoint(
        checkpoint,
        torch=torch,
        residual=linear,
        optimizer=linear_optimizer,
        step=1,
    )
    quadratic = SameLayerLowRankKVResidual(
        torch=torch, layers=1, heads=1, head_dim=2, rank=1, kind="quadratic"
    )
    quadratic_optimizer = torch.optim.AdamW(quadratic.parameters(), lr=0.01)

    with pytest.raises(ValueError, match="architecture"):
        load_checkpoint(
            checkpoint,
            torch=torch,
            residual=quadratic,
            optimizer=quadratic_optimizer,
        )


def test_cli_defaults_preserve_strict_gate_holdout_and_allow_selection_only() -> None:
    defaults = parse_args(["--config", "config.yaml", "--mapper", "mapper.bin"])
    assert defaults.base_mode == "direct"
    assert defaults.feature_mode == "base"
    assert defaults.residual_kind == "linear"
    assert defaults.final_samples == 28
    assert defaults.final_chunk_offset == 100
    assert defaults.lr_schedule == "constant"
    assert defaults.residual_scale == 1.0
    assert defaults.key_rank is None
    assert defaults.value_rank is None

    quadratic = parse_args(
        [
            "--config",
            "config.yaml",
            "--mapper",
            "mapper.bin",
            "--residual-kind",
            "quadratic",
            "--final-samples",
            "0",
        ]
    )
    assert quadratic.residual_kind == "quadratic"
    assert quadratic.final_samples == 0

    gated = parse_args(
        [
            "--config",
            "config.yaml",
            "--mapper",
            "mapper.bin",
            "--base-mode",
            "ridge",
            "--feature-mode",
            "source_base",
            "--residual-kind",
            "gated",
            "--key-rank",
            "4",
            "--value-rank",
            "12",
        ]
    )
    assert gated.residual_kind == "gated"
    assert gated.key_rank == 4
    assert gated.value_rank == 12

    ridge = parse_args(
        ["--config", "config.yaml", "--mapper", "mapper.bin", "--base-mode", "ridge"]
    )
    assert ridge.base_mode == "ridge"

    source_features = parse_args(
        [
            "--config",
            "config.yaml",
            "--mapper",
            "mapper.bin",
            "--base-mode",
            "ridge",
            "--feature-mode",
            "source_base",
        ]
    )
    assert source_features.feature_mode == "source_base"
    mapper_features = parse_args(
        [
            "--config",
            "config.yaml",
            "--mapper",
            "mapper.bin",
            "--base-mode",
            "ridge",
            "--feature-mode",
            "mapper_source_base",
        ]
    )
    assert mapper_features.feature_mode == "mapper_source_base"
    with pytest.raises(ValueError, match="require --base-mode=ridge"):
        parse_args(
            [
                "--config",
                "config.yaml",
                "--mapper",
                "mapper.bin",
                "--feature-mode",
                "source",
            ]
        )

    split = parse_args(
        [
            "--config",
            "config.yaml",
            "--mapper",
            "mapper.bin",
            "--device",
            "cuda:0",
            "--source-device",
            "cuda:0",
            "--target-device",
            "cuda:1",
        ]
    )
    assert split.device == "cuda:0"
    assert split.source_device == "cuda:0"
    assert split.target_device == "cuda:1"

    stabilized = parse_args(
        [
            "--config",
            "config.yaml",
            "--mapper",
            "mapper.bin",
            "--lr-schedule",
            "cosine",
            "--min-lr",
            "1e-5",
            "--warmup-steps",
            "10",
            "--kv-warmup-steps",
            "20",
            "--batch-size",
            "8",
            "--residual-scale",
            "0.5",
            "--residual-scales",
            "0",
            "0.5",
            "1",
        ]
    )
    assert stabilized.lr_schedule == "cosine"
    assert stabilized.min_lr == pytest.approx(1e-5)
    assert stabilized.warmup_steps == 10
    assert stabilized.kv_warmup_steps == 20
    assert stabilized.batch_size == 8
    assert stabilized.residual_scale == pytest.approx(0.5)
    assert stabilized.residual_scales == [0.0, 0.5, 1.0]

    with pytest.raises(ValueError, match="checkpoint"):
        parse_args(
            [
                "--config",
                "config.yaml",
                "--mapper",
                "mapper.bin",
                "--eval-only",
            ]
        )


def test_cache_to_device_preserves_gradient_path() -> None:
    keys = torch.randn(1, 1, 2, 2, requires_grad=True)
    values = torch.randn(1, 1, 2, 2, requires_grad=True)

    (moved,) = _cache_to_device((CacheLayer(keys=keys, values=values),), "cpu")
    (moved.keys.sum() + moved.values.sum()).backward()

    assert moved.keys.device.type == "cpu"
    assert moved.values.device.type == "cpu"
    assert keys.grad is not None
    assert values.grad is not None


def test_direct_cache_accepts_split_device_normalized_layers() -> None:
    layers = tuple(
        CacheLayer(keys=torch.randn(1, 2, 3, 4), values=torch.randn(1, 2, 3, 4))
        for _ in range(3)
    )

    selected = _direct_cache(layers, 2)

    assert selected[0] is layers[0]
    assert selected[1] is layers[2]


def test_cross_device_rope_uses_target_for_exact_siblings_and_bridges_width_mismatch() -> None:
    class Model:
        def __init__(self, rope_theta: float) -> None:
            self.config = type(
                "Config",
                (),
                {
                    "rope_theta": rope_theta,
                    "rope_scaling": None,
                    "max_position_embeddings": 16,
                    "hidden_size": 4,
                    "num_attention_heads": 1,
                    "num_key_value_heads": 1,
                    "head_dim": 4,
                },
            )()

    source_rope = ScalingRope()
    target_rope = ScalingRope()
    chosen = _source_cache_rope_for_device(
        source_model=Model(10000.0),
        target_model=Model(10000.0),
        source_rope=source_rope,
        target_rope=target_rope,
        source_device="cuda:0",
        target_device="cuda:1",
    )
    assert chosen is target_rope

    bridged = _source_cache_rope_for_device(
        source_model=Model(10000.0),
        target_model=Model(500000.0),
        source_rope=source_rope,
        target_rope=target_rope,
        source_device="cpu",
        target_device="cpu:0",
    )
    keys = torch.ones(1, 1, 2, 2)
    positions = torch.arange(2)
    assert torch.equal(bridged.apply_keys(keys, positions), keys * 2.0)
    assert len(source_rope.calls) == 1
    assert len(target_rope.calls) == 0


@pytest.mark.parametrize("kind", ["linear", "quadratic"])
def test_ridge_base_zero_residual_reproduces_mapped_cache_without_double_rope(
    kind: str,
) -> None:
    artifact = _identity_artifact()
    source_cache = (
        CacheLayer(
            keys=torch.tensor([[[[3.0], [5.0]]]]),
            values=torch.tensor([[[[7.0], [11.0]]]]),
        ),
    )
    positions = torch.arange(2)
    residual = SameLayerLowRankKVResidual(
        torch=torch, layers=1, heads=1, head_dim=1, rank=1, kind=kind
    )
    source_rope = ScalingRope()
    target_rope = ScalingRope()

    ridge = _base_cache(
        source_cache,
        artifact,
        positions=positions,
        source_rope=source_rope,
        target_rope=target_rope,
        base_mode="ridge",
    )
    out = _apply_residual_to_base(
        ridge,
        residual,
        positions=positions,
        base_mode="ridge",
        source_rope=source_rope,
        target_rope=target_rope,
    )

    assert len(source_rope.calls) == 0
    assert len(target_rope.calls) == 2
    assert torch.equal(out[0].keys, ridge[0].keys)
    assert torch.equal(out[0].values, ridge[0].values)


def _identity_artifact() -> TransferMapArtifact:
    def head_map(kind: str) -> LinearHeadMap:
        return LinearHeadMap(
            weights=torch.ones(1, 1),
            x_mean=torch.zeros(1),
            y_mean=torch.zeros(1),
            source_layers=(0,),
            target_layer=0,
            target_head=0,
            kind=kind,  # type: ignore[arg-type]
        )

    return TransferMapArtifact(
        source_model_id="source",
        source_revision="source-rev",
        target_model_id="target",
        target_revision="target-rev",
        layer_maps=(
            TargetLayerMap(
                target_layer=0,
                source_layers=(0,),
                key_maps=(head_map("key"),),
                value_maps=(head_map("value"),),
            ),
        ),
        source_kv_heads=1,
        head_dim=1,
    )


def test_public_residual_cli_accepts_source_teacher_objective() -> None:
    config = parse_args(
        [
            "--config",
            "protocol.json",
            "--mapper",
            "mapper.safetensors",
            "--objective",
            "source_32b_teacher_kl",
            "--native-8b-anchor-weight",
            "0.25",
        ]
    )

    assert config.objective == "source_32b_teacher_kl"
    assert config.native_8b_anchor_weight == pytest.approx(0.25)


def test_source_teacher_objective_loss_detaches_teachers_and_anchors() -> None:
    candidate = torch.tensor([[[1.0, -1.0, 0.0]]], requires_grad=True)
    source_teacher = torch.tensor([[[-1.0, 1.0, 0.0]]], requires_grad=True)
    native_teacher = torch.tensor([[[0.0, 1.0, -1.0]]], requires_grad=True)

    loss, metrics = source_teacher_objective_loss(
        candidate_logits=candidate,
        source_teacher_logits=source_teacher,
        native_8b_logits=native_teacher,
        native_8b_anchor_weight=0.5,
    )
    loss.backward()

    assert loss.item() == pytest.approx(
        metrics["source_teacher_kl"] + 0.5 * metrics["native_8b_anchor_kl"]
    )
    assert candidate.grad is not None
    assert candidate.grad.abs().sum() > 0
    assert source_teacher.grad is None
    assert native_teacher.grad is None


def test_source_teacher_greedy_tokens_drive_source_native_and_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(residual_rollout, "create_dynamic_cache", lambda cache: cache)
    monkeypatch.setattr(residual_rollout, "to_legacy_cache", lambda cache: cache)
    cache = ((torch.zeros(1, 1, 3, 1), torch.zeros(1, 1, 3, 1)),)

    class RecordingModel:
        def __init__(self, *, source: bool) -> None:
            self.source = source
            self.tokens: list[int] = []

        def __call__(self, *, input_ids: torch.Tensor, past_key_values: object, **_: object):
            token = int(input_ids.item())
            self.tokens.append(token)
            logits = torch.zeros(1, 1, 6)
            logits[..., (token + 2) % 6 if self.source else token] = 5.0
            return SimpleNamespace(logits=logits, past_key_values=past_key_values)

    source = RecordingModel(source=True)
    target = RecordingModel(source=False)
    source_next = torch.zeros(1, 6)
    source_next[:, 2] = 5.0
    native_next = torch.zeros(1, 6)

    source_logits, candidate_logits, native_logits = _source_teacher_forced_logits(
        source_model=source,
        target_model=target,
        source_oracle_next=source_next,
        source_oracle_cache=cache,
        native_oracle_next=native_next,
        native_oracle_cache=cache,
        candidate_cache=(CacheLayer(keys=cache[0][0], values=cache[0][1]),),
        boundary_source=torch.tensor([[1]]),
        boundary_target=torch.tensor([[1]]),
        steps=3,
    )

    assert source.tokens == [2, 4]
    assert target.tokens == [1, 2, 2, 4, 4]
    assert source_logits.argmax(dim=-1).tolist() == [[2, 4, 0]]
    assert candidate_logits.shape == native_logits.shape == source_logits.shape
