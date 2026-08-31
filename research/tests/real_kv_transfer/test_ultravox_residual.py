from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from router.research.real_kv_transfer.ultravox_residual import (
    ExperimentConfig,
    TRAIN_INDICES,
    VALIDATION_INDICES,
    _module_execution_device,
    _load_validation_references,
    _lr,
    _teacher_path,
    build_residual,
    bounded_development_references,
    cache_reconstruction_loss,
    checkpoint_stop_reason,
    config_payload,
    mapper_source_base_input_dim,
    parse_args,
    residual_spec,
    task_aligned_objective_loss,
    training_progress_percent,
    validate_split_indices,
)


def config(tmp_path: Path, **overrides: object) -> ExperimentConfig:
    values: dict[str, object] = {
        "campaign_root": tmp_path / "campaign",
        "output_dir": tmp_path / "output",
        "mapper_path": tmp_path / "mapper.safetensors",
        "teacher_dir": tmp_path / "teachers",
        "steps": 10,
        "warmup_steps": 2,
    }
    values.update(overrides)
    return ExperimentConfig(**values)  # type: ignore[arg-type]


def test_experiment_split_is_immutable_and_never_opens_final() -> None:
    validate_split_indices(TRAIN_INDICES, VALIDATION_INDICES)
    with pytest.raises(ValueError, match="exactly 0-319"):
        validate_split_indices(tuple(range(1, 320)), VALIDATION_INDICES)
    with pytest.raises(ValueError, match="exactly 320-383"):
        validate_split_indices(TRAIN_INDICES, tuple(range(321, 385)))


def test_teacher_paths_fail_closed_at_final_boundary(tmp_path: Path) -> None:
    experiment = config(tmp_path)
    assert _teacher_path(experiment, 383).name == "sample-383.safetensors"
    with pytest.raises(ValueError, match="final sample"):
        _teacher_path(experiment, 384)


def test_module_execution_device_uses_accelerate_hook_for_meta_parameters() -> None:
    module = torch.nn.Linear(2, 2, device="meta")
    module._hf_hook = SimpleNamespace(execution_device="cpu")  # type: ignore[attr-defined]

    assert _module_execution_device(module) == torch.device("cpu")


def test_module_execution_device_finds_nested_sequential_hook() -> None:
    module = torch.nn.Linear(2, 2, device="meta")
    module._hf_hook = SimpleNamespace(  # type: ignore[attr-defined]
        execution_device=None,
        hooks=(SimpleNamespace(execution_device="cpu"),),
    )

    assert _module_execution_device(module) == torch.device("cpu")


def test_module_execution_device_rejects_unmanaged_meta_module() -> None:
    module = torch.nn.Linear(2, 2, device="meta")

    with pytest.raises(RuntimeError, match="only meta tensors"):
        _module_execution_device(module)


def test_module_execution_device_supports_parameterless_rotary_buffer() -> None:
    module = torch.nn.Module()
    module.register_buffer("inv_freq", torch.ones(2), persistent=False)

    assert _module_execution_device(module) == torch.device("cpu")


def test_registered_residual_is_exact_zero_gated_k4_v64() -> None:
    spec = residual_spec()
    assert spec["residual_kind"] == "gated"
    assert spec["feature_mode"] == "mapper_source_base"
    assert spec["key_rank"] == 4
    assert spec["value_rank"] == 64
    residual = build_residual(
        torch,
        layers=2,
        heads=2,
        head_dim=3,
        input_dim=9,
        key_rank=2,
        value_rank=4,
        scale=0.3,
    )
    features = torch.randn(1, 2, 5, 9)
    key_delta = residual.delta(features, layer_index=0, cache_kind="key")
    value_delta = residual.delta(features, layer_index=0, cache_kind="value")
    assert torch.equal(key_delta, torch.zeros_like(key_delta))
    assert torch.equal(value_delta, torch.zeros_like(value_delta))
    (key_delta.sum() + value_delta.sum()).backward()
    assert residual.key_gate.grad is not None
    assert residual.value_gate.grad is not None
    assert torch.count_nonzero(residual.key_gate.grad) > 0
    assert torch.count_nonzero(residual.value_gate.grad) > 0


@pytest.mark.parametrize(("k", "expected"), ((1, 256), (2, 384), (4, 640)))
def test_mapper_source_base_width_tracks_selected_k(k: int, expected: int) -> None:
    artifact = SimpleNamespace(
        head_dim=128,
        layer_maps=tuple(
            SimpleNamespace(source_layers=tuple(range(k))) for _ in range(32)
        ),
    )
    assert mapper_source_base_input_dim(artifact) == expected


def test_mapper_source_base_width_rejects_inconsistent_k() -> None:
    artifact = SimpleNamespace(
        head_dim=128,
        layer_maps=(
            SimpleNamespace(source_layers=(0,)),
            SimpleNamespace(source_layers=(0, 1)),
        ),
    )
    with pytest.raises(ValueError, match="consistent K"):
        mapper_source_base_input_dim(artifact)


def test_config_metadata_is_json_safe_and_records_anchor(tmp_path: Path) -> None:
    experiment = config(tmp_path, native_anchor_weight=0.05, residual_scale=0.3)
    experiment.validate()
    payload = config_payload(experiment)
    assert payload["native_anchor_weight"] == 0.05
    assert payload["residual_scale"] == 0.3
    assert payload["campaign_root"] == str(tmp_path / "campaign")
    json.dumps(payload)


def test_config_records_explicit_nf4_source_cache_directory(tmp_path: Path) -> None:
    source_cache_dir = tmp_path / "source-70b-nf4-openbookqa-dev"
    experiment = config(tmp_path, source_cache_dir=source_cache_dir)
    payload = config_payload(experiment)
    assert payload["source_cache_dir"] == str(source_cache_dir)

    parsed = parse_args(
        ["train-eval", "--source-cache-dir", str(source_cache_dir)]
    )
    assert parsed.source_cache_dir == source_cache_dir


def test_learning_rate_warms_up_then_cosine_decays(tmp_path: Path) -> None:
    experiment = config(tmp_path, lr=3e-4, min_lr=3e-5)
    assert _lr(1, experiment) == pytest.approx(1.5e-4)
    assert _lr(2, experiment) == pytest.approx(3e-4)
    assert _lr(10, experiment) == pytest.approx(3e-5)


def test_task_aligned_learning_rate_decays_over_effective_320_steps(
    tmp_path: Path,
) -> None:
    experiment = config(tmp_path, steps=80, lr=3e-4, min_lr=3e-5)
    assert _lr(80, experiment, total_steps=320) > experiment.min_lr
    assert _lr(320, experiment, total_steps=320) == pytest.approx(3e-5)


def test_training_progress_is_bounded_by_effective_steps() -> None:
    assert training_progress_percent(0, 320) == 8
    assert training_progress_percent(80, 320) == 21
    assert training_progress_percent(320, 320) == 60
    assert training_progress_percent(999, 320) == 60
    with pytest.raises(ValueError, match="positive"):
        training_progress_percent(1, 0)


def test_cli_exposes_no_split_override() -> None:
    parsed = parse_args(["train-eval", "--steps", "7", "--rollout-steps", "2"])
    assert parsed.steps == 7
    assert parsed.rollout_steps == 2
    assert not hasattr(parsed, "train_start")
    assert not hasattr(parsed, "validation_start")


def test_validation_references_are_fail_closed_and_never_need_final(
    tmp_path: Path,
) -> None:
    path = (
        tmp_path / "ridge-arms" / "normalized-k2-ridge-10-train0-319-eval320-383.json"
    )
    path.parent.mkdir(parents=True)
    rows = [
        {
            "index": index,
            "reference": "A",
            "native_8b_predicted": "A",
            "native_8b_correct": True,
        }
        for index in VALIDATION_INDICES
    ]
    path.write_text(
        json.dumps({"eval_indices": list(VALIDATION_INDICES), "results": rows})
    )
    assert tuple(_load_validation_references(tmp_path)) == VALIDATION_INDICES

    rows.append({"index": 384, "reference": "A"})
    path.write_text(
        json.dumps({"eval_indices": list(VALIDATION_INDICES), "results": rows})
    )
    with pytest.raises(ValueError, match="ordered, unique validation"):
        _load_validation_references(tmp_path)


def test_cache_reconstruction_loss_is_zero_only_at_native() -> None:
    from router.research.real_kv_transfer.mapper import CacheLayer

    native = (
        CacheLayer(torch.randn(1, 2, 3, 4), torch.randn(1, 2, 3, 4)),
        CacheLayer(torch.randn(1, 2, 3, 4), torch.randn(1, 2, 3, 4)),
    )
    zero, terms = cache_reconstruction_loss(native, native)
    assert zero.item() == 0.0
    assert terms["normalized_key_mse"] == 0.0
    candidate = tuple(
        CacheLayer(layer.keys + 0.1, layer.values - 0.2) for layer in native
    )
    nonzero, _ = cache_reconstruction_loss(candidate, native)
    assert nonzero.item() > 0


def test_cli_exposes_explicit_reconstruction_phase() -> None:
    parsed = parse_args(["train-reconstruction-eval", "--steps", "2"])
    assert parsed.phase == "train-reconstruction-eval"


def test_task_aligned_mode_is_opt_in_and_baseline_defaults_are_unchanged() -> None:
    baseline = parse_args(["train-eval"])
    assert baseline.steps == 80
    assert baseline.rollout_steps == 4
    assert baseline.data_path is None

    aligned = parse_args(
        ["train-task-aligned-eval", "--data-path", "openbookqa.parquet"]
    )
    assert aligned.phase == "train-task-aligned-eval"
    assert aligned.task_aligned_cycles == 1
    assert aligned.teacher_aux_weight == pytest.approx(0.1)


def test_bounded_labels_stop_before_prospective_rows() -> None:
    requested: list[int] = []

    def batches():
        for batch in range(7):
            requested.append(batch)
            if batch == 6:
                raise AssertionError("opened prospective rows")
            yield ["ABCD"[index % 4] for index in range(64)]

    assert len(bounded_development_references(batches())) == 384
    assert requested == list(range(6))


def test_task_aligned_objective_has_full_vocab_ce_and_both_kl_gradients() -> None:
    torch.manual_seed(3)
    candidate = torch.randn(1, 4, 11, requires_grad=True)
    teacher = torch.randn(1, 4, 11)
    native = torch.randn(1, 4, 11)
    loss, terms = task_aligned_objective_loss(
        candidate_logits=candidate,
        correct_token_id=9,
        teacher_logits=teacher,
        native_logits=native,
        teacher_aux_weight=0.2,
        native_anchor_weight=0.05,
    )
    loss.backward()
    assert set(terms) == {
        "loss",
        "correct_label_full_vocab_ce",
        "source_teacher_kl",
        "native_8b_anchor_kl",
    }
    assert candidate.grad is not None
    assert torch.count_nonzero(candidate.grad[:, 1:, :]) > 0


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"correct": 54}, "accuracy_at_or_below_54_of_64"),
        ({"invalid_outputs": 1}, "added_invalid_outputs"),
        ({"residual_teacher_kl": float("nan")}, "nonfinite"),
        (
            {"correct": 56, "ridge_teacher_kl": 1.0, "residual_teacher_kl": 0.96},
            "below_57_of_64_and_kl_improvement_under_5_percent",
        ),
    ],
)
def test_task_checkpoint_gates(kwargs: dict[str, object], reason: str) -> None:
    values: dict[str, object] = {
        "step": 80,
        "correct": 57,
        "invalid_outputs": 0,
        "baseline_invalid_outputs": 0,
        "ridge_teacher_kl": 1.0,
        "residual_teacher_kl": 0.9,
    }
    values.update(kwargs)
    assert checkpoint_stop_reason(**values) == reason  # type: ignore[arg-type]


def test_task_checkpoint_passes_at_registered_boundary() -> None:
    assert checkpoint_stop_reason(
        step=80,
        correct=57,
        invalid_outputs=0,
        baseline_invalid_outputs=0,
        ridge_teacher_kl=1.0,
        residual_teacher_kl=0.96,
    ) is None
