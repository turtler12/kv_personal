from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path
import sys
from typing import Any

import pytest


ROOT = Path(__file__).resolve().parent
SUPPORT = ROOT.parent / "qwen-phi-selected-layer-comparison-v1/candidate-v5/upload-v1"
sys.path.insert(0, str(SUPPORT))


def load() -> Any:
    spec = importlib.util.spec_from_file_location("multisource_adapter_tests", ROOT / "multisource_adapter.py")
    assert spec is not None and spec.loader is not None
    value = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = value
    spec.loader.exec_module(value)
    return value


subject = load()


def dimensions() -> dict[str, int]:
    return {"source_layers": 36, "source_width": 2048, "target_layers": 32,
            "target_width": 6144, "rank": 256, "residual_rank": 64}


def digest(value: Any) -> str:
    return hashlib.sha256(value.detach().contiguous().numpy().tobytes()).hexdigest()


def test_exact_partition_parameter_count_and_base_rng_identity() -> None:
    torch = pytest.importorskip("torch")
    from mesh_adapter import PositionAwareAdapter  # pyright: ignore[reportMissingImports]

    assert subject.TREATED == tuple(i for i in range(32) if i not in (0, 1, 2, 7, 8, 27, 31))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        base = PositionAwareAdapter(**dimensions())
        base_rng = torch.random.get_rng_state()
    expected = {name: digest(value) for name, value in base.named_parameters()}
    del base
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(19)
        treatment = subject.MultisourcePositionAwareAdapter(**dimensions())
        treatment_rng = torch.random.get_rng_state()
    observed = {name: digest(value) for name, value in treatment.named_parameters()
                if name != "companion_encoder"}
    assert observed == expected
    assert torch.equal(base_rng, treatment_rng)
    assert sum(value.numel() for value in treatment.parameters()) == 110_444_544
    assert treatment.companion_encoder.numel() == 13_107_200


def test_companion_changes_only_treated_latents() -> None:
    torch = pytest.importorskip("torch")
    treatment = subject.MultisourcePositionAwareAdapter(**dimensions())
    source = torch.randn(36, 2, 2048)
    with torch.no_grad():
        baseline = super(subject.MultisourcePositionAwareAdapter, treatment).encode(source)
        treatment.companion_encoder.fill_(0.01)
        observed = treatment.encode(source)
    delta = (observed - baseline).abs().sum(dim=(1, 2))
    assert all(float(delta[layer]) == 0.0 for layer in subject.UNTREATED)
    assert all(float(delta[layer]) > 0.0 for layer in subject.TREATED)


def test_untreated_initializer_inputs_are_exact_primary_anchor_inputs() -> None:
    torch = pytest.importorskip("torch")
    source = torch.randn(36, 5, 2048)
    target = torch.randn(32, 5, 6144)
    for layer in subject.UNTREATED:
        x, companion, y = subject._layer_training_tensors(
            [{"source": source, "target": target}], layer, 16_384
        )
        assert companion is None
        assert torch.equal(x, torch.cat((source[subject.PRIMARY[layer]], source[0]), -1))
        assert torch.equal(y, target[layer])


def test_seven_untreated_layers_replay_reference_initialization_exactly() -> None:
    torch = pytest.importorskip("torch")
    from mesh_adapter import PositionAwareAdapter  # pyright: ignore[reportMissingImports]

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        reference = PositionAwareAdapter(**dimensions())
        reference.selected.copy_(torch.tensor(subject.PRIMARY))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        adapter = subject.MultisourcePositionAwareAdapter(**dimensions())
    source = torch.randn(36, 2, 2048)
    target = torch.randn(32, 2, 6144)
    captures = [{"source": source, "target": target}]
    for layer in subject.UNTREATED:
        x, companion, y = subject._layer_training_tensors(captures, layer, 16_384)
        assert companion is None
        xm, ym = x.mean(0, keepdim=True), y.mean(0, keepdim=True)
        xscale = x.std(0, keepdim=True).clamp_min(0.01)
        yscale = y.std(0, keepdim=True).clamp_min(0.01)
        latent = ((x - xm) / xscale) @ reference.encoder[layer]
        normalized_target = (y - ym) / yscale
        gram = latent.T @ latent
        gram.diagonal().add_(0.01 * x.shape[0])
        rhs = latent.T @ normalized_target
        matrix64, rhs64 = gram.double(), rhs.double()
        coefficient64 = torch.linalg.solve(matrix64, rhs64)
        expected = coefficient64.float()
        error = subject._backward_error(matrix64, coefficient64, rhs64)
        mse = float((latent @ expected - normalized_target).square().mean().item())
        regularized = float(
            (
                (latent.double() @ coefficient64 - normalized_target.double()).square().sum()
                + 0.01 * x.shape[0] * coefficient64.square().sum()
            ).item()
        )
        zero = float(normalized_target.double().square().sum().item())
        with torch.no_grad():
            reference.decoder[layer].copy_(expected)
            reference.x_mean[layer].copy_(xm)
            reference.x_scale[layer].copy_(xscale)
            reference.y_mean[layer].copy_(ym)
            reference.y_scale[layer].copy_(yscale)
        row = subject._initialize_layer(
            adapter, captures, target_layer=layer, solve_device="cpu"
        )
        assert torch.equal(adapter.decoder[layer], reference.decoder[layer])
        expected_frozen_row = {
            "mapping_sha256": subject.canonical(list(subject.PRIMARY)),
            "layer": layer,
            "source_layer": subject.PRIMARY[layer],
            "rows": int(x.shape[0]),
            "ridge": 0.01,
            "ridge_diagonal": 0.01 * x.shape[0],
            "gram_float32_sha256": subject._tensor_digest(gram),
            "rhs_float32_sha256": subject._tensor_digest(rhs),
            "coefficient_float32_sha256": subject._tensor_digest(expected),
            "backward_error": error,
            "backward_error_maximum": 1e-10,
            "postcast_normalized_mse": mse,
            "regularized_training_objective": regularized,
            "zero_coefficient_training_objective": zero,
            "objective_no_worse_than_zero_with_1e_10_tolerance": True,
            "finite": True,
        }
        assert {name: row[name] for name in expected_frozen_row} == expected_frozen_row
        assert row["treated"] is False
        assert row["post_layer_manifest"] == subject._layer_manifest(reference, layer)


def test_initializer_emits_each_completed_layer(monkeypatch: pytest.MonkeyPatch) -> None:
    emitted: list[dict[str, Any]] = []
    monkeypatch.setattr(
        subject,
        "_initialize_layer",
        lambda _adapter, _captures, *, target_layer, **_kwargs: {"layer": target_layer},
    )
    rows = subject.initialize_multisource(
        object(), [{"bound": True}], solve_device="cpu", evidence_sink=emitted.append
    )
    assert rows == emitted == [{"layer": layer} for layer in range(32)]


def test_exact_subclass_control_and_base_factory_rejection() -> None:
    torch = pytest.importorskip("torch")
    import transfer_controls  # pyright: ignore[reportMissingImports]

    parent = subject.MultisourcePositionAwareAdapter(**dimensions())
    with pytest.raises(transfer_controls.TransferControlError, match="buffers differ"):
        transfer_controls.build_untrained_control(parent, subject.MultisourcePositionAwareAdapter, torch)
    control, metadata = subject.build_multisource_untrained_control(parent)
    assert type(control) is subject.MultisourcePositionAwareAdapter
    assert metadata["schema"] == "qwen-phi-multisource-untrained-control/v1"
    assert metadata["fresh_trainable_parameters"] == 110_444_544
    assert metadata["companion_parameter_count"] == 13_107_200
    assert metadata["seed"] == 2026100207
    assert metadata["companion_seed"] == 2026100207
    assert metadata["companion_target_layers"] == list(subject.TREATED)
    for name in (
        "quality_certified", "qualification_allowed", "route_qualified",
        "promotion_allowed", "winner_selected",
    ):
        assert metadata[name] is False
    assert not control.training
    assert all(not value.requires_grad for value in control.parameters())
    parent_parameters = dict(parent.named_parameters())
    control_parameters = dict(control.named_parameters())
    assert not torch.equal(
        parent_parameters["companion_encoder"], control_parameters["companion_encoder"]
    )
    for name, value in parent_parameters.items():
        assert value.data_ptr() != control_parameters[name].data_ptr()
    for name, value in parent.named_buffers():
        other = dict(control.named_buffers())[name]
        assert torch.equal(value, other)
        assert value.data_ptr() != other.data_ptr()
