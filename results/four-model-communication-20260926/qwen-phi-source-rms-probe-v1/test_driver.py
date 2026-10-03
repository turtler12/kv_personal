from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("source_rms_driver", HERE / "source_rms_capture.py")
assert SPEC is not None and SPEC.loader is not None
driver = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = driver
SPEC.loader.exec_module(driver)

FEATURE_SPEC = importlib.util.spec_from_file_location("rms_features_for_driver", HERE / "rms_features.py")
assert FEATURE_SPEC is not None and FEATURE_SPEC.loader is not None
features = importlib.util.module_from_spec(FEATURE_SPEC)
FEATURE_SPEC.loader.exec_module(features)

PROBE_SPEC = importlib.util.spec_from_file_location("rms_probe_driver", HERE / "multi_source_probe.py")
assert PROBE_SPEC is not None and PROBE_SPEC.loader is not None
probe = importlib.util.module_from_spec(PROBE_SPEC)
PROBE_SPEC.loader.exec_module(probe)


class Norm(torch.nn.Module):
    def __init__(self, width: int, epsilon: float = 1e-6) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.linspace(0.5, 1.5, width).half())
        self.variance_epsilon = epsilon

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        denominator = torch.rsqrt(
            value.float().square().mean(-1, keepdim=True) + self.variance_epsilon
        )
        normalized = (value.float() * denominator).half()
        return normalized * self.weight


class Model(torch.nn.Module):
    def __init__(self, layers: int, heads: int, width: int) -> None:
        super().__init__()
        self.model = SimpleNamespace(
            layers=torch.nn.ModuleList([
                torch.nn.ModuleDict({"self_attn": torch.nn.ModuleDict({"k_norm": Norm(width)})})
                for _ in range(layers)
            ])
        )

    def forward(self, rows: list[torch.Tensor]) -> list[torch.Tensor]:
        return [
            layer["self_attn"]["k_norm"](row)
            for layer, row in zip(self.model.layers, rows, strict=True)
        ]


def test_native_hook_restores_key_magnitude_and_preserves_values() -> None:
    layers, tokens, heads, width = 3, 5, 2, 4
    model = Model(layers, heads, width)
    hooks = driver.KeyNormHooks(torch, layers=layers, kv_heads=heads, head_dim=width)
    hooks.install(model)
    generator = torch.Generator().manual_seed(41)
    raw = [
        torch.randn(1, tokens, heads, width, generator=generator).half()
        for _ in range(layers)
    ]
    post = model(raw)
    captured = hooks.finish()
    values = torch.randn(layers, tokens, heads * width, generator=generator)
    key = torch.stack([row[0] for row in post]).reshape(layers, tokens, heads * width)
    fresh = torch.cat((key, values), dim=-1)
    treatment, rms, receipt = driver.restore_source_rms(
        fresh,
        fresh.clone(),
        captured,
        torch,
    )
    expected = torch.stack([
        row[0].float() * model.model.layers[index]["self_attn"]["k_norm"].weight
        for index, row in enumerate(raw)
    ])
    assert torch.allclose(
        treatment[..., : heads * width].reshape(layers, tokens, heads, width),
        expected,
        rtol=0.002,
        atol=0.002,
    )
    assert torch.equal(treatment[..., heads * width :], values)
    assert rms.shape == (layers, tokens, heads)
    assert receipt["values_unchanged"] is True
    assert receipt["finite"] is True


def test_real_fp16_hook_output_is_accepted_by_feature_validator() -> None:
    layers, tokens, heads, width = 36, 2, 8, 128
    model = Model(layers, heads, width)
    hooks = driver.KeyNormHooks(torch)
    hooks.install(model)
    generator = torch.Generator().manual_seed(43)
    raw = [
        torch.randn(1, tokens, heads, width, generator=generator).half()
        for _ in range(layers)
    ]
    model(raw)
    captured = hooks.finish()
    rms = features.key_rms(captured.pre_key, captured.epsilon, torch)
    validated = features.validate_post_key(
        captured.pre_key, captured.post_key, captured.gamma, rms, captured.epsilon, torch
    )
    assert captured.pre_key.dtype == torch.float16
    assert captured.post_key.dtype == torch.float16
    assert captured.gamma.dtype == torch.float16
    assert validated["execution_dtype"] == "float16"
    assert validated["native_post_key_parity"]["passed"] is True


def test_capture_parity_is_required_before_restoration() -> None:
    capture = driver.KeyNormCapture(
        pre_key=torch.ones(1, 2, 1, 2),
        post_key=torch.ones(1, 2, 1, 2),
        gamma=torch.ones(1, 2),
        epsilon=1e-6,
    )
    fresh = torch.ones(1, 2, 4)
    saved = fresh.clone()
    saved[0, 0, 0] = 2
    with pytest.raises(driver.SourceRMSProbeError, match="fresh source K parity"):
        driver.restore_source_rms(
            fresh,
            saved,
            capture,
            torch,
        )


def test_hook_rejects_missing_layer_call() -> None:
    model = Model(2, 1, 2)
    hooks = driver.KeyNormHooks(torch, layers=2, kv_heads=1, head_dim=2)
    hooks.install(model)
    model.model.layers[0]["self_attn"]["k_norm"](torch.ones(1, 3, 1, 2))
    with pytest.raises(driver.SourceRMSProbeError, match="incomplete"):
        hooks.finish()


def test_score_layer_rejects_failed_fit_mean_equivalence(monkeypatch: pytest.MonkeyPatch) -> None:
    cases = [
        {"audit_split": "fit"},
        {"audit_split": "selection"},
    ]
    block = torch.ones(32, 8, 4)
    target = torch.ones(32, 8, 6)
    extracts = [
        {
            "baseline": (block, block),
            "treatment": (block, block),
            "rotated_rms": (block, block),
            "target": target,
        }
        for _ in cases
    ]
    mean_blocks = [(block, block) for _ in cases]
    fake_features = SimpleNamespace(
        mean_normalization_equivalence=lambda *_args: {"passed": False}
    )
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self: self)
    with pytest.raises(RuntimeError, match="standardized equivalence"):
        probe._score_layer(
            extracts,
            mean_blocks,
            cases,
            0,
            {"fit"},
            "selection",
            torch,
            SimpleNamespace(),
            fake_features,
        )
