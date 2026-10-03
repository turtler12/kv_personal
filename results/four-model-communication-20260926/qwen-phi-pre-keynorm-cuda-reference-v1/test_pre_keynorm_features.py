from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest
import torch

ROOT = Path(__file__).resolve().parent


def load_module() -> Any:
    spec = importlib.util.spec_from_file_location("pre_keynorm_features_tested", ROOT / "pre_keynorm_features.py")
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = value
    spec.loader.exec_module(value)
    return value


features = load_module()


class Plan:
    def __init__(self, dense: torch.Tensor) -> None:
        self._dense = dense
        self.target_tokens, self.source_tokens = dense.shape

    def to_dense(self) -> torch.Tensor:
        return self._dense


def geometry(tokens: int, *, added: bool = False) -> dict[str, Any]:
    return {
        "schema_version": "mesh-render-geometry/v1",
        "token_count": tokens,
        "character_count": tokens,
        "region_count": 1,
        "regions": [
            {
                "name": "document",
                "kind": "semantic",
                "char_start": 0,
                "char_end": tokens,
                "added_points": [0] if added else [],
                "token_pieces": [
                    {"token": index, "start": index, "end": index + 1}
                    for index in range(tokens)
                ],
            }
        ],
    }


def fixture(tokens: int = 9) -> tuple[torch.Tensor, torch.Tensor, Any, Plan]:
    generator = torch.Generator().manual_seed(2026100214)
    pre = (torch.randn(36, tokens, 8, 128, generator=generator) * 0.2).half()
    gamma = (0.5 + torch.rand(36, 128, generator=generator)).half()
    epsilon = 1e-6
    inverse = torch.rsqrt(pre.float().square().mean(dim=-1) + epsilon)
    post = (pre.float() * inverse[..., None]).half() * gamma[:, None, None, :]
    value = torch.randn(36, tokens, 1024, generator=generator).half()
    saved = torch.cat((post.reshape(36, tokens, 1024), value), dim=-1).float()
    fresh = saved.clone()
    capture = SimpleNamespace(pre_key=pre, post_key=post, gamma=gamma, epsilon=epsilon)
    plan = Plan(torch.eye(tokens, dtype=torch.float32))
    return saved, fresh, capture, plan


def cpu_native_reference(pre: Any, gamma: Any, epsilon: float, _device: str, torch: Any) -> Any:
    inverse = torch.rsqrt(pre.float().square().mean(dim=-1) + epsilon)
    return ((pre.float() * inverse[..., None]).to(torch.float16) * gamma[:, None, None, :]).cpu()


def extract(
    saved: torch.Tensor,
    fresh: torch.Tensor,
    capture: Any,
    plan: Plan,
    *,
    source_geometry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    features._native_keynorm_reference = cpu_native_reference
    return features.extract_features(
        saved,
        fresh,
        capture,
        list(range(32)),
        plan,
        source_geometry or geometry(saved.shape[1]),
        list(range(8)),
        native_device="cuda:0",
        torch=torch,
    )


def test_exact_four_arm_formulas_shapes_hashes_and_v_identity() -> None:
    saved, fresh, capture, plan = fixture()
    result = extract(saved, fresh, capture, plan)
    aligned = result["aligned_features"]
    d = result["d"]
    assert aligned.shape == (4, 2, 32, 8, 2048)
    assert aligned.dtype == torch.float32 and aligned.device.type == "cpu"
    assert aligned.is_contiguous()
    assert d.shape == (36, 9, 8) and d.dtype == torch.float32 and d.is_contiguous()
    assert result["parity"]["fresh_historical_key"]["passed"] is True
    assert result["parity"]["fresh_historical_value"]["passed"] is True
    assert result["parity"]["native_keynorm_cuda_formula"]["passed"] is True
    assert result["parity"]["native_keynorm_cuda_formula"]["admission_gate"] is True
    assert result["parity"]["native_keynorm_cpu_formula_descriptive"]["descriptive_only"] is True
    assert result["parity"]["restoration_identity_checked"] is False
    assert torch.equal(aligned[:, :, :, :, 1024:], aligned[0:1, :, :, :, 1024:].expand(4, -1, -1, -1, -1))

    expected_d = torch.sqrt(capture.pre_key.float().square().mean(dim=-1) + capture.epsilon)
    assert torch.equal(d, expected_d)
    expected_t = capture.pre_key[0, :8].float() * capture.gamma[0].float()[None, None, :]
    assert torch.equal(aligned[2, 0, 0, :, :1024], expected_t.reshape(8, 1024))
    expected_c = capture.post_key[0, :8].float().reshape(8, 1024)
    assert torch.equal(aligned[1, 0, 0, :, :1024], expected_c)
    evidence = result["evidence"]
    assert evidence["arm_order"] == list(features.ARM_ORDER)
    assert evidence["block_order"] == ["primary", "anchor"]
    assert len(evidence["d_summaries"]) == 36 * 8
    assert all(len(value) == 64 for value in evidence["pre_overlap_sha256"].values())
    assert all(len(value) == 64 for value in evidence["post_overlap_sha256"].values())


def test_cpu_formula_disagreement_is_descriptive_and_does_not_change_features() -> None:
    saved, fresh, capture, plan = fixture()
    capture.post_key = capture.post_key.clone()
    capture.post_key[5] += torch.tensor(0.02, dtype=torch.float16)
    cuda_reference = capture.post_key.clone()
    features._native_keynorm_reference = lambda *_args: cuda_reference
    result = features.extract_features(
        saved, fresh, capture, list(range(32)), plan, geometry(saved.shape[1]), list(range(8)),
        native_device="cuda:0", torch=torch,
    )
    assert result["parity"]["native_keynorm_cuda_formula"]["passed"] is True
    assert result["parity"]["native_keynorm_cpu_formula_descriptive"]["passed"] is False
    assert result["parity"]["native_keynorm_cpu_formula_descriptive"]["admission_gate"] is False
    assert torch.equal(result["d"], torch.sqrt(capture.pre_key.float().square().mean(-1) + capture.epsilon))


def test_native_reference_helper_preserves_original_arm_arithmetic() -> None:
    saved, fresh, capture, plan = fixture()
    reference = features._native_keynorm_reference(
        capture.pre_key, capture.gamma, capture.epsilon, "cpu", torch
    )
    assert reference.shape == capture.post_key.shape
    assert reference.dtype == torch.float16 and reference.device.type == "cpu"
    result = extract(saved, fresh, capture, plan)
    expected_t = capture.pre_key.float() * capture.gamma.float()[:, None, None, :]
    assert torch.equal(
        result["aligned_features"][2, 0, 0, :, :1024],
        expected_t[0, :8].reshape(8, 1024),
    )


def test_production_feature_boundary_rejects_non_cuda_reference() -> None:
    saved, fresh, capture, plan = fixture()
    with pytest.raises(features.PreKeyNormFeatureError, match="must use CUDA"):
        features.extract_features(
            saved, fresh, capture, list(range(32)), plan, geometry(saved.shape[1]), list(range(8)),
            native_device="cpu", torch=torch,
        )


def test_cuda_reference_change_is_bit_identical_to_frozen_parent_features() -> None:
    parent_path = ROOT.parent / "qwen-phi-pre-keynorm-probe-v1/pre_keynorm_features.py"
    spec = importlib.util.spec_from_file_location("frozen_parent_pre_keynorm_features", parent_path)
    assert spec and spec.loader
    parent = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = parent
    spec.loader.exec_module(parent)
    saved, fresh, capture, plan = fixture()
    setattr(
        parent,
        "_parity",
        lambda observed, reference, name, torch: features._parity(
            observed, reference, name, torch, enforce=False
        ),
    )
    old = parent.extract_features(
        saved, fresh, capture, list(range(32)), plan, geometry(saved.shape[1]), list(range(8)),
        torch=torch,
    )
    new = extract(saved, fresh, capture, plan)
    assert torch.equal(new["aligned_features"], old["aligned_features"])
    assert torch.equal(new["d"], old["d"])


def test_actual_cache_to_content_boundary_is_fp32_and_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = importlib.util.spec_from_file_location(
        "pre_keynorm_mesh_architectures",
        ROOT.parent / "qwen-phi-selected-layer-comparison-v1/candidate-v5/upload-v1/mesh_architectures.py",
    )
    assert spec and spec.loader
    architectures = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = architectures
    spec.loader.exec_module(architectures)

    tokens = 9
    generator = torch.Generator().manual_seed(2026100214)
    pairs = [
        (
            torch.randn(1, 8, tokens, 128, generator=generator).half(),
            torch.randn(1, 8, tokens, 128, generator=generator).half(),
        )
        for _ in range(36)
    ]
    monkeypatch.setattr(
        architectures,
        "geometry",
        lambda _model: SimpleNamespace(layers=36, kv_heads=8, head_dim=128, rotary_dim=128),
    )
    monkeypatch.setattr(architectures, "cache_pairs", lambda _cache: pairs)
    monkeypatch.setattr(
        architectures,
        "_angles",
        lambda _model, length, width, device: (
            torch.ones(1, 1, length, width, device=device),
            torch.zeros(1, 1, length, width, device=device),
        ),
    )
    saved = architectures.cache_to_content(object(), object())
    assert saved.dtype == torch.float32

    _, _, capture, plan = fixture(tokens)
    result = extract(saved, saved.clone(), capture, plan)
    assert result["aligned_features"].dtype == torch.float32


def test_rotated_null_preserves_scalar_multiset_and_rotates_only_magnitude() -> None:
    saved, fresh, capture, plan = fixture()
    result = extract(saved, fresh, capture, plan)
    aligned = result["aligned_features"]
    d = result["d"]
    treatment = aligned[2, 0, 0, :, :1024].reshape(8, 8, 128)
    rotated = aligned[3, 0, 0, :, :1024].reshape(8, 8, 128)
    expected = treatment / d[0, :8, :, None] * d[0].roll(1, dims=0)[:8, :, None]
    assert torch.allclose(rotated, expected, rtol=0, atol=0)
    assert result["evidence"]["rotated_d_multiset_preserved"] is True
    assert result["evidence"]["d_reference_floor_count"] == 0


def test_weighted_overlap_is_applied_after_each_arm() -> None:
    saved, fresh, capture, _ = fixture()
    dense = torch.eye(9)
    dense[0].zero_()
    dense[0, 0] = 0.25
    dense[0, 1] = 0.75
    result = extract(saved, fresh, capture, Plan(dense))
    expected = 0.25 * saved[0, 0].float() + 0.75 * saved[0, 1].float()
    assert torch.equal(result["aligned_features"][0, 0, 0, 0], expected)


@pytest.mark.parametrize(
    "bad", ["fresh", "native_formula", "geometry", "negative_start", "overlap"]
)
def test_invalid_parity_formula_geometry_and_overlap_fail_closed(bad: str) -> None:
    saved, fresh, capture, plan = fixture()
    source_geometry = geometry(9)
    if bad == "fresh":
        fresh = fresh.clone()
        fresh[0, 0, 0] += 1
    elif bad == "native_formula":
        capture.post_key = capture.post_key.clone()
        capture.post_key[0, 0, 0, 0] += 1
    elif bad == "geometry":
        source_geometry = geometry(9, added=True)
    elif bad == "negative_start":
        source_geometry["regions"][0]["token_pieces"][0]["start"] = -1
    else:
        dense = torch.eye(9)
        dense[0, 0] = -0.5
        dense[0, 1] = 1.5
        plan = Plan(dense)
    with pytest.raises(features.PreKeyNormFeatureError):
        extract(saved, fresh, capture, plan, source_geometry=source_geometry)
