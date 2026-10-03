from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch


ROOT = Path(__file__).resolve().parent
PROBE_MATH = ROOT.parent / "qwen-phi-latent-bottleneck-probe-v1" / "probe_math.py"


def _load():
    spec = importlib.util.spec_from_file_location("source_rms_features", ROOT / "rms_features.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


FEATURES = _load()


def _load_probe_math():
    spec = importlib.util.spec_from_file_location("source_rms_probe_math", PROBE_MATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _geometry(tokens: int = 8) -> dict[str, object]:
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
                "added_points": [],
                "token_pieces": [
                    {"token": index, "start": index, "end": index + 1}
                    for index in range(tokens)
                ],
            }
        ],
    }


class Plan:
    source_tokens = 8
    target_tokens = 8

    def __init__(self, dense: torch.Tensor | None = None) -> None:
        self.dense = torch.eye(8) if dense is None else dense

    def to_dense(self) -> torch.Tensor:
        return self.dense


def test_native_rmsnorm_and_restoration_identity() -> None:
    generator = torch.Generator().manual_seed(7)
    pre = torch.randn((36, 3, 8, 128), generator=generator).half()
    gamma = torch.randn((36, 128), generator=generator).half()
    epsilon = 1e-6
    rms = FEATURES.key_rms(pre, epsilon, torch)
    inverse = torch.rsqrt(pre.float().square().mean(dim=-1) + epsilon)
    post = (pre.float() * inverse[..., None]).half() * gamma[:, None, None]
    receipt = FEATURES.validate_post_key(pre, post, gamma, rms, epsilon, torch)
    assert receipt["raw_gamma_is_approximate_reference"] is True
    assert receipt["native_post_key_parity"]["passed"] is True
    assert receipt["restored_key_raw_gamma_parity"]["passed"] is True
    assert receipt["normalized_cast_before_gamma"] is True


def test_post_key_mutation_is_rejected() -> None:
    pre = torch.ones((36, 2, 8, 128), dtype=torch.float16)
    gamma = torch.ones((36, 128), dtype=torch.float16)
    rms = FEATURES.key_rms(pre, 1e-6, torch)
    post = (pre.float() / rms[..., None]).half()
    post[0, 0, 0, 0] += 1
    with pytest.raises(FEATURES.RMSFeatureError, match="native_post_key"):
        FEATURES.validate_post_key(pre, post, gamma, rms, 1e-6, torch)


def test_feature_arms_restore_only_key_before_overlap() -> None:
    source = torch.zeros((36, 8, 2048))
    source[..., :1024] = 2
    source[..., 1024:] = torch.arange(8)[None, :, None]
    rms = torch.ones((36, 8, 8))
    rms[:, :, :] = torch.arange(1, 9)[None, :, None]
    fit_mean = torch.full((36, 8), 3.0)
    result = FEATURES.extract_rms_features(
        source,
        tuple(range(32)),
        Plan(),
        _geometry(),
        tuple(range(8)),
        rms,
        torch=torch,
    )
    baseline_primary, baseline_anchor = result["baseline"]
    treatment_primary, treatment_anchor = result["treatment"]
    rotated_primary, rotated_anchor = result["rotated_rms"]
    mean_primary, mean_anchor = FEATURES.apply_fit_mean_rms(
        result["baseline"], tuple(range(32)), fit_mean, torch
    )
    expected = torch.arange(1, 9) * 2
    assert torch.equal(treatment_primary[0, :, 0], expected)
    assert torch.equal(treatment_anchor[0, :, 0], expected)
    assert torch.equal(rotated_primary[0, :, 0], expected.roll(1))
    assert torch.equal(rotated_anchor[0, :, 0], expected.roll(1))
    assert torch.equal(mean_primary[..., 0], torch.full((32, 8), 6.0))
    assert torch.equal(mean_anchor[..., 0], torch.full((32, 8), 6.0))
    for primary, anchor in (result["treatment"], result["rotated_rms"], (mean_primary, mean_anchor)):
        assert torch.equal(primary[..., 1024:], baseline_primary[..., 1024:])
        assert torch.equal(anchor[..., 1024:], baseline_anchor[..., 1024:])


def test_overlap_must_be_convex() -> None:
    source = torch.ones((36, 8, 2048))
    rms = torch.ones((36, 8, 8))
    bad = torch.eye(8)
    bad[0, 0], bad[0, 1] = -0.5, 1.5
    with pytest.raises(FEATURES.RMSFeatureError, match="row stochastic"):
        FEATURES.extract_rms_features(
            source,
            tuple(range(32)),
            Plan(bad),
            _geometry(),
            tuple(range(8)),
            rms,
            torch=torch,
        )


def test_fit_rms_is_article_macro_and_commutes_with_overlap() -> None:
    articles = []
    for index in range(32):
        # Different token counts prove that articles, rather than tokens, receive equal weight.
        articles.append(torch.full((36, 1 + index % 3, 8), float(index + 1)))
    fitted = FEATURES.fit_article_mean_rms(articles, torch)
    assert torch.equal(fitted, torch.full((36, 8), 16.5))

    source = torch.randn((36, 8, 2048), generator=torch.Generator().manual_seed(9))
    dense = torch.zeros((8, 8))
    dense[:, 0], dense[:, 1] = 0.25, 0.75
    rms = fitted[:, None].expand(-1, 8, -1)
    extracted = FEATURES.extract_rms_features(
        source,
        tuple(range(32)),
        Plan(dense),
        _geometry(),
        tuple(range(8)),
        rms,
        torch=torch,
    )
    post = FEATURES.apply_fit_mean_rms(
        extracted["baseline"], tuple(range(32)), fitted, torch
    )
    assert torch.allclose(post[0], extracted["treatment"][0], rtol=1e-6, atol=1e-5)
    assert torch.allclose(post[1], extracted["treatment"][1], rtol=1e-6, atol=1e-5)


def test_geometry_rejects_added_points_before_rotation() -> None:
    source = torch.ones((36, 8, 2048))
    rms = torch.ones((36, 8, 8))
    geometry = _geometry()
    geometry["regions"][0]["added_points"] = [0]  # type: ignore[index]
    with pytest.raises(FEATURES.RMSFeatureError, match="semantic document"):
        FEATURES.extract_rms_features(
            source,
            tuple(range(32)),
            Plan(),
            geometry,
            tuple(range(8)),
            rms,
            torch=torch,
        )


def test_fit_mean_scaling_cancels_under_actual_probe_normalization() -> None:
    probe_math = _load_probe_math()
    generator = torch.Generator().manual_seed(12)
    baseline_fit = (
        torch.randn((256, 11), generator=generator),
        torch.randn((256, 7), generator=generator),
    )
    baseline_eval = (
        torch.randn((128, 11), generator=generator),
        torch.randn((128, 7), generator=generator),
    )
    scales = (torch.linspace(0.2, 2.0, 11), torch.linspace(0.4, 1.8, 7))
    mean_fit = tuple(block * scale for block, scale in zip(baseline_fit, scales, strict=True))
    mean_eval = tuple(block * scale for block, scale in zip(baseline_eval, scales, strict=True))
    receipt = FEATURES.mean_normalization_equivalence(
        baseline_fit, baseline_eval, mean_fit, mean_eval, probe_math, torch
    )
    assert receipt["passed"] is True
    assert receipt["no_scale_floor_clipping"] is True
    assert receipt["maximum_fit_standardized_absolute_error"] <= 1e-4
    assert receipt["maximum_eval_standardized_absolute_error"] <= 1e-4


def test_shared_constant_clipping_is_reported_but_equivalent() -> None:
    probe_math = _load_probe_math()
    baseline_fit = (torch.ones((32, 3)),)
    baseline_eval = (torch.ones((16, 3)),)
    receipt = FEATURES.mean_normalization_equivalence(
        baseline_fit,
        baseline_eval,
        (baseline_fit[0] * 2,),
        (baseline_eval[0] * 2,),
        probe_math,
        torch,
    )
    assert receipt["positive_scaling_cancels_under_fit_normalization"] is True
    assert receipt["baseline_scale_floor_clipping_counts"] == [3]
    assert receipt["fit_mean_scale_floor_clipping_counts"] == [3]
    assert receipt["no_scale_floor_clipping"] is False
    assert receipt["passed"] is True


def test_asymmetric_scale_floor_clipping_breaks_equivalence() -> None:
    probe_math = _load_probe_math()
    pattern = torch.tensor([-0.5e-6, 0.5e-6] * 16, dtype=torch.float32)[:, None]
    baseline_fit = (pattern,)
    baseline_eval = (torch.tensor([[-0.5e-6], [0.5e-6]], dtype=torch.float32),)
    receipt = FEATURES.mean_normalization_equivalence(
        baseline_fit,
        baseline_eval,
        (pattern * 4,),
        (baseline_eval[0] * 4,),
        probe_math,
        torch,
    )
    assert receipt["baseline_scale_floor_clipping_counts"] == [1]
    assert receipt["fit_mean_scale_floor_clipping_counts"] == [0]
    assert receipt["maximum_fit_standardized_absolute_error"] > 1e-4
    assert receipt["passed"] is False


@pytest.mark.parametrize(
    ("value", "epsilon"),
    [
        (torch.ones((35, 2, 8, 128)), 1e-6),
        (torch.ones((36, 2, 8, 128)), 0.0),
    ],
)
def test_key_rms_rejects_geometry_or_epsilon(value: torch.Tensor, epsilon: float) -> None:
    with pytest.raises(FEATURES.RMSFeatureError):
        FEATURES.key_rms(value, epsilon, torch)


def test_public_module_has_no_model_or_io_dependency() -> None:
    assert FEATURES.__all__ == [
        "RMSFeatureError",
        "apply_fit_mean_rms",
        "extract_rms_features",
        "fit_article_mean_rms",
        "key_rms",
        "mean_normalization_equivalence",
        "validate_post_key",
    ]
    assert not hasattr(FEATURES, "Path")
    assert isinstance(SimpleNamespace(source_tokens=8), SimpleNamespace)
