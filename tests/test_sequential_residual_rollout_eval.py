from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from research.router.research.real_kv_transfer.sequential_residual_rollout_eval import (
    ROPE_COMPAT_FIELDS,
    assert_manifest_compatible_with_target,
    parse_args,
    summarize_rows,
)


def _row(
    sample_id: str, direct: float, ridge: float, direct_nn: float, ridge_nn: float
):
    return {
        "sample_id": sample_id,
        "direct_kl32": direct,
        "static_ridge_kl32": ridge,
        "direct_nn_kl32": direct_nn,
        "ridge_nn_kl32": ridge_nn,
        "direct_top1": 0.1,
        "static_ridge_top1": 0.2,
        "direct_nn_top1": 0.3,
        "ridge_nn_top1": 0.4,
    }


def test_summarize_rows_means_se_wins_and_provenance() -> None:
    summary = summarize_rows(
        [_row("a", 4.0, 3.0, 2.0, 1.0), _row("b", 2.0, 4.0, 1.0, 3.0)],
        provenance={"mapper_digest": "abc", "rollout_steps": 32},
    )

    assert summary["n"] == 2
    assert summary["mapper_digest"] == "abc"
    assert summary["direct_kl32"] == 3.0
    assert summary["direct_kl32_se"] == pytest.approx(1.0)
    assert summary["direct_nn_kl32"] == 1.5
    assert summary["direct_nn_wins"] == 1
    assert summary["ridge_nn_wins"] == 1
    assert summary["direct_nn_gap_recovery_vs_direct"] == pytest.approx(0.5)
    assert summary["ridge_nn_top1"] == pytest.approx(0.4)


def test_parse_args_defaults_and_required_paths() -> None:
    args = parse_args(
        [
            "--config",
            "cfg.yaml",
            "--mapper",
            "mapper.safetensors",
            "--direct-residual-checkpoint",
            "direct.pt",
            "--ridge-residual-checkpoint",
            "ridge.pt",
            "--output-dir",
            "out",
            "--cache-dir",
            "cache",
            "--device",
            "cuda:0",
            "--dtype",
            "bfloat16",
            "--local-files-only",
        ]
    )

    assert args.config == Path("cfg.yaml")
    assert args.final_samples == 28
    assert args.final_chunk_offset == 0
    assert args.rollout_steps == 32
    assert args.device == "cuda:0"
    assert args.local_files_only is True


def test_manifest_target_compatibility_fails_fast() -> None:
    source = {field: 1 for field in ROPE_COMPAT_FIELDS}
    target_config = SimpleNamespace(**source)
    assert_manifest_compatible_with_target(
        {"source_config": source}, SimpleNamespace(config=target_config)
    )

    target_config.head_dim = 2
    with pytest.raises(ValueError, match="head_dim"):
        assert_manifest_compatible_with_target(
            {"source_config": source}, SimpleNamespace(config=target_config)
        )


def test_manifest_target_compatibility_requires_source_config() -> None:
    with pytest.raises(ValueError, match="source_config"):
        assert_manifest_compatible_with_target(
            {}, SimpleNamespace(config=SimpleNamespace())
        )
