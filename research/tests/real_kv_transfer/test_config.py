"""Tests for strict real KV-transfer config loading."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from router.research.real_kv_transfer.config import (
    RealKvTransferConfig,
    load_config,
)

PIN_A = "a" * 40
PIN_B = "b" * 40


def _valid_config_text() -> str:
    return f"""
source:
  model_id: Qwen/Qwen3-0.6B
  revision: {PIN_A}
  snapshot_path: /models/source
target:
  model_id: local/qwen3-target
  revision: {PIN_B}
  snapshot_path: /models/target
transfer:
  k: 8
  lambda: 0.125
  shared_layers: 20
  solve_dtype: float64
  standardize: true
sequence:
  lengths: [512, 2048, 8192]
  max_length: 8192
counts:
  train_prompts: 64
  calibration_prompts: 8
  eval_prompts: 16
thresholds:
  same_model_max_logit_error: 0.0001
  same_model_cache_nrmse: 0.05
  cache_nrmse: 0.01
  logit_nrmse: 0.001
  kl_divergence: 0.0005
  top_token_agreement: 0.99
""".strip()


def test_load_config_accepts_pinned_revisions_and_validated_knobs(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(_valid_config_text(), encoding="utf-8")

    config = load_config(path)

    assert isinstance(config, RealKvTransferConfig)
    assert config.source.revision == PIN_A
    assert config.target.revision == PIN_B
    assert config.transfer.k == 8
    assert config.transfer.lambda_ == 0.125
    assert config.transfer.solve_dtype == "float64"
    assert config.transfer.standardize is True
    assert config.sequence.lengths == (512, 2048, 8192)
    assert config.counts.eval_prompts == 16
    assert config.thresholds.top_token_agreement == 0.99
    assert config.thresholds.same_model_cache_nrmse == 0.05
    assert config.to_dict()["transfer"]["lambda"] == 0.125
    assert config.to_dict()["transfer"]["solve_dtype"] == "float64"
    assert config.to_dict()["transfer"]["standardize"] is True


def test_wikitext_chunk_offset_round_trips_and_rejects_negative_values(tmp_path: Path) -> None:
    source = (
        Path(__file__).parents[3]
        / "configs"
        / "kv-transfer"
        / "qwen3-1p7b-to-4b-diagnostics.yaml"
    ).read_text(encoding="utf-8")
    path = tmp_path / "config.yaml"
    path.write_text(
        source.replace(
            "  wikitext_continuation_length: 1024",
            "  wikitext_continuation_length: 1024\n  wikitext_chunk_offset: 100",
        ),
        encoding="utf-8",
    )

    config = load_config(path)
    assert config.data is not None
    assert config.data.wikitext_chunk_offset == 100
    assert config.to_dict()["data"]["wikitext_chunk_offset"] == 100

    path.write_text(
        path.read_text().replace("wikitext_chunk_offset: 100", "wikitext_chunk_offset: -1")
    )
    with pytest.raises(ValueError, match="wikitext_chunk_offset"):
        load_config(path)


def test_raw_token_chat_template_waiver_is_explicit_and_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        _valid_config_text().replace(
            "transfer:\n",
            "runtime:\n"
            "  device: cuda\n"
            "  dtype: bfloat16\n"
            "  attention_implementation: sdpa\n"
            "  seed: 20260815\n"
            "  local_files_only: false\n"
            "  allow_chat_template_mismatch_for_raw_tokens: true\n"
            "transfer:\n",
        ),
        encoding="utf-8",
    )

    config = load_config(path)

    assert config.runtime is not None
    assert config.runtime.allow_chat_template_mismatch_for_raw_tokens is True
    assert config.to_dict()["runtime"]["allow_chat_template_mismatch_for_raw_tokens"] is True


def test_sibling_configs_pin_bidirectional_exact_architecture_pair() -> None:
    root = Path(__file__).parents[3] / "configs" / "kv-transfer"
    forward = load_config(root / "qwen3-4b-instruct-2507-to-thinking-2507.yaml")
    reverse = load_config(root / "qwen3-4b-thinking-2507-to-instruct-2507.yaml")

    assert forward.source == reverse.target
    assert forward.target == reverse.source
    assert forward.runtime is not None
    assert reverse.runtime is not None
    assert forward.runtime.allow_chat_template_mismatch_for_raw_tokens
    assert reverse.runtime.allow_chat_template_mismatch_for_raw_tokens
    assert forward.transfer.k_candidates == (1, 2, 4, 8)
    assert reverse.transfer.k_candidates == (1, 2, 4, 8)
    assert forward.data is not None
    assert reverse.data is not None
    assert forward.data.wikitext.name == "wikitext-103-raw-v1"
    assert forward.data.wikitext.split == "validation"
    assert reverse.data.wikitext.split == "validation"
    assert forward.data.wikitext_chunk_offset == 0
    assert reverse.data.wikitext_chunk_offset == 0

    freshness = json.loads(
        (root / "qwen3-4b-instruct-thinking-freshness.json").read_text(encoding="utf-8")
    )
    assert freshness["created_before_measurement"] is True
    assert freshness["dataset"]["split"] == "validation"
    assert freshness["selection"] == {
        "chunk_count": 100,
        "chunk_offset": 0,
        "chunk_tokens": 2048,
        "total_split_tokens": 262210,
    }
    assert freshness["prior_manifest_check"]["intersection_count"] == 0
    assert freshness["prior_manifest_check"]["candidate_hashes_unique"] is True
    assert len(freshness["chunks"]) == 100

    protocol = json.loads(
        (root / "qwen3-4b-instruct-thinking-sibling-protocol.json").read_text(
            encoding="utf-8"
        )
    )
    complete_chunks = (
        freshness["selection"]["total_split_tokens"]
        // freshness["selection"]["chunk_tokens"]
    )
    replay_count = protocol["evaluation"]["forced_replay_prompts"]
    assert replay_count == complete_chunks - freshness["selection"]["chunk_count"] == 28
    assert protocol["post_launch_operational_amendment"]["replay_started_before_amendment"] is False

    launcher = (root.parents[1] / "research" / "kv-transfer" / "run_sibling_arm.sh").read_text(
        encoding="utf-8"
    )
    assert "--count 28" in launcher


@pytest.mark.parametrize(
    ("bad_yaml", "message"),
    [
        (_valid_config_text().replace("revision: " + PIN_A, "revision: main", 1), "pinned"),
        (_valid_config_text().replace("k: 8", "k: 0"), "transfer.k"),
        (_valid_config_text().replace("lambda: 0.125", "lambda: .nan"), "transfer.lambda"),
        (
            _valid_config_text().replace("solve_dtype: float64", "solve_dtype: float16"),
            "solve_dtype",
        ),
        (
            _valid_config_text().replace(
                "lengths: [512, 2048, 8192]",
                "lengths: [2048, 512]",
            ),
            "sorted",
        ),
        (
            _valid_config_text().replace("train_prompts: 64", "train_prompts: 0"),
            "counts.train_prompts",
        ),
        (
            _valid_config_text().replace(
                "top_token_agreement: 0.99",
                "top_token_agreement: 1.5",
            ),
            "top_token_agreement",
        ),
    ],
)
def test_load_config_rejects_unpinned_or_invalid_values(
    tmp_path: Path,
    bad_yaml: str,
    message: str,
) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(bad_yaml, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_config(path)


def test_load_config_rejects_unknown_top_level_and_nested_keys(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(_valid_config_text() + "\nextra: true\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"unknown key.*config.*extra"):
        load_config(path)

    nested = _valid_config_text().replace(
        "shared_layers: 20",
        "shared_layers: 20\n  surprise: true",
    )
    path.write_text(nested, encoding="utf-8")

    with pytest.raises(ValueError, match=r"unknown key.*transfer.*surprise"):
        load_config(path)
