"""Tests for the controlled decoder KV-cache transfer probe."""

from __future__ import annotations

import numpy as np
import pytest
from router.research.kv_transfer import ToyConfig, ToyDecoder, main, run_probe


def test_same_model_prefill_cache_matches_full_forward() -> None:
    config = ToyConfig(vocab_size=31, d_model=16, num_heads=2, num_layers=3)
    model = ToyDecoder.random(config, seed=4)
    tokens = [2, 7, 3, 19, 5, 11]

    full_logits, _full_cache = model.forward(tokens)
    prefix_cache = model.forward(tokens[:-1])[1]
    incremental_logits = model.decode_token(tokens[-1], prefix_cache)

    np.testing.assert_allclose(incremental_logits, full_logits[-1], rtol=1e-12, atol=1e-12)


def test_related_model_probe_separates_shared_and_changed_layers() -> None:
    report = run_probe(train_prompts=64, test_prompts=16)

    assert report.passed
    assert report.same_model_control_passed
    assert report.shared_layer_control_passed
    assert report.direct_cache_nrmse_by_layer[0] == 0.0
    assert all(value > 0.05 for value in report.direct_cache_nrmse_by_layer[1:])
    # The first changed layer receives the same hidden states from the exact
    # shared prefix. De-rotating keys exposes its known affine relationship.
    assert report.mapped_cache_nrmse_by_layer[1] < 1e-5
    assert report.transfer.mapped_cache_nrmse < report.transfer.direct_cache_nrmse
    assert report.transfer.mapped_logit_nrmse < report.transfer.direct_logit_nrmse
    assert report.mapping_preserved_or_improved_agreement


@pytest.mark.parametrize("train_prompts,test_prompts", [(1, 1), (2, 0)])
def test_probe_rejects_invalid_sample_counts(train_prompts: int, test_prompts: int) -> None:
    with pytest.raises(ValueError, match="train_prompts"):
        run_probe(train_prompts=train_prompts, test_prompts=test_prompts)


@pytest.mark.parametrize("shared_layers", [0, 4])
def test_probe_rejects_degenerate_shared_layer_controls(shared_layers: int) -> None:
    with pytest.raises(ValueError, match="shared_layers must be between 1 and 3"):
        run_probe(shared_layers=shared_layers)


def test_cli_reports_degenerate_settings_without_a_traceback(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["--shared-layers", "0"])

    assert exc_info.value.code == 2
    assert "shared_layers must be between 1 and 3" in capsys.readouterr().err
