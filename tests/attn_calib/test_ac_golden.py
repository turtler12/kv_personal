"""attn_calib vs the OLD HeteroFold calibration (``~/kvt_ref`` ``calibrate_artifact`` / ``calibrate_traces``, golden
file written by ``tests/golden/E-hf-controls/capture_old.py``) on a tiny fp32 Qwen3 pair through the real
GqaAdapter: the loss formula, the corpus fixed_best and early_stop maps, the trace early_stop map, the e2e KL curves
and the selected steps."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from kvt.methods.attn_calib import AttnCalib, calibration_loss
from tests.attn_calib.ac_helpers import (
    base_map,
    corpus_cfg,
    corpus_data,
    golden,
    golden_map,
    make_ctx,
    max_rel,
    pair,
    trace_cfg,
    trace_data,
)

TOL = 1e-4


@pytest.fixture(scope="module")
def models(tmp_path_factory: pytest.TempPathFactory):  # noqa: ANN201
    return pair(tmp_path_factory.mktemp("tiny_e"))


def test_loss_formula() -> None:
    _meta, t = golden()
    cfg = corpus_cfg(key_kl_weight=0.7, key_out_weight=1.3)
    v = calibration_loss(q=t["loss.q"], k_native=t["loss.kn"], v_native=t["loss.vn"], k_mapped=t["loss.km"],
                         v_mapped=t["loss.vm"], o_native=t["loss.o"], w_o=t["loss.wo"], scaling=16 ** -0.5,
                         q_positions=t["loss.qpos"], cfg=cfg)
    assert torch.allclose(v.reshape(1), t["loss.value"], rtol=1e-6, atol=0)


def _curve(meta: dict, run: str) -> dict[int, float]:
    return {int(k): v for k, v in json.loads(meta[run]["calib_es_curve"]).items()}


@pytest.mark.parametrize("run", ["fixed", "early", "traces"])
def test_matches_old(models, run: str, tmp_path: Path) -> None:  # noqa: ANN001
    src, tgt = models
    base = base_map(src, tgt)
    meta, _ = golden()
    cfg = {"fixed": lambda: corpus_cfg("fixed_best"), "early": corpus_cfg, "traces": trace_cfg}[run]()
    data = trace_data() if run == "traces" else corpus_data()
    out, rec = AttnCalib().train(cfg, base, make_ctx(src, tgt, data, tmp_path))
    assert max_rel(out, golden_map(base, run)) < TOL
    assert out.digest() != base.digest()
    if run == "fixed":
        assert rec["rule"] == "fixed_best" and set(rec["layer_best_epoch"]) == {"0", "1", "2", "3"}
        return
    want = _curve(meta, run)
    got = dict(rec["curve"])
    assert sorted(got) == sorted(want)
    for s, v in want.items():
        assert abs(got[s] - v) <= 1e-5 * max(1.0, abs(v)), (s, got[s], v)
    assert rec["best_step"] == int(meta[run]["calib_es_best_step"])
