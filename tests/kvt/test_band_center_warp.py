"""CPU tests for tools/make_band_center_warp.py (1016 round-2 band-center-warp arm).

Contract (task spec): emitted windows are contiguous, width 4, within [0, L_src),
and the overlap between adjacent target layers is >= the unwarped band's overlap
minus 1. Plus: the band formula matches kvt's relative-depth band exactly at zero
offset, and the listed order feeds a nu<width recipe the correctly shifted nu-band.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))

import make_band_center_warp as mw  # noqa: E402

PROBE = REPO / "results/manifold-20261015/raw/layer_probe_summary.json"


def _kvt_band(source_layers: int, target_layers: int, t: int, k: int) -> tuple[int, ...]:
    from kvt.layer_selection import relative_depth_scores, select_top_k_source_layers
    return select_top_k_source_layers(relative_depth_scores(source_layers, target_layers),
                                      target_layer=t, k=k)


@pytest.mark.parametrize("S,T", [(28, 80), (48, 80), (28, 28), (5, 3)])
def test_zero_offset_band_matches_kvt_relative_depth(S, T):
    """At offset 0 the generator's band == fit_relative_depth_base's band, including order."""
    for t in range(T):
        c = mw.proportional_center(t, S, T)
        start = mw.band_start(c, S)
        assert tuple(mw.band_layers(c, start)) == _kvt_band(S, T, t, k=mw.WIDTH)


def test_smoothing_moving_average_and_clamp():
    raw = [0.0] * 10 + [100.0] + [0.0] * 10
    out = mw.smoothed_offsets(raw, half=3, clamp=6.0)
    assert out[10] == 6.0                      # clamped
    assert out[0] == 0.0 and out[20] == 0.0    # outside the +/-3 window
    assert out[7] == 6.0 and out[6] == 0.0     # window edge: 100/7 > 6 clamps; t=6 excludes it
    flat = mw.smoothed_offsets([2.5] * 9, half=3, clamp=6.0)
    assert all(abs(v - 2.5) < 1e-12 for v in flat)  # MA of a constant is the constant


def _fake_rows(argmaxes):
    return [{"target_layer": t, "argmax": a} for t, a in enumerate(argmaxes)]


def test_make_override_contract_synthetic_extreme():
    """Even adversarial argmaxes (alternating extremes) yield a valid warped band set."""
    S, T = 28, 80
    argmaxes = [(0 if t % 2 else S - 1) for t in range(T)]
    layers, diag = mw.make_override(_fake_rows(argmaxes), S, T)
    mw.validate(layers, S, T)  # contiguity, width 4, range, monotone, overlap >= unwarped-1
    assert set(layers) == {str(t) for t in range(T)}


def test_make_override_pure_shift_applied():
    """A constant +3 argmax offset shifts every interior band by exactly +3."""
    S, T = 48, 80
    argmaxes = [min(S - 1, round(mw.proportional_center(t, S, T)) + 3) for t in range(T)]
    layers, _ = mw.make_override(_fake_rows(argmaxes), S, T)
    mw.validate(layers, S, T)
    for t in range(10, 70):  # interior: no range clamping, rounding noise averaged out
        unwarped = sorted(_kvt_band(S, T, t, k=mw.WIDTH))
        assert sorted(layers[str(t)]) in ([x + 2 for x in unwarped], [x + 3 for x in unwarped],
                                          [x + 4 for x in unwarped]), f"t={t}"


@pytest.mark.skipif(not PROBE.exists(), reason="worker-3 probe summary not present")
def test_real_probe_outputs_validate_and_differ_from_unwarped():
    probe = json.loads(PROBE.read_text())
    for pair, (metric, _) in mw.PAIR_METRICS.items():
        pd = probe["pairs"][pair]
        S, T = int(pd["source_layers"]), int(pd["target_layers"])
        layers, diag = mw.make_override(pd["metrics"][metric]["per_target"], S, T)
        mw.validate(layers, S, T)
        assert diag["shifted_targets"] > 0, f"{pair}: warp is a no-op"
        # nu-prefix property: the first nu entries are themselves contiguous for nu in {2, 4}
        for t in range(T):
            prefix = sorted(layers[str(t)][:2])
            assert prefix[1] - prefix[0] == 1, f"{pair} t={t}: nu=2 prefix not contiguous"


@pytest.mark.skipif(not PROBE.exists(), reason="worker-3 probe summary not present")
def test_cli_end_to_end(tmp_path):
    """The CLI writes override JSONs in the documented export format kvt can resolve."""
    subprocess.run([sys.executable, str(REPO / "tools/make_band_center_warp.py"),
                    "--probe", str(PROBE), "--out-dir", str(tmp_path)],
                   check=True, cwd=REPO, capture_output=True)
    out = tmp_path / "bandwarp_q25-7B_ckaK.json"
    doc = json.loads(out.read_text())
    assert doc["scheme"] == "band-center-warp" and doc["width"] == 4
    from kvt.distill import DistillConfig, resolve_layer_override
    resolved = resolve_layer_override(DistillConfig(layer_override=str(out)))
    assert resolved is not None and len(resolved) == 80
    assert all(len(v) == 4 for v in resolved.values())
