"""tools/layer_probe.py: CPU correctness tests on synthetic caches with KNOWN alignment.

The ground-truth check the PLAN requires: a synthetic model pair where each target layer
is a (noisy linear image of a) duplicated source layer, so the true argmax source layer
per target layer is known. CKA and the same-head ridge R^2 grids must both recover it.
No models, no datasets, no GPU.
"""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import layer_probe as LP  # noqa: E402


def _synthetic_pair(n_src=5, n_tgt=10, heads=2, dim=8, n=96, noise=0.02, seed=0):
    """Target layer t duplicates source layer ``t % n_src`` through a fixed random
    invertible linear map (per layer) plus small noise -> true argmax = t % n_src."""
    g = torch.Generator().manual_seed(seed)
    src = torch.randn(n_src, 1, heads, n, dim, generator=g)
    tgt = torch.empty(n_tgt, 1, heads, n, dim)
    truth = []
    for t in range(n_tgt):
        s = t % n_src
        truth.append(s)
        w = torch.randn(dim, dim, generator=g) + 3.0 * torch.eye(dim)  # well-conditioned
        tgt[t] = src[s] @ w + noise * torch.randn(1, heads, n, dim, generator=g)
    return src, tgt, truth


def test_cka_recovers_duplicated_layers():
    src, tgt, truth = _synthetic_pair()
    grid = LP.linear_cka_grid(src, tgt)
    assert grid.shape == (10, 5)
    assert np.all(grid >= -1e-6) and np.all(grid <= 1 + 1e-6)
    assert [int(np.argmax(grid[t])) for t in range(10)] == truth


def test_cka_identity_is_one():
    src, _tgt, _ = _synthetic_pair(noise=0.0)
    grid = LP.linear_cka_grid(src, src)
    assert np.allclose(np.diag(grid), 1.0, atol=1e-5)


def test_ridge_r2_recovers_duplicated_layers():
    src, tgt, truth = _synthetic_pair()
    key_r2, value_r2 = LP.ridge_r2_grids(src, src, tgt, tgt)
    assert key_r2.shape == (10, 5)
    for grid in (key_r2, value_r2):
        assert [int(np.argmax(grid[t])) for t in range(10)] == truth
        # the true layer is an (almost) exact linear image: near-perfect R^2
        assert all(grid[t, truth[t]] > 0.99 for t in range(10))


def test_relative_depth_windows_match_distill_band():
    # S=28, T=80 (7B -> 72B), nu=4: band of the 4 source layers nearest t*(27/79).
    windows = LP.relative_depth_windows(28, 80, 4)
    assert len(windows) == 80
    for t, window in enumerate(windows):
        center = t * 27 / 79
        by_distance = sorted(range(28), key=lambda s: (abs(s - center), s))[:4]
        assert sorted(window) == sorted(by_distance)
    assert set(windows[0]) == {0, 1, 2, 3}
    assert set(windows[79]) == {24, 25, 26, 27}


def test_overlap_analysis_full_and_zero_overlap():
    windows = [(0, 1), (2, 3)]
    grid = np.array([
        [1.0, 0.9, 0.1, 0.0],   # top-2 = {0,1} = window -> overlap 1, gain 0
        [1.0, 0.9, 0.1, 0.0],   # top-2 = {0,1}, window {2,3} -> overlap 0, gain 0.95-0.05
    ])
    rows = LP.overlap_analysis(grid, windows, nu=2)
    assert rows[0]["overlap"] == 1.0 and abs(rows[0]["gain"]) < 1e-12
    assert rows[1]["overlap"] == 0.0 and abs(rows[1]["gain"] - 0.9) < 1e-12
    assert rows[1]["argmax"] == 0


def test_top_k_tie_breaks_lower_index():
    assert LP.top_k_by_score([0.5, 0.5, 0.9], 2) == (2, 0)


def test_assert_identical_tokens():
    LP.assert_identical_tokens([[1, 2], [3]], [[1, 2], [3]], names="a and b")
    with pytest.raises(RuntimeError, match="NOT shared"):
        LP.assert_identical_tokens([[1, 2]], [[1, 3]], names="a and b")


def test_analyze_end_to_end(tmp_path):
    """npz -> PNGs + summary JSON on the synthetic pair (plot code path)."""
    pytest.importorskip("matplotlib")
    src, tgt, _ = _synthetic_pair()
    grid_path = tmp_path / "grid.npz"
    np.savez(grid_path, source="tiny-src", target="tiny-tgt",
             source_layers=5, target_layers=10, source_kv_heads=2, target_kv_heads=2,
             rows=96, docs=1, length=96, stride=1,
             cka_K=LP.linear_cka_grid(src, tgt), cka_V=LP.linear_cka_grid(src, tgt))
    LP.main(["analyze", "--grids", str(grid_path), "--outdir", str(tmp_path / "out"), "--nu", "2"])
    assert (tmp_path / "out/figures/layer_probe_heatmaps_tiny-src-to-tiny-tgt.png").exists()
    assert (tmp_path / "out/figures/layer_probe_overlap_tiny-src-to-tiny-tgt.png").exists()
    summary = (tmp_path / "out/raw/layer_probe_summary.json").read_text()
    assert "tiny-src-to-tiny-tgt" in summary
