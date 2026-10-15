"""CPU exactness tests for the manifold-20261015 inference-time arms (Worker 1).

Covers the splice/concat geometry of the sink-native splice, the anchor-tail (native recent
window) token split, and the per-head norm-matching math (`head_log_rms_stats` +
`match_head_norms`) -- all pure tensor ops, no models.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

torch = pytest.importorskip("torch")

from kvt.arm import head_log_rms_stats, match_head_norms, splice_native_sink  # noqa: E402
from kvt.evaluate_benchmark import split_ctx_window  # noqa: E402


def _cache(layers: int, heads: int, seq: int, dim: int, *, seed: int, dtype=torch.float32) -> tuple:
    g = torch.Generator().manual_seed(seed)
    return tuple(
        (torch.randn(1, heads, seq, dim, generator=g, dtype=dtype),
         torch.randn(1, heads, seq, dim, generator=g, dtype=dtype))
        for _ in range(layers)
    )


class TestSpliceNativeSink:
    def test_positions_come_from_the_right_cache(self) -> None:
        native, bridged = _cache(3, 2, 16, 8, seed=0), _cache(3, 2, 40, 8, seed=1)
        out = splice_native_sink(native, bridged, 16)
        assert len(out) == 3
        for (nk, nv), (bk, bv), (ok, ov) in zip(native, bridged, out):
            assert ok.shape == bk.shape and ov.shape == bv.shape  # geometry: full bridged length
            assert torch.equal(ok[:, :, :16], nk) and torch.equal(ov[:, :, :16], nv)
            assert torch.equal(ok[:, :, 16:], bk[:, :, 16:]) and torch.equal(ov[:, :, 16:], bv[:, :, 16:])

    def test_native_longer_than_sink_uses_only_first_positions(self) -> None:
        native, bridged = _cache(1, 2, 20, 4, seed=2), _cache(1, 2, 30, 4, seed=3)
        out = splice_native_sink(native, bridged, 8)
        assert torch.equal(out[0][0][:, :, :8], native[0][0][:, :, :8])
        assert torch.equal(out[0][0][:, :, 8:], bridged[0][0][:, :, 8:])

    def test_sink_zero_is_identity(self) -> None:
        native, bridged = _cache(2, 2, 4, 4, seed=4), _cache(2, 2, 10, 4, seed=5)
        out = splice_native_sink(native, bridged, 0)
        for (bk, bv), (ok, ov) in zip(bridged, out):
            assert ok is bk and ov is bv

    def test_dtype_follows_bridged(self) -> None:
        native = _cache(1, 2, 16, 4, seed=6)  # float32 (as from a prefill on another device/dtype)
        bridged = tuple((k.to(torch.bfloat16), v.to(torch.bfloat16)) for k, v in _cache(1, 2, 20, 4, seed=7))
        out = splice_native_sink(native, bridged, 16)
        assert out[0][0].dtype == torch.bfloat16 and out[0][1].dtype == torch.bfloat16

    def test_sink_beyond_either_cache_raises(self) -> None:
        with pytest.raises(ValueError):
            splice_native_sink(_cache(1, 2, 8, 4, seed=8), _cache(1, 2, 30, 4, seed=9), 16)
        with pytest.raises(ValueError):
            splice_native_sink(_cache(1, 2, 16, 4, seed=8), _cache(1, 2, 10, 4, seed=9), 16)


class TestSplitCtxWindow:
    CTX = list(range(100, 150))  # 50 context tokens
    TAIL = list(range(900, 910))

    def test_window_zero_is_plain_ctx_split(self) -> None:
        assert split_ctx_window(self.CTX, self.TAIL, window=0, sink=0) == (0, self.CTX, self.TAIL)

    def test_window_moves_last_m_context_tokens_to_b(self) -> None:
        w, pre, b = split_ctx_window(self.CTX, self.TAIL, window=16, sink=0)
        assert w == 16
        assert pre == self.CTX[:-16]
        assert b == self.CTX[-16:] + self.TAIL
        assert pre + b == self.CTX + self.TAIL  # exact token coverage, no loss or overlap

    def test_window_clamped_so_a_keeps_one_token(self) -> None:
        w, pre, b = split_ctx_window(self.CTX, self.TAIL, window=1024, sink=0)
        assert w == len(self.CTX) - 1
        assert len(pre) == 1
        assert pre + b == self.CTX + self.TAIL

    def test_window_clamped_to_preserve_sink_positions(self) -> None:
        w, pre, b = split_ctx_window(self.CTX, self.TAIL, window=1024, sink=16)
        assert w == len(self.CTX) - 16  # the [0, 16) sink positions must stay in A's mapped prefix
        assert len(pre) == 16
        assert pre + b == self.CTX + self.TAIL

    def test_window_frac_half(self) -> None:
        w, pre, b = split_ctx_window(self.CTX, self.TAIL, window=0, sink=0, window_frac=0.5)
        assert w == len(self.CTX) // 2 == 25
        assert pre + b == self.CTX + self.TAIL

    def test_window_frac_one_clamps_to_l_minus_1(self) -> None:
        w, pre, b = split_ctx_window(self.CTX, self.TAIL, window=0, sink=0, window_frac=1.0)
        assert w == len(self.CTX) - 1
        assert len(pre) == 1
        assert pre + b == self.CTX + self.TAIL

    def test_frac_one_with_sink_one_leaves_exactly_position_zero_bridged(self) -> None:
        """Worker 5 arm 1 (native-token0): f=1.0 + sink=1 => A keeps exactly ctx[0:1], B
        recomputes ctx[1:] natively, and the sink splice replaces position 0 with B's own
        native KV -- the resulting prefix cache is 100% natively computed by B while still
        flowing through the bridged-prefix code path."""
        w, pre, b = split_ctx_window(self.CTX, self.TAIL, window=0, sink=1, window_frac=1.0)
        assert w == len(self.CTX) - 1
        assert pre == self.CTX[:1]
        assert b == self.CTX[1:] + self.TAIL
        native, bridged = _cache(2, 2, 1, 4, seed=20), _cache(2, 2, 1, 4, seed=21)
        out = splice_native_sink(native, bridged, 1)
        for (ok, ov), (nk, nv) in zip(out, native):  # whole 1-token prefix now == native
            assert torch.equal(ok, nk) and torch.equal(ov, nv)

    def test_window_frac_exclusive_with_window(self) -> None:
        with pytest.raises(ValueError):
            split_ctx_window(self.CTX, self.TAIL, window=16, sink=0, window_frac=0.5)


class TestHeadNormMatching:
    def test_stats_shape_and_value(self) -> None:
        cache = _cache(2, 3, 8, 4, seed=10)
        stats = head_log_rms_stats(cache)
        assert set(stats) == {"key", "value"}
        assert len(stats["key"]) == 2 and len(stats["key"][0]) == 3
        # reference: direct computation for layer 0, head 1, keys
        k = cache[0][0].float()
        ref = k.pow(2).mean(-1).sqrt().log()[0, 1].mean()
        assert abs(stats["key"][0][1] - float(ref)) < 1e-6

    def test_match_reaches_target_stats_exactly(self) -> None:
        mapped = tuple((k * 0.3, v * 2.5) for k, v in _cache(2, 3, 16, 8, seed=11))  # shrunk/blown up
        native = _cache(2, 3, 64, 8, seed=12)
        target = head_log_rms_stats(native)
        out = match_head_norms(mapped, target)
        got = head_log_rms_stats(out)
        for kind in ("key", "value"):
            for li in range(2):
                for hi in range(3):
                    assert abs(got[kind][li][hi] - target[kind][li][hi]) < 1e-5

    def test_idempotent_on_matching_cache(self) -> None:
        cache = _cache(1, 2, 32, 8, seed=13)
        stats = head_log_rms_stats(cache)
        out = match_head_norms(cache, stats)
        for (k, v), (ok, ov) in zip(cache, out):
            assert torch.allclose(ok, k, atol=1e-5) and torch.allclose(ov, v, atol=1e-5)

    def test_only_scale_changes_per_head(self) -> None:
        """Each head is multiplied by one scalar: directions (normalized vectors) are unchanged."""
        mapped = _cache(1, 2, 16, 8, seed=14)
        out = match_head_norms(mapped, head_log_rms_stats(_cache(1, 2, 16, 8, seed=15)))
        k, ok = mapped[0][0], out[0][0]
        ratio = ok / k
        for h in range(2):
            vals = ratio[0, h].flatten()
            assert torch.allclose(vals, vals[0].expand_as(vals), rtol=1e-4)
