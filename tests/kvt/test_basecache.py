"""kvt/basecache.py: stage-1 base fits are cached bit-exactly and shared only when they are truly identical."""

from __future__ import annotations

import dataclasses
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

try:
    import torch  # noqa: F401

    HAVE_TORCH = True
except ImportError:  # pragma: no cover
    HAVE_TORCH = False


def _tiny_artifact():
    import torch

    from kvt.mapper import fit_heterofold_map

    g = torch.Generator().manual_seed(7)
    sk, sv = torch.randn(4, 1, 2, 40, 8, generator=g), torch.randn(4, 1, 2, 40, 8, generator=g)
    tk, tv = torch.randn(5, 1, 2, 40, 8, generator=g), torch.randn(5, 1, 2, 40, 8, generator=g)
    return fit_heterofold_map(sk, sv, tk, tv, radius=4, solve_dtype="float32", source_model_id="s",
                              source_revision="r", target_model_id="t", target_revision="r")


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestBaseCache(unittest.TestCase):
    def setUp(self) -> None:
        from kvt import store

        self.tmp = tempfile.TemporaryDirectory()
        self.patch = mock.patch.object(store, "MAPPER_ROOT", Path(self.tmp.name))
        self.patch.start()

    def tearDown(self) -> None:
        self.patch.stop()
        self.tmp.cleanup()

    def test_round_trip_is_bit_exact(self) -> None:
        import torch

        from kvt import basecache

        art = _tiny_artifact()
        basecache.save("heterofold_base", "1.7B", "8B", "abc", art, {"k": 1}, heldout_nrmse=0.4)
        got, meta = basecache.load("heterofold_base", "1.7B", "8B", "abc")
        self.assertEqual(got.digest(), art.digest())
        self.assertEqual(meta["heldout_nrmse"], 0.4)
        for a, b in zip(art.layer_maps, got.layer_maps):
            for x, y in zip(a.key_maps + a.value_maps, b.key_maps + b.value_maps):
                self.assertTrue(torch.equal(torch.as_tensor(x.weights), torch.as_tensor(y.weights)))
                self.assertTrue(torch.equal(torch.as_tensor(x.x_mean), torch.as_tensor(y.x_mean)))

    def test_disabled_and_missing(self) -> None:
        from kvt import basecache

        self.assertIsNone(basecache.load("heterofold_base", "1.7B", "8B", "nope"))
        with mock.patch.dict("os.environ", {"KVT_BASE_CACHE": "off"}):
            basecache.save("heterofold_base", "1.7B", "8B", "x", _tiny_artifact(), {})
            self.assertIsNone(basecache.load("heterofold_base", "1.7B", "8B", "x"))

    def test_key_ignores_tag_only(self) -> None:
        from kvt import basecache
        from kvt.calibration import CALIBRATIONS

        spec = CALIBRATIONS["fineweb-16k-s16"]
        kw = dict(ridge_lambda=0.01, standardize=False, dtype="bfloat16", fit_device_type="cuda", nu=2,
                  center_ridge=False, tokens_sha=basecache.tokens_digest([[1, 2, 3]], [[4, 5]]))
        h0, _ = basecache.base_key("ridge_distill_base", "1.7B", "8B", spec, **kw)
        same = basecache.base_key("ridge_distill_base", "1.7B", "8B", dataclasses.replace(spec, tag="kv-x"), **kw)[0]
        self.assertEqual(h0, same)  # the learned-stage tag never affects the base
        for change in (dict(capture_stride=8), dict(train_sequences=200), dict(sequence_length=8192)):
            other = basecache.base_key("ridge_distill_base", "1.7B", "8B", dataclasses.replace(spec, **change), **kw)[0]
            self.assertNotEqual(h0, other, change)
        for k, v in (("nu", 3), ("center_ridge", True), ("fit_device_type", "cpu"), ("ridge_lambda", 0.1),
                     ("dtype", "float32"), ("tokens_sha", basecache.tokens_digest([[1, 2, 3]], [[4, 6]]))):
            self.assertNotEqual(h0, basecache.base_key("ridge_distill_base", "1.7B", "8B", spec, **{**kw, k: v})[0], k)
        self.assertNotEqual(h0, basecache.base_key("ridge_distill_base", "1.7B", "4B", spec, **kw)[0])

    def test_heterofold_variants_share_one_base_fit(self) -> None:
        """Two HeteroFold runs on the same base docs but different learned-stage tags fit the Recolor base once."""
        import importlib

        L = importlib.import_module("kvt.learn")  # `kvt.learn` the function shadows the module name
        from kvt.calibration import CALIBRATIONS

        art = _tiny_artifact()
        calls = []

        def fake_fit(*a, **k):
            calls.append(k["spec"].tag)
            return art, 0.42

        spec = CALIBRATIONS["fineweb-16k-s16"]
        with mock.patch.object(L, "_fit_recolor_stage", side_effect=fake_fit), \
                mock.patch.object(L, "select_calibration_tokens", return_value=([[1, 2, 3]], [[4, 5]])), \
                mock.patch.object(L, "_tokenizer", return_value=None):
            for tag in ("hf-d50-nocal", "hf-d200-cs1k-v2"):
                out = L._learn_heterofold("1.7B", "8B", spec=dataclasses.replace(spec, tag=tag), ridge_lambda=0.01,
                                          standardize=False, reuse=False, device="cpu", dtype="bfloat16",
                                          calibrate=False, attn_calib_config=None, fit_device="cuda:0")
                self.assertEqual(out.artifact.digest(), art.digest())
        self.assertEqual(len(calls), 1)

    def test_kvlingo_variants_share_one_ridge_base(self) -> None:
        """KVLingo runs differing only in the learned stage (tag) reuse one relative-depth ridge base; a different
        nu does not."""
        import importlib

        from kvt.calibration import CALIBRATIONS
        from kvt.distill import DistillConfig

        L = importlib.import_module("kvt.learn")
        art = _tiny_artifact()
        calls = []

        def fake_fit(*a, **k):
            calls.append((k["spec"].tag, k["nu"]))
            return art, 0.3

        spec = CALIBRATIONS["fineweb-16k-s16"]
        with mock.patch.object(L, "_fit_relative_depth_stage", side_effect=fake_fit), \
                mock.patch.object(L, "select_calibration_tokens", return_value=([[1, 2, 3]], [[4, 5]])), \
                mock.patch.object(L, "_tokenizer", return_value=None):
            for tag, nu in (("kv-r16-d500-v2", 2), ("kv-r16-d500-L8k-D8k-v2", 2), ("kv-nu3", 3)):
                L._learn_ridge_distill("1.7B", "8B", spec=dataclasses.replace(spec, tag=tag), ridge_lambda=0.01,
                                       standardize=False, reuse=False, device="cpu", dtype="bfloat16",
                                       fit_device="cpu", calibrate=False, distill_config=DistillConfig(nu=nu))
        self.assertEqual([c[1] for c in calls], [2, 3])  # nu=2 fitted once (shared), nu=3 separately


# Source pins for the code that produces a cached base. If any of it changes, cached bases may no longer equal a
# fresh fit: bump kvt.basecache.SCHEME[kind] (invalidates the cache) and then update the pin here.
BASE_SOURCES = {
    "ridge_distill_base": ["kvt.learn:_fit_relative_depth_stage", "kvt.distill:fit_relative_depth_base",
                           "kvt.layer_selection:relative_depth_scores", "kvt.calibration:capture_content_cache",
                           "kvt.calibration:select_calibration_tokens", "kvt.learn:_heldout_nrmse", "kvt.ridge:"],
    "heterofold_base": ["kvt.learn:_fit_recolor_stage", "kvt.mapper:fit_heterofold_map",
                        "kvt.calibration:capture_content_cache", "kvt.calibration:select_calibration_tokens",
                        "kvt.learn:_heldout_nrmse", "kvt.moment_match:"],
}
PINNED = {  # kind -> (SCHEME it was pinned with, source hash)
    # Re-pinned 2026-10-09 without a SCHEME bump: select_calibration_tokens now scans a domain pool larger than
    # scan_limit over its first scan_limit rows instead of raising -- no cached base can come from that path.
    # v3 (2026-10-14): train captures via kvt/capstore.py; accelerator fits from kvt/suffstats.py moments.
    # Re-pinned 2026-10-14 (1013 §4.3) without a SCHEME bump: select_calibration_tokens gained the task-corpus branch
    # (kvt/task_corpus.py; a new dataset pin) and a token_cap guard -- every existing spec selects exactly as before.
    # Re-pinned 2026-10-14 without a SCHEME bump: crash-resume (kvt/resume.py) -- the moment-path base is saved to
    # the resume state right after its fit and the held-out NRMSE is checkpointed per doc; the fit is unchanged.
    # Re-pinned 2026-10-15 without a SCHEME bump (two source deltas since 2a53fca3):
    # - af1e1065 (fit_relative_depth_base): the uncentered artifact records source_kv_heads/head_dim from the
    #   SOURCE cache instead of the target's. Metadata-only; the fitted maps are untouched. For equal-head pairs
    #   (every base cached so far was selected/keyed per pair) the recorded values are identical; unequal-head
    #   uncentered bases could not run through stage 2 before this fix, so no valid cached base changes meaning.
    # - 5071cfb0 (_fit_relative_depth_stage, 1016_warp): optional layer_override + base_fit='recolor' dispatch.
    #   Defaults preserve old fits exactly: _stage1_scores(..., None) returns relative_depth_scores verbatim and
    #   _override_knob(None) == {} (asserted in tests/kvt/test_layer_override.py::run-hash/base-key discipline),
    #   so every existing cache key and its fit are unchanged; overrides enter the key only when set.
    # Re-pinned 2026-10-16 without a SCHEME bump: the 1015 pair_shuffle null-map control adds a branch taken only with
    # pair_shuffle="cross_doc" (which also enters the base-cache key); the default path is unchanged.
    # Re-pinned 2026-10-16 (round4-g2n8 merge of manifold-1015 + lily a10b9456) without a SCHEME bump: the merged
    # _fit_relative_depth_stage / base_key carry the UNION of both branches' default-off knobs (layer_override,
    # base_fit, pair_shuffle); every knob enters the base-cache key only when set away from its default, so every
    # existing cached base keeps its key and meaning (both parents assert this for their own knobs).
    "ridge_distill_base": ("relative-depth-v3", "d016abd779107a9a"),
    "heterofold_base": ("recolor-radius4-v3", "e559ce0e5821a4d2"),
}


def _source_hash(kind: str) -> str:
    import hashlib
    import importlib
    import inspect

    h = hashlib.sha256()
    for ref in BASE_SOURCES[kind]:
        mod, name = ref.split(":")
        m = importlib.import_module(mod)
        h.update(inspect.getsource(getattr(m, name) if name else m).encode())
    return h.hexdigest()[:16]


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestBaseCacheSchemePinned(unittest.TestCase):
    def test_tokens_digest_is_order_and_boundary_sensitive(self) -> None:
        from kvt.basecache import tokens_digest

        a = tokens_digest([[1, 2], [3]], [[4]])
        self.assertNotEqual(a, tokens_digest([[1], [2, 3]], [[4]]))  # same tokens, different doc boundaries
        self.assertNotEqual(a, tokens_digest([[3], [1, 2]], [[4]]))  # same docs, different order
        self.assertNotEqual(a, tokens_digest([[1, 2], [3], [4]], []))  # a held-out doc is not a train doc

    def test_base_fit_code_unchanged_or_scheme_bumped(self) -> None:
        from kvt import basecache

        for kind, (scheme, src) in PINNED.items():
            got = _source_hash(kind)
            if basecache.SCHEME[kind] == scheme:
                self.assertEqual(got, src, f"{kind}: base-fit code changed -> bump kvt.basecache.SCHEME[{kind!r}] "
                                           f"and re-pin (new source hash {got})")


if __name__ == "__main__":
    unittest.main()
