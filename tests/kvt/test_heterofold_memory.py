"""CPU exactness tests for the memory-bounded HeteroFold Recolor base fit.

1. ``capture_content_cache`` now writes into preallocated tensors instead of per-layer lists +
   ``torch.cat`` + ``torch.stack``: it must return bit-identical tensors to that former code
   (kept verbatim below as the reference).
2. ``fit_recolor_map`` was split into moments + ``recolor_from_moments``: bit-identical to the
   former single function (kept verbatim below).
3. The streamed (chunked, float64) Recolor sufficient statistics equal the full-tensor moments,
   and the streamed heterofold fit equals the default full-tensor fit to float tolerance.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

try:
    import torch

    HAVE_TORCH = True
except ImportError:  # pragma: no cover - torch always present in the kvt env
    HAVE_TORCH = False


_SAVED_THREADS = None


def setUpModule() -> None:  # small CPU problems: avoid oversubscribing a CPU-quota'd slice
    global _SAVED_THREADS
    if HAVE_TORCH:
        _SAVED_THREADS = torch.get_num_threads()
        torch.set_num_threads(min(_SAVED_THREADS, 4))


def tearDownModule() -> None:
    if HAVE_TORCH and _SAVED_THREADS is not None:
        torch.set_num_threads(_SAVED_THREADS)


# ---------------------------------------------------------------- references (former code, verbatim)

def _reference_capture(model, token_batches, *, stride, dtype):
    from kvt.cache_adapter import to_legacy_cache
    from kvt.decode import model_device, runtime_dtype
    from kvt.modeling import QwenRotaryAdapter

    rotary = QwenRotaryAdapter(model)
    device = model_device(model)
    rt_dtype = runtime_dtype(dtype)
    per_layer_keys: list = []
    per_layer_values: list = []
    for tokens in token_batches:
        input_ids = torch.tensor([tokens], device=device, dtype=torch.long)
        with torch.inference_mode():
            output = model(input_ids=input_ids, use_cache=True)
        legacy = to_legacy_cache(output.past_key_values)
        positions = torch.arange(input_ids.shape[1], device=device)
        if not per_layer_keys:
            per_layer_keys = [[] for _ in legacy]
            per_layer_values = [[] for _ in legacy]
        for layer_index, (key, value) in enumerate(legacy):
            content_key = rotary.strip_keys(key.float(), positions).to(dtype=rt_dtype)
            per_layer_keys[layer_index].append(content_key[:, :, ::stride, :].cpu())
            per_layer_values[layer_index].append(value.to(dtype=rt_dtype)[:, :, ::stride, :].cpu())
        del input_ids, output, legacy
    keys = torch.stack([torch.cat(chunks, dim=2) for chunks in per_layer_keys])
    values = torch.stack([torch.cat(chunks, dim=2) for chunks in per_layer_values])
    return keys, values


def _reference_fit_recolor_map(x, y, *, solve_dtype=None, jitter=1e-6):
    from kvt.moment_match import _symmetric_power
    from kvt.ridge import RidgeMap

    common_dtype = torch.promote_types(x.dtype, y.dtype)
    if common_dtype in {torch.float16, torch.bfloat16}:
        common_dtype = torch.float32
    if solve_dtype is not None:
        common_dtype = {"float32": torch.float32, "float64": torch.float64}[solve_dtype]
    x_work = x.to(dtype=common_dtype)
    y_work = y.to(dtype=common_dtype, device=x.device)
    samples, _p = x_work.shape
    x_mean = x_work.mean(dim=0)
    y_mean = y_work.mean(dim=0)
    x_centered = x_work - x_mean
    y_centered = y_work - y_mean
    del x_work, y_work
    denom = float(samples)
    cov_x = (x_centered.transpose(0, 1) @ x_centered) / denom
    cov_y = (y_centered.transpose(0, 1) @ y_centered) / denom
    cov_xy = (x_centered.transpose(0, 1) @ y_centered) / denom
    del x_centered, y_centered
    floor_x = jitter * (torch.diagonal(cov_x).mean().clamp_min(0.0) + jitter)
    floor_y = jitter * (torch.diagonal(cov_y).mean().clamp_min(0.0) + jitter)
    inv_sqrt_x = _symmetric_power(cov_x, -0.5, floor=float(floor_x))
    sqrt_y = _symmetric_power(cov_y, 0.5, floor=float(floor_y))
    inv_sqrt_y = _symmetric_power(cov_y, -0.5, floor=float(floor_y))
    whitened = inv_sqrt_x @ cov_xy @ inv_sqrt_y
    u, _s, vh = torch.linalg.svd(whitened, full_matrices=False)
    rotation = u @ vh
    coef = inv_sqrt_x @ rotation @ sqrt_y
    return RidgeMap(x_mean=x_mean.detach().clone(), y_mean=y_mean.detach().clone(),
                    coef=coef.detach().clone(), regularization=float(jitter))


# ---------------------------------------------------------------- a tiny fake Qwen-like model

if HAVE_TORCH:

    class _Rotary:
        def __init__(self, dim: int) -> None:
            self.inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))

        def __call__(self, reference, position_ids):
            freqs = position_ids[..., None].float() * self.inv_freq  # [b, s, dim/2]
            emb = torch.cat([freqs, freqs], dim=-1)
            return emb.cos().to(reference.dtype), emb.sin().to(reference.dtype)

    class _FakeModel(torch.nn.Module):
        """Deterministic per-token KV: post-RoPE keys and values from a fixed embedding table."""

        def __init__(self, layers=3, heads=2, dim=8, vocab=97, seed=0) -> None:
            super().__init__()
            g = torch.Generator().manual_seed(seed)
            self.emb = torch.nn.Parameter(torch.randn(vocab, 16, generator=g))
            self.wk = torch.randn(layers, 16, heads * dim, generator=g)
            self.wv = torch.randn(layers, 16, heads * dim, generator=g)
            self.heads, self.dim = heads, dim
            self.model = SimpleNamespace(rotary_emb=_Rotary(dim))

        def forward(self, input_ids, use_cache=True, logits_to_keep=0):
            from kvt.rope import apply_rope

            h = self.emb[input_ids]  # [1, s, 16]
            b, s, _ = h.shape
            pos = torch.arange(s).unsqueeze(0)
            cos, sin = self.model.rotary_emb(h, pos)
            cache = []
            for wk, wv in zip(self.wk, self.wv):
                k = (h @ wk).view(b, s, self.heads, self.dim).transpose(1, 2).to(torch.bfloat16)
                v = (h @ wv).view(b, s, self.heads, self.dim).transpose(1, 2).to(torch.bfloat16)
                cache.append((apply_rope(k.float(), cos, sin).to(torch.bfloat16), v))
            return SimpleNamespace(past_key_values=tuple(cache))


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestPreallocatedCapture(unittest.TestCase):
    def test_capture_bit_identical_to_list_cat_stack(self) -> None:
        from kvt.calibration import capture_content_cache

        model = _FakeModel()
        g = torch.Generator().manual_seed(1)
        docs = [torch.randint(0, 97, (n,), generator=g).tolist() for n in (37, 64, 50, 1, 16)]
        for stride in (1, 4, 16):
            for dtype in ("bfloat16", "float32"):
                ref_k, ref_v = _reference_capture(model, docs, stride=stride, dtype=dtype)
                new_k, new_v = capture_content_cache(model, docs, stride=stride, dtype=dtype)
                for ref, new in ((ref_k, new_k), (ref_v, new_v)):
                    self.assertEqual(ref.shape, new.shape)
                    self.assertEqual(ref.dtype, new.dtype)
                    self.assertEqual(new.device.type, "cpu")
                    self.assertTrue(new.is_contiguous())
                    self.assertTrue(torch.equal(ref, new), msg=f"stride={stride} dtype={dtype}")


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestRecolorStreamedMoments(unittest.TestCase):
    def _sample(self, n=1200, p=48, d=16, seed=0, dtype=torch.float64):
        g = torch.Generator().manual_seed(seed)
        z = torch.randn(n, p, generator=g, dtype=torch.float64)
        x = z + 0.3 * torch.randn(n, p, generator=g, dtype=torch.float64) + 2.0
        y = z @ torch.randn(p, d, generator=g, dtype=torch.float64) + 0.5 * torch.randn(
            n, d, generator=g, dtype=torch.float64) - 1.0
        return x.to(dtype), y.to(dtype)

    def test_refactored_fit_recolor_map_bit_identical(self) -> None:
        from kvt.moment_match import fit_recolor_map

        for dtype, solve in ((torch.float32, None), (torch.float32, "float32"), (torch.float64, "float64"),
                             (torch.bfloat16, None)):
            x, y = self._sample(dtype=dtype)
            ref = _reference_fit_recolor_map(x, y, solve_dtype=solve)
            new = fit_recolor_map(x, y, solve_dtype=solve)
            for field in ("coef", "x_mean", "y_mean"):
                self.assertTrue(torch.equal(getattr(ref, field), getattr(new, field)), msg=f"{field} {dtype}")

    def test_streamed_moments_equal_full_tensor(self) -> None:
        from kvt.moment_match import streamed_recolor_moments

        x, y = self._sample()
        n = x.shape[0]
        xc, yc = x - x.mean(0), y - y.mean(0)
        full = (x.mean(0), y.mean(0), xc.T @ xc / n, yc.T @ yc / n, xc.T @ yc / n)
        for chunk in (7, 256, n, n + 5):
            chunks = ((x[i:i + chunk], y[i:i + chunk]) for i in range(0, n, chunk))
            got = streamed_recolor_moments(chunks)
            self.assertEqual(got[5], n)
            for a, b in zip(full, got[:5]):
                self.assertTrue(torch.allclose(a, b, rtol=1e-11, atol=1e-11),
                                msg=f"chunk={chunk} max err {float((a - b).abs().max()):.2e}")
            self.assertTrue(torch.equal(got[2], got[2].T))

    def test_streamed_fit_equals_full_fit(self) -> None:
        from kvt.moment_match import fit_recolor_map, fit_recolor_map_streamed

        x, y = self._sample()
        for solve, tol in (("float64", 1e-9), ("float32", 2e-3)):
            full = fit_recolor_map(x.float(), y.float(), solve_dtype=solve)
            chunks = ((x[i:i + 512].float(), y[i:i + 512].float()) for i in range(0, x.shape[0], 512))
            streamed = fit_recolor_map_streamed(chunks, solve_dtype=solve)
            for field in ("coef", "x_mean", "y_mean"):
                a, b = getattr(full, field), getattr(streamed, field)
                self.assertEqual(a.dtype, b.dtype)
                self.assertTrue(torch.allclose(a, b, rtol=tol, atol=tol),
                                msg=f"{solve} {field} max err {float((a - b).abs().max()):.2e}")


@unittest.skipUnless(HAVE_TORCH, "torch required")
class TestHeterofoldStreamedFit(unittest.TestCase):
    def _captures(self, n_src=7, n_tgt=4, heads=2, seq=400, dim=8, seed=0):
        # bf16 [layers, 1, heads, seq, dim] captures like the real ones; targets correlated with sources.
        g = torch.Generator().manual_seed(seed)
        latent = torch.randn(seq, 24, generator=g)

        def make(n_layers):
            out = []
            for _ in range(n_layers):
                mix = torch.randn(24, heads * dim, generator=g)
                feat = latent @ mix + 0.4 * torch.randn(seq, heads * dim, generator=g) + torch.randn(1, heads * dim, generator=g)
                out.append(feat.view(1, seq, heads, dim).transpose(1, 2))
            return torch.stack(out).to(torch.bfloat16).contiguous()

        return make(n_src), make(n_src), make(n_tgt), make(n_tgt)

    def test_streamed_heterofold_equals_default(self) -> None:
        from kvt.mapper import fit_heterofold_map

        sk, sv, tk, tv = self._captures()
        ids = dict(source_model_id="s", source_revision="r", target_model_id="t", target_revision="r")
        for solve, tol in (("float64", 1e-8), ("float32", 2e-3)):
            ref = fit_heterofold_map(sk, sv, tk, tv, solve_dtype=solve, **ids)
            for chunk_rows in (64, 10_000):
                new = fit_heterofold_map(sk, sv, tk, tv, solve_dtype=solve, stats_device="cpu",
                                         chunk_rows=chunk_rows, **ids)
                self.assertEqual(new.metadata.get("recolor_moments"), "streamed-float64")
                for lr, ln in zip(ref.layer_maps, new.layer_maps):
                    self.assertEqual(lr.source_layers, ln.source_layers)
                    for hr, hn in zip(lr.key_maps + lr.value_maps, ln.key_maps + ln.value_maps):
                        for field in ("weights", "x_mean", "y_mean"):
                            a, b = getattr(hr, field), getattr(hn, field)
                            self.assertEqual(a.shape, b.shape)
                            self.assertTrue(
                                torch.allclose(a, b, rtol=tol, atol=tol),
                                msg=f"{solve} chunk={chunk_rows} L{lr.target_layer} {hr.kind} {field} "
                                    f"max err {float((a - b).abs().max()):.2e}")
        # default path metadata (and so the digest of existing configs) is unchanged
        self.assertNotIn("recolor_moments", ref.metadata)


if __name__ == "__main__":
    unittest.main()
