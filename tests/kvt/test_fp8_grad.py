"""kvt/fp8_grad.py (1018 GLM-5 stage 2), CPU, transformers >= 5.15: input gradients through frozen FP8 linears.

The Triton FP8 kernel needs a GPU, so the kernel is replaced here by a CPU stand-in that computes the same function
(``F.linear(x, dequant(W))``); what is tested is the wrapper: forward passes the kernel's output through unchanged,
backward == autograd of the bf16/fp32 dequantised linear, weights get no gradient, the original function is restored,
and transformers' ``FP8Linear`` (forward via the module-global ``fp8_linear``) picks the wrapper up.
"""

from __future__ import annotations

import os
import unittest
from unittest import mock

try:
    import torch
    import transformers

    HAVE_TF5 = tuple(int(x) for x in transformers.__version__.split(".")[:2]) >= (5, 15)
except ImportError:  # pragma: no cover
    HAVE_TF5 = False


def _quantized(n: int, k: int, block: int = 128, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(n, k, generator=g)
    sn, sk = -(-n // block), -(-k // block)
    scale = torch.rand(sn, sk, generator=g) * 0.02 + 0.005
    full = scale.repeat_interleave(block, 0)[:n].repeat_interleave(block, 1)[:, :k]
    q = (w / full).clamp(-448, 448).to(torch.float8_e4m3fn)
    return q, scale, q.float() * full


def _cpu_kernel(input, weight, weight_scale_inv, block_size=None, bias=None, activation_scale=None,
                allow_deepgemm=True):
    from kvt.fp8_grad import dequant_fp8_block

    out = torch.nn.functional.linear(input, dequant_fp8_block(weight, weight_scale_inv, block_size, input.dtype))
    return out if bias is None else out + bias


@unittest.skipUnless(HAVE_TF5, "transformers >= 5.15 required")
class Fp8GradTest(unittest.TestCase):
    def test_dequant_blockwise(self) -> None:
        from kvt.fp8_grad import dequant_fp8_block

        for n, k in ((256, 384), (200, 130)):  # exact blocks and ragged edges
            q, s, ref = _quantized(n, k)
            self.assertTrue(torch.equal(dequant_fp8_block(q, s, (128, 128)), ref))
        q, _s, _ = _quantized(64, 64)
        self.assertTrue(torch.equal(dequant_fp8_block(q, torch.tensor(0.5), None), q.float() * 0.5))

    @mock.patch.dict(os.environ, {"KVT_FP8_BWD_DTYPE": "fp32"})
    def test_wrapper_forward_and_input_grad(self) -> None:
        from kvt.fp8_grad import _FP8Linear

        q, s, ref_w = _quantized(256, 384, seed=1)
        wrapped = _FP8Linear.wrap(_cpu_kernel)
        for dtype in (torch.float32, torch.bfloat16):
            x = torch.randn(5, 7, 384, generator=torch.Generator().manual_seed(2)).to(dtype).requires_grad_(True)
            y = wrapped(x, q, s, [128, 128])
            self.assertTrue(torch.equal(y, _cpu_kernel(x.detach(), q, s, [128, 128])))  # forward = the kernel
            g = torch.randn(y.shape, generator=torch.Generator().manual_seed(3)).to(dtype)
            (y * g).sum().backward()
            x2 = x.detach().clone().requires_grad_(True)
            (torch.nn.functional.linear(x2.float(), ref_w) * g.float()).sum().backward()
            tol = 1e-5 if dtype == torch.float32 else 2e-2
            torch.testing.assert_close(x.grad.float(), x2.grad.float(), rtol=tol, atol=tol)
        with torch.no_grad():  # no grad needed -> the kernel is called directly
            self.assertTrue(torch.equal(wrapped(x.detach(), q, s, [128, 128]), _cpu_kernel(x.detach(), q, s, [128, 128])))

    def test_bf16_backward_close_to_fp32(self) -> None:
        """The default backward (bf16 matmul, the Qwen path's precision) is within bf16 tolerance of fp32."""
        from kvt.fp8_grad import _FP8Linear

        q, s, _ = _quantized(256, 384, seed=8)
        wrapped = _FP8Linear.wrap(_cpu_kernel)
        grads = {}
        for dt in ("fp32", "bf16"):
            with mock.patch.dict(os.environ, {"KVT_FP8_BWD_DTYPE": dt}):
                x = torch.randn(6, 384, generator=torch.Generator().manual_seed(9)).requires_grad_(True)
                wrapped(x, q, s, [128, 128]).square().sum().backward()
                grads[dt] = x.grad
        rel = float((grads["bf16"] - grads["fp32"]).norm() / grads["fp32"].norm())
        self.assertLess(rel, 1e-2)

    @mock.patch.dict(os.environ, {"KVT_FP8_BWD_DTYPE": "fp32"})
    def test_context_patches_fp8linear_and_restores(self) -> None:
        from transformers.integrations import finegrained_fp8 as f8

        from kvt.fp8_grad import fp8_input_grads

        q, s, ref_w = _quantized(256, 384, seed=4)
        lin = f8.FP8Linear(384, 256, block_size=(128, 128))
        with torch.no_grad():
            lin.weight = torch.nn.Parameter(q, requires_grad=False)
            lin.weight_scale_inv = torch.nn.Parameter(s, requires_grad=False)
        with mock.patch.object(f8, "fp8_linear", _cpu_kernel):
            with fp8_input_grads():
                self.assertIsNot(f8.fp8_linear, _cpu_kernel)
                x = torch.randn(3, 384, generator=torch.Generator().manual_seed(5), requires_grad=True)
                lin(x).square().sum().backward()
            self.assertIs(f8.fp8_linear, _cpu_kernel)
            x2 = x.detach().clone().requires_grad_(True)
            torch.nn.functional.linear(x2, ref_w).square().sum().backward()
            torch.testing.assert_close(x.grad, x2.grad, rtol=1e-4, atol=1e-4)
            self.assertIsNone(lin.weight.grad)


@unittest.skipUnless(HAVE_TF5, "transformers >= 5.15 required")
class RowChunkingTest(unittest.TestCase):
    @mock.patch.dict(os.environ, {"KVT_FP8_BWD_DTYPE": "fp32"})
    def test_large_calls_split_below_the_int32_limit(self) -> None:
        """kvt.glm5.install_fp8_row_chunking: a call whose output would reach FP8_MAX_OUT_ELEMS is split into row
        blocks under it; the result equals one call; small calls pass through; the wrapper composes with
        fp8_input_grads (input gradients still flow)."""
        from transformers.integrations import finegrained_fp8 as f8

        import kvt.glm5 as g
        from kvt.fp8_grad import fp8_input_grads

        q, s, ref_w = _quantized(256, 384, seed=6)
        calls: list[int] = []

        def kernel(x, w, sc, bs=None, bias=None, act=None, dg=True):
            calls.append(int(x.reshape(-1, x.shape[-1]).shape[0]))
            return _cpu_kernel(x, w, sc, bs, bias, act, dg)

        with mock.patch.object(f8, "fp8_linear", kernel), mock.patch.object(g, "FP8_MAX_OUT_ELEMS", 256 * 10):
            g.install_fp8_row_chunking()
            g.install_fp8_row_chunking()  # idempotent
            x = torch.randn(3, 9, 384, generator=torch.Generator().manual_seed(7))
            y = f8.fp8_linear(x, q, s, [128, 128])
            self.assertEqual(calls, [10, 10, 7])  # 27 rows x 256 outputs in blocks of 10 rows
            torch.testing.assert_close(y, _cpu_kernel(x, q, s, [128, 128]), rtol=1e-5, atol=1e-4)  # CPU stand-in: blocked matmul
            calls.clear()
            f8.fp8_linear(x[:, :2], q, s, [128, 128])
            self.assertEqual(calls, [6])  # under the limit: one call
            with fp8_input_grads():
                xg = x.clone().requires_grad_(True)
                f8.fp8_linear(xg, q, s, [128, 128]).sum().backward()
            torch.testing.assert_close(xg.grad, torch.ones(3, 9, 256) @ ref_w, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
