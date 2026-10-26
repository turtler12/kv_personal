"""MLA speed paths (CPU, tiny GLM fixtures): split-bf16 absorbed attention = the float32 one, causal no-pad feeds
(lower-right SDPA bias) = the explicit-mask path for chunked prefill and decode-state fills, and the sparse DSA
gather = attention over the top-k columns."""

from __future__ import annotations

import pytest
import torch
from mla_helpers import load, rel, tiny

import kvt.models.mla_absorb as mab
from kvt.models.mla_dsa import MlaDsaAdapter
from tests.fixtures.tiny_models import TinyModel

GLM = ("glm4_moe_lite", "glm_moe_dsa_sparse")


@pytest.fixture(scope="module", autouse=True)
def roots(tmp_path_factory: pytest.TempPathFactory):  # noqa: ANN201
    base = tmp_path_factory.mktemp("kvt_roots")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KVT_HOT", str(base / "hot"))
        mp.setenv("KVT_DURABLE", str(base / "durable"))
        yield base


@pytest.fixture(scope="module")
def fixtures(tmp_path_factory: pytest.TempPathFactory) -> dict[str, TinyModel]:
    root = tmp_path_factory.mktemp("tiny")
    return {n: tiny(n, root) for n in GLM}


_ADAPTERS: dict[tuple[str, bool, int | None], MlaDsaAdapter] = {}


def adapter(fixtures: dict[str, TinyModel], name: str, *, fp32: bool = True, chunk: int | None = None
            ) -> MlaDsaAdapter:
    if (name, fp32, chunk) not in _ADAPTERS:
        _ADAPTERS[name, fp32, chunk] = load(fixtures[name], fp32=fp32, prefill_chunk=chunk)
    return _ADAPTERS[name, fp32, chunk]


def ids(n: int, seed: int) -> torch.Tensor:
    return torch.randint(16, 97, (n,), generator=torch.Generator().manual_seed(seed))


def test_split_mm_is_float32_accurate() -> None:
    """fp32 x @ bf16 y via the hi + residual split: relative error far below bf16 rounding of x (2^-9)."""
    g = torch.Generator().manual_seed(0)
    x = torch.randn(3, 7, 64, generator=g)
    y = torch.randn(3, 64, 50, generator=g).to(torch.bfloat16)
    ref = torch.bmm(x.double(), y.double())
    assert rel(mab.split_mm(x, y).double(), ref) < 1e-5
    assert rel(torch.bmm(x.to(torch.bfloat16).double(), y.double()), ref) > 1e-4   # plain bf16 x would not be


def test_absorbed_bf16_latents_equal_float32(fixtures: dict[str, TinyModel]) -> None:
    """absorbed_attention on a bf16 latent cache (split GEMMs) = the float32-latent path, masked columns included."""
    a = adapter(fixtures, "glm4_moe_lite")
    attn = a.decoder_layers()[0].self_attn
    g = torch.Generator().manual_seed(1)
    B, T = 3, 40
    q_pass = torch.randn(B, attn.num_heads, 1, attn.qk_nope_head_dim, generator=g)
    q_rot = torch.randn(B, attn.num_heads, 1, attn.qk_rope_head_dim, generator=g)
    lat = torch.randn(B, T, attn.kv_lora_rank, generator=g).to(torch.bfloat16)
    rk = torch.randn(B, T, attn.qk_rope_head_dim, generator=g).to(torch.bfloat16)
    mask = torch.rand(B, 1, T, generator=g) > 0.3
    mask[:, :, 0] = True
    with torch.no_grad():
        got = mab.absorbed_attention(attn, q_pass, q_rot, lat, rk, mask, torch.float32)
        ref = mab.absorbed_attention(attn, q_pass, q_rot, lat.float(), rk.float(), mask, torch.float32)
    assert rel(got, ref) < 1e-5


@pytest.fixture
def lower_right_calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int]]:
    import torch.nn.attention.bias as bias

    calls: list[tuple[int, int]] = []
    orig = bias.causal_lower_right

    def spy(q: int, k: int):  # noqa: ANN202
        calls.append((q, k))
        return orig(q, k)

    monkeypatch.setattr(bias, "causal_lower_right", spy)
    return calls


@pytest.mark.parametrize("name", GLM)
def test_causal_chunked_prefill_equals_mask_path(fixtures: dict[str, TinyModel], name: str,
                                                 lower_right_calls: list[tuple[int, int]],
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    """Chunked no-pad prefill: the lower-right causal bias (MLA without DSA only) = the explicit mask, fp32."""
    import kvt.models.mla_dsa as md

    a = adapter(fixtures, name, chunk=7)
    seq = ids(30, 2)[None]
    with torch.no_grad():
        fast = a.prefill(seq, logits_to_keep=5).logits
        n_fast = len(lower_right_calls)
        monkeypatch.setattr(md, "causal_feed", lambda on=True: mab.causal_feed(False))
        slow = a.prefill(seq, logits_to_keep=5).logits
    assert rel(fast, slow) < 1e-5
    n_layers = len(a.decoder_layers())
    assert n_fast == (0 if name.startswith("glm_moe_dsa") else n_layers * 4)   # chunks 7, 14, 21, 28 have a past


def test_causal_fill_equals_mask_path(fixtures: dict[str, TinyModel], lower_right_calls: list[tuple[int, int]],
                                      monkeypatch: pytest.MonkeyPatch) -> None:
    """Decode-state extend of a 1-row tail at an offset (lower-right bias) = the explicit-mask fill, fp32."""
    import kvt.models.mla_dsa as md

    a = adapter(fixtures, "glm4_moe_lite")
    pre, tail = ids(11, 3), ids(9, 4)

    def run() -> torch.Tensor:
        ds = a.new_decode_state(2, 32)
        with torch.no_grad():
            ds.insert(1, a.prefill(pre[None]).cache, 11)
            out = ds.extend(1, tail)
            return torch.stack([out, ds.step(torch.tensor([0, 5]), torch.tensor([False, True]))[1]])

    fast = run()
    assert (len(tail), 11 + len(tail)) in lower_right_calls
    monkeypatch.setattr(md, "causal_feed", lambda on=True: mab.causal_feed(False))
    assert rel(fast, run()) < 1e-5


def test_sparse_dsa_attends_only_topk(fixtures: dict[str, TinyModel], monkeypatch: pytest.MonkeyPatch) -> None:
    """Sparse GLM-5.3 one-query steps run attention over exactly index_topk gathered columns."""
    a = adapter(fixtures, "glm_moe_dsa_sparse")
    widths: list[int] = []
    orig = mab.absorbed_attention

    def spy(attn, q_pass, q_rot, latent, rope_k, mask, out_dtype):  # noqa: ANN001, ANN202
        widths.append(int(latent.shape[1]))
        return orig(attn, q_pass, q_rot, latent, rope_k, mask, out_dtype)

    monkeypatch.setattr(mab, "absorbed_attention", spy)
    ds = a.new_decode_state(1, 40)
    with torch.no_grad():
        ds.insert(0, a.prefill(ids(30, 5)[None]).cache, 30)
        ds.step(torch.tensor([7]), torch.tensor([True]))
    topk = a.model.config.index_topk
    assert topk < 31 and widths and set(widths) == {topk}


def test_decode_window_is_aligned_and_exact(fixtures: dict[str, TinyModel]) -> None:
    """Step windows are rounded up to WIDTH_ALIGN masked columns: logits = an unrounded window, fp32."""
    import kvt.models.mla_dsa as md

    a = adapter(fixtures, "glm_moe_dsa_sparse")

    def run(align: int) -> tuple[torch.Tensor, list[int]]:
        widths: list[int] = []
        orig = md._Window.set

        def spy(self, rows, cols, view, width):  # noqa: ANN001, ANN202
            widths.append(width)
            return orig(self, rows, cols, view, width)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(md, "WIDTH_ALIGN", align)
            mp.setattr(md._Window, "set", spy)
            ds = a.new_decode_state(2, 60)
            with torch.no_grad():
                for s, n in ((0, 29), (1, 13)):
                    ds.insert(s, a.prefill(ids(n, 40 + s)[None]).cache, n)
                out = [ds.step(torch.tensor([7, 9]), torch.tensor([True, s != 1])) for s in range(3)]
        return torch.stack(out), widths

    got, w16 = run(16)
    ref, w1 = run(1)
    assert w1 == [30, 31, 32] and w16 == [32, 32, 32]
    assert rel(got, ref) < 1e-5
