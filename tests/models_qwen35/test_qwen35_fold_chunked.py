"""``Qwen35Adapter.fold`` over position ranges (``prefill_chunk`` at a time, the DeltaNet state carried from range to
range, each range's conv reading the previous kernel - 1 columns) equals the one-pass fold up to float noise: the
DeltaNet states and conv states of ``from_slots`` and the next tokens' logits on the rebuilt caches, with several
ranges and a partial last one; gradient-carrying folds (stage 2) use the same bounded ranges and preserve the
state and input gradients up to float noise. The chaining itself
(``gated_delta.final_state`` with ``initial_state``) is checked with slow decays, so early tokens still count. (The
4B -> 27B mapped MRCR evals at ~258k tokens OOMed in the one-pass fold of the receiver, 2026-10-24.)"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("transformers")

from kvt.models import gated_delta  # noqa: E402
from tests.models_qwen35.q35_tiny import tiny_adapter  # noqa: E402

T = 37
CHUNK = 8   # 5 ranges, the last of 5 tokens


@pytest.fixture(scope="module")
def ad(tmp_path_factory: pytest.TempPathFactory):  # noqa: ANN201
    return tiny_adapter(tmp_path_factory.mktemp("q35fold"))


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.detach().float() - b.detach().float()).abs().max() /
                 b.detach().float().abs().max().clamp_min(1e-12))


def _slots(ad, seed: int):  # noqa: ANN001, ANN202
    """Native slots of a random prompt, perturbed (a mapped prefix is not a native one)."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(16, 97, (1, T), generator=g).to(ad.input_device)
    slots = ad.to_slots(ad.prefill(ids).cache)
    return {s: [None if x is None else x + 0.05 * torch.randn(x.shape, generator=g).to(x) for x in per]
            for s, per in slots.items() if s != "h"}


def _ranges(ad, monkeypatch: pytest.MonkeyPatch) -> list[int]:  # noqa: ANN001
    seen: list[int] = []
    real = ad._fold_range

    def spy(layer, qkv, a, b, skip, state):  # noqa: ANN001, ANN202
        seen.append(int(a.shape[1]))
        return real(layer, qkv, a, b, skip, state)

    monkeypatch.setattr(ad, "_fold_range", spy)
    return seen


def test_chunked_from_slots_equals_one_pass(ad, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    slots = _slots(ad, 1)
    seen = _ranges(ad, monkeypatch)
    monkeypatch.setattr(ad, "prefill_chunk", None)
    with torch.inference_mode():
        whole = ad.from_slots(slots, positions=torch.arange(T), dtype=ad.dtype, frozen=False)
    assert seen == [T] * len(ad.delta_layers)
    seen.clear()
    monkeypatch.setattr(ad, "prefill_chunk", CHUNK)
    with torch.inference_mode():
        parts = ad.from_slots(slots, positions=torch.arange(T), dtype=ad.dtype, frozen=False)
    assert seen == [8, 8, 8, 8, 5] * len(ad.delta_layers)
    for i in ad.delta_layers:
        assert torch.equal(parts.layers[i].conv_states[0], whole.layers[i].conv_states[0])
        assert _rel(parts.layers[i].recurrent_states[0], whole.layers[i].recurrent_states[0]) < 1e-4, i
    g = torch.Generator().manual_seed(2)
    nxt = torch.randint(16, 97, (1, 5), generator=g).to(ad.input_device)
    with torch.inference_mode():
        la, lb = (ad.forward(nxt, c, position_ids=torch.arange(T, T + 5)[None], logits_to_keep=5).logits
                  for c in (whole, parts))
    assert _rel(lb, la) < 1e-4


@pytest.mark.parametrize("chunk", [1, CHUNK, T + 5])
def test_grad_fold_is_chunked_and_matches_one_pass(ad, monkeypatch: pytest.MonkeyPatch, chunk: int) -> None:  # noqa: ANN001
    """Stage 2 bounds each differentiable fold range and preserves the one-pass state and input gradients."""
    slots = _slots(ad, 3)
    i = ad.delta_layers[0]
    values = [torch.cat([slots[s][i] for s in ("q_pre", "k_pre", "v_pre")], -1),
              slots["a"][i], slots["b"][i]]

    monkeypatch.setattr(ad, "prefill_chunk", None)
    whole_inputs = [x.detach().clone().requires_grad_(True) for x in values]
    whole = ad.fold(i, *whole_inputs)
    whole.square().sum().backward()

    seen = _ranges(ad, monkeypatch)
    monkeypatch.setattr(ad, "prefill_chunk", chunk)
    part_inputs = [x.detach().clone().requires_grad_(True) for x in values]
    parts = ad._fold_saving(i, *part_inputs)
    parts.square().sum().backward()

    expected = [min(chunk, T - s) for s in range(0, T, chunk)]
    assert seen == expected * 2                       # forward + the checkpoint's recompute
    assert _rel(parts, whole) < 1e-4
    for part, one in zip(part_inputs, whole_inputs, strict=True):
        assert part.grad is not None and one.grad is not None
        rtol = 1e-4 if part.is_cuda else 1e-5
        assert torch.allclose(part.grad, one.grad, rtol=rtol, atol=1e-7), _rel(part.grad, one.grad)


def test_fold_ranges_materializes_offloaded_linear_attention(ad, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    """Streamed folding enters the layer's offload hook even though it bypasses ``_fold_saving``."""
    slots = _slots(ad, 4)
    i = ad.delta_layers[0]
    qkv = torch.cat([slots[s][i] for s in ("q_pre", "k_pre", "v_pre")], -1)
    a, b = slots["a"][i], slots["b"][i]
    monkeypatch.setattr(ad, "prefill_chunk", CHUNK)
    with torch.no_grad():
        expected = ad._fold_ranges(i, qkv, a, b, 0, None)

    la = ad._layers()[i].linear_attn
    saved = {name: value.detach().clone() for name, value in la.state_dict().items()}

    class OffloadHook:
        calls = 0

        def pre_forward(self, module, *args):  # noqa: ANN001, ANN202
            self.calls += 1
            module.load_state_dict(saved, assign=True)
            return args, {}

        def post_forward(self, module, output):  # noqa: ANN001, ANN202
            module.to_empty(device="meta")

    hook = OffloadHook()
    la.to_empty(device="meta")
    monkeypatch.setattr(la, "_hf_hook", hook, raising=False)
    assert all(p.device.type == "meta" for p in la.parameters())

    with torch.no_grad():
        actual = ad._fold_ranges(i, qkv, a, b, 0, None)

    assert hook.calls == 1
    assert all(p.device.type == "meta" for p in la.parameters())
    la.load_state_dict(saved, assign=True)
    assert _rel(actual, expected) < 1e-6


def test_final_state_chains(ad) -> None:  # noqa: ANN001
    """final_state over a sequence = final_state over its tail from the state after its head (slow decays)."""
    g = torch.Generator().manual_seed(5)
    t, h, d = 150, 4, 16
    q, k, v = (torch.randn(1, t, h, d, generator=g).to(ad.input_device) for _ in range(3))
    gate = (-0.01 * F.softplus(torch.randn(1, t, h, generator=g))).to(ad.input_device)
    beta = torch.sigmoid(torch.randn(1, t, h, generator=g)).to(ad.input_device)
    with torch.no_grad():
        whole = gated_delta.final_state(q, k, v, gate, beta)
        state = None
        for s in range(0, t, 37):
            sl = slice(s, s + 37)
            state = gated_delta.final_state(q[:, sl], k[:, sl], v[:, sl], gate[:, sl], beta[:, sl], state)
    assert _rel(state, whole) < 1e-4
