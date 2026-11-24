"""Qwen35DecodeState (``kvt/models/qwen3_5_decode.py``) against HF's own forward-loop decode on a DynamicCache
(``Qwen35Adapter.prefill`` + one-token ``forward`` per step).

Tiny random hybrid (fp32; tests/models_qwen35/q35_tiny.py), teacher-forced on the reference's greedy tokens so every
step's logits are compared:

* ``fill`` of rows of different lengths (two of equal length share one forward), batched steps with an idle slot, a
  mid-flight refill, rows idling while another runs (their state must stay unchanged);
* the engine's drive: device feeds of the state's own draws, reserved slots, an all-idle step, a slot re-filled
  mid-stream from an inserted prefix, rows crossing a page boundary;
* document prefixes ``insert``ed from a native prefill and from ``from_slots`` (the mapped-arm path), tails filled
  after them; the refusals (a cut prefix, a shifted cache, a fill not at the slot's end);
* the engine on top (``PaddedEngine``): greedy generation with a shared document prefix, refills, stop ids and a
  follow-up request, sampled rows independent of the batch, ``next_logprobs`` (letters choice scoring), and (CUDA
  only) captured steps drawing the eager steps' tokens.

Real checkpoints (GPU; skips without CUDA or the pinned weights): rows of different lengths filled natively plus one
``from_slots`` prefix + tail, then free-running greedy decoding of all rows batched: identical tokens for 32 steps,
logits at bf16 noise; the letters path through the engine with native and rebuilt document prefixes; a sampled
generation smoke with its throughput. Prints ``Q35-DECODE {json}`` lines (run with ``-s``).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass

import pytest
import torch
from torch import Tensor

from kvt.config.load import load_model
from kvt.config.schema import Sampling
from kvt.engine.padded import PaddedEngine
from kvt.evals.arms import NativePrefix
from kvt.gen.base import GenRequest, GenResult
from kvt.models.base import ModelAdapter, NativeCache
from tests.models_qwen35.q35_tiny import tiny_adapter

REL = 5e-3 if torch.cuda.is_available() else 1e-4   # fla's Triton kernels (tf32 dots) on CUDA, exact torch on CPU
SAMPLED = Sampling(temperature=0.7, top_p=0.9, top_k=20)


@pytest.fixture(scope="module")
def ad(tmp_path_factory: pytest.TempPathFactory):  # noqa: ANN201
    return tiny_adapter(tmp_path_factory.mktemp("q35dec"))


def _ids(n: int, seed: int) -> Tensor:
    return torch.randint(16, 97, (n,), generator=torch.Generator().manual_seed(seed))


def _rel(a: Tensor, b: Tensor) -> float:
    a, b = a.float().cpu(), b.float().cpu()
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-12))


@torch.no_grad()
def _greedy(a: ModelAdapter, ids: Tensor, n: int, cache: NativeCache | None = None,
            start: int = 0) -> tuple[list[int], list[Tensor]]:
    """HF's own decode (the model's forward on a DynamicCache, its default attention): ``ids`` [T] prefilled (on
    ``cache`` holding ``start`` tokens, or a new one), then ``n - 1`` one-token forwards of the greedy tokens. Returns
    (n tokens, the n logits [V] fp32 CPU they were drawn from). Not ``adapter.forward``: its cuDNN-first SDPA
    (``sdpa_first``) is another attention kernel, a bf16-noise difference that the 4B amplifies to diverging tokens."""
    from transformers import DynamicCache

    dev = a.input_device
    cache = DynamicCache(config=a.model.config) if cache is None else cache

    def run(x: Tensor, at: int) -> Tensor:
        out = a.model(input_ids=x.to(dev), past_key_values=cache, use_cache=True, logits_to_keep=1,
                      position_ids=torch.arange(at, at + x.shape[1], device=dev)[None])
        return out.logits[0, -1].float().cpu()

    logits = [run(ids[None], start)]
    toks = [int(logits[-1].argmax())]
    for i in range(n - 1):
        logits.append(run(torch.tensor([[toks[-1]]]), start + len(ids) + i))
        toks.append(int(logits[-1].argmax()))
    return toks, logits


def _assert_greedy(got: list[int], ref: list[int], ref_logits: list[Tensor], tol: float, what: str) -> None:
    """Equal tokens, except that the sequences may part at a near-tie of the reference (then stop comparing)."""
    assert len(got) == len(ref), what
    for i, (g, r) in enumerate(zip(got, ref, strict=True)):
        if g != r:
            row = ref_logits[i]
            assert float(row[r] - row[g]) <= tol * float(row.abs().max()), f"{what}: step {i}: {got} vs {ref}"
            return


def _rebuilt(a: ModelAdapter, cache: NativeCache, n: int, shift: int = 0) -> NativeCache:
    """The cache rebuilt from its own slots (the mapped-arm path with an identity map)."""
    return a.from_slots(a.to_slots(cache), positions=torch.arange(n) + shift, dtype=a.dtype, frozen=False)


# ------------------------------------------------------------------------------------------------- tiny: state
def test_fill_and_steps_equal_native(ad) -> None:  # noqa: ANN001
    n = 10
    prompts = {0: _ids(30, 1), 1: _ids(9, 2), 3: _ids(17, 3), 4: _ids(17, 4)}   # 3 and 4: one fill forward
    late = _ids(12, 5)                                                           # slot 2, filled mid-flight
    refs = {s: _greedy(ad, p, n + 1) for s, p in prompts.items()} | {2: _greedy(ad, late, n + 1)}
    ds = ad.new_decode_state(5, 64)
    assert (ds.n_slots, ds.capacity) == (5, 64) and ds.lengths().tolist() == [0] * 5
    assert not ds.graphable or torch.device(ad.input_device).type == "cuda"
    pos: dict[int, int] = {}

    def check(slot: int, logits: Tensor) -> None:
        toks, ref = refs[slot]
        assert _rel(logits, ref[pos.get(slot, 0)]) < REL, f"slot {slot} step {pos.get(slot, 0)}"
        pos[slot] = pos.get(slot, 0) + 1

    for s, lg in zip(prompts, ds.fill(list(prompts), list(prompts.values())), strict=True):
        check(s, lg)
    assert ds.lengths().tolist() == [30, 9, 0, 17, 17]
    for t in range(n + 3):
        if t == 3:
            check(2, ds.fill([2], [late])[0])
        active = torch.tensor([s in pos and pos[s] < n for s in range(5)])
        if not active.any():
            break
        before = ds.lengths()
        feed = torch.tensor([refs[s][0][pos[s] - 1] if s in pos else 0 for s in range(5)])
        logits = ds.step(feed.to(ad.input_device), active.to(ad.input_device))
        assert logits.shape[0] == 5 and (ds.lengths() - before).tolist() == active.long().tolist()
        for s in range(5):
            if active[s]:
                check(s, logits[s])
    for s in (0, 2):   # one more step alone: slot 0 idled 3 steps while slot 2 ran, slot 2 is the late refill
        active = torch.tensor([i == s for i in range(5)])
        feed = torch.tensor([refs[s][0][n - 1]] * 5)
        check(s, ds.step(feed.to(ad.input_device), active)[s])
    ds.evict(1)
    assert int(ds.lengths()[1]) == 0
    with pytest.raises(NotImplementedError):
        ds.compile_step(lambda *a: None)


def test_inserted_prefixes_native_and_rebuilt(ad) -> None:  # noqa: ANN001
    doc, n = _ids(25, 6), 6
    tails = [_ids(5, 7), _ids(5, 8), _ids(8, 9)]
    native = ad.prefill(doc[None].to(ad.input_device)).cache
    rebuilt = _rebuilt(ad, native, 25)
    refs = [_greedy(ad, torch.cat([doc, t]), n) for t in tails]
    ds = ad.new_decode_state(4, 48)
    for slot, cache in ((0, native), (1, rebuilt), (2, native)):
        ds.insert(slot, cache, 25)
    assert ds.lengths().tolist() == [25, 25, 25, 0]
    first = ds.fill([0, 1, 2], tails, start=25)
    for j in range(3):
        assert _rel(first[j], refs[j][1][0]) < REL, f"row {j} first logits"
    active = torch.tensor([True, True, True, False])
    for i in range(1, n):
        feed = torch.tensor([refs[j][0][i - 1] for j in range(3)] + [0])
        logits = ds.step(feed.to(ad.input_device), active)
        for j in range(3):
            assert _rel(logits[j], refs[j][1][i]) < REL, f"row {j} step {i}"
    with pytest.raises(ValueError, match="whole"):
        ds.insert(3, native, 20)
    with pytest.raises(ValueError, match="positions"):
        ds.insert(3, _rebuilt(ad, native, 25, shift=3), 25)
    with pytest.raises(ValueError, match="grows at its end"):
        ds.fill([0], [tails[0]], start=25)


def test_attention_pages_cpu_write_and_decode_are_zero_copy() -> None:
    from kvt.models.paged import PAGE
    from kvt.models.qwen3_5_decode import _Call, _layer_classes

    call = _Call()
    rows = torch.tensor([0])
    page = torch.tensor([[1, 1]])
    off = torch.tensor([[0, 1]])
    call.set(rows, slice(0, 1), page, off, start=0, fresh=True)
    keys = torch.zeros(3, 2, PAGE, 3)
    values = torch.zeros_like(keys)
    layer = _layer_classes()[0](keys, values, torch.tensor([[1, 2]]), call)
    incoming_k = torch.arange(12, dtype=torch.float64).reshape(1, 2, 2, 3)
    incoming_v = incoming_k + 100

    out_k, out_v = layer.update(incoming_k, incoming_v)

    expected_k, expected_v = incoming_k.float(), incoming_v.float()
    assert torch.equal(out_k, expected_k) and torch.equal(out_v, expected_v)
    assert torch.equal(keys[1, :, :2], expected_k[0])
    assert torch.equal(values[1, :, :2], expected_v[0])

    call.set(rows, slice(0, 1), torch.tensor([[1]]), torch.tensor([[2]]), start=0, fresh=False, dest=rows)
    decoded_k, decoded_v = layer.update(expected_k[:, :, :1], expected_v[:, :, :1])
    assert decoded_k.data_ptr() == keys.data_ptr()
    assert decoded_v.data_ptr() == values.data_ptr()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="mixed CPU/CUDA cache placement requires CUDA")
def test_attention_pages_cpu_offload_keeps_storage_cpu_and_returns_cuda() -> None:
    from kvt.models.paged import PAGE
    from kvt.models.qwen3_5_decode import _Call, _layer_classes

    call = _Call()
    rows = torch.tensor([0])
    keys = torch.zeros(3, 2, PAGE, 3, dtype=torch.bfloat16)
    values = torch.zeros_like(keys)
    layer = _layer_classes()[0](keys, values, torch.tensor([[1, 2]]), call)

    first_k = torch.arange(12, dtype=torch.bfloat16, device="cuda").reshape(1, 2, 2, 3)
    first_v = first_k + 100
    call.set(rows, slice(0, 1), torch.tensor([[1, 1]]), torch.tensor([[0, 1]]), start=0, fresh=True)
    out_k, out_v = layer.update(first_k, first_v)
    assert out_k.device.type == out_v.device.type == "cuda"
    assert torch.equal(keys[1, :, :2], first_k.cpu()[0])
    assert torch.equal(values[1, :, :2], first_v.cpu()[0])

    next_k, next_v = first_k[:, :, :1] + 20, first_v[:, :, :1] + 20
    call.set(rows, slice(0, 1), torch.tensor([[1]]), torch.tensor([[2]]), start=2, fresh=False)
    joined_k, joined_v = layer.update(next_k, next_v)
    assert joined_k.device.type == joined_v.device.type == "cuda"
    assert torch.equal(joined_k, torch.cat([first_k, next_k], dim=2))
    assert torch.equal(joined_v, torch.cat([first_v, next_v], dim=2))

    call.set(rows, slice(0, 1), torch.tensor([[1]]), torch.tensor([[3]]), start=0, fresh=False, dest=rows)
    decoded_k, decoded_v = layer.update(next_k, next_v)
    assert decoded_k.device.type == decoded_v.device.type == "cuda"
    assert keys.device.type == values.device.type == "cpu"
    assert torch.equal(decoded_k.cpu(), keys) and torch.equal(decoded_v.cpu(), values)


def test_delta_slots_mixed_device_conv_update() -> None:
    if not torch.cuda.is_available():
        pytest.skip("mixed CPU/CUDA cache placement requires CUDA")

    from kvt.models.qwen3_5_decode import _Call, _layer_classes

    call = _Call()
    rows = torch.tensor([0])
    call.set(rows, slice(0, 1), rows[:, None], rows[:, None], start=4, fresh=False)
    conv = torch.arange(16, dtype=torch.float32, device="cuda").reshape(2, 2, 4)
    state = torch.zeros(2, 1, 2, 2, dtype=torch.float32, device="cuda")
    layer = _layer_classes()[1](conv.clone(), state, call)
    layer.begin()

    incoming = torch.tensor([[[20.0, 21.0], [22.0, 23.0]]])
    expected = torch.cat([conv[:1].cpu(), incoming], dim=-1)
    full = layer.update_conv_state(incoming)

    assert full.device.type == "cpu"
    assert torch.equal(full, expected)
    assert layer.conv_states[0].device.type == "cuda"
    assert torch.equal(layer.conv_states[0].cpu(), expected[..., -4:])
    recurrent = torch.arange(4, dtype=torch.float32).reshape(1, 1, 2, 2)
    layer.update_recurrent_state(recurrent)
    assert torch.equal(layer.conv[0].cpu(), expected[..., -4:][0])
    assert torch.equal(layer.state[0].cpu(), recurrent[0])


def test_delta_slots_cpu_decode_and_prefill_keep_existing_device_behavior() -> None:
    from kvt.models.qwen3_5_decode import _Call, _layer_classes

    call = _Call()
    rows = torch.tensor([0])
    conv = torch.arange(16, dtype=torch.float32).reshape(2, 2, 4)
    state = torch.arange(8, dtype=torch.float32).reshape(2, 1, 2, 2)
    layer = _layer_classes()[1](conv.clone(), state.clone(), call)

    # Prefill is not eagerly restaged by begin; update_conv_state continues to follow the projected input device.
    call.set(rows, slice(0, 1), rows[:, None], rows[:, None], start=4, fresh=False)
    layer.begin()
    assert layer.conv_states[0].device.type == "cpu"
    incoming = torch.tensor([[[20.0, 21.0], [22.0, 23.0]]])
    full = layer.update_conv_state(incoming)
    assert torch.equal(full, torch.cat([conv[:1], incoming], dim=-1))

    # Same-device decode still uses a detached active copy and writes its final value back to the canonical row.
    call.set(rows, slice(0, 1), rows[:, None], rows[:, None], start=0, fresh=False, dest=rows)
    layer.begin()
    active = layer.conv_states[0]
    assert active.device.type == "cpu" and active.data_ptr() != layer.conv.data_ptr()
    active.add_(100)
    layer.update_recurrent_state(layer.recurrent_states[0] + 10)
    assert torch.equal(layer.conv[0], conv[0] + 100)
    assert torch.equal(layer.state[0], state[0] + 10)


def test_delta_slots_cpu_offload_places_recurrent_state_for_kernel() -> None:
    if not torch.cuda.is_available():
        pytest.skip("mixed CPU/CUDA cache placement requires CUDA")

    from kvt.models.qwen3_5_decode import _Call, _layer_classes

    call = _Call()
    rows = torch.tensor([0])
    call.set(rows, slice(0, 1), rows[:, None], rows[:, None], start=4, fresh=False)
    conv = torch.arange(16, dtype=torch.bfloat16).reshape(2, 2, 4)
    state = torch.arange(8, dtype=torch.float32).reshape(2, 1, 2, 2)
    layer = _layer_classes()[1](conv.clone(), state.clone(), call)
    layer.begin()

    incoming = torch.tensor([[[20.0, 21.0], [22.0, 23.0]]], dtype=torch.bfloat16, device="cuda")
    full = layer.update_conv_state(incoming)

    assert full.device.type == "cuda"
    assert layer.recurrent_states[0].device.type == "cuda"
    assert layer.recurrent_states[0].dtype == torch.float32
    assert torch.equal(layer.recurrent_states[0].cpu(), state[:1])

    final = layer.recurrent_states[0] + 10
    layer.update_recurrent_state(final)
    assert layer.conv.device.type == "cpu" and layer.state.device.type == "cpu"
    assert torch.equal(layer.state[0], final[0].cpu())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="mixed CPU/CUDA cache placement requires CUDA")
def test_delta_slots_cpu_offload_stages_one_token_decode_conv_state_on_cuda() -> None:
    from kvt.models.qwen3_5_decode import _Call, _layer_classes

    call = _Call()
    rows = torch.tensor([0])
    call.set(rows, slice(0, 1), rows[:, None], rows[:, None], start=0, fresh=False, dest=rows)
    conv = torch.arange(16, dtype=torch.bfloat16).reshape(2, 2, 4)
    state = torch.arange(8, dtype=torch.float32).reshape(2, 1, 2, 2)
    layer = _layer_classes()[1](conv.clone(), state.clone(), call, torch.device("cuda"))

    layer.begin()

    # These are the two states HF reads directly on its one-token path. The recurrent state is forwarded as FLA's
    # initial_state and becomes the Triton kernel's h0 pointer.
    active = layer.conv_states[0]
    recurrent = layer.recurrent_states[0]
    assert active.device.type == recurrent.device.type == "cuda"
    assert layer.conv.device.type == layer.state.device.type == "cpu"
    assert torch.equal(active.cpu(), conv[:1])
    assert torch.equal(recurrent.cpu(), state[:1])

    active.add_(10)
    final = recurrent + 20
    layer.update_recurrent_state(final)
    assert layer.conv.device.type == layer.state.device.type == "cpu"
    assert torch.equal(layer.conv[0], conv[0] + 10)
    assert torch.equal(layer.state[0], state[0] + 20)


def test_decode_attention_without_mask_equals_masked() -> None:
    from transformers.integrations.sdpa_attention import repeat_kv

    from kvt.models.gqa import _causal_attention

    gen = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(3, h, n, 32, generator=gen) for h, n in ((8, 1), (2, 41), (2, 41)))
    module = torch.nn.Module()
    full = torch.ones(3, 1, 1, 41, dtype=torch.bool)
    fast = _causal_attention(module, q, k, v, None, scaling=0.3)[0]
    masked = _causal_attention(module, q, k, v, full, scaling=0.3)[0]
    ref = torch.nn.functional.scaled_dot_product_attention(q, repeat_kv(k, 4), repeat_kv(v, 4), scale=0.3)
    assert fast.shape == (3, 1, 8, 32)
    assert _rel(fast, masked) < 1e-6 and _rel(fast, ref.transpose(1, 2)) < 1e-6


def test_engine_driven_steps_cross_pages(ad) -> None:  # noqa: ANN001
    """The engine's drive: device feeds of the state's own greedy draws, reserved slots, an all-idle step (the graph
    warm-up), a slot freed and re-filled mid-stream from an inserted prefix, rows crossing a page boundary."""
    from kvt.models.paged import PAGE

    n = 24
    prompts = {0: _ids(PAGE - 8, 70), 1: _ids(5, 71), 2: _ids(40, 72)}   # slot 0 crosses its first page
    doc, tail = _ids(PAGE + 3, 73), _ids(4, 74)                          # slot 1's second request, from step 9
    refs = {s: _greedy(ad, p, n) for s, p in prompts.items()}
    late = _greedy(ad, torch.cat([doc, tail]), n - 9)
    dev = ad.input_device
    ds = ad.new_decode_state(4, 2 * PAGE + 32)
    first = ds.fill(list(prompts), list(prompts.values()))
    got = {s: [int(x.argmax())] for s, x in zip(prompts, first, strict=True)}
    active = torch.tensor([True, True, True, False], device=dev)
    feed = torch.tensor([got[0][0], got[1][0], got[2][0], 0], device=dev)
    for t in range(1, n):
        if t == 9:   # slot 1 finished early: evict it, start the document request there
            ds.evict(1)
            ds.insert(1, ad.prefill(doc[None].to(dev)).cache, len(doc))
            lg = ds.fill([1], [tail], start=len(doc))[0]
            refs[1] = late
            got[1] = [int(lg.argmax())]
            feed[1] = got[1][0]
        if t == 5:   # nothing active: nothing changes
            before = ds.lengths()
            ds.step(torch.zeros(4, dtype=torch.long, device=dev), torch.zeros(4, dtype=torch.bool, device=dev))
            assert torch.equal(ds.lengths(), before)
        for s in range(3):
            assert ds.reserve(s, int(ds.lengths()[s]) + 1)
        logits = ds.step(feed, active)
        feed = torch.where(active, logits.argmax(-1), feed)
        for s in range(3):
            if len(got[s]) < len(refs[s][0]):
                got[s].append(int(feed[s]))
    assert int(ds.lengths()[0]) > PAGE and int(ds.lengths()[1]) > PAGE
    for s in range(3):
        _assert_greedy(got[s], refs[s][0], refs[s][1], REL, f"slot {s}")
    assert not ds.reserve(0, ds.capacity + 1)


def test_decode_bytes_size_the_state(ad) -> None:  # noqa: ANN001
    from kvt.engine.padded import plan_buckets
    from kvt.models.paged import PAGE

    per_token, per_slot = ad.decode_bytes()
    ds = ad.new_decode_state(3, 20)
    held = sum(t.numel() * t.element_size() for layer in ds._layers
               for t in ((layer.keys, layer.values) if hasattr(layer, "keys") else (layer.conv, layer.state)))
    row = per_slot - PAGE * per_token   # one row's DeltaNet conv + S
    assert held == (1 + 3 * ds.width) * PAGE * per_token + 4 * row   # + the scratch page and the scratch row
    assert held <= 3 * (per_token * (20 + 1) + per_slot) + PAGE * per_token + row
    assert per_token < ad.cache.bytes_per_token()          # the capture slots are not decode storage
    reqs = [_req(f"r{j}", _ids(10, j), 10) for j in range(64)]
    budget = 5 * (per_token * 1024 + per_slot)
    assert plan_buckets(reqs, bytes_per_token=per_token, slot_bytes=per_slot, budget_bytes=budget,
                        slots=None)[0].slots == 5


# ------------------------------------------------------------------------------------------------- tiny: engine
@dataclass
class _Rebuilt:
    """A document prefix rebuilt through the slots on the receiver (the MappedPrefix path, identity map)."""

    key: str
    ids: tuple[int, ...]

    @property
    def length(self) -> int:
        return len(self.ids)

    def build(self, receiver: ModelAdapter, chunk: int | None = None) -> NativeCache:
        with torch.inference_mode():
            cache = receiver.prefill(torch.tensor([self.ids], device=receiver.input_device)).cache
            return _rebuilt(receiver, cache, self.length)

    def build_bytes(self, receiver: ModelAdapter) -> dict[torch.device, int]:
        """Prefix protocol (``kvt.engine.padded.kv_budget_bytes``): nothing beyond the receiver's own cache."""
        return {}


def _req(rid: str, prompt: Tensor, max_new: int, *, prefix: object = None, sampling: Sampling | None = None,
         seed: int = 0, stop: frozenset[int] = frozenset()) -> GenRequest:
    return GenRequest(row_id=rid, prompt_ids=tuple(int(t) for t in prompt), messages=None, thinking=False,
                      max_new=max_new, sampling=sampling, seed=seed, stop_ids=stop, prefix=prefix)   # type: ignore[arg-type]


def _generate(a: ModelAdapter, reqs: list[GenRequest], slots: int, follow=None) -> dict[str, GenResult]:  # noqa: ANN001
    out: dict[str, GenResult] = {}

    def sink(r: GenResult) -> list[GenRequest]:
        out[r.row_id] = r
        return follow(r) if follow is not None else []

    PaddedEngine(a, loop=None, slots=slots, cuda_graphs=False).generate(reqs, sink, done=frozenset())
    return out


def test_engine_generate(ad) -> None:  # noqa: ANN001
    n, doc = 8, _ids(25, 10)
    prefix = NativePrefix(key="doc", ids=tuple(int(t) for t in doc))
    qs = {f"q{j}": torch.cat([doc, _ids(k, 20 + j)]) for j, k in enumerate((4, 6, 6))}
    plain = {f"p{j}": _ids(k, 30 + j) for j, k in enumerate((7, 13, 21, 13))}
    refs = {rid: _greedy(ad, p, n) for rid, p in (qs | plain).items()}
    stop = refs["p1"][0][2]   # p1 stops at its third token (kept)
    reqs = ([_req(rid, p, n, prefix=prefix) for rid, p in qs.items()]
            + [_req(rid, p, n, stop=frozenset({stop}) if rid == "p1" else frozenset()) for rid, p in plain.items()])
    retry = _req("p0|retry", plain["p0"], 12, sampling=SAMPLED, seed=7)
    out = _generate(ad, reqs, 3, follow=lambda r: [retry] if r.row_id == "p0" else [])
    assert sorted(out) == sorted([*refs, "p0|retry"])
    for rid, (toks, logits) in refs.items():
        if rid == "p1":
            cut = toks.index(stop) + 1
            assert list(out[rid].ids) == toks[:cut] and out[rid].finish == "stop"
        else:
            _assert_greedy(list(out[rid].ids), toks, logits, REL, rid)
            assert out[rid].finish == "length"
    # a sampled row depends on its seed and logits only: alone in a 1-slot engine it draws the same tokens
    alone = _generate(ad, [retry], 1)
    assert out["p0|retry"].ids == alone["p0|retry"].ids and len(alone["p0|retry"].ids) == 12


def test_engine_next_logprobs(ad) -> None:  # noqa: ANN001
    doc = _ids(25, 11)
    letters = [3, 5, 7, 11]
    prefixes = {"native": NativePrefix(key="n", ids=tuple(int(t) for t in doc)),
                "rebuilt": _Rebuilt(key="r", ids=tuple(int(t) for t in doc))}
    full = {f"{k}{j}": torch.cat([doc, _ids(m, 40 + j)]) for k in prefixes for j, m in enumerate((3, 9, 9))}
    reqs = [_req(rid, p, 1, prefix=prefixes["native" if rid.startswith("native") else "rebuilt"])
            for rid, p in full.items()] + [_req("plain", _ids(14, 50), 1)]
    full["plain"] = _ids(14, 50)
    got: dict[str, Tensor] = {}
    with torch.inference_mode():
        PaddedEngine(ad, loop=None, slots=4, cuda_graphs=False).next_logprobs(
            reqs, lambda r: letters, lambda r, lp: got.__setitem__(r.row_id, lp))
        for rid, p in full.items():
            want = _greedy(ad, p, 1)[1][0].log_softmax(-1)[letters]
            assert float((got[rid] - want).abs().max()) < REL * 10, rid


def test_engine_cuda_graphs_equal_eager(ad) -> None:  # noqa: ANN001
    if torch.device(ad.input_device).type != "cuda":
        pytest.skip("needs CUDA")
    reqs = [_req(f"r{j}", _ids(k, 80 + j), 12 + 3 * j, sampling=SAMPLED if j % 2 else None, seed=j)
            for j, k in enumerate((7, 30, 140, 3, 60))]
    runs = {}
    for graphs in (False, True):
        out: dict[str, GenResult] = {}
        eng = PaddedEngine(ad, loop=None, slots=3, cuda_graphs=graphs)
        eng.generate(reqs, lambda r: out.__setitem__(r.row_id, r) or [], done=frozenset())   # noqa: B023
        runs[graphs] = ({k: r.ids for k, r in out.items()}, eng.stats["graphs"])
    assert runs[False][1] == 0 and runs[True][1] >= 1
    assert runs[True][0] == runs[False][0]


# ------------------------------------------------------------------------------------------------- real weights
MODELS = ("qwen3.5-0.8b", "qwen3.5-4b")
STEPS, EXACT = 40, 32


@pytest.fixture(scope="module", params=MODELS)
def real(request: pytest.FixtureRequest):  # noqa: ANN201
    from kvt.config.schema import SpeedConfig
    from kvt.models import registry
    from kvt.models.base import Placement

    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    spec = load_model(request.param)
    try:
        registry.hf_config(spec, local_files_only=True)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"{spec.name} not in the local HF cache: {e}")
    a = registry.load(spec, Placement(("cuda:0",)), speed=SpeedConfig())
    yield a
    del a
    torch.cuda.empty_cache()


def _readme_ids(a: ModelAdapter, n: int) -> Tensor:
    """``n`` ids of the model's pinned README.md (real prose, tables and code)."""
    from huggingface_hub import hf_hub_download

    from kvt import paths
    from kvt.models import chat

    path = hf_hub_download(a.spec.hf_id, "README.md", revision=a.spec.revision, local_files_only=True,
                           cache_dir=str(paths.weights_cache(a.spec.hf_cache)))
    with open(path, encoding="utf-8") as f:
        ids = chat.raw_ids(a.spec, a.tok, f.read())
    if len(ids) < n:
        pytest.skip(f"README has {len(ids)} tokens < {n}")
    return torch.tensor(ids[:n])


def test_real_greedy_equals_hf(real) -> None:  # noqa: ANN001
    a = real
    ids = _readme_ids(a, 3040)
    prompts = [ids[0:1200], ids[1200:1900], ids[1900:2201]]
    doc, tail = ids[2300:3000], ids[3000:3040]
    refs = [_greedy(a, p, STEPS) for p in prompts]
    with torch.inference_mode():
        rebuilt = _rebuilt(a, a.prefill(doc[None].to(a.input_device)).cache, len(doc))
        refs.append(_greedy(a, tail, STEPS, cache=a.clone_cache(rebuilt), start=len(doc)))
        noise = a.prefill(prompts[1][None].to(a.input_device)).logits[0, -1].float().cpu()   # cuDNN-first SDPA
        ds = a.new_decode_state(4, 1200 + STEPS + 8)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        first = list(ds.fill([0, 1, 2], prompts))
        ds.insert(3, rebuilt, len(doc))
        first.append(ds.extend(3, tail))
        toks = [[int(x.argmax())] for x in first]
        logits = [[x.float().cpu()] for x in first]
        active = torch.ones(4, dtype=torch.bool)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        for _ in range(STEPS - 1):
            out = ds.step(torch.tensor([t[-1] for t in toks], device=a.input_device), active)
            for j in range(4):
                logits[j].append(out[j].float().cpu())
                toks[j].append(int(out[j].argmax()))
        torch.cuda.synchronize()
        t2 = time.perf_counter()
    agree = [next((i for i, (x, y) in enumerate(zip(t, r[0], strict=True)) if x != y), STEPS)
             for t, r in zip(toks, refs, strict=True)]
    diff = [max(float((g - w).abs().max()) for g, w in zip(lg[:k], r[1][:k], strict=True))
            for lg, r, k in zip(logits, refs, [max(1, x) for x in agree], strict=True)]
    top = [max(float((g - w)[w.topk(20).indices].abs().max()) for g, w in zip(lg[:k], r[1][:k], strict=True))
           for lg, r, k in zip(logits, refs, [max(1, x) for x in agree], strict=True)]
    res = {"model": a.spec.name, "rows": [len(p) for p in prompts] + [f"{len(doc)}+{len(tail)}"],
           "first_divergence": agree, "logits_maxabs": diff, "top20_logits_maxabs": top,
           "logits_scale": float(refs[0][1][0].abs().max()),
           "adapter_prefill_vs_hf": float((noise - refs[1][1][0]).abs().max()),
           "fill_s": round(t1 - t0, 3), "step_ms": round(1000 * (t2 - t1) / (STEPS - 1), 1)}
    print("Q35-DECODE " + json.dumps(res))
    assert min(agree) >= EXACT, res
    # bf16 noise of the masked SDPA kernel (rows of different lengths) vs HF's unmasked one-row kernel: with the same
    # kernel the steps are bitwise HF's (scratchpads/qwen35/decode/dbg_steps.py); the 4B amplifies it to ~2-4 logits
    assert max(top) < 0.2 * res["logits_scale"], res


def test_real_engine_letters_and_sampling(real) -> None:  # noqa: ANN001
    a = real
    ids = _readme_ids(a, 2400)
    doc = tuple(int(t) for t in ids[:2000])
    questions = [ids[2000 + 40 * j:2040 + 40 * j] for j in range(4)]
    letters = [int(t) for t in a.tok.convert_tokens_to_ids(["A", "B", "C", "D"])]
    prefixes = {"native": NativePrefix(key="n", ids=doc), "rebuilt": _Rebuilt(key="r", ids=doc)}
    reqs = [_req(f"{k}{j}", torch.tensor(doc + tuple(int(t) for t in q)), 1, prefix=p)
            for k, p in prefixes.items() for j, q in enumerate(questions)]
    got: dict[str, Tensor] = {}
    with torch.inference_mode():
        PaddedEngine(a, loop=None, slots="auto", cuda_graphs=False).next_logprobs(
            reqs, lambda r: letters, lambda r, lp: got.__setitem__(r.row_id, lp))
        want = {r.row_id: _greedy(a, torch.tensor(r.prompt_ids), 1)[1][0].log_softmax(-1)[letters] for r in reqs}
    err = max(float((got[k] - w).abs().max()) for k, w in want.items())
    p_err = max(float((got[k].exp() - w.exp()).abs().max()) for k, w in want.items())
    agree = sum(int(got[k].argmax()) == int(w.argmax()) for k, w in want.items())
    # sampled generation smoke (the answers path): 32 rows of 128 tokens, stop on <|im_end|>
    stop = frozenset({int(a.tok.convert_tokens_to_ids("<|im_end|>"))})
    gen = [_req(f"s{j}", ids[64 * j:64 * j + 200], 128, sampling=SAMPLED, seed=j, stop=stop) for j in range(32)]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = _generate(a, gen, 32)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    res = {"model": a.spec.name, "letters_logp_maxabs": err, "letters_p_maxabs": p_err,
           "letters_argmax_agree": f"{agree}/{len(want)}",
           "gen_rows": len(out), "gen_tokens": sum(r.gen_tokens for r in out.values()),
           "gen_tok_per_s": round(sum(r.gen_tokens for r in out.values()) / dt, 1)}
    print("Q35-DECODE " + json.dumps(res))
    # README text: the letters are improbable tokens (log-p ~ -20), where bf16 noise moves log-p by whole units and
    # their argmax; the probabilities are what choice scoring reads
    assert p_err < 0.02, res
    assert len(out) == 32 and all(r.finish in ("stop", "length") for r in out.values())
