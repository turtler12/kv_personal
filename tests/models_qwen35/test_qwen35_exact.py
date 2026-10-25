"""Exactness gate of Qwen35Adapter on the REAL checkpoints (GPU; skips without CUDA or the pinned weights in the
local HF cache): native prefill of a real 3072-token text (the model's own pinned README) -> ``to_slots`` (stride 1)
-> ``from_slots`` vs the native cache: attention V bitwise, K after the RoPE strip / re-apply round trip within bf16
rounding, DeltaNet conv states bitwise, S (float32) to a tiny relative error; then the first-step logits and the next
16 greedy tokens of a continuation from both caches (identical tokens, logits at bf16 noise; the reported reference
is the same text run natively as row 0 of a batch of 3), and a frozen prefix's multi-token logits equal to the plain
one's. Prints one ``Q35-EXACT {json}`` line per model (run with ``-s``)."""

from __future__ import annotations

import json
import time

import pytest
import torch

from kvt.config.load import load_model
from kvt.config.schema import SpeedConfig
from kvt.models import registry
from kvt.models.base import Placement

MODELS = ("qwen3.5-4b", "qwen3.5-0.8b")
PREFIX = 3072
STEPS = 16


@pytest.fixture(scope="module", params=MODELS)
def adapter(request: pytest.FixtureRequest):  # noqa: ANN201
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


def _text_ids(a) -> torch.Tensor:  # noqa: ANN001
    """PREFIX + 1 ids of the model's pinned README.md (real English prose, tables and code)."""
    from huggingface_hub import hf_hub_download

    from kvt import paths
    from kvt.models import chat

    path = hf_hub_download(a.spec.hf_id, "README.md", revision=a.spec.revision, local_files_only=True,
                           cache_dir=str(paths.weights_cache(a.spec.hf_cache)))
    with open(path, encoding="utf-8") as f:
        ids = chat.raw_ids(a.spec, a.tok, f.read())
    if len(ids) < PREFIX + 1:
        pytest.skip(f"README has {len(ids)} tokens < {PREFIX + 1}")
    return torch.tensor([ids[: PREFIX + 1]])


@torch.inference_mode()
def _greedy(a, cache, first: torch.Tensor, start: int) -> tuple[torch.Tensor, list[int]]:  # noqa: ANN001
    ids, toks, logits0 = first.to(a.input_device), [], None
    for i in range(STEPS):
        lg = a.forward(ids, cache, position_ids=torch.tensor([[start + i]])).logits[0, -1].float()
        logits0 = lg if logits0 is None else logits0
        toks.append(int(lg.argmax()))
        ids = torch.tensor([[toks[-1]]], device=a.input_device)
    return logits0, toks


def test_rebuilt_cache_equals_native(adapter) -> None:  # noqa: ANN001
    a = adapter
    ids = _text_ids(a)
    pos = torch.arange(PREFIX)
    with torch.inference_mode():
        native = a.prefill(ids[:, :PREFIX].to(a.input_device)).cache
        slots = a.to_slots(native)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        rebuilt = a.from_slots(slots, positions=pos, dtype=a.dtype, frozen=False)
        torch.cuda.synchronize()
        from_s = time.perf_counter() - t0
    k_rel, v_eq, conv_eq, s_rel, s_max = [], [], [], [], []
    for i in a.attn_layers:
        kn, kr = native.layers[i].keys.float(), rebuilt.layers[i].keys.float()
        k_rel.append(float((kn - kr).abs().max() / kn.abs().max()))
        v_eq.append(torch.equal(native.layers[i].values, rebuilt.layers[i].values))
    for i in a.delta_layers:
        conv_eq.append(torch.equal(native.layers[i].conv_states[0], rebuilt.layers[i].conv_states[0]))
        sn, sr = native.layers[i].recurrent_states[0], rebuilt.layers[i].recurrent_states[0]
        assert sr.dtype == torch.float32
        s_rel.append(float((sn - sr).norm() / sn.norm()))
        s_max.append(float((sn - sr).abs().max()))
    # frozen prefix (no grad here): a multi-token continuation equals the plain cache's
    cont = ids[:, PREFIX:].to(a.input_device)
    with torch.inference_mode():
        frozen = a.from_slots(slots, positions=pos, dtype=a.dtype, frozen=True)
        tail = torch.cat([cont, cont], dim=1)
        tpos = torch.arange(PREFIX, PREFIX + 2)[None]
        lf = a.forward(tail, frozen, position_ids=tpos, logits_to_keep=2).logits.float()
        lp = a.forward(tail, a.clone_cache(rebuilt), position_ids=tpos, logits_to_keep=2).logits.float()
    with torch.inference_mode():   # bf16 noise reference: the same prefix, natively, as row 0 of a batch of 3
        lc = a.prefill(ids[:, :PREFIX + 1].expand(3, -1).to(a.input_device)).logits[0, -1].float()
    la, ta = _greedy(a, native, cont, PREFIX)
    lb, tb = _greedy(a, rebuilt, cont, PREFIX)
    res = {"model": a.spec.name, "prefix": PREFIX, "k_rel_maxabs": max(k_rel), "v_bitwise": all(v_eq),
           "conv_bitwise": all(conv_eq), "S_rel_fro_max": max(s_rel), "S_maxabs": max(s_max),
           "logits0_maxabs": float((la - lb).abs().max()), "logits0_scale": float(la.abs().max()),
           "batch3_native_logits0_maxabs": float((la - lc).abs().max()),
           "argmax0_equal": int(la.argmax()) == int(lb.argmax()), "greedy_equal": ta == tb,
           "greedy_agree": sum(x == y for x, y in zip(ta, tb, strict=True)), "frozen_vs_plain_maxabs":
           float((lf - lp).abs().max()), "from_slots_s": round(from_s, 3)}
    print("Q35-EXACT " + json.dumps(res))
    assert res["v_bitwise"] and res["conv_bitwise"]
    assert res["k_rel_maxabs"] < 1e-2          # one bf16 rounding of the stripped key, then the bf16 re-rotation
    assert res["S_rel_fro_max"] < 1e-5
    assert res["greedy_equal"] and res["argmax0_equal"]
    assert res["logits0_maxabs"] < 0.05 * res["logits0_scale"]
    assert res["frozen_vs_plain_maxabs"] == 0.0
