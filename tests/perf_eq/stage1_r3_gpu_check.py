"""GPU check for stage-1 round 3 (run on a GPU pod with podtest.sh; not a pytest file). Prints JSON lines.

``fuse`` (``kvt.models.fuse``): per model, RoPE-free slots (stride 1) and the last 64 logits of 4k tokens of real
text with the fused element-wise ops vs the same model eager (``torch.compiler.set_stance("force_eager")``), each
against the model in float32 (eager, math / efficient attention). Fused must be no further from float32 than eager
(bf16 noise). Then the ``doc_slots`` seconds of a 32k doc (stride 16), eager vs fused, on the Qwen3 pair models.
``grad``: a train-mode receiver forward over a grad-carrying frozen prefix (the stage-2 path): prefix gradients
fused vs eager vs float32. ``mla``: GLM-4.7-Flash fused vs eager. ``save``: the durable stats write on the critical path,
synchronous vs background, and a cached load with and without the file read beforehand.
"""

from __future__ import annotations

import glob
import json
import os
import sys
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from kvt.config.load import load_models, load_pair
from kvt.config.schema import SpeedConfig
from kvt.models import registry
from kvt.models.base import Placement
from kvt.stats.capture import doc_slots

REF_ORDER = [SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]


def out(**kw: object) -> None:
    print(json.dumps(kw), flush=True)


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).norm() / b.double().norm())


def timed(fn, reps: int = 2) -> float:  # noqa: ANN001
    fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return round((time.perf_counter() - t0) / reps, 4)


def once(fn) -> float:  # noqa: ANN001
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    return round(time.perf_counter() - t0, 4)


def text_ids(tok, n: int) -> torch.Tensor:  # noqa: ANN001
    """``n`` tokens of real text: the transformers modeling sources installed on this machine."""
    import transformers

    ids: list[int] = []
    for f in sorted(glob.glob(f"{os.path.dirname(transformers.__file__)}/models/*/modeling_*.py")):
        ids += tok.encode(open(f).read(), add_special_tokens=False)
        if len(ids) >= n:
            break
    return torch.tensor([ids[:n]], dtype=torch.long)


def slots_logits(a, ids: torch.Tensor, stride: int = 1, order=None) -> tuple[dict, torch.Tensor]:  # noqa: ANN001
    from contextlib import nullcontext

    with torch.no_grad(), (sdpa_kernel(order, set_priority=True) if order else nullcontext()):
        o = a.prefill(ids.to(a.input_device), logits_to_keep=64)
        return a.to_slots(o.cache, stride=stride), o.logits.float()


def eager():  # noqa: ANN201
    return torch.compiler.set_stance("force_eager")


def fuse_check(names: list[str], time_names: set[str]) -> None:
    models = load_models()
    for name in names:
        spec = models[name]
        a = registry.load(spec, Placement(("cuda:0",)), speed=SpeedConfig())
        ids = text_ids(a.tok, 4096)
        t_first = once(lambda a=a, ids=ids: slots_logits(a, ids))       # the process's first fused forward: compiles
        out(check="fuse_first_call", model=name, tokens=4096, s=t_first)
        fused = slots_logits(a, ids)
        with eager():
            plain = slots_logits(a, ids)
        if name in time_names:
            ids32 = text_ids(a.tok, 32768)
            t_f = timed(lambda a=a, ids32=ids32: doc_slots(a, ids32, stride=16))
            with eager():
                t_e = timed(lambda a=a, ids32=ids32: doc_slots(a, ids32, stride=16))
            out(check="fuse_time", model=name, tokens=32768, eager_s=t_e, fused_s=t_f)
        a.model.float()
        with eager():
            ref = slots_logits(a, ids, order=REF_ORDER)
        res = {}
        for lab, (s, lg) in (("eager", plain), ("fused", fused)):
            res[lab] = {"logits_rel": rel(lg, ref[1]),
                        **{f"{sl}_rel": sum(rel(x, y) for x, y in zip(s[sl], ref[0][sl], strict=True)) / len(s[sl])
                           for sl in s}}
        res["fused_vs_eager_k"] = max(rel(x, y) for x, y in zip(fused[0]["k" if "k" in fused[0] else "latent"],
                                                                plain[0]["k" if "k" in plain[0] else "latent"],
                                                                strict=True))
        out(check="fuse", model=name, tokens=4096, **res)
        del a, fused, plain, ref
        torch.cuda.empty_cache()


def mla_check(name: str = "glm4.7-flash") -> None:
    """GLM-4.7-Flash (MLA + MoE; too big for a float32 copy): slots and logits of 2k tokens fused vs eager, against the
    bf16 floor of the same eager prefill in 512-token chunks (MoE routing amplifies any rounding change), and the
    ``doc_slots`` seconds of an 8k doc both ways."""
    a = registry.load(load_models()[name], Placement(("cuda:0",)), speed=SpeedConfig())
    ids = text_ids(a.tok, 2048)
    fused = slots_logits(a, ids)
    with eager():
        plain = slots_logits(a, ids)
    chunk, a.prefill_chunk = a.prefill_chunk, 512    # the bf16 floor: eager, the same prefill in 512-token chunks
    with eager():
        floor = slots_logits(a, ids)
    a.prefill_chunk = chunk
    out(check="mla_floor", model=name, eager_chunked_vs_eager_whole=True, logits_rel=rel(floor[1], plain[1]),
        **{f"{sl}_rel_max": max(rel(x, y) for x, y in zip(floor[0][sl], plain[0][sl], strict=True)
                                if x is not None) for sl in floor[0]})
    ids8 = text_ids(a.tok, 8192)
    t_f = timed(lambda: doc_slots(a, ids8, stride=16))
    with eager():
        t_e = timed(lambda: doc_slots(a, ids8, stride=16))
    out(check="mla", model=name, logits_rel=rel(fused[1], plain[1]),
        argmax_agree=float((fused[1].argmax(-1) == plain[1].argmax(-1)).float().mean()),
        **{f"{sl}_rel_max": max(rel(x, y) for x, y in zip(fused[0][sl], plain[0][sl], strict=True)
                                if x is not None) for sl in fused[0]},
        doc_slots_8k={"eager_s": t_e, "fused_s": t_f})


def grad_check(name: str) -> None:
    """d loss / d prefix slots through a train-mode receiver (stage 2's path), fused vs eager vs float32."""
    spec = load_models()[name]
    a = registry.load(spec, Placement(("cuda:0",)), train=True, speed=SpeedConfig())
    ids = text_ids(a.tok, 2048)
    with torch.no_grad():
        slots = a.to_slots(a.prefill(ids[:, :1536].to(a.input_device)).cache)

    def grads(dtype: torch.dtype) -> tuple[torch.Tensor, list[torch.Tensor]]:
        leaf = {s: [t.detach().float().requires_grad_(True) for t in per] for s, per in slots.items()}
        cache = a.from_slots(leaf, positions=torch.arange(1536), dtype=dtype, frozen=True)
        cont = ids[:, 1536:].to(a.input_device)
        lg = a.forward(cont, cache, position_ids=torch.arange(1536, 2048), logits_to_keep=512).logits.float()
        loss = torch.nn.functional.cross_entropy(lg[0, :-1], cont[0, 1:])
        loss.backward()
        return loss.detach(), [t.grad for per in leaf.values() for t in per]

    l_f, g_f = grads(a.dtype)
    with eager():
        l_e, g_e = grads(a.dtype)
    a.model.float()
    with eager(), sdpa_kernel(REF_ORDER, set_priority=True):
        l_r, g_r = grads(torch.float32)
    out(check="grad", model=name, loss={"fused": float(l_f), "eager": float(l_e), "fp32": float(l_r)},
        grad_rel={"fused": sum(rel(x, y) for x, y in zip(g_f, g_r, strict=True)) / len(g_r),
                  "eager": sum(rel(x, y) for x, y in zip(g_e, g_r, strict=True)) / len(g_r)})


def save_check(pair) -> None:  # noqa: ANN001
    """The durable stats write at the canonical pair's geometry (zero sums, same bytes): seconds on the critical path
    for the old synchronous ``save_moments`` vs the background write (pinned snapshot: first allocation and a reused
    buffer), and a cached load from the path vs from bytes read beforehand (what ``kvt.fit.moments`` overlaps with
    the model load)."""
    import tempfile
    from pathlib import Path

    from kvt.config.load import load_globals
    from kvt.models.base import feature_groups, routing
    from kvt.models.registry import adapter_class, cache_spec
    from kvt.stats import capture
    from kvt.stats.moments import MomentAccumulator, load_moments, save_moments, with_tensors
    from kvt.store import atomic

    models = load_models()
    src, tgt = models[pair.source], models[pair.receiver]
    sc, tc = cache_spec(src), cache_spec(tgt)
    route = routing(adapter_class(src.adapter), adapter_class(tgt.adapter), sc, tc)
    acc = MomentAccumulator(feature_groups(route, sc), route, tc, target_cov=False, device=torch.device("cuda"))
    m = acc.result(docs_sha="x", stride=16, n_docs=1)
    kw = dict(source=src, receiver=tgt, context_len=32768, slot_schemes={"source": "s", "receiver": "s"},
              rules=load_globals(), tgt=tc)
    path = Path(tempfile.mkdtemp(dir=os.environ["KVT_HOT"])) / "moments.safetensors"
    t_sync = once(lambda: save_moments(path, m, **kw))
    gib = path.stat().st_size / 2**30
    snap: dict = {}
    t_first = once(lambda: snap.update(capture._snapshot(acc.state()[0], None)))
    t_reuse = once(lambda: capture._snapshot(acc.state()[0], snap))
    t_bg = once(lambda: capture.write_behind(lambda: save_moments(path, with_tensors(m, snap), **kw)))
    t0 = time.perf_counter()
    capture.join_writes()
    t_write = round(time.perf_counter() - t0, 2)
    t_load = once(lambda: load_moments(path, device="cuda"))
    data = atomic.read_bytes(path)
    t_parse = once(lambda: load_moments(path, device="cuda", data=data))
    out(check="save", gib=round(gib, 2), sync_save_s=t_sync, snapshot_first_s=t_first, snapshot_reused_s=t_reuse,
        background_submit_s=t_bg, background_write_s=t_write, load_s=t_load, load_after_read_s=t_parse)
    path.unlink()


def main(parts: list[str]) -> None:
    pair = load_pair("qwen3-1.7b__qwen3-8b")
    out(check="env", torch=torch.__version__, gpu=torch.cuda.get_device_name(0))
    parts = parts or ["fuse", "grad", "mla", "save"]
    if "fuse" in parts:
        fuse_check([pair.source, pair.receiver, "ernie-0.3b", "ministral-3b"], {pair.source, pair.receiver})
    if "grad" in parts:
        grad_check(pair.source)
    if "mla" in parts:
        mla_check()
    if "save" in parts:
        save_check(pair)


if __name__ == "__main__":
    main(sys.argv[1:])
