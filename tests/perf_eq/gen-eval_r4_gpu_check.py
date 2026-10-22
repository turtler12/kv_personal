"""GPU check for gen-eval round 4 (run on the H200 with podtest.sh; not a pytest file):
``python tests/perf_eq/gen-eval_r4_gpu_check.py <tag> [scenario ...]`` (qwen3-8b; default: every scenario).

Through ``LocalGenerator`` with the real eval prefix providers (``kvt.evals.arms``), each scenario run twice (the second
warm) -> wall seconds, decode steps, the engine's slots and KV pages, peak GiB above the loaded model:

* ``docs``: 40 sampled rows on 4 native 24k-token document prefixes (10 questions each) x 256 new;
* ``mapped``: 16 rows on 2 MAPPED 24k prefixes (the 8B mapped into itself by an identity map, bf16) x 64 new;
* ``long64k``: 2 rows on one native 64k-token prefix x 64 new (RoPE past the 32k window: timing / memory only);
* ``long128k``: 1 plain 128k-token prompt x 32 new (one long fill);
* ``wide``: 512 sampled rows, 300-token prompts x 256 new (the slot count).

``close`` (the round-4 tree only): a 20k-token document built into pages in 4096-token pieces (native fill; mapped
pieces) vs one prefill copied in, then 4 greedy steps of 3 questions: max relative logit error and argmax agreement."""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from dataclasses import replace

import torch

from kvt.config.load import load_globals, load_models
from kvt.config.schema import Sampling, SpeedConfig
from kvt.engine.base import item_seed
from kvt.evals.arms import MappedPrefix, NativePrefix
from kvt.gen.base import GenRequest
from kvt.gen.local import LocalGenerator
from kvt.maps.artifact import SlotLayerMap, SlotMap
from kvt.models import registry
from kvt.models.base import ModelAdapter, Placement

THINK = Sampling(temperature=0.6, top_p=0.95, top_k=20)
GiB = 1 << 30


class _Plan(logging.Handler):
    """Keeps the engine's last 'engine: N requests, S slots, P KV pages' line."""

    last = ""

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        if msg.startswith("engine"):
            _Plan.last = msg


def identity_map(a: ModelAdapter) -> SlotMap:
    layers = [SlotLayerMap(target_layer=t, target_slot=s.name, inputs=((t, s.name),), heads=s.heads,
                           W=torch.eye(s.width), x_mean=None, y_mean=None) for s in a.cache.slots for t in s.layers]
    ident = a.spec.identity()
    return SlotMap(source=ident, receiver=ident, n_target_layers=a.cache.n_layers, layers=tuple(layers), meta={})


def _ids(g: torch.Generator, n: int) -> list[int]:
    return torch.randint(1000, 100_000, (n,), generator=g).tolist()


def _req(rid: str, prompt: list[int], max_new: int, sampling: Sampling | None, prefix: object = None) -> GenRequest:
    return GenRequest(row_id=rid, prompt_ids=tuple(prompt), messages=None, thinking=False, max_new=max_new,
                      sampling=sampling, seed=item_seed(0, rid), stop_ids=frozenset(), prefix=prefix)  # type: ignore[arg-type]


def _scenarios(a: ModelAdapter, names: list[str]) -> dict[str, list[GenRequest]]:
    g = torch.Generator().manual_seed(0)
    out: dict[str, list[GenRequest]] = {}
    if "docs" in names:
        docs = [NativePrefix(f"d{d}", tuple(_ids(g, 24000))) for d in range(4)]
        out["docs"] = [_req(f"q{i}", list(docs[i // 10].ids) + _ids(g, 40), 256, THINK, docs[i // 10])
                       for i in range(40)]
    if "mapped" in names:
        m = identity_map(a)
        docs = [MappedPrefix(f"m{d}", tuple(_ids(g, 24000)), source=a, slot_map=m, map_dtype="bf16") for d in range(2)]
        out["mapped"] = [_req(f"mq{i}", list(docs[i // 8].ids) + _ids(g, 40), 64, THINK, docs[i // 8])
                         for i in range(16)]
    if "long64k" in names:
        doc = NativePrefix("l64", tuple(_ids(g, 65536)))
        out["long64k"] = [_req(f"l{i}", list(doc.ids) + _ids(g, 30), 64, THINK, doc) for i in range(2)]
    if "long128k" in names:
        out["long128k"] = [_req("p0", _ids(g, 131072), 32, THINK)]
    if "wide" in names:
        out["wide"] = [_req(f"w{i}", _ids(g, 300), 256, THINK) for i in range(512)]
    return out


def _time(gen: LocalGenerator, reqs: list[GenRequest]) -> dict[str, object]:
    out: dict[str, list[int]] = {}
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    free, total = torch.cuda.mem_get_info()
    others = (total - free - torch.cuda.memory_reserved()) / GiB   # held by other processes on the GPU
    retries = torch.cuda.memory_stats().get("num_alloc_retries", 0)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    gen.run(reqs, lambda r: out.__setitem__(r.row_id, list(r.ids)), done=frozenset())
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    st = dict(gen.engine.stats)   # type: ignore[union-attr]
    toks = sum(map(len, out.values()))
    return {"wall_s": round(wall, 3), "tok": toks, "tok_s": round(toks / wall, 1), "steps": st.get("steps", 0),
            "peak_gib": round((torch.cuda.max_memory_allocated() - base) / GiB, 1), "plan": _Plan.last,
            "resident_gib": round(base / GiB, 1), "others_gib": round(others, 1),
            "alloc_retries": torch.cuda.memory_stats().get("num_alloc_retries", 0) - retries,
            **{k: st[k] for k in ("prefix_builds", "preempted", "graphs") if k in st}}


def _close(a: ModelAdapter) -> dict[str, object]:
    """A 20k-token document built into pages in 4096-token pieces vs one prefill copied in: the questions' fill and 4
    greedy steps, both fed the reference's tokens."""
    from kvt.models.gqa_decode import GqaDecodeState

    if not hasattr(GqaDecodeState, "build_prefix"):
        return {}
    g = torch.Generator().manual_seed(1)
    doc = _ids(g, 20000)
    qs = [_ids(g, 30 + 7 * i) for i in range(3)]
    m = identity_map(a)
    out: dict[str, object] = {}
    for kind, pre in (("native", NativePrefix("doc", tuple(doc))),
                      ("mapped", MappedPrefix("doc", tuple(doc), source=a, slot_map=m, map_dtype="bf16"))):
        runs: list[list[torch.Tensor]] = []
        for chunk in (None, 4096):
            ds = a.new_decode_state(4, 21000)
            with torch.no_grad():
                if chunk is None:   # reference: the whole prefix cache, written into the slot
                    ds.insert(3, pre.build(a), len(doc))
                    ds.adopt(3, "doc")
                else:
                    ds.build_prefix(3, pre, chunk)
                for s in range(3):
                    ds.share(s, "doc")
                steps = [ds.fill([0, 1, 2], [torch.tensor(q) for q in qs], len(doc))]
                for i in range(4):
                    feed = (runs[0] if runs else steps)[i].argmax(-1)
                    steps.append(ds.step(feed, torch.ones(3, dtype=torch.bool, device="cuda")))
            runs.append(steps)
            del ds
        errs = [float((x - y).abs().max() / y.abs().max()) for x, y in zip(runs[1], runs[0], strict=True)]
        agree = sum(int((x.argmax(-1) == y.argmax(-1)).sum()) for x, y in zip(*runs, strict=True))
        out[kind] = {"max_rel_err": round(max(errs), 4), "argmax_agree": f"{agree}/{3 * len(errs)}"}
    return out


def main() -> None:
    tag = sys.argv[1]
    names = sys.argv[2:] or ["docs", "mapped", "long64k", "long128k", "wide"]
    logging.getLogger("kvt.engine.padded").addHandler(_Plan())
    logging.getLogger("kvt.engine.padded").setLevel(logging.INFO)
    spec = load_models()["qwen3-8b"]
    spec = replace(spec, context_max=max(spec.context_max, 131072 + 64))
    a = registry.load(spec, Placement(("cuda:0",)), speed=SpeedConfig())
    gen = LocalGenerator.from_adapter(a, speed=SpeedConfig(), loop=load_globals().loop)
    out: dict[str, object] = {"tag": tag, "free_gib": round(torch.cuda.mem_get_info()[0] / GiB, 1),
                              "close": _close(a)}
    print(json.dumps(out), flush=True)
    for rep in range(int(os.environ.get("REPS", "2"))):
        for scen, reqs in _scenarios(a, names).items():
            t = _time(gen, reqs)
            out[f"{scen}_{rep}"] = t
            print(json.dumps({scen: t, "rep": rep}), flush=True)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
