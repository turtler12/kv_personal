"""GPU check for gen-eval round 2 (run on the H200 with podtest.sh; not a pytest file):
``python tests/perf_eq/gen-eval_r2_gpu_check.py <tag> [model ...]``.

Per model, through ``LocalGenerator`` (the real engine): (1) 128 sampled rows of 300-token prompts x 256 new tokens,
run twice (the second run has every shape compiled) -> wall seconds, steps, ms per step, tok/s; (2) 64 rows on 8
shared 2000-token document prefixes (40-token question tails, 128 new tokens); (3) 32 greedy rows whose ids are saved
to ``$KVT_HOT/gpu_<tag>.json`` so two tags (before / after a change) can be compared (bf16: near-ties may flip a
token, so the check reports the share of identical rows and of identical leading tokens)."""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from kvt.config.load import load_globals, load_models
from kvt.config.schema import Sampling, SpeedConfig
from kvt.engine.base import item_seed
from kvt.gen.base import GenRequest
from kvt.gen.local import LocalGenerator
from kvt.models import registry
from kvt.models.base import ModelAdapter, NativeCache, Placement

THINK = Sampling(temperature=0.6, top_p=0.95, top_k=20)


@dataclass
class _Prefix:
    key: str
    length: int
    ids: tuple[int, ...]

    def build(self, receiver: ModelAdapter) -> NativeCache:
        return receiver.prefill(torch.tensor([self.ids], device=receiver.input_device)).cache


def _ids(g: torch.Generator, n: int) -> list[int]:
    return torch.randint(1000, 100_000, (n,), generator=g).tolist()


def _req(rid: str, prompt: list[int], max_new: int, sampling: Sampling | None, prefix: object = None) -> GenRequest:
    return GenRequest(row_id=rid, prompt_ids=tuple(prompt), messages=None, thinking=False, max_new=max_new,
                      sampling=sampling, seed=item_seed(0, rid), stop_ids=frozenset(), prefix=prefix)  # type: ignore[arg-type]


def _time(gen: LocalGenerator, reqs: list[GenRequest]) -> tuple[dict[str, float], dict[str, list[int]]]:
    out: dict[str, list[int]] = {}
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    gen.run(reqs, lambda r: out.__setitem__(r.row_id, list(r.ids)), done=frozenset())
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    st = dict(gen.engine.stats)   # type: ignore[union-attr]
    toks = sum(map(len, out.values()))
    return {"wall_s": round(wall, 3), "tok": toks, "tok_s": round(toks / wall, 1), "steps": st.get("steps", 0),
            "ms_per_step": round(1000 * wall / max(1, st.get("steps", 1)), 3)}, out


def _closeness(a: ModelAdapter, g: torch.Generator) -> dict[str, float]:
    """Batched ``fill`` logits (16 fresh prompts in one forward; 8 tails after one inserted 3000-token prefix) vs the
    batch-1 native prefill of each sequence (the round-1 refill): max relative error and argmax agreement."""
    ds = a.new_decode_state(16, 4096)
    prompts = [torch.tensor(_ids(g, 60 + 61 * i)) for i in range(16)]
    doc = torch.tensor(_ids(g, 3000))
    tails = [torch.tensor(_ids(g, 5 + 9 * i)) for i in range(8)]
    with torch.no_grad():
        got = ds.fill(list(range(16)), prompts)
        cache = a.prefill(doc[None].cuda()).cache
        for s in range(8):
            ds.insert(s, cache, len(doc))
        got_t = ds.fill(list(range(8)), tails, len(doc))
        ref = torch.stack([a.prefill(p[None].cuda()).logits[0, -1].float() for p in prompts])
        ref_t = torch.stack([a.prefill(torch.cat([doc, t])[None].cuda()).logits[0, -1].float() for t in tails])

    def rel(x: torch.Tensor, y: torch.Tensor) -> float:
        return float(((x - y).abs().amax(-1) / y.abs().amax(-1)).max())

    return {"fresh_max_rel": round(rel(got, ref), 4), "fresh_argmax_agree": float((got.argmax(-1) == ref.argmax(-1))
                                                                                   .float().mean()),
            "tails_max_rel": round(rel(got_t, ref_t), 4),
            "tails_argmax_agree": float((got_t.argmax(-1) == ref_t.argmax(-1)).float().mean())}


def main(tag: str, models: list[str]) -> None:
    rules = load_globals()
    res: dict[str, object] = {}
    for name in models:
        a = registry.load(load_models()[name], Placement(devices=("cuda:0",)), speed=SpeedConfig())
        gen = LocalGenerator.from_adapter(a, speed=SpeedConfig(), loop=rules.loop)
        g = torch.Generator().manual_seed(0)
        plain = [_req(f"s{i}", _ids(g, 300), 256, THINK) for i in range(128)]
        r: dict[str, object] = {"plain_cold": _time(gen, plain)[0], "plain_warm": _time(gen, plain)[0]}
        docs = [_Prefix(f"doc{d}", 2000, tuple(_ids(g, 2000))) for d in range(8)]
        pref = [_req(f"p{d}_{q}", list(docs[d].ids) + _ids(g, 40), 128, THINK, docs[d]) for d in range(8)
                for q in range(8)]
        _time(gen, pref)
        r["prefix_warm"] = _time(gen, pref)[0]
        greedy = [_req(f"g{i}", _ids(g, 100 + 37 * i), 64, None) for i in range(32)]
        _time(gen, greedy)
        r["greedy_warm"], ids = _time(gen, greedy)
        r["fill_closeness"] = _closeness(a, g)
        res[name] = r
        print(json.dumps({name: r}), flush=True)
        path = Path(os.environ["KVT_HOT"]) / f"gpu_{tag}_{name}.json"
        path.write_text(json.dumps(ids))
        other = sorted(Path(os.environ["KVT_HOT"]).glob(f"gpu_*_{name}.json"))
        for p in other:
            if p != path:
                ref = json.loads(p.read_text())
                same = sum(ref[k] == v for k, v in ids.items())
                lead = [next((i for i, (x, y) in enumerate(zip(ref[k], v, strict=True)) if x != y), len(v))
                        for k, v in ids.items()]
                print(json.dumps({"vs": p.name, "identical_rows": f"{same}/{len(ids)}",
                                  "mean_identical_lead": sum(lead) / len(lead)}), flush=True)
        gen.close()
        del gen, a
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] or ["qwen3-1.7b", "qwen3-8b"])
