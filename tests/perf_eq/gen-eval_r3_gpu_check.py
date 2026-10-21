"""GPU check for gen-eval round 3 (run on the H200 with podtest.sh; not a pytest file):
``python tests/perf_eq/gen-eval_r3_gpu_check.py <tag> [model]`` (default qwen3-8b).

Through ``LocalGenerator`` (the real engine), each scenario run twice (the second run is warm) -> wall seconds, decode
steps, ms per step, tok/s:

* ``one``: 1 greedy row, 300-token prompt x 512 new (step latency at one live row);
* ``eight``: 8 sampled rows, 300-token prompts x 512 new;
* ``wide``: 128 sampled rows, 300-token prompts x 256 new;
* ``docs``: 64 sampled rows on 8 shared 2000-token document prefixes, 40-token question tails x 128 new;
* ``mixed``: 64 sampled rows with long-tailed budgets (32 x 64, 16 x 256, 8 x 1024, 8 x 2048), the drain tail of
  one eval pass;
* ``long``: 4 sampled rows on one 28k-token document prefix x 128 new (long context, few rows).

Closeness (``close``): fill of 3 prompts (300 / 2100 / 9000 tokens) then 4 greedy steps on a decode state vs a full
native prefill of each sequence: max relative logit error and argmax agreement (bf16). Greedy ids of 32 rows go to
``$KVT_HOT/gpu_r3_<tag>.json``; when ``gpu_r3_before.json`` exists the other tags report identical rows / tokens."""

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


def wait_idle(limit_s: float = 1800.0) -> bool:
    """Wait until no other process computes on the GPU (other agents share the pod); False after ``limit_s``."""
    import subprocess

    t0 = time.time()
    while time.time() - t0 < limit_s:
        q = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True,
                           text=True, check=False).stdout.split()
        if not [p for p in q if int(p) != os.getpid()]:
            return True
        time.sleep(10)
    return False


def _time(gen: LocalGenerator, reqs: list[GenRequest]) -> tuple[dict[str, float], dict[str, list[int]]]:
    out: dict[str, list[int]] = {}
    idle = wait_idle()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    gen.run(reqs, lambda r: out.__setitem__(r.row_id, list(r.ids)), done=frozenset())
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    st = dict(gen.engine.stats)   # type: ignore[union-attr]
    toks = sum(map(len, out.values()))
    return {"wall_s": round(wall, 3), "tok": toks, "tok_s": round(toks / wall, 1), "steps": st.get("steps", 0),
            "ms_per_step": round(1000 * wall / max(1, st.get("steps", 1)), 3), "gpu_idle": idle,
            **{k: st[k] for k in ("prefix_builds", "preempted", "graphs") if k in st}}, out


def _scenarios(g: torch.Generator) -> dict[str, list[GenRequest]]:
    docs = [_Prefix(f"d{d}", 2000, tuple(_ids(g, 2000))) for d in range(8)]
    long = _Prefix("long", 28000, tuple(_ids(g, 28000)))
    budgets = [64] * 32 + [256] * 16 + [1024] * 8 + [2048] * 8
    return {
        "one": [_req("o0", _ids(g, 300), 512, None)],
        "eight": [_req(f"e{i}", _ids(g, 300), 512, THINK) for i in range(8)],
        "wide": [_req(f"w{i}", _ids(g, 300), 256, THINK) for i in range(128)],
        "docs": [_req(f"q{i}", list(docs[i // 8].ids) + _ids(g, 40), 128, THINK, docs[i // 8]) for i in range(64)],
        "mixed": [_req(f"m{i}", _ids(g, 200 + 7 * i), budgets[i], THINK) for i in range(64)],
        "long": [_req(f"l{i}", list(long.ids) + _ids(g, 30), 128, THINK, long) for i in range(4)],
        "greedy": [_req(f"g{i}", _ids(g, 100 + 37 * i), 64, None) for i in range(32)],
    }


def _close(a: ModelAdapter, g: torch.Generator) -> dict[str, object]:
    lens = (300, 2100, 9000)
    ds = a.new_decode_state(len(lens), max(lens) + 16)
    prompts = [torch.tensor(_ids(g, n)) for n in lens]
    errs, agree = [], 0
    with torch.no_grad():
        logits = [ds.fill([s], [p])[0] for s, p in enumerate(prompts)]
        seqs = [p.clone() for p in prompts]
        for _step in range(5):
            for s in range(len(lens)):
                ref = a.prefill(seqs[s][None].cuda()).logits[0, -1].float()
                errs.append(float((logits[s] - ref).abs().max() / ref.abs().max()))
                agree += int(logits[s].argmax() == ref.argmax())
            nxt = torch.stack([x.argmax() for x in logits])
            seqs = [torch.cat([seqs[s], nxt[s:s + 1].cpu()]) for s in range(len(lens))]
            out = ds.step(nxt.cuda(), torch.ones(len(lens), dtype=torch.bool, device="cuda"))
            logits = list(out)
    return {"max_rel_err": round(max(errs), 4), "argmax_agree": f"{agree}/{len(errs)}"}


def main() -> None:
    tag = sys.argv[1]
    name = sys.argv[2] if len(sys.argv) > 2 else "qwen3-8b"
    spec = load_models()[name]
    a = registry.load(spec, Placement(("cuda:0",)), speed=SpeedConfig())
    gen = LocalGenerator.from_adapter(a, speed=SpeedConfig(), loop=load_globals().loop)
    out: dict[str, object] = {"tag": tag, "model": name, "close": _close(a, torch.Generator().manual_seed(1))}
    print(json.dumps(out), flush=True)
    greedy: dict[str, list[int]] = {}
    for rep in range(2):
        for scen, reqs in _scenarios(torch.Generator().manual_seed(0)).items():
            t, ids = _time(gen, reqs)
            out[f"{scen}_{rep}"] = t
            print(json.dumps({scen: t, "rep": rep}), flush=True)
            if scen == "greedy":
                greedy = ids
    try:   # shared-prefix (cascade) kernels vs the same rows without groups: 64 greedy rows on 8 documents
        from kvt.models import gqa_decode

        docs = [_Prefix(f"c{d}", 4000, tuple(_ids(torch.Generator().manual_seed(d), 4000))) for d in range(8)]
        g2 = torch.Generator().manual_seed(9)
        reqs = [_req(f"c{i}", list(docs[i // 8].ids) + _ids(g2, 40), 96, None, docs[i // 8]) for i in range(64)]
        keep = gqa_decode.CASCADE_L2
        for _rep in range(2):   # the second round is warm (the first compiles the shared-prefix kernels)
            gqa_decode.CASCADE_L2 = keep
            t_on, on = _time(gen, reqs)
            gqa_decode.CASCADE_L2 = 1 << 40
            t_off, off = _time(gen, reqs)
        gqa_decode.CASCADE_L2 = keep
        lead = sum(next((i for i, (x, y) in enumerate(zip(on[k], v, strict=False)) if x != y), len(v)) for k, v in off.items())
        out["cascade"] = {"on": t_on, "off": t_off, "identical_rows": f"{sum(on[k] == v for k, v in off.items())}/64",
                          "identical_leading_tokens": f"{lead}/{sum(map(len, off.values()))}"}
        print(json.dumps({"cascade": out["cascade"]}), flush=True)
    except ImportError:   # the before tree has no paged state
        pass
    hot = Path(os.environ["KVT_HOT"])
    (hot / f"gpu_r3_{tag}.json").write_text(json.dumps(greedy))
    base = hot.parent / "gen-eval-r3-before" / "gpu_r3_before.json"
    if tag != "before" and base.exists():
        ref = json.loads(base.read_text())
        same = sum(ref[k] == v for k, v in greedy.items())
        lead = sum(next((i for i, (x, y) in enumerate(zip(ref[k], v, strict=False)) if x != y), len(v)) for k, v in greedy.items())
        out["greedy_vs_before"] = {"identical_rows": f"{same}/{len(greedy)}",
                                   "identical_leading_tokens": f"{lead}/{sum(map(len, greedy.values()))}"}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
