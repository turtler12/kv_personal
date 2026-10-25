"""GPU smoke of the card sampling on a real Qwen3.5 model (hybrid decode state through PaddedEngine): generate a few
rows with the model's ModelSpec.sampling (think + nothink: presence penalty on), then teacher-force each row through
ONE plain HF forward and re-draw every position with an independent reference sampler (vLLM order: presence penalty
on the row's generated ids, temperature, min-p, top-k, top-p, inverse CDF at u[i]). Reports per-position agreement
(float noise between the decode state and the full forward can flip a draw only at a CDF boundary) and that the
penalty changes the rows. Usage: python gpu_smoke.py qwen3.5-0.8b [n_new]"""

from __future__ import annotations

import sys
from dataclasses import replace

import torch

from kvt.config.load import load_globals
from kvt.config.schema import Sampling, SpeedConfig
from kvt.engine.base import item_seed, uniforms
from kvt.gen.base import GenRequest
from kvt.gen.local import LocalGenerator
from kvt.models import chat, registry
from kvt.models.base import Placement

name, n_new = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 96
a = registry.load(registry.model_spec(name), Placement(("cuda:0",)), speed=SpeedConfig())
fmt, tok, rules = chat.for_spec(a.spec, a.tok), a.tok, load_globals()
print(name, "sampling:", a.spec.sampling)
QS = ["List the first ten prime numbers and say which of them are twin primes.",
      "Write a short poem about the sea, then explain its rhyme scheme.",
      "What is 17 * 23? Show the steps.",
      "Name three sorting algorithms and their worst-case complexity."]


def reqs(think: bool, sampling: Sampling) -> list[GenRequest]:
    out = []
    for i, q in enumerate(QS):
        ids = tuple(chat.user_ids(fmt, tok, q) + chat.tail_ids(fmt, tok, think))
        out.append(GenRequest(row_id=f"{'t' if think else 'n'}{i}", prompt_ids=ids, messages=None, thinking=think,
                              max_new=n_new, sampling=sampling, seed=item_seed(0, str(i)), stop_ids=frozenset()))
    return out
def run(rs: list[GenRequest], slots: int | str) -> dict[str, tuple[int, ...]]:
    gen = LocalGenerator.from_adapter(a, speed=SpeedConfig(ring_slots=slots), loop=rules.loop)
    got: dict[str, tuple[int, ...]] = {}
    gen.run(rs, lambda r: got.__setitem__(r.row_id, r.ids), done=frozenset())
    gen.close()
    return got


def ref_draw(logits: torch.Tensor, generated: list[int], u: float, s: Sampling, got: int) -> tuple[bool, float]:
    """Whether ``got`` is the reference draw, up to exactly tied logits (bf16 logits tie; CPU and GPU topk order ties
    differently), and the distance of u to the nearest CDF boundary."""
    x = logits.float().clone()
    if generated:
        x[sorted(set(generated))] -= s.presence_penalty
    x = x / s.temperature
    p = torch.softmax(x, -1)
    x = x.masked_fill(p < s.min_p * p.max(), float("-inf"))
    vals, idx = torch.topk(x, s.top_k)
    probs = torch.softmax(vals, -1)
    probs = probs * (torch.cumsum(probs, -1) - probs < s.top_p)
    cdf = torch.cumsum(probs, -1) / probs.sum()
    j = min(int((cdf < u).sum()), s.top_k - 1)
    return bool(x[got] == vals[j]), float((cdf - u).abs().min())


def forced_logits(r: GenRequest, ids: list[int], how: str) -> torch.Tensor:
    """[len(ids), V] logits each generated token was drawn from: ``hf`` = one plain full forward; ``state`` = the
    decode state alone (fill + one-token steps), the numerics a one-slot engine run sees."""
    n = len(r.prompt_ids)
    with torch.inference_mode():
        if how == "hf":
            full = torch.tensor([list(r.prompt_ids) + ids], device="cuda")
            return a.model(input_ids=full).logits[0, n - 1:n - 1 + len(ids)].float().cpu()
        ds = a.new_decode_state(1, n + len(ids) + 2)
        out = [ds.fill([0], [torch.tensor(r.prompt_ids)])[0].float().cpu()]
        for t in ids[:-1]:
            out.append(ds.step(torch.tensor([t], device="cuda"), torch.ones(1, dtype=torch.bool))[0].float().cpu())
        return torch.stack(out)


for think, pp in ((True, None), (False, None), (True, 0.0), (False, 0.0)):   # card profile, then penalty 0
    prof = a.spec.sampling.for_thinking(think)
    prof = prof if pp is None else replace(prof, presence_penalty=pp)
    rs = reqs(think, prof)
    for slots, how in ((1, "state"), ("auto", "hf")):
        got = run(rs, slots)
        nopen = run(reqs(think, replace(prof, presence_penalty=0.0)), slots) if pp is None and slots == 1 else None
        agree = total = 0
        flips = []
        for r in rs:
            ids = list(got[r.row_id])
            u = uniforms(r.seed, r.max_new).float()
            lg = forced_logits(r, ids, how)
            for i, t in enumerate(ids):
                same, gap = ref_draw(lg[i], ids[:i], float(u[i]), prof, t)
                total += 1
                if same:
                    agree += 1
                else:
                    flips.append(round(gap, 5))
            if nopen is not None:
                rep, rep0 = len(ids) - len(set(ids)), len(nopen[r.row_id]) - len(set(nopen[r.row_id]))
                print(f"  {r.row_id}: repeated ids {rep} (penalty 0: {rep0}), differs from penalty 0: "
                      f"{tuple(ids) != nopen[r.row_id]} | {tok.decode(ids[:30])!r}")
        print(f"think={think} pp={prof.presence_penalty} engine slots={slots} vs reference on {how} logits: "
              f"{agree}/{total} draws agree; u-to-boundary gaps at disagreements {sorted(flips)[:8]}")

# Exact check of the sampler on the engine's OWN logits (model numerics out of the picture): record every draw of a
# one-slot run (a refill draw starts the next row), then re-draw each position with the reference on those logits.
from kvt.engine import padded   # noqa: E402

orig, rec = padded._SlotDraws.draw, []


def spy(self, logits, rows):   # noqa: ANN001, ANN202
    rec.append((logits.detach().float().cpu().clone(), not isinstance(rows, slice)))
    return orig(self, logits, rows)


padded._SlotDraws.draw = spy
for think in (True, False):
    prof = a.spec.sampling.for_thinking(think)
    rs = reqs(think, prof)
    rec.clear()
    got = run(rs, 1)
    starts = [i for i, (_, refill) in enumerate(rec) if refill]
    agree = total = 0
    for r, s0 in zip(rs, starts, strict=True):   # rows run in request order on one slot
        ids = list(got[r.row_id])
        u = uniforms(r.seed, r.max_new).float()
        for i, t in enumerate(ids):
            same, _ = ref_draw(rec[s0 + i][0][0], ids[:i], float(u[i]), prof, t)
            agree += same
            total += 1
    print(f"think={think} pp={prof.presence_penalty}: reference on the engine's own logits {agree}/{total} draws agree")
padded._SlotDraws.draw = orig
