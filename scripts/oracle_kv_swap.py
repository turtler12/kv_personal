"""Oracle K/V swap (eval-only): does a mapped prefix lose the answer in its keys or in its values?

Per item, on the mapped eval arm's prompt layout (native chat head, context, native question), four prefixes: the
receiver's own prefill (``native``), the eval's mapped prefix (``mapped``), and the mapped slots with the receiver's own
``v`` (``mapK_natV``) or ``k`` (``natK_mapV``) slots swapped in. Decoded with the eval's budgets, scored by its scorer.

    python scripts/oracle_kv_swap.py --pipeline P --pair A__B --map M --eval ruler@off --n 50 --tp 4 --out DIR
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import sys
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import Tensor

from kvt.config.schema import EvalSpec, GlobalsConfig
from kvt.evals.arms import MAP_DTYPES, MappedPrefix, NativePrefix, prefix_provider
from kvt.evals.base import ArmId, BenchItem, ResultRow, ScoreRow
from kvt.evals.generate import GenJob, GenPlan, RowContext, merge_retry, run_plans
from kvt.evals.protocol import Prompt, build_prompt, head_ids
from kvt.evals.run import Loaded
from kvt.maps.artifact import SlotMap
from kvt.maps.bridge import head_rows, mapped_cache, source_slots
from kvt.models.base import ModelAdapter, NativeCache, PrefixProvider, Slots
from kvt.models.chat import ChatFormat, for_spec, stop_ids

ARMS: dict[str, tuple[str, ...] | None] = {"native": None, "mapped": (), "mapK_natV": ("v",), "natK_mapV": ("k",)}
"""Arm -> receiver-native slots in its mapped prefix (None: the receiver's own prefill, () the eval's mapped prefix)."""


# ------------------------------------------------------------------------------------------------- the swap
def receiver_slots(receiver: ModelAdapter, ids: Tensor) -> Slots:
    """The receiver's RoPE-free mapped slots of its own prefill of ``ids`` [1, T]; collective on a TP receiver."""
    names = [s.name for s in receiver.cache.mapped_slots]
    with torch.no_grad():
        out = receiver.prefill(ids.to(receiver.input_device), logits_to_keep=1)
        got = receiver.to_slots(out.cache)
    return {n: got[n] for n in names}


def swap_slots(mapped: Slots, native: Slots, names: Collection[str]) -> Slots:
    """``mapped`` with slots ``names`` replaced per layer by ``native`` (its last rows when the slot keeps a tail), in
    the mapped tensor's dtype and device; other slots untouched."""
    out = dict(mapped)
    for name in names:
        per: list[Tensor | None] = []
        for i, (m, n) in enumerate(zip(mapped[name], native[name], strict=True)):
            if m is not None and n is not None and n.shape[1] >= m.shape[1]:
                n = n[:, n.shape[1] - m.shape[1]:]
            if (m is None) != (n is None) or (m is not None and m.shape != n.shape):
                raise ValueError(f"slot {name} layer {i}: mapped {getattr(m, 'shape', None)} vs native "
                                 f"{getattr(n, 'shape', None)}")
            per.append(None if m is None else n.to(m.device, m.dtype))
        out[name] = per
    return out


def swapped_cache(source: ModelAdapter, receiver: ModelAdapter, slot_map: SlotMap, ids: Tensor, *,
                  map_dtype: torch.dtype, head: Sequence[int] | None, native: Collection[str]) -> NativeCache:
    """The eval's mapped receiver cache of ``ids`` [1, T] (head rows native) with slots ``native`` taken from the
    receiver's own prefill of the same ids."""
    sm = slot_map.shard(getattr(receiver, "tp", None))
    own = receiver_slots(receiver, ids) if native else {}

    def mapper(slots: Slots) -> Slots:
        return swap_slots(sm.apply(slots, dtype=map_dtype), own, native)

    return mapped_cache(source_slots(source, ids), mapper, receiver, positions=torch.arange(int(ids.shape[1])),
                        map_dtype=None, frozen=False, head=head_rows(receiver, ids, head))


@dataclass
class SwapPrefix(MappedPrefix):
    """:class:`MappedPrefix` with the slots ``native`` from the receiver's own prefill, built in one piece."""

    native: tuple[str, ...] = ()

    def build(self, receiver: ModelAdapter, chunk: int | None = None) -> NativeCache:
        with torch.no_grad():
            return swapped_cache(self.source, receiver, self.slot_map, torch.tensor([self.ids], dtype=torch.long),
                                 map_dtype=MAP_DTYPES[self.map_dtype], head=self.head, native=self.native)

    def pieces(self, receiver: ModelAdapter, chunk: int) -> Iterator[NativeCache]:
        yield self.build(receiver, chunk)

    def build_bytes(self, receiver: ModelAdapter) -> dict[torch.device, int]:
        """The mapped build's bytes plus, on the receiver's devices, its own prefill, both slot sets and the cache."""
        out = dict(super().build_bytes(receiver))
        extra = 4 * self.length * receiver.cache.bytes_per_token()
        devs = [torch.device(d) for d in receiver.layer_devices]
        for d in set(devs):
            out[d] = out.get(d, 0) + extra * devs.count(d) // len(devs)
        return out


def arm_prefix(name: str, prompt: Prompt, arm: ArmId, loaded: Loaded, head: tuple[int, ...]) -> PrefixProvider | None:
    """The document prefix of ``prompt`` under oracle arm ``name`` (None: nothing to prefill)."""
    ids = prompt.ids[:prompt.context_len]
    if not ids:
        return None
    native = ARMS[name]
    key = name + "|" + hashlib.sha256(json.dumps(list(ids)).encode()).hexdigest()[:16]
    if native is None:
        return NativePrefix(key=key, ids=ids)
    if not native:
        return prefix_provider(arm, key, ids, source=loaded.source, slot_map=loaded.slot_map, head=head)
    assert loaded.source is not None and loaded.slot_map is not None and arm.map_dtype is not None
    return SwapPrefix(key=key, ids=ids, source=loaded.source, slot_map=loaded.slot_map, map_dtype=arm.map_dtype,
                      head=head, native=native)


# ------------------------------------------------------------------------------------------------- generate + score
def run_arms(spec: EvalSpec, items: Sequence[BenchItem], arm: ArmId, loaded: Loaded, *, rules: GlobalsConfig,
             sampling: object, arms: Sequence[str] = tuple(ARMS)) -> dict[str, dict[str, ResultRow]]:
    """Every item under every oracle arm in ONE generator call (eval budgets, retry merged); arm -> item id -> row.
    ``sampling`` = the decoding model's profiles (a profile of None decodes greedily)."""
    if spec.mode != "generate" or loaded.generator is None:
        raise ValueError(f"{spec.id}: the oracle runs generate evals on a local generator")
    tok, model = loaded.tok, loaded.model
    fmt = for_spec(model, tok)
    prompts = [build_prompt(spec, it, model=model, tok=tok, qonly=False) for it in items]
    rows: dict[str, dict[str, ResultRow]] = {a: {} for a in arms}
    plans = []
    for name in arms:
        ctx = RowContext(spec=spec, arm=replace(arm, label=name), rules=rules, fmt=fmt,
                         sampling=sampling, keep_ids=False)   # type: ignore[arg-type]
        jobs = [GenJob(it, p, arm_prefix(name, p, arm, loaded, head_ids(spec, model, tok, p.thinking)))
                for it, p in zip(items, prompts, strict=True)]
        plans.append(GenPlan(ctx, jobs, stop_ids=stop_ids(fmt, tok), have={},
                             sink=lambda r, n=name: rows[n].__setitem__(r.rid, r)))
    run_plans(plans, loaded.generator)
    return {a: merge_retry(r) for a, r in rows.items()}


def score_rows(spec: EvalSpec, rows: Mapping[str, ResultRow], items: Mapping[str, BenchItem], fmt: ChatFormat,
               rules: GlobalsConfig) -> dict[str, ScoreRow]:
    """item id -> score row of the eval's inline (pure Python) scorer."""
    from kvt.scoring.base import inline_scorer, scorer_fn
    from kvt.scoring.common import Reply

    if spec.scorer is None or not inline_scorer(spec.scorer):
        raise ValueError(f"{spec.id}: scorer {spec.scorer!r} is not an inline scorer")
    reply = Reply(fmt=fmt, thinking=spec.thinking, after_think=spec.score_after_think,
                  answer_pattern=spec.prompt.answer_pattern, boxed_fallback=spec.prompt.boxed_fallback)
    fn = scorer_fn(spec.scorer)
    todo = [r for r in rows.values() if r.text is not None]
    return {s.id: s for s in fn(todo, items, harness=None, reply=reply,   # type: ignore[attr-defined]
                                **dict(rules.scorers.get(spec.scorer, {})))}


def greedy_profiles() -> object:
    """Sampling profiles whose every profile is None: the engine decodes greedily."""
    return SimpleNamespace(think=None, nothink=None)


# ------------------------------------------------------------------------------------------------- CLI
def keep(item: BenchItem, filters: Sequence[str]) -> bool:
    """``KEY=GLOB`` filters over the item's ``meta`` (``id`` too), all must match."""
    fields = {"id": item.id, **item.meta}
    return all(fnmatch.fnmatchcase(str(fields.get(k, "")), g) for k, _, g in (f.partition("=") for f in filters))


def write(out: Path, spec: EvalSpec, items: Sequence[BenchItem], rows: Mapping[str, Mapping[str, ResultRow]],
          scores: Mapping[str, Mapping[str, ScoreRow]]) -> dict[str, dict[str, object]]:
    """``<out>/<eval>.jsonl`` (one line per item and arm); returns arm -> {n, acc, by_task}."""
    out.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict[str, object]] = {}
    with open(out / f"{spec.id}.jsonl", "w", encoding="utf-8") as f:
        for it in items:
            for a in rows:
                r, s = rows[a].get(it.id), scores[a].get(it.id)
                f.write(json.dumps({"eval": spec.id, "id": it.id, "arm": a, "score": s and s.score,
                                    "correct": s and s.correct, "detail": s and dict(s.detail), "gold": it.gold,
                                    "text": r and r.text, "finish": r and r.finish, "gen_tokens": r and r.gen_tokens,
                                    "context_tokens": r and r.context_tokens, "meta": dict(it.meta)}) + "\n")
    for a in rows:
        got = [(it.meta.get("task", ""), float(scores[a][it.id].score or 0.0)) for it in items if it.id in scores[a]]
        tasks: dict[str, list[float]] = {}
        for t, v in got:
            tasks.setdefault(t, []).append(v)
        summary[a] = {"n": len(got), "acc": sum(v for _, v in got) / max(1, len(got)),
                      "by_task": {t: [round(sum(v) / len(v), 4), len(v)] for t, v in sorted(tasks.items()) if t}}
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pipeline", required=True, type=Path)
    ap.add_argument("--pair", required=True)
    ap.add_argument("--map", required=True)
    ap.add_argument("--eval", required=True, nargs="+", help="eval ids, e.g. ruler@off arc_chat@off")
    ap.add_argument("--n", type=int, default=50, help="items per eval, the first of the pair's set that pass --filter")
    ap.add_argument("--filter", action="append", default=[], help="KEY=GLOB over item meta, e.g. task=niah_*")
    ap.add_argument("--phase", default="screen", help="the eval node whose arm and item set are used (screen / full)")
    ap.add_argument("--pool", type=int, default=0, help="draw from the pair's first POOL answered items (default: the "
                    "node's n), for filters that keep few of them")
    ap.add_argument("--sampled", action="store_true", help="the eval's seeded sampler (default: greedy)")
    ap.add_argument("--tp", type=int, default=1, help="re-launch under torch.distributed.run with this many ranks")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)

    from kvt.pipeline.tensor_parallel import join, launched, torchrun_argv

    if a.tp > 1 and not launched():
        import os

        cmd = torchrun_argv([sys.executable, str(Path(__file__).resolve()), *(argv or sys.argv[1:])], a.tp)
        os.execv(cmd[0], cmd)
    join()
    from kvt.dist import tp

    try:
        return _run(a)
    finally:
        tp.shutdown()


def _run(a: argparse.Namespace) -> int:
    from kvt.dist import tp
    from kvt.evals.run import load_arm
    from kvt.gen.local import LocalGenerator
    from kvt.pipeline.runner import node_speed, planned
    from kvt.pipeline.steps import local_devices

    p = planned(a.pipeline)
    bodies = []
    for eval_id in a.eval:
        node = p.node(f"eval-{a.pair}/map:{a.map}/{eval_id}/{a.phase}")
        body = node.body()
        if body.arm() is None:
            raise RuntimeError(f"{node.key}: map {a.map} is not fitted / not on this hot root")
        bodies.append((node, body))
    node, first = bodies[0]
    arm = first.arm()
    if any(b.arm() != arm for _, b in bodies):
        raise ValueError("the evals resolve to different mapped arms (map_dtype?): run them separately")
    speed = tp.agree_obj(node_speed(p.ctx, node, p.ctx.pipeline))
    tokens = max((b.tokens for _, b in bodies if b.tokens is not None), default=None)
    loaded = load_arm(first.spec, arm, first.pair, models=first.models(), speed=speed, rules=p.ctx.rules,
                      devices=local_devices(), tokens=tokens)
    loaded.generator = LocalGenerator.from_adapter(loaded.decoder, speed=speed, loop=p.ctx.rules.loop)
    model = first.models()[arm.model]
    sampling = model.sampling if a.sampled else greedy_profiles()
    fmt = for_spec(loaded.model, loaded.tok)
    report: dict[str, object] = {"pipeline": str(a.pipeline), "pair": a.pair, "map": a.map, "map_digest":
                                 arm.map_digest, "sampler": "eval" if a.sampled else "greedy", "filter": a.filter,
                                 "evals": {}}
    try:
        for _, body in bodies:
            spec = body.spec
            body.n = max(body.n, a.pool)
            items = [it for it in body.wanted() if keep(it, a.filter)][:a.n]
            if tp.is_main:
                print(f"{spec.id}: {len(items)} items (of the pair's first {body.n}) x {len(ARMS)} arms", flush=True)
            rows = run_arms(spec, items, arm, loaded, rules=p.ctx.rules, sampling=sampling)
            if not tp.is_main:
                continue
            by_id = {it.id: it for it in items}
            scores = {name: score_rows(spec, r, by_id, fmt, p.ctx.rules) for name, r in rows.items()}
            summary = write(a.out, spec, items, rows, scores)
            report["evals"][spec.id] = summary   # type: ignore[index]
            for name, s in summary.items():
                print(f"  {spec.id:16s} {name:10s} n={s['n']:4d} acc={s['acc']:.3f}", flush=True)
    finally:
        loaded.generator.close()
    if tp.is_main:
        (a.out / "summary.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
