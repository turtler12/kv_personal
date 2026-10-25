"""``kvt perf --pair P --stage stage1|nu|stage2|answers|eval|loop|all [--n N] [--nu 2,4,8]``: time each pipeline stage at small n on
the real models of a pair, through the real code paths, and print JSON comparable to ``docs/perf_baseline_old.md``.

Inputs are synthetic token streams at the recipe's shapes (timing depends on shapes, not on content), so no data pin
is needed: stage-1 docs of ``docs.context_len`` tokens at ``docs.stride``; stage-2 examples with prompts of a quarter
to the whole ``prompt_cap`` and ``cont.length`` continuation rows; answer prompts of 500-7500 tokens decoded to the
answer cap (stop ids off, so every row runs its full budget); a choice eval of 10 questions per document on
``context_len // 4``-token documents and a generate eval at its first-pass budget, on an in-memory bench.

Per stage: stage 1 = capture + moments seconds per doc and the plug-in's solve (+ held-out NRMSE on the selection
docs); nu = a stage-1 nu sweep (``--nu``, ``kvt fit --stage1-only``) after the moments: per nu the solve seconds, NRMSE and
boundary NLL, and ``sweep_s`` (every solve + the one held-out pass); stage 2 = seconds per optimizer step and per held-out check (first check includes the held-out teacher pass);
answers = generated tok/s; eval = items/s (choice, generate) and decode tok/s; ``peak_gib`` = peak CUDA memory
allocated in the stage. loop = the fixed CPU costs of one iteration (edit a recipe, ``kvt run``) on the first repo
pipeline that runs the pair, on its real data pins: ``plan`` (``kvt run``) vs ``nodes`` (each ``kvt step``), the
map's inputs with the doc selection uncached / from the hot doc-set cache (a new process) / memoised (every other
node), and the reconcile (``done()`` of every node). Speed knobs are the pair's (``"auto"`` resolved by the code itself, as in a pipeline run).

A pair whose layout is tensor parallel (``SpeedConfig.tensor_parallel``, :func:`perf_degree`) is timed under
``torchrun`` (``kvt perf`` re-launches itself): every rank runs every stage, rank 0 logs and prints.
"""

from __future__ import annotations

import atexit
import json
import shutil
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import torch

from kvt.config.schema import KLDistillConfig, PairConfig, SpeedConfig
from kvt.data.base import Doc, DocSet, Example
from kvt.evals.base import BenchItem
from kvt.evals.benches.core import BenchBase

STAGES = ("stage1", "stage2", "answers", "eval")
"""``all``; ``loop`` (CPU only, real data pins) runs on its own."""


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _peak_reset() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def _peak() -> float:
    return round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else 0.0


class _Timer:
    """Wraps ``obj.name`` to accumulate synchronized wall seconds per call (restored on exit)."""

    def __init__(self, obj: object, name: str) -> None:
        self.obj, self.name, self.calls = obj, name, []

    def __enter__(self) -> _Timer:
        self.real = getattr(self.obj, self.name)
        real, calls = self.real, self.calls

        def timed(*a, **k):  # noqa: ANN002, ANN003, ANN202
            _sync()
            t0 = time.perf_counter()
            out = real(*a, **k)
            _sync()
            calls.append(time.perf_counter() - t0)
            return out

        setattr(self.obj, self.name, timed)
        return self

    def __exit__(self, *exc: object) -> None:
        setattr(self.obj, self.name, self.real)


@dataclass
class _Bench(BenchBase):
    """An in-memory bench of synthetic items (registered under a ``perf-*`` name for one measurement)."""

    rows: list[BenchItem] = field(default_factory=list)

    def items(self, which, *, prompt, rules):  # noqa: ANN001, ANN201
        return list(self.rows)


@dataclass
class Perf:
    """One pair's loaded models and synthetic inputs."""

    pair: PairConfig
    map_name: str
    n: int
    preset: str | None = None
    log: Callable[[str], None] = print
    speed: SpeedConfig | None = None      # the base speed (a pipeline's ``[speed]``; None: the defaults), pair's over it

    def __post_init__(self) -> None:
        from kvt.config.load import load_evals, load_globals, load_models
        from kvt.models import registry
        from kvt.models.placement import perf_need
        from kvt.pipeline.tensor_parallel import rank_layout as step_layout

        self.models, self.rules, self.evals = load_models(), load_globals(), load_evals()
        from kvt.config.load import load_method

        self.method = load_method(self.preset) if self.preset else self.pair.maps[self.map_name].method
        self.speed = (self.speed or SpeedConfig()).over(self.pair.speed)
        self.src_spec, self.tgt_spec = self.models[self.pair.source], self.models[self.pair.receiver]
        tokens, work = perf_need(self.rules, self.method, self.src_spec, self.tgt_spec)
        lay = step_layout(self.src_spec, self.tgt_spec, tokens, train=work)
        t0 = time.perf_counter()
        self.src = registry.load(self.src_spec, lay.placement("source"), speed=self.speed)
        self.tgt = registry.load(self.tgt_spec, lay.placement("receiver"), train=True, speed=self.speed)
        from kvt.fit import token_features
        from kvt.maps import tokfeat

        tokfeat.enable(self.src, token_features(self.method))   # as kvt.fit.Models
        from kvt.fit import band

        if band(self.method) != "relative":
            from kvt.models.gemma4 import enable_type_bands_for

            enable_type_bands_for(self.src, None)
        self.load_s = round(time.perf_counter() - t0, 2)
        self.tok = self.tgt.tok
        self.gen = torch.Generator().manual_seed(0)
        self.tmp = Path(tempfile.mkdtemp(prefix="kvt-perf-"))
        atexit.register(shutil.rmtree, self.tmp, ignore_errors=True)   # checkpoints / stats of the timed run (GBs)
        self.base = None

    def ids(self, n: int) -> tuple[int, ...]:
        hi = min(len(self.tok), 100_000)
        return tuple(int(i) for i in torch.randint(1000, hi, (n,), generator=self.gen))

    # -- stage 1 ------------------------------------------------------------------------------------------------------
    def stage1(self, n_docs: int, context_len: int | None = None) -> dict[str, object]:
        ctx, out, moments, _ = self._stage1_context(n_docs, context_len)
        s1 = self.method.stage1
        from kvt.methods.base import stage1_plugin

        plugin = stage1_plugin(s1.kind)
        if plugin.stats == "moments":
            moments()
        _sync()
        t0 = time.perf_counter()
        self.base, _ = plugin().fit(s1, ctx)
        _sync()
        out["solve_and_select_s"] = round(time.perf_counter() - t0, 2)
        out["peak_gib"] = _peak()
        return out

    def nu_sweep(self, n_docs: int, nus: tuple[int, ...]) -> dict[str, object]:
        """``kvt fit --stage1-only``'s work after the moments: every nu solved, one held-out pass (NLL + NRMSE)."""
        from kvt.methods.reldepth_ridge import sweep

        ctx, out, moments, release = self._stage1_context(n_docs, None)
        moments()
        _sync()
        t0 = time.perf_counter()
        got = sweep(self.method.stage1, nus, ctx, release=release)   # type: ignore[arg-type]
        _sync()
        out["sweep_s"] = round(time.perf_counter() - t0, 2)
        out["rows"] = [{"nu": r.nu, "solve_s": round(r.solve_s, 2), "nrmse": r.heldout.nrmse()["pooled"],
                        "heldout_nll": None if r.heldout.invalid else sum(r.heldout.nlls) / len(r.heldout.nlls)}
                       for r in got]
        out["peak_gib"] = _peak()
        return out

    def _stage1_context(self, n_docs: int, context_len: int | None):  # noqa: ANN202
        """A stage-1 context over ``n_docs`` synthetic docs (+ a quarter as select docs), its output dict, the
        timed moments call and the call that drops the moments (as ``kvt fit`` before a nu sweep's held-out pass)."""
        from kvt.data.corpora import raw_prefix
        from kvt.methods.base import Stage1Context, stage1_plugin
        from kvt.models.base import feature_groups, routing
        from kvt.stats.capture import capture_moments, capture_set, free_device_memory
        from kvt.stats.gather import full_cache
        from kvt.store.checkpoint import Checkpoint

        s1 = self.method.stage1
        d = s1.docs
        L = context_len or d.context_len
        pre = raw_prefix(self.src_spec, self.tgt_spec, self.tok)
        n_sel = max(1, n_docs // 4) if d.n_select > 0 else 0   # no held-out docs: the fit runs no held-out pass
        docs = [Doc(id=f"d{i}", ids=pre + self.ids(L - len(pre)), family=None) for i in range(n_docs + n_sel)]
        ds = DocSet.of("perf", docs[:n_docs], docs[n_docs:])
        src_cache, tgt_cache = full_cache(self.src), full_cache(self.tgt)   # whole models' (as kvt fit), not a rank's
        from kvt.fit import band

        if band(self.method) == "relative":
            route = routing(type(self.src), type(self.tgt), src_cache, tgt_cache)
        else:   # as kvt.fit.fit_inputs (the source's cache carries the type-band slots once switched on)
            from kvt.models.gemma4 import type_band_routes

            route = type_band_routes(src_cache, tgt_cache)
        groups = feature_groups(route, src_cache)
        from kvt.fit import token_features
        from kvt.maps import tokfeat

        if token_features(self.method) != "none":   # as kvt.fit.fit_inputs
            groups = tokfeat.with_tokens(groups, token_features(self.method), tokfeat.hidden_size(self.src.model.config))
        plugin = stage1_plugin(s1.kind)
        out: dict[str, object] = {"docs": n_docs, "select_docs": n_sel, "context_len": L, "stride": d.stride}
        _peak_reset()
        mom: dict[str, object] = {}

        def moments():  # noqa: ANN202
            if "m" not in mom:
                _sync()
                t0 = time.perf_counter()
                mom["m"] = capture_moments(self.src, self.tgt, ds, route, groups, stride=d.stride,
                                           target_cov=plugin.target_cov,
                                           ckpt=Checkpoint("perf-moments", {"t": time.time()}, root=self.tmp / "m"),
                                           speed=replace(self.speed, moments_checkpoint_docs=10**6), log=self.log)
                _sync()
                out["capture_moments_s_per_doc"] = round((time.perf_counter() - t0) / n_docs, 3)
            return mom["m"]

        def release() -> None:
            mom.clear()
            free_device_memory()

        def captures():  # noqa: ANN202
            return capture_set(self.src, self.tgt, ds, stride=d.stride, query_every=s1.query_every,  # type: ignore[union-attr]
                               min_gap=s1.min_gap, sinks=s1.sinks, speed=self.speed, log=self.log)  # type: ignore[union-attr]

        ctx = Stage1Context(pair=self.pair, map_name=self.map_name, method=self.method, src_spec=self.src_spec,
                            tgt_spec=self.tgt_spec, src_cache=src_cache, tgt_cache=tgt_cache, routing=route,
                            groups=groups, docs=lambda: ds, moments=moments, captures=captures,
                            models=lambda: (self.src, self.tgt),
                            ckpt=Checkpoint("perf-stage1", {"t": time.time()}, root=self.tmp / "s1"),
                            speed=self.speed, log=self.log)
        return ctx, out, moments, release

    # -- stage 2 ------------------------------------------------------------------------------------------------------
    def stage2(self, n_train: int, steps: int) -> dict[str, object]:
        from kvt.methods.base import Stage2Context, stage2_plugin
        from kvt.store.checkpoint import Checkpoint
        from kvt.train.base import Stage2Data
        from kvt.train.batching import PairObjective
        from kvt.train.teacher import memo_for

        s2 = self.method.stage2
        if not isinstance(s2, KLDistillConfig):
            return {"skipped": f"stage 2 {None if s2 is None else s2.kind} is not timed (kl_distill only)"}
        if self.base is None:
            self.stage1(2, context_len=min(self.method.stage1.docs.context_len, 4096))
        cap = getattr(s2.data, "prompt_cap", None) or s2.data.context_len - s2.cont.length

        def ex(i: int) -> Example:
            p = int(cap * (0.25 + 0.75 * torch.rand((), generator=self.gen)))
            return Example(id=f"e{i}", prefix=self.ids(p), cont=self.ids(s2.cont.length), thinking=None, group=f"e{i}")

        n_held = max(2, n_train // 2)
        train, held = [ex(i) for i in range(n_train)], [ex(10_000 + i) for i in range(n_held)]
        every = max(1, steps // 2)
        cfg = replace(s2, optim=replace(s2.optim, steps=steps, warmup_steps=1), heldout=replace(s2.heldout, every=every))
        data = Stage2Data(kind="selfstudy", train=tuple(train), heldout=tuple(held), inputs_key="perf", sha="perf")
        rows = sum(len(e.cont) for e in (*train, *held))
        teacher = memo_for(replace(self.speed, heldout_teacher_disk=False), device=self.tgt.input_device,
                           receiver=self.tgt_spec.name, need_bytes=rows * len(self.tok) * 2)
        stop = type("NoStop", (), {"requested": staticmethod(lambda: "none")})()
        ctx = Stage2Context(pair=self.pair, map_name=self.map_name, method=self.method, src=self.src, tgt=self.tgt,
                            data=data, teacher=teacher, rollout=None,   # type: ignore[arg-type]
                            ckpt=Checkpoint("perf-stage2", {"t": time.time()}, root=self.tmp / "s2"), speed=self.speed,
                            stop=stop, log=self.log)
        _peak_reset()
        with _Timer(PairObjective, "heldout_kl") as checks, _Timer(torch.optim.AdamW, "step") as opt:
            _sync()
            t0 = time.perf_counter()
            _, rec = stage2_plugin(cfg.kind)().train(cfg, self.base.to(self.tgt.input_device), ctx)   # type: ignore[union-attr]
            _sync()
            total = time.perf_counter() - t0
        train_s = total - sum(checks.calls)
        n_steps = max(1, len(opt.calls))
        later = checks.calls[1:] or checks.calls
        return {"train_examples": n_train, "heldout_examples": n_held, "steps": n_steps,
                "eff_batch": cfg.optim.eff_batch, "s_per_step": round(train_s / n_steps, 3),
                "heldout_check_s": [round(c, 2) for c in checks.calls],
                "heldout_s_per_example": round(sum(later) / len(later) / n_held, 3),
                "heldout_check_s_at_recipe_n": round(sum(later) / len(later) / n_held * s2.data.n_heldout, 1),
                "speed": rec.get("speed"), "peak_gib": _peak()}

    # -- answers ------------------------------------------------------------------------------------------------------
    def answers(self, rows: int) -> dict[str, object]:
        from kvt.gen.base import GenRequest
        from kvt.gen.local import LocalGenerator
        from kvt.models import chat

        cap = getattr(getattr(self.method.stage2, "data", None), "answers_cap", None) or 1024
        fmt = chat.for_spec(self.tgt_spec, self.tok)
        reqs = []
        for i in range(rows):
            think = i % 2 == 0
            tail = chat.tail_ids(fmt, self.tok, think)
            user = chat.user_ids(fmt, self.tok, self.tok.decode(list(self.ids(500 + (i * 977) % 7000))),
                                 thinking=think)
            reqs.append(GenRequest(row_id=f"r{i}", prompt_ids=tuple(user + tail), messages=None, thinking=think,
                                   max_new=cap - len(tail), sampling=self.tgt_spec.sampling.for_thinking(think),
                                   seed=i, stop_ids=frozenset()))
        got: list[int] = []
        gen = LocalGenerator.from_adapter(self.tgt, speed=self.speed, loop=self.rules.loop)
        _peak_reset()
        _sync()
        t0 = time.perf_counter()
        try:
            gen.run(reqs, lambda r: got.append(r.gen_tokens), done=frozenset())
        finally:
            gen.close()
        _sync()
        wall = time.perf_counter() - t0
        return {"rows": rows, "cap": cap, "tokens": sum(got), "s": round(wall, 2), "tok_per_s": round(sum(got) / wall, 1),
                "peak_gib": _peak()}

    # -- eval ---------------------------------------------------------------------------------------------------------
    def _eval(self, eval_id: str, items: Sequence[BenchItem], n: int) -> dict[str, object]:
        from kvt.config.schema import BackendId
        from kvt.evals import benches
        from kvt.evals.base import ArmId
        from kvt.evals.run import Loaded, run_loaded
        from kvt.gen.local import LocalGenerator, served_hf
        from kvt.store.rowlog import read_with_shards

        base = self.evals.evals[eval_id]
        name = f"perf-{base.dataset}"                     # its own dataset / bench: never the real eval's results
        benches.BENCHES[name] = _Bench(name=name, rows=list(items))
        spec = replace(base, id=f"{name}@{eval_id.partition('@')[2]}", dataset=name, bench=name, n=n,
                       budget_retry=None)
        arm = ArmId(kind="native", label="native:receiver", model=self.tgt_spec.name, backend=BackendId(kind="hf"))
        gen = None if spec.mode == "choice" else LocalGenerator.from_adapter(self.tgt, speed=self.speed,
                                                                              loop=self.rules.loop)
        loaded = Loaded(model=self.tgt_spec, tok=self.tok, decoder=self.tgt, generator=gen, served=served_hf(self.tgt))
        root = self.tmp / name
        _peak_reset()
        _sync()
        t0 = time.perf_counter()
        try:
            with torch.inference_mode():
                base = run_loaded(spec, arm, loaded, models={self.tgt_spec.name: self.tgt_spec}, n=n, items="eval",
                                  shard=None, n_shards=1, speed=self.speed, rules=self.rules,
                                  root=lambda rel: root / rel)
        finally:
            if gen is not None:
                gen.close()
            del benches.BENCHES[name]
        _sync()
        wall = time.perf_counter() - t0
        _, rows = read_with_shards(base)
        toks = sum(int(r.get("gen_tokens") or 0) for r in rows.values())
        out = {"eval": eval_id, "items": n, "s": round(wall, 2), "items_per_s": round(n / wall, 3), "peak_gib": _peak()}
        if spec.mode != "choice":
            out.update(budget=spec.budget_first, decode_tokens=toks, decode_tok_per_s=round(toks / wall, 1))
        return out

    def eval(self, n: int, *, choice_eval: str = "quality@off", gen_eval: str = "zebralogic@on") -> dict[str, object]:
        L = self.method.stage1.docs.context_len // 4
        docs = [self.tok.decode(list(self.ids(L))) for _ in range(max(1, n // 10))]
        choice = [BenchItem(id=f"c{i}", doc=f"doc{i // 10}", context=docs[(i // 10) % len(docs)] + "\n\n",
                            question=self.tok.decode(list(self.ids(40))),
                            options=tuple(self.tok.decode(list(self.ids(8))) for _ in range(4)), gold="A")
                  for i in range(n)]
        gen = [BenchItem(id=f"g{i}", doc=f"g{i}", context="", question=self.tok.decode(list(self.ids(300))),
                         options=(), gold="") for i in range(n)]
        return {"choice": self._eval(choice_eval, choice, n), "generate": self._eval(gen_eval, gen, n)}


def loop(pair: str, map_name: str) -> dict[str, object]:
    """The iteration loop's fixed costs (module doc)."""
    from kvt.config.load import config_root
    from kvt.data.corpora import stage1_docs
    from kvt.fit import fit_inputs
    from kvt.pipeline.dag import load_context, nodes, plan

    d = config_root() / "pipelines"
    pipe = next(p for p in (*sorted(d.glob("*.toml")), *sorted(d.glob("archive/*.toml"))) if f'"{pair}"' in p.read_text())
    out: dict[str, object] = {"pipeline": pipe.stem}

    def timed(name: str, fn: Callable[[], object]) -> object:
        t0 = time.perf_counter()
        got = fn()
        out[name] = round(time.perf_counter() - t0, 3)
        return got

    ctx = load_context(pipe)
    dag = timed("plan_s", lambda: plan(ctx))
    timed("nodes_s", lambda: nodes(load_context(pipe)))
    fi = timed("fit_inputs_first_s", lambda: fit_inputs(ctx, pair, map_name))
    timed("select_docs_uncached_s", lambda: stage1_docs(fi.method.stage1.docs, fi.src, fi.tgt, fi.tok,  # type: ignore[attr-defined]
                                                        ctx.rules.docs))
    fresh = load_context(pipe)
    timed("fit_inputs_new_process_s", lambda: fit_inputs(fresh, pair, map_name))
    timed("fit_inputs_memo_s", lambda: fit_inputs(fresh, pair, map_name))

    def reconcile() -> int:
        done = 0
        for n in dag.steps.values():   # type: ignore[attr-defined]
            try:
                done += bool(n.done())
            except Exception:  # noqa: BLE001 - as the runner: a broken predicate is "not done"
                pass
        return done

    out["done"] = timed("reconcile_s", reconcile)
    out["steps"] = len(dag.steps)   # type: ignore[attr-defined]
    return out


def perf_degree(pair: str, *, map_name: str | None, preset: str | None, speed: SpeedConfig | None = None) -> int:
    """The tensor-parallel degree ``kvt perf`` runs ``pair`` at on this host's GPUs (the training layout of the timed
    recipe under the pair's ``tensor_parallel``, as a pipeline plans it): 1 = one process."""
    from kvt.config.load import load_globals, load_method, load_models, load_pair
    from kvt.models.placement import Gpus, perf_need
    from kvt.pipeline.tensor_parallel import plan_layout

    if map_name is None and preset is None:
        return 1
    p = load_pair(pair, maps=() if map_name is None else (map_name,))
    method = load_method(preset) if preset else p.maps[str(map_name)].method
    models, speed = load_models(), (speed or SpeedConfig()).over(p.speed)
    tokens, work = perf_need(load_globals(), method, models[p.source], models[p.receiver])
    lay = plan_layout(models[p.source], models[p.receiver], Gpus.detect(), tokens, train=work,
                      degree=speed.tensor_parallel)
    return lay.tp


def perf(pair: str, stage: str, *, n: int, map_name: str | None = None, preset: str | None = None,
         steps: int = 6, nus: tuple[int, ...] = (), speed: SpeedConfig | None = None) -> dict[str, object]:
    """Time ``stage`` (or ``all``) of ``pair``'s map recipe ``map_name``, or of method preset ``preset`` on the pair's
    models (e.g. ``kvlingo`` on the 0.6B -> 1.7B smoke pair), at size ``n``; ``speed`` = the base speed knobs (``kvt
    perf --speed-of <pipeline>``: that pipeline's ``[speed]``, as its steps run; default: the defaults), the pair's
    over them."""
    from kvt.config.load import load_pair

    if map_name is None and preset is None:
        raise ValueError("kvt perf: give --map or --preset")
    p = load_pair(pair, maps=() if map_name is None else (map_name,))
    name = map_name or str(preset)
    if stage == "loop":
        return {"pair": pair, "map": name, "loop": loop(pair, name)}
    from kvt.dist import tp

    pf = Perf(p, name, n, preset, log=print if tp.is_main else lambda s: None, speed=speed)
    import transformers

    out: dict[str, object] = {
        "pair": pair, "map": preset or name, "n": n, "load_s": pf.load_s, "tensor_parallel": tp.world,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__, "tf": transformers.__version__, "time": time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                                                         time.gmtime())}
    for s in STAGES if stage == "all" else (stage,):
        if s == "nu":
            out[s] = pf.nu_sweep(n, nus)
        elif s == "stage1":
            out[s] = pf.stage1(n)
        elif s == "stage2":
            out[s] = pf.stage2(max(n, 2 * pf.method.stage2.optim.eff_batch) if pf.method.stage2 else n, steps)  # type: ignore[union-attr]
        elif s == "answers":
            out[s] = pf.answers(n)
        elif s == "eval":
            out[s] = pf.eval(n)
        else:
            raise ValueError(f"unknown stage {s!r} (one of {STAGES}, loop or all)")
        pf.log(json.dumps({s: out[s]}, default=str))
    return out
