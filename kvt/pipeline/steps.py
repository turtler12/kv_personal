"""Step kinds (``STEP_KINDS``: what each kind does, its outputs, ``done()`` and resume unit, and its body factory) and
``kvt step <key> --pipeline P``, the one way to run a DAG node (the runner's subprocess, or by hand).

A body factory ``(node, ctx) -> StepBody`` reads the node's ``spec.args`` (plain JSON) and the plan context. Bodies are
registered with :func:`register_body`; a kind without one cannot run (``kvt run`` refuses it before claiming the
pipeline). Every ``done()`` is a predicate on the (hot mirror of the) durable outputs; content keys (answers / stats /
run / result / control keys) are resolved by the body from configs + data pins (``kvt.fit.fit_inputs``), so the
eval, score and plot bodies find the map a fit wrote without any pointer file. The paid parity report is not a step:
run ``kvt.gen.parity`` by hand, when asked for.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from kvt.pipeline.base import StepKey

if TYPE_CHECKING:
    from kvt.config.schema import EvalSpec, ModelSpec, PairConfig, SpeedConfig
    from kvt.evals.run import Loaded
    from kvt.models.placement import Gpus
    from kvt.pipeline.base import StepContext
    from kvt.pipeline.dag import Node, PlanContext
    from kvt.train.base import Stage2Data

log = logging.getLogger(__name__)


class NoStepBody(NotImplementedError):
    """No body factory is registered for a step kind."""


class StepBody(Protocol):
    """The work of one node (``kvt.pipeline.base.Step`` minus the DAG fields)."""

    def outputs(self) -> tuple[str, ...]: ...

    def inputs(self) -> tuple[str, ...]: ...

    def resume_rels(self) -> tuple[str, ...]: ...

    def result_key(self) -> str | None: ...

    def done(self) -> bool: ...

    def run(self, ctx: StepContext) -> None: ...


BodyFactory = Callable[["Node", "PlanContext"], StepBody]


@dataclass
class StepKindInfo:
    """``doc`` = what the kind does / writes / when it is done / what it resumes from (``kvt list steps``)."""

    doc: str
    body: BodyFactory | None = None


STEP_KINDS: dict[str, StepKindInfo] = {
    "weights": StepKindInfo("pinned weights + tokenizer of one model into its own HF cache (hot only); done = the "
                            "snapshot is cached"),
    "scorer_env": StepKindInfo("one harness scorer's environment (_hot/scorer_envs/<scorer>@<version>); done = built"),
    "answers": StepKindInfo("receiver answer set (policy/<receiver>/<answers_key>/); done = rows >= n; resumes per row"),
    "traces": StepKindInfo("receiver traces on a bench's task_train / task_val items (results/<traces eval>/...); "
                           "done = rows >= n; resumes per row"),
    "stats": StepKindInfo("stage-1 moments (stats/<pair>/<stats_key>/); done = record exists; resumes every N docs"),
    "fit": StepKindInfo("one map: stage 1 (+ stage 2) -> maps/<pair>/<run_key>/; done = record exists; resumes at "
                        "every held-out check"),
    "control": StepKindInfo("one A+LoRA / A+FT control -> controls/<pair>/<control_key>/; done = record exists"),
    "native": StepKindInfo("native / qonly arm rows (results/<eval>/native/<model>/); done = rows >= n; per row"),
    "eval": StepKindInfo("mapped / control arm rows (results/<eval>/<mapped|control>/<pair>/); done = rows >= n"),
    "score": StepKindInfo("score file of one result file (<result>.scores/<scorer>.jsonl); done = no pending row "
                          "among the first n"),
    "plot": StepKindInfo("one plot of the pipeline (runs/<p>/plots/<plot>-<phase>.png + .json)"),
}


def register_body(kind: str) -> Callable[[BodyFactory], BodyFactory]:
    """Decorator: register the body factory of a step kind."""
    def deco(fn: BodyFactory) -> BodyFactory:
        info = STEP_KINDS[kind]
        if info.body is not None and info.body is not fn:
            raise ValueError(f"step kind {kind!r} has two body factories")
        info.body = fn
        return fn
    return deco


def missing_bodies(kinds: set[str]) -> list[str]:
    return sorted(k for k in kinds if STEP_KINDS[k].body is None)


# ------------------------------------------------------------------------------------------------- weights
def fetch_weights(spec: ModelSpec, *, local_only: bool = False) -> Path | None:
    """The pinned weight snapshot of ``spec`` in its own HF cache (downloaded unless ``local_only``; then None when
    it is not cached). A download also fetches the pinned tokenizer. A local checkpoint directory (``hf_id`` is a
    path) is its own snapshot."""
    if Path(spec.hf_id).is_dir():
        return Path(spec.hf_id)
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    from kvt import paths
    from kvt.models.fp8_dequant import WEIGHT_PATTERNS

    try:
        snap = snapshot_download(repo_id=spec.hf_id, revision=spec.revision, allow_patterns=list(WEIGHT_PATTERNS),
                                 cache_dir=str(paths.weights_cache(spec.hf_cache)), local_files_only=local_only)
    except LocalEntryNotFoundError:
        return None
    if not local_only:
        from kvt.models.registry import load_tokenizer

        load_tokenizer(spec)
    return Path(snap)


@dataclass
class WeightsBody:
    spec: ModelSpec

    def outputs(self) -> tuple[str, ...]:
        return ()

    def inputs(self) -> tuple[str, ...]:
        return ()

    def resume_rels(self) -> tuple[str, ...]:
        return ()

    def result_key(self) -> str | None:
        return None

    def done(self) -> bool:
        return fetch_weights(self.spec, local_only=True) is not None

    def run(self, ctx: StepContext) -> None:
        ctx.log(f"weights {self.spec.name}: {fetch_weights(self.spec)}")


@register_body("weights")
def _weights(node: Node, ctx: PlanContext) -> StepBody:
    return WeightsBody(ctx.models[str(node.spec.args["model"])])


# ------------------------------------------------------------------------------------------------- shared helpers
def local_devices() -> tuple[str, ...] | None:
    """None on a GPU host (the derived layout decides placement, ``placement.step_layout``), ``("cpu",)`` without
    CUDA."""
    import torch

    return None if torch.cuda.is_available() else ("cpu",)


@dataclass
class _Body:
    """Defaults of a body: no inputs, no resume state."""

    node: Node
    ctx: PlanContext

    @property
    def args(self) -> Mapping[str, object]:
        return self.node.spec.args

    def inputs(self) -> tuple[str, ...]:
        return ()

    def resume_rels(self) -> tuple[str, ...]:
        return ()

    def result_key(self) -> str | None:
        return None


# ------------------------------------------------------------------------------------------------- answers
@dataclass
class AnswersBody(_Body):
    """The receiver's answer set to the first ``rows`` prompt rows (``kvt.fit.answer_set``: a stored set of the same
    content is reused)."""

    def __post_init__(self) -> None:
        from kvt.fit import answer_set

        a = self.args
        self.pair = self.ctx.pairs[str(a["pair"])]
        self.recv = self.ctx.models[str(a["receiver"])]
        self.tok = self.ctx.tokenizer(self.recv.name)
        self.pset = self.ctx.prompt_set(str(a["prompts"]))
        self.header = answer_set(self.ctx, self.pair, int(a["cap"]), self.tok, self.pset)   # type: ignore[call-overload]
        self.rows = self.pset.rows[:int(a["rows"])]                                          # type: ignore[call-overload]

    def outputs(self) -> tuple[str, ...]:
        from kvt import paths

        return (paths.policy_rel(self.recv.name, self.header.answers_key),)

    def result_key(self) -> str | None:
        return self.header.answers_key

    def done(self) -> bool:
        from kvt.gen.answers import read_answers

        have = read_answers(self.header)
        return all(r.id in have for r in self.rows)

    def run(self, sctx: StepContext) -> None:
        from kvt.gen.answers import ensure_answers, extend_seed_index, read_index_map

        backend = self.ctx.backend(str(self.args["backend"]))
        if dict(backend.identity()) != dict(self.header.backend):
            raise RuntimeError(f"answer set {self.header.answers_key} is a stored {self.header.backend} set with "
                               f"{len(self.rows)} rows wanted; it is read-only here")
        rules = self.ctx.rules
        if backend.kind == "openrouter":
            from kvt.gen.openrouter import OpenRouterGenerator

            assert backend.endpoint is not None
            gen = OpenRouterGenerator(self.recv, backend.endpoint, speed=sctx.speed, reask=rules.reask, tok=self.tok)
        else:
            from kvt.gen.local import LocalGenerator
            from kvt.models import registry
            from kvt.models.base import Placement
            from kvt.models.placement import stage_tokens, step_layout

            devs = local_devices()
            tokens = int(self.args.get("tokens", stage_tokens(rules)))   # type: ignore[call-overload]  # as planned
            place = Placement(devs) if devs else step_layout(None, self.recv, tokens,
                                                             train=False).placement("receiver")
            adapter = registry.load(self.recv, place, speed=sctx.speed)
            gen = LocalGenerator.from_adapter(adapter, speed=sctx.speed, loop=rules.loop)
        index = extend_seed_index(read_index_map(self.header), [r.id for r in self.rows])
        try:
            ensure_answers(self.header, self.rows, index, receiver=self.recv, generator=gen, tok=self.tok,
                           reask=rules.reask)
        finally:
            gen.close()


# ------------------------------------------------------------------------------------------------- stats / fit
@dataclass
class FitBody(_Body):
    """``stats`` (the moments only) or ``fit`` (one map) of ``(pair, map)``: :mod:`kvt.fit`."""

    stats_only: bool = False

    def __post_init__(self) -> None:
        from kvt.fit import fit_inputs

        self.fi = fit_inputs(self.ctx, str(self.args["pair"]), str(self.args["map"]))

    def outputs(self) -> tuple[str, ...]:
        from kvt import paths

        fi = self.fi
        if self.stats_only:
            return (paths.stats_rel(fi.pair.name, fi.stats_key),)   # type: ignore[arg-type]
        return (paths.map_rel(fi.pair.name, fi.run_key),)

    def inputs(self) -> tuple[str, ...]:
        from kvt import paths

        fi, out = self.fi, []
        if fi.stats_key is not None and not self.stats_only:
            out.append(paths.stats_rel(fi.pair.name, fi.stats_key))
        if fi.answers is not None:
            out.append(paths.policy_rel(fi.tgt.name, fi.answers.answers_key))
        s2 = fi.method.stage2
        if s2 is not None and s2.data.kind == "traces":
            spec = self.ctx.evals.evals[s2.data.traces_eval]   # type: ignore[union-attr]
            out += [paths.result_rel(spec.id, f"native/{fi.tgt.name}", str(k)) for k in fi.stage2_inputs.values()]  # type: ignore[union-attr]
        return tuple(out)

    def resume_rels(self) -> tuple[str, ...]:
        return self.fi.resume_rels()

    def result_key(self) -> str | None:
        return self.fi.stats_key if self.stats_only else self.fi.run_key

    def done(self) -> bool:
        from kvt import paths

        fi = self.fi
        if self.stats_only:   # its own moments, or a token-feature recipe's that hold them (kvt.fit.moments_files)
            from kvt.fit import moments_files

            return any(p.exists() for p in moments_files(fi))
        return paths.hot(paths.map_record_rel(fi.pair.name, fi.run_key)).exists()

    def run(self, sctx: StepContext) -> None:
        from kvt.fit import Models, fit, moments
        from kvt.pipeline.ledger import LedgerStopSignal

        devs = local_devices()
        if self.stats_only:
            moments(self.fi, Models(self.fi, sctx.speed, train=False, devices=devs, step="stats"), speed=sctx.speed,
                    log=sctx.log, keep=False)
            return
        fit(self.fi, speed=sctx.speed, stop=LedgerStopSignal(self.node.key), log=sctx.log, devices=devs)


# ------------------------------------------------------------------------------------------------- controls
def control_ref(ctx: PlanContext, pair: PairConfig, name: str) -> tuple[str, Stage2Data | None]:
    """(control_key, None) of a pair's control (the data are built only by :class:`ControlBody`)."""
    from kvt.config.keys import canonical_json, control_key
    from kvt.config.schema import LoraKLControl
    from kvt.fit import _traces_keys

    c = pair.controls[name].control
    if not isinstance(c, LoraKLControl):
        raise NotImplementedError(f"{pair.name}:control:{name}: SFT controls need a target-example builder in "
                                  "kvt/data (gold / traces / eval_rows targets), which does not exist yet")
    src, tgt = ctx.models[pair.source], ctx.models[pair.receiver]
    data_key = canonical_json(_traces_keys(ctx, c.data, tgt))
    return control_key(control=c, model=src, receiver=tgt, data_key=data_key, rules=ctx.rules), None


@dataclass
class ControlBody(_Body):
    """One A+LoRA control (``kvt.controls.finetune.train_lora_kl``) on the receiver's trace rows."""

    def __post_init__(self) -> None:
        self.pair = self.ctx.pairs[str(self.args["pair"])]
        self.name = str(self.args["control"])
        self.key, _ = control_ref(self.ctx, self.pair, self.name)

    def outputs(self) -> tuple[str, ...]:
        from kvt import paths

        return (paths.control_rel(self.pair.name, self.key),)

    def resume_rels(self) -> tuple[str, ...]:
        from kvt import paths
        from kvt.config.keys import job_key

        return (paths.resume_rel(self.key, job_key("control", self.key, {})),)

    def result_key(self) -> str | None:
        return self.key

    def done(self) -> bool:
        from kvt import paths

        return paths.hot(paths.control_record_rel(self.pair.name, self.key)).exists()

    def run(self, sctx: StepContext) -> None:
        from kvt import paths
        from kvt.config.keys import job_key
        from kvt.controls.finetune import ControlContext, train_lora_kl
        from kvt.data.examples import trace_examples
        from kvt.evals.protocol import build_prompt
        from kvt.evals.traces import load_traces, task_items
        from kvt.fit import _traces_keys
        from kvt.models import registry
        from kvt.models.base import Placement
        from kvt.pipeline.ledger import LedgerStopSignal
        from kvt.store.checkpoint import Checkpoint
        from kvt.train.teacher import memo_for

        c, rules = self.pair.controls[self.name].control, self.ctx.rules
        src, tgt = self.ctx.models[self.pair.source], self.ctx.models[self.pair.receiver]
        d, spec = c.data, self.ctx.evals.evals[c.data.traces_eval]   # type: ignore[union-attr]
        tok = self.ctx.tokenizer(tgt.name)
        keys = _traces_keys(self.ctx, d, tgt)   # type: ignore[arg-type]
        data = trace_examples(d, c.cont, rules.traces, lambda it: build_prompt(spec, it, tgt, tok, qonly=False),  # type: ignore[arg-type,union-attr]
                              task_items(spec, "task_train", d.n_train, rules=rules),
                              task_items(spec, "task_val", d.n_heldout, rules=rules),
                              load_traces(spec, tgt, "task_train", n=d.n_train, rules=rules),
                              load_traces(spec, tgt, "task_val", n=d.n_heldout, rules=rules), tgt, tok,
                              train_key=str(keys["train"]), val_key=str(keys["val"]))
        from kvt.models.placement import stage_tokens, step_layout

        devs = local_devices()
        loader = None if devs is None else (
            lambda spec_, place, train: registry.load(spec_, Placement(devs), train=train, speed=sctx.speed))
        rows = sum(len(e.cont) for e in (*data.train, *data.heldout))
        teacher = memo_for(sctx.speed, device=devs[0] if devs else "cuda:0", receiver=tgt.name,
                           need_bytes=rows * len(tok) * 2)
        cctx = ControlContext(pair=self.pair, name=self.name, source=src, receiver=tgt,
                              layout=step_layout(src, tgt, stage_tokens(rules), train=True),
                              data=data, teacher=teacher, control_key=self.key,
                              out_dir=paths.hot(paths.control_rel(self.pair.name, self.key)),
                              ckpt=Checkpoint(job_key("control", self.key, {}), {"data": data.sha}, owner=self.key),
                              speed=sctx.speed, stop=LedgerStopSignal(self.node.key), log=sctx.log, loader=loader)
        train_lora_kl(c, cctx)   # type: ignore[arg-type]


# ------------------------------------------------------------------------------------------------- eval rows
_HELD: dict[str, object] = {}
"""``"arm"`` -> ((ArmId, SpeedConfig), Loaded): the arm this process has loaded (:meth:`EvalBody.loaded`);
``"batch"`` -> [(ArmId, tokens)]: the most tokens any node of this process needs per arm (:func:`run_step`)."""


def release_arm() -> None:
    """Close the held arm's generator and free its models (the end of a ``kvt step`` process, another arm, a
    failure)."""
    held = _HELD.pop("arm", None)
    if held is None:
        return
    gen = held[1].generator   # type: ignore[index]
    del held
    if gen is not None:
        gen.close()
    del gen
    import gc

    gc.collect()
    from kvt.stats.capture import free_device_memory

    free_device_memory()


def pair_items_of(ctx: PlanContext, spec: EvalSpec, pair: str, n: int) -> tuple[list[str], int]:
    """(answered item ids, skipped) of ``pair`` on ``spec``'s eval set at size ``n``: the D29 rule
    (``kvt.evals.lengths.pair_walk`` over the source's and receiver's own item lengths and the items their native
    endpoints refuse), cached per plan context."""
    from kvt.evals.benches import bench
    from kvt.evals.lengths import pair_lengths, pair_walk, pair_window

    def walk() -> tuple[list[str], int]:
        p = ctx.pairs[pair]
        every = eval_items_of(ctx, spec, "eval")
        window = pair_window(p, ctx.models, ctx.rules)
        lens = pair_lengths(spec, every, p, ctx.models, ctx.tokenizer, bench_version=bench(spec.bench).version, n=n,
                            window=window)
        return pair_walk([it.id for it in every], n, window, lens, pair_refused_of(ctx, spec, pair))

    return ctx.cached(("pair_items", spec.id, pair, n), walk)


def pair_refused_of(ctx: PlanContext, spec: EvalSpec, pair: str) -> frozenset[str]:
    """The eval-set items a native endpoint of ``pair`` refuses (``kvt.evals.lengths.pair_refused``), cached."""
    from kvt.evals.lengths import pair_refused

    return ctx.cached(("pair_refused", spec.id, pair), lambda: pair_refused(
        spec, eval_items_of(ctx, spec, "eval"), ctx.pairs[pair], ctx.endpoints))


def eval_items_of(ctx: PlanContext, spec: EvalSpec, items: str) -> list:
    """The eval's items on ``items`` in fill order (``kvt.evals.protocol.eval_items``), loaded once per plan context:
    every arm, phase, shard, score and plot of an eval shares them."""
    from kvt.evals.benches import bench
    from kvt.evals.protocol import eval_items

    return ctx.cached(("items", spec.id, items), lambda: eval_items(spec, bench(spec.bench), items,  # type: ignore[arg-type]
                                                                     rules=ctx.rules))


@dataclass
class EvalBody(_Body):
    """``native`` / ``traces`` / ``eval`` rows of one (eval, arm, items, n[, shard]) and, with ``scorer``, the
    ``score`` step of those rows (``kvt.evals.run`` / ``kvt.scoring.score``)."""

    def __post_init__(self) -> None:
        a = self.args
        self.spec = self.ctx.evals.evals[str(a["eval"])]
        self.items = str(a.get("items", "eval"))
        self.n = int(a["n"])   # type: ignore[call-overload]
        shard = a.get("shard")
        self.shard, self.n_shards = (None, 1) if not shard else (int(shard[0]), int(shard[1]))   # type: ignore[index]
        self.pair = self.ctx.pairs.get(str(a["pair"]))
        self._arm: object = None
        self._scored_inline = False

    # -- the arm --------------------------------------------------------------------------------------------------
    def arm(self):  # noqa: ANN201 - an ArmId, or None while its map / control does not exist
        if self._arm is None:   # a miss is not cached: the map / control may be fitted later in this process
            self._arm = self._resolve()
        return self._arm

    def _resolve(self):  # noqa: ANN202
        from kvt.config.schema import BackendId
        from kvt.evals.base import ArmId, ArmRef
        from kvt.evals.traces import receiver_arm

        a, ctx = self.args, self.ctx
        if self.node.key.kind == "traces":
            return receiver_arm(ctx.models[str(a["model"])])
        label = str(a["arm"])
        if label in ("native", "qonly"):
            return ArmId(kind=label, label=f"{label}:{a['model']}", model=str(a["model"]),
                         backend=ctx.backend(str(a["backend"])))
        arm_ref = ArmRef.parse(label)
        kind, name = arm_ref.kind, arm_ref.name
        pair = self.pair
        assert pair is not None
        hf = BackendId(kind="hf")
        if kind == "map":
            from kvt.fit import fit_inputs, map_ref

            ref = map_ref(pair, fit_inputs(ctx, pair.name, name).run_key)
            if ref is None:
                return None
            return ArmId(kind="mapped", label=label, model=pair.receiver, backend=hf, source=pair.source,
                         pair=pair.name, map_digest=ref[1], map_dtype=self.spec.map_dtype, map_run_key=ref[0])
        import json

        from kvt import paths

        ckey, _ = control_ref(ctx, pair, name)
        rec = paths.hot(paths.control_record_rel(pair.name, ckey))
        if not rec.exists():
            return None
        return ArmId(kind="control", label=label, model=pair.source, backend=hf, pair=pair.name,
                     ckpt_digest=str(json.loads(rec.read_text())["digest"]), control_key=ckey)

    def models(self) -> dict[str, ModelSpec]:
        arm = self.arm()
        return {m: self.ctx.models[m] for m in {arm.model, arm.source} if m}

    def base(self) -> Path | None:
        from kvt.evals.traces import result_path

        arm = self.arm()
        if arm is None:
            return None
        return result_path(self.spec, arm, self.models(), self.items, rules=self.ctx.rules)   # type: ignore[arg-type]

    def wanted(self) -> list:
        """This node's items, then its shard: on the eval set the D29 rule (``kvt.evals.lengths.pair_walk``: the first
        ``n`` items of the fill order that fit the pair window in the source's and the receiver's own tokenizer, the
        SAME items for every arm of the pair; a native node shared by several pairs runs the union of their sets,
        args ``pairs``), on task splits the first ``n``; of them the ones within the arm's window and the step's
        planned tokens (``kvt.evals.lengths.within_window``: only an extra native model's smaller window or a pod too
        small for the longest items leaves any out)."""
        from kvt.evals.benches import bench
        from kvt.evals.lengths import within_window
        from kvt.evals.generate import shard_items

        every = eval_items_of(self.ctx, self.spec, self.items)
        pairs = [str(p) for p in self.args.get("pairs", [self.args["pair"]])]   # type: ignore[union-attr]
        if self.items == "eval":
            keep = set().union(*(pair_items_of(self.ctx, self.spec, p, self.n)[0] for p in pairs))
            items = [it for it in every if it.id in keep]
        else:
            items = list(every[:self.n])
        items = items if self.shard is None else shard_items(items, self.n_shards)[self.shard]
        arm = self.arm()
        if arm is None:
            return items
        key = ("within_window", self.spec.id, self.items, self.n, self.shard, self.n_shards, arm.model, arm.source,
               arm.kind)
        return self.ctx.cached((*key, self.tokens), lambda: within_window(
            self.spec, items, arm, models=self.models(), rules=self.ctx.rules, tok=self.ctx.tokenizer(arm.model),
            bench_version=bench(self.spec.bench).version, max_tokens=self.tokens))

    @property
    def tokens(self) -> int | None:
        """The sequence size this node was planned for (args ``tokens``; ``kvt.pipeline.dag._Builder.eval_tokens``)."""
        t = self.args.get("tokens")
        return None if t is None else int(t)   # type: ignore[call-overload]

    # -- Step body ------------------------------------------------------------------------------------------------
    def outputs(self) -> tuple[str, ...]:
        from kvt import paths

        base = self.base()
        if base is None:
            return ()
        rel = paths.result_rel(self.spec.id, self.arm().path_segment(), base.stem, self.shard)
        return (rel,)

    def inputs(self) -> tuple[str, ...]:
        from kvt import paths

        arm = self.arm()
        if arm is None or arm.kind not in ("mapped", "control"):
            return ()
        pair = self.pair
        if arm.kind == "control":
            return (paths.control_rel(pair.name, arm.control_key),)   # type: ignore[union-attr]
        return (paths.map_rel(pair.name, arm.map_run_key),)   # type: ignore[union-attr]

    def result_key(self) -> str | None:
        base = self.base()
        return None if base is None else base.stem

    def done(self) -> bool:
        from kvt.evals.base import ResultRow
        from kvt.evals.generate import out_of_budget
        from kvt.store.rowlog import read_with_shards

        base = self.base()
        if base is None:
            return False
        _, raw = read_with_shards(base)
        have = {rid: ResultRow.from_json(r) for rid, r in raw.items()}

        def finished(it) -> bool:  # noqa: ANN001
            first = have.get(f"{it.id}|first")
            return first is not None and (self.spec.budget_retry is None or not out_of_budget(first)
                                          or f"{it.id}|retry" in have)

        return all(finished(it) for it in self.wanted())

    def run(self, sctx: StepContext) -> None:
        self.run_group([self], sctx)

    @staticmethod
    def run_group(bodies: list[EvalBody], sctx: StepContext,
                  on_done: Callable[[EvalBody], None] = lambda b: None) -> None:
        """Run eval nodes of ONE arm and speed knobs on its loaded models (``kvt.evals.run.run_works``: their
        generate / traces passes share one decode stream); ``on_done(body)`` runs as each node's last row lands."""
        from kvt.evals.run import EvalWork, run_works

        first = bodies[0]
        arm = first.arm()
        if arm is None:
            raise RuntimeError(f"{first.node.key}: the arm's map / control does not exist yet")

        def finished(b: EvalBody) -> None:
            b.score_inline()
            on_done(b)

        works = [EvalWork(b.spec, b.items, b.n, b.shard, b.n_shards,  # type: ignore[arg-type]
                          on_done=lambda b=b: finished(b), tokens=b.tokens, ids=tuple(it.id for it in b.wanted()))
                 for b in bodies]
        for b, w in zip(bodies, works, strict=True):
            if b.items == "eval":      # D29: n answered (target n), k skipped per pair
                pairs = [str(p) for p in b.args.get("pairs", [b.args["pair"]])]   # type: ignore[union-attr]
                sets = {p: pair_items_of(b.ctx, b.spec, p, b.n) for p in pairs}
                sctx.log(f"{b.spec.id}: {len(w.ids or ())} items here; " + "; ".join(
                    f"{p}: n={len(k)} of {b.n}, {s} skipped beyond its window or refused by its endpoint"
                    for p, (k, s) in sets.items()))
        sizes = [b.tokens for b in bodies if b.tokens is not None]
        run_works(works, arm, first.loaded(arm, sctx.speed, max(sizes) if sizes else None), models=first.models(),
                  speed=sctx.speed,
                  rules=first.ctx.rules)
        for b in bodies:
            b.score_inline()

    def items_by_id(self) -> dict:
        """The eval's items on this node's item set, by id (gold answers for scoring)."""
        return {it.id: it for it in eval_items_of(self.ctx, self.spec, self.items)}

    def score_inline(self) -> None:
        """Score this node's rows here when its scorer is pure Python (no harness, no endpoint) and it is unsharded;
        its score node then reads done. A failure is logged and left to the score node."""
        from kvt.dist import tp

        if self._scored_inline or self.score_key() is None or not tp.is_main:
            return
        from kvt.scoring.score import score_result

        try:
            base = self.base()
            if base is not None:
                s = score_result(self.spec, base, items=self.items_by_id(), rules=self.ctx.rules)
                log.info("%s: scored inline (%d new, %d pending)", self.node.key, s.new, s.pending)
                self._scored_inline = True
        except Exception as e:  # noqa: BLE001 - the score node scores what this left
            log.warning("%s: inline scoring failed (%r); its score step will score it", self.node.key, e)

    def score_key(self) -> StepKey | None:
        """The key of this node's inline-scored score node (``kvt.pipeline.dag._Builder.score``), else None."""
        from kvt.scoring.base import inline_scorer

        if (self.spec.scorer is None or self.shard is not None or self.items != "eval"
                or self.node.key.kind not in ("eval", "native") or not inline_scorer(self.spec.scorer)):
            return None
        return StepKey("score", f"{self.spec.scorer}/{self.node.key.kind}/{self.node.key.name}")

    def streams_with(self, other: object, speed: SpeedConfig, other_speed: SpeedConfig) -> bool:
        """``other`` (a body this process also runs) can share this node's decode stream: a generate / traces eval
        of the same arm with the same speed knobs, writing another result file."""
        return (type(other) is type(self) and isinstance(other, EvalBody) and speed == other_speed
                and "choice" not in (self.spec.mode, other.spec.mode) and other.arm() == self.arm()
                and other.outputs() != self.outputs())

    def loaded(self, arm, speed: SpeedConfig, tokens: int | None = None) -> Loaded:  # noqa: ANN001 - an ArmId
        """The arm's models (``kvt.evals.run.load_arm``): the ones this process holds for the same arm and speed
        knobs (``run_step`` batches), else a fresh load once the held arm is released; plus a generator on them when
        this eval generates and the held arm was loaded for a choice eval."""
        from kvt.evals.run import load_arm
        from kvt.gen.local import LocalGenerator

        held = _HELD.get("arm")
        size = tokens if tokens is not None else self.tokens
        if size is not None:   # one load serves every later node of the arm in this process
            size = max([size, *(t for a, t in _HELD.get("batch", ()) if a == arm)])   # type: ignore[attr-defined]
        if held is None or held[0] != (arm, speed) or (size or 0) > (_HELD.get("tokens") or 0):
            release_arm()
            _HELD["arm"] = ((arm, speed), load_arm(self.spec, arm, self.pair, models=self.models(), speed=speed,
                                                   rules=self.ctx.rules, devices=local_devices(), tokens=size))
            _HELD["tokens"] = size     # a held load serves any later eval of the arm needing no more tokens
        loaded: Loaded = _HELD["arm"][1]   # type: ignore[index]
        if loaded.generator is None and self.spec.mode != "choice" and loaded.decoder is not None:
            loaded.generator = LocalGenerator.from_adapter(loaded.decoder, speed=speed, loop=self.ctx.rules.loop)
        return loaded


@dataclass
class ScoreBody(EvalBody):
    """The score file of one eval node's rows (its first ``n`` items)."""

    def __post_init__(self) -> None:
        super().__post_init__()
        from kvt.scoring.base import score_file_name

        self.scorer = score_file_name(str(self.args["scorer"]))

    def _paths(self) -> tuple[Path, Path] | None:
        from kvt.analysis.results import score_path

        base = self.base()
        return None if base is None else (base, score_path(base, self.scorer))

    def outputs(self) -> tuple[str, ...]:
        from kvt import paths

        got = self._paths()
        if got is None:
            return ()
        hot = paths.hot_root().resolve()
        return (str(got[1].resolve().relative_to(hot)),)

    def inputs(self) -> tuple[str, ...]:
        from kvt import paths

        got = self._paths()
        if got is None:
            return ()
        return (str(got[0].parent.resolve().relative_to(paths.hot_root().resolve())),)

    def done(self) -> bool:
        got = self._paths()
        return got is not None and scored(*got) and super().done()

    def run(self, sctx: StepContext) -> None:
        from kvt.scoring.score import score_result

        got = self._paths()
        if got is None:
            raise RuntimeError(f"{self.node.key}: nothing to score yet")
        s = score_result(self.spec, got[0], items=self.items_by_id(), rules=self.ctx.rules)
        sctx.log(f"score {s.scorer}: {s.rows} rows, {s.new} new, {s.pending} pending")
        if s.pending:
            raise RuntimeError(f"{s.pending} rows still unscored (a rerun retries them)")


_SCORED: dict[tuple[Path, Path], tuple[object, bool]] = {}


def scored(base: Path, score: Path) -> bool:
    """Every finished row of result file ``base`` (+ shards) has a score row in ``score``; cached by (mtime, size)."""
    from kvt.analysis.results import read_result, read_scores
    from kvt.scoring.common import text_sha

    files = [base, score, *sorted(base.parent.glob(f"{base.name.removesuffix('.jsonl')}.shard*.jsonl"))]
    stamp = tuple((st.st_mtime_ns, st.st_size) if (st := _stat(f)) else None for f in files)
    hit = _SCORED.get((base, score))
    if hit is not None and hit[0] == stamp:
        return hit[1]
    _, rows = read_result(base)
    _, scores = read_scores(score)
    want = [r for r in rows.values() if r.text is not None and r.finish is not None]
    ok = bool(want) and all(f"{r.id}|{r.pass_}|{text_sha(r.text or '')}" in scores for r in want)
    _SCORED[(base, score)] = (stamp, ok)
    return ok


def _stat(path: Path):  # noqa: ANN202 - os.stat_result | None
    try:
        return path.stat()
    except OSError:
        return None


# ------------------------------------------------------------------------------------------------- plot
@dataclass
class PlotBody(_Body):
    """One plot of the pipeline over every artifact its pairs have (``kvt.analysis.plot``). Its key is the plot's
    config only, so it is done when its files exist AND were drawn over the same terminal steps, with the same output
    keys, as it depends on now (``plan_deps`` in its JSON = its deps + args ``inputs``): adding evals or arms, or
    re-keying an input (e.g. a new bench version), redraws the plot."""

    def __post_init__(self) -> None:
        self.cfg = next(p for p in self.ctx.pipeline.plots if p.name == str(self.args["plot"]))
        self.phase = self.node.phase or "full"

    def _rel(self, ext: str) -> str:
        from kvt import paths

        return paths.run_plot_rel(self.ctx.pipeline.name, self.cfg.name, self.phase, ext)   # type: ignore[arg-type]

    def outputs(self) -> tuple[str, ...]:
        return (self._rel("png"), self._rel("json"), self._rel("csv"))

    def _plan_deps(self) -> str:
        from kvt.config.keys import h16

        return h16([sorted(str(d) for d in self.node.deps), self.args.get("inputs")])

    def done(self) -> bool:
        import json

        from kvt import paths

        if not all(paths.hot(r).exists() for r in self.outputs()):
            return False
        try:
            return json.loads(paths.hot(self._rel("json")).read_text()).get("plan_deps") == self._plan_deps()
        except (OSError, ValueError, AttributeError):
            return False

    def artifacts(self) -> dict[str, object]:
        from kvt.analysis.plot import PairArtifacts
        from kvt.evals.arms import ArtifactRef
        from kvt.fit import fit_inputs, map_ref

        out = {}
        for name in self.cfg.pairs:
            pair = self.ctx.pairs.get(name)
            if pair is None:
                continue
            maps, ctrls = {}, {}
            for m in pair.maps:
                try:
                    ref = map_ref(pair, fit_inputs(self.ctx, name, m).run_key)
                except Exception as err:  # noqa: BLE001 - a map whose inputs do not exist yet is "not fitted"
                    log.info("plot %s: map %s unresolved (%s)", self.cfg.name, m, err)
                    ref = None
                if ref is not None:
                    maps[m] = ArtifactRef(*ref)
            for c in pair.controls:
                import json

                from kvt import paths

                try:
                    ckey, _ = control_ref(self.ctx, pair, c)
                except NotImplementedError:
                    continue
                rec = paths.hot(paths.control_record_rel(name, ckey))
                if rec.exists():
                    ctrls[c] = ArtifactRef(key=ckey, digest=str(json.loads(rec.read_text())["digest"]))
            out[name] = PairArtifacts(maps=maps, controls=ctrls)
        return out

    def run(self, sctx: StepContext) -> None:
        sctx.log(f"plot -> {self.draw()}")

    def inputs_of_plot(self):  # noqa: ANN201 - a kvt.analysis.plot.PlotInputs
        """What the plot reads besides configs: artifacts, item lists, bench versions, lengths, refused items."""
        from kvt.analysis.plot import PlotInputs
        from kvt.analysis.results import item_list_of
        from kvt.evals.benches import bench
        from kvt.evals.lengths import LazyLengths
        from kvt.pipeline.dag import configs_root

        def lengths_of(spec, model: str):  # noqa: ANN001, ANN202 - EvalSpec -> item id -> ItemLength (lazy)
            return self.ctx.cached(("lengths", spec.id, model), lambda: LazyLengths(
                spec, eval_items_of(self.ctx, spec, "eval"), self.ctx.models[model], self.ctx.tokenizer(model),
                bench_version=bench(spec.bench).version))

        return PlotInputs(artifacts=self.artifacts(),
                          items_of=lambda spec: item_list_of(eval_items_of(self.ctx, spec, "eval")),
                          bench_version=lambda b: bench(b).version, configs=configs_root(self.ctx.path),
                          lengths_of=lengths_of, refused_of=lambda spec, p: pair_refused_of(self.ctx, spec, p))

    def draw(self, *, record: bool = True) -> Path:
        """Compute and draw the plot over whatever results exist; ``record`` = stamp ``plan_deps`` (the runner's
        drawing; a by-hand draw leaves the plot not done, so the runner redraws it over finished deps)."""
        import json

        from kvt import paths
        from kvt.analysis.plot import plot
        from kvt.store.atomic import write_json_atomic

        out = plot(self.cfg, self.ctx.pipeline, phase=self.phase,  # type: ignore[arg-type]
                   out=paths.hot(self._rel("png")), inputs=self.inputs_of_plot())
        if record:
            table = paths.hot(self._rel("json"))
            write_json_atomic(table, {**json.loads(table.read_text()), "plan_deps": self._plan_deps()})
        return out


def plot_body(ctx: PlanContext, plot: str, phase: str) -> PlotBody:
    """A plot's body without planning the DAG (by-hand draws and ``kvt compare``; never stamps ``plan_deps``)."""
    from kvt.pipeline.base import Resources
    from kvt.pipeline.dag import Node, StepSpec

    if plot not in {p.name for p in ctx.pipeline.plots}:
        raise KeyError(f"no [[plots]] {plot!r} in pipeline {ctx.pipeline.name}")
    spec = StepSpec(kind="plot", phase=phase, out="", extent={}, args={"plot": plot})  # type: ignore[arg-type]
    node = Node(StepKey("plot", f"{plot}/{phase}"), (), phase, spec,  # type: ignore[arg-type]
                Resources(gpus=0, cpu_threads=1, host_ram_gb=1.0), label="", ctx=ctx)
    return PlotBody(node, ctx)


# ------------------------------------------------------------------------------------------------- scorer envs
@dataclass
class ScorerEnvBody(_Body):
    """A harness scorer's environment (hot only; built by ``kvt.scoring.harness.ensure``)."""

    def outputs(self) -> tuple[str, ...]:
        return ()

    def done(self) -> bool:
        from kvt.scoring.harness import default_env

        return (default_env(str(self.args["scorer"])) / "LOCK").exists()

    def run(self, sctx: StepContext) -> None:
        from kvt.scoring.harness import ensure

        sctx.log(f"scorer env {self.args['scorer']}: lock {ensure(str(self.args['scorer']))}")


register_body("answers")(AnswersBody)
register_body("stats")(lambda node, ctx: FitBody(node, ctx, stats_only=True))
register_body("fit")(FitBody)
register_body("control")(ControlBody)
for _kind in ("native", "traces", "eval"):
    register_body(_kind)(EvalBody)
register_body("score")(ScoreBody)
register_body("plot")(PlotBody)
register_body("scorer_env")(ScorerEnvBody)


# ------------------------------------------------------------------------------------------------- kvt step
def _owner_pid() -> int:
    """The pid the runner launched for this process and wrote into its ledger rows: this process, or the ``torchrun``
    process that started this tensor-parallel rank (its parent)."""
    import os

    from kvt.dist import tp

    return os.getppid() if tp.active else os.getpid()


def _stream_mates(p: Any, node: Node, led: Any, ran: set[str]) -> list[Node]:
    """The further nodes the runner gave this process that share ``node``'s decode stream (``EvalBody.streams_with``:
    generate / traces evals of the same arm and speed knobs), in DAG order. Tensor parallel: rank 0's choice, so every
    rank runs the same nodes."""
    from kvt.dist import tp
    from kvt.pipeline.runner import step_context

    body = node.body()
    if not isinstance(body, EvalBody):
        return []
    picked: list[str] | None = None
    if tp.is_main:
        speed = step_context(node, p.ctx, led).speed
        keys = [StepKey.parse(r["step_key"]) for r in led.rows() if r["pid"] == _owner_pid()
                and r["status"] == "running" and r["step_key"] not in ran and r["step_key"] != str(node.key)]
        mates = [p.node(str(k)) for k in p.dag.order(keys)]
        picked = [str(m.key) for m in mates if body.streams_with(m.body(), speed, step_context(m, p.ctx, led).speed)]
    return [p.node(k) for k in tp.agree_obj(picked)]


def _arm_tokens(nodes: list[Node]) -> list[tuple[object, int]]:
    """(arm, planned tokens) of the eval nodes among ``nodes`` whose arm exists."""
    out = []
    for n in nodes:
        b = n.body()
        if isinstance(b, EvalBody) and not isinstance(b, ScoreBody) and b.tokens is not None \
                and (arm := b.arm()) is not None:
            out.append((arm, b.tokens))
    return out


def _rank_context(node: Node, p: Any, led: Any) -> StepContext:
    """``runner.step_context`` with rank 0's speed knobs and attempt on every rank (the ledger is read once, by rank 0,
    under tensor parallelism) and a log that prints on rank 0 only."""
    from kvt.dist import tp
    from kvt.pipeline.runner import step_context

    sctx = step_context(node, p.ctx, led, log_fn=print if tp.is_main else lambda s: None)
    if tp.active:
        sctx.speed, sctx.attempt = tp.agree_obj((sctx.speed, sctx.attempt))
    return sctx


def run_step(pipeline: Path, key: str, *, from_runner: bool, gpus: Gpus | None = None) -> int:
    """``kvt step <key> --pipeline P``: rebuild the DAG (from the runner: from its config snapshot), find the node and
    run its body with a ledger heartbeat. From the runner the process then runs every further node the runner gave
    it (its ledger rows are ``running`` with this pid: eval nodes of the same arm, ``kvt.pipeline.runner`` Batches) on
    the models it already loaded, marking each done as it finishes; a failed node is reported and the next one runs.
    Its generate / traces eval nodes of one arm (:func:`_stream_mates`) run together, in ONE decode stream, each
    marked done as its last row lands (so its score starts while the others decode).
    By hand the step also claims the pipeline first, raises on a failure and pushes what it wrote after. Returns 0,
    ``kvt.pipeline.runner.OOM_EXIT`` when a node ran out of CUDA memory, else 1 when a node failed.

    A tensor-parallel rank process (``kvt.pipeline.tensor_parallel``) runs the same nodes on every rank (rank 0 reads
    the ledger and picks them; the others follow), and rank 0 alone claims, heartbeats, marks, writes and pushes; a
    failed node fails the whole process group (a rank may be waiting in a collective), so the runner retries it."""
    import contextlib
    import time
    import traceback

    from kvt.dist import tp
    from kvt.models.placement import is_oom
    from kvt.pipeline.ledger import Ledger, StepHeartbeat
    from kvt.pipeline.runner import OOM_ERROR, OOM_EXIT, planned
    from kvt.store import sync, writer

    p = planned(pipeline, gpus)
    node: Node | None = p.node(key)
    led = Ledger()
    main = tp.is_main
    prev: dict[str, object] | None = None
    if not from_runner and main:
        from kvt import paths

        prev = writer.claim(p.ctx.pipeline.name, paths.pod_id(), takeover=False, outputs=p.dag.output_keys(),
                            stale_after_s=p.ctx.rules.runner.stale_after_s)
    rc, ran = 0, {key}

    def mark_done(n: Node) -> None:
        if from_runner and main and str(n.key) not in marked and n.done():
            body = n.body()
            sk = body.score_key() if isinstance(body, EvalBody) and not isinstance(body, ScoreBody) else None
            if sk is not None and sk in p.dag.steps and p.dag.steps[sk].done():   # scored inline: no score process
                led.mark(sk, "done", finished=time.time(), rc=0, error=None, pid=None)
            led.mark(n.key, "done", finished=time.time(), rc=0, error=None, pid=None)
            marked.add(str(n.key))

    marked: set[str] = set()
    if from_runner:
        keys = [r["step_key"] for r in led.rows() if r["pid"] == _owner_pid() and r["status"] == "running"] \
            if main else None
        _HELD["batch"] = _arm_tokens([p.node(k) for k in tp.agree_obj(keys)])
    try:
        while node is not None:
            group = [node, *_stream_mates(p, node, led, ran)] if from_runner else [node]
            ran.update(str(n.key) for n in group)
            with contextlib.ExitStack() as beats:
                for n in group if main else ():
                    beats.enter_context(StepHeartbeat(n.key, led, every_s=p.ctx.rules.runner.heartbeat_s))
                try:
                    if len(group) == 1:
                        node.run(_rank_context(node, p, led))
                    else:   # generate evals of one arm: one decode stream, each node done as its last row lands
                        by_body = {id(n.body()): n for n in group}
                        EvalBody.run_group([n.body() for n in group], _rank_context(node, p, led),  # type: ignore[misc]
                                           on_done=lambda b, by=by_body: mark_done(by[id(b)]))
                except Exception as e:
                    oom = is_oom(e)
                    if not (oom or from_runner):
                        raise
                    print(f"{node.key}: {'out of memory' if oom else 'failed'}:\n{traceback.format_exc()}", flush=True)
                    rc = OOM_EXIT if oom else rc or 1
                    # only these nodes' auto knobs are halved (runner: Exit handling); every rank marks them, since a
                    # rank-local OOM under tensor parallelism reaches the runner as torchrun's exit code
                    if oom and from_runner:
                        for n in group:
                            if str(n.key) not in marked:
                                led.mark(n.key, "running", error=OOM_ERROR)
                    if tp.active:
                        raise                 # the group exits together (torchrun tears it down)
                    release_arm()             # the next node starts from a clean device
                else:
                    for n in group:
                        mark_done(n)
            mine = None
            if main:
                mine = [r["step_key"] for r in led.rows() if from_runner and r["pid"] == _owner_pid()
                        and r["status"] == "running" and r["step_key"] not in ran]
            mine = [StepKey.parse(k) for k in tp.agree_obj(mine)]
            node = p.node(str(p.dag.order(mine)[0])) if mine else None
    finally:
        release_arm()
    if not from_runner and main:
        print(f"push: {sync.push([*p.node(key).outputs(), *p.node(key).resume_rels()])} files")
        if prev is None or prev.get("released"):    # not this pod's runner's claim: give it back
            writer.release(p.ctx.pipeline.name, paths.pod_id())
    return rc
