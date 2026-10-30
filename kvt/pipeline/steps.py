"""Step kinds (``STEP_KINDS``: outputs, ``done()``, resume unit, body factory) and ``kvt step <key> --pipeline P``.

A body factory ``(node, ctx) -> StepBody`` reads ``spec.args`` and the plan context. Every ``done()`` is a predicate on the hot mirror of the durable outputs; content keys are
resolved from configs + data pins (``kvt.fit.fit_inputs``), so bodies need no pointer files."""

from __future__ import annotations

import json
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


class StepBody(Protocol):
    """The work of one node (``kvt.pipeline.base.Step`` minus the DAG fields)."""

    def outputs(self) -> tuple[str, ...]: ...

    def inputs(self) -> tuple[str, ...]: ...

    def resume_rels(self) -> tuple[str, ...]: ...

    def result_key(self) -> str | None: ...

    def done(self) -> bool: ...

    def run(self, ctx: StepContext) -> None: ...


BodyFactory = Callable[["Node", "PlanContext"], StepBody]


@dataclass(frozen=True)
class StepKindInfo:
    """``doc`` = what the kind does / writes / when done / resumes from (``kvt list steps``)."""

    doc: str
    body: BodyFactory


# -- weights
def fetch_weights(spec: ModelSpec, *, local_only: bool = False) -> Path | None:
    """The pinned weight snapshot of ``spec`` (downloaded unless ``local_only``, then None if uncached); a local
    checkpoint directory is its own snapshot."""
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
        snap = fetch_weights(self.spec, local_only=True)
        return snap is not None and not missing_shards(snap)

    def run(self, ctx: StepContext) -> None:
        snap = fetch_weights(self.spec)
        if snap is not None and (gone := missing_shards(snap)):
            raise RuntimeError(f"weights {self.spec.name}: snapshot {snap} lacks {len(gone)} indexed shards "
                               f"(first {gone[0]})")
        ctx.log(f"weights {self.spec.name}: {snap}")


def missing_shards(snap: Path) -> list[str]:
    """Files the snapshot's ``*.safetensors.index.json`` weight maps name that are not on disk."""
    want = {f for idx in snap.glob("*.safetensors.index.json")
            for f in json.loads(idx.read_text()).get("weight_map", {}).values()}
    return sorted(f for f in want if not (snap / f).exists())


def _weights(node: Node, ctx: PlanContext) -> StepBody:
    return WeightsBody(ctx.models[str(node.spec.args["model"])])


# -- shared helpers
def local_devices() -> tuple[str, ...] | None:
    """None on a GPU host (the derived layout places), ``("cpu",)`` without CUDA."""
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


# -- answers
@dataclass
class AnswersBody(_Body):
    """The receiver's answer set to the first ``rows`` prompt rows (a stored set of the same content is reused)."""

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


# -- stats / fit
@dataclass
class FitBody(_Body):
    """``stats`` (the moments only) or ``fit`` (one map) of ``(pair, map)``."""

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

    def stage1_base_rels(self) -> tuple[str, ...]:
        """(map, record) relpaths of the stage-1 base this fit restores stage 1 from."""
        from kvt import paths

        unit = paths.resume_rel(*self.fi.resume_jobs["stage1"])
        return tuple(f"{unit}/{name}" for name in paths.STAGE1_BASE)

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


# -- controls
def control_ref(ctx: PlanContext, pair: PairConfig, name: str) -> tuple[str, Stage2Data | None]:
    """(control_key, None) of a pair's control."""
    from kvt.config.keys import canonical_json, control_key
    from kvt.fit import _traces_keys

    c = pair.controls[name].control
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


# -- eval rows
_HELD: dict[str, object] = {}
"""``"arm"`` -> ((ArmId, SpeedConfig, export dir), Loaded): the arm this process has loaded (:meth:`EvalBody.loaded`);
``"batch"`` -> [(ArmId, tokens)]: the most tokens any node of this process needs per arm (:func:`run_step`)."""


def release_arm() -> None:
    """Close the held arm's generator and free its models."""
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
    """(answered item ids, skipped) of ``pair`` on ``spec``'s eval set at size ``n``, cached per plan context."""
    from kvt.evals.benches import bench
    from kvt.evals.lengths import pair_lengths, pair_walk, pair_window, strata_of

    def walk() -> tuple[list[str], int]:
        p = ctx.pairs[pair]
        every = eval_items_of(ctx, spec, "eval")
        ids = [it.id for it in every]
        strata = strata_of(spec, ids, {it.id: it.meta for it in every})
        window = pair_window(p, ctx.models, ctx.rules)
        total = n if strata is None else n * len(set(strata.values()))   # sizes the first length round
        lens = pair_lengths(spec, every, p, ctx.models, ctx.tokenizer, bench_version=bench(spec.bench).version,
                            n=total, window=window)
        return pair_walk(ids, n, window, lens, pair_refused_of(ctx, spec, pair), strata)

    return ctx.cached(("pair_items", spec.id, pair, n), walk)


def pair_refused_of(ctx: PlanContext, spec: EvalSpec, pair: str) -> frozenset[str]:
    """The eval-set items a native endpoint of ``pair`` refuses (its jobs' native backends), cached."""
    from kvt.config.validate import pipeline_natives
    from kvt.evals.lengths import pair_refused

    p = ctx.pairs[pair]
    natives = pipeline_natives(p, ctx.pipeline.jobs if ctx.pipeline is not None else ())
    return ctx.cached(("pair_refused", spec.id, pair), lambda: pair_refused(
        spec, eval_items_of(ctx, spec, "eval"), p, natives, ctx.endpoints, ctx.servers))


def eval_items_of(ctx: PlanContext, spec: EvalSpec, items: str) -> list:
    """The eval's items on ``items`` in fill order, loaded once per plan context."""
    from kvt.evals.benches import bench
    from kvt.evals.protocol import eval_items

    return ctx.cached(("items", spec.id, items), lambda: eval_items(spec, bench(spec.bench), items,  # type: ignore[arg-type]
                                                                     rules=ctx.rules))


@dataclass
class EvalBody(_Body):
    """``native`` / ``traces`` / ``eval`` rows of one (eval, arm, items, n[, shard]); with ``scorer``, their score."""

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

    # -- the arm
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
            from kvt.evals.base import GAIN_SEP, ORACLE_SEP, RERUN_SEP
            from kvt.fit import fit_inputs, map_ref

            if "rerun_tag" in a:   # experiment-only rerun arm map:<name>+rerun-<tag>
                name = name.rsplit(RERUN_SEP, 1)[0]
            if "native_slots" in a:   # experiment-only oracle arm map:<name>+nat<slots>
                name = name.rsplit(ORACLE_SEP, 1)[0]
            if "map_gain_slots" in a:   # experiment-only map-side gain arm map:<name>*<slots>@x<gain> / @xL<hash6>
                name = name.rsplit(GAIN_SEP, 1)[0]
            if "map_overlay" in a:    # experiment-only map overlay arm map:<name>+kgmlp@<sha8>
                from kvt.maps.overlay import LABEL_TAG

                name = name.rsplit(LABEL_TAG, 1)[0]
            ref = map_ref(pair, fit_inputs(ctx, pair.name, name).run_key)
            if ref is None:
                return None
            backend = ctx.backend(str(a.get("backend", "hf")))
            src = ctx.backend(str(a["source_backend"])) if "source_backend" in a else None
            nat = tuple(str(x) for x in a["native_slots"]) if "native_slots" in a else None   # type: ignore[union-attr]
            mix = float(a["native_mix"]) if "native_mix" in a else None   # type: ignore[arg-type]
            op = str(a["native_op"]) if "native_op" in a else None
            swap = str(a["native_swap"]) if "native_swap" in a else None
            tau = float(a["native_tau"]) if "native_tau" in a else (1.0 if swap == "scale" else None)  # type: ignore[arg-type]
            gain = float(a["map_gain"]) if "map_gain" in a else None   # type: ignore[arg-type]
            gslots = (tuple(str(x) for x in a["map_gain_slots"])   # type: ignore[union-attr]
                      if "map_gain_slots" in a else None)
            glayers = (tuple((int(k), float(g)) for k, g in a["map_gain_layers"])   # type: ignore[union-attr,misc]
                       if "map_gain_layers" in a else None)
            return ArmId(kind="mapped", label=label, model=pair.receiver, backend=backend, source=pair.source,
                         pair=pair.name, map_digest=ref[1], map_dtype=self.spec.map_dtype, map_run_key=ref[0],
                         source_backend=src, native_slots=nat, native_mix=mix, native_op=op, native_tau=tau,
                         native_blend=float(a["native_blend"]) if "native_blend" in a else None,  # type: ignore[arg-type]
                         native_swap=swap,
                         rerun_tag=str(a["rerun_tag"]) if "rerun_tag" in a else None,
                         map_gain=gain, map_gain_slots=gslots, map_gain_layers=glayers,
                         map_overlay=str(a["map_overlay"]) if "map_overlay" in a else None,
                         map_overlay_path=str(a["map_overlay_path"]) if "map_overlay" in a else None)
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
        """This node's items, then its shard: the pair's answered items (same for every arm) within the arm's window;
        never cut by the planned tokens."""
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
               arm.kind, arm.backend.spec_str(), tuple(sorted(pairs)))
        fit = self.ctx.cached(key, lambda: within_window(
            self.spec, items, arm, models=self.models(), rules=self.ctx.rules, tok=self.ctx.tokenizer(arm.model),
            bench_version=bench(self.spec.bench).version))
        if len(fit) < len(items):
            raise ValueError(f"{self.spec.id} {self.items} n={self.n}: {len(items) - len(fit)} of {len(items)} items "
                             f"do not fit arm {arm.label}'s window or are refused by its endpoint "
                             f"{arm.backend.spec_str()}; they would be silently missing")
        return fit

    def needs(self, items: list) -> dict[str, int]:
        """item id -> tokens (prompt + largest decode) of each of ``items`` on this node's arm."""
        from kvt.evals.benches import bench
        from kvt.evals.lengths import item_lengths

        arm = self.arm()
        lens = item_lengths(self.spec, items, self.ctx.models[arm.model], self.ctx.tokenizer(arm.model),
                            bench_version=bench(self.spec.bench).version, qonly=arm.kind == "qonly")
        return {it.id: lens[it.id].need for it in items}

    @property
    def tokens(self) -> int | None:
        """The sequence size this node was planned for (args ``tokens``)."""
        t = self.args.get("tokens")
        return None if t is None else int(t)   # type: ignore[call-overload]

    # -- Step body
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
        return self.base() is not None and not self.todo()

    def todo(self) -> list:
        """The wanted items without a finished row (a first pass, and its retry when it ran out of budget)."""
        from kvt.evals.base import ResultRow
        from kvt.evals.generate import out_of_budget
        from kvt.store.rowlog import read_with_shards

        base = self.base()
        if base is None:
            return self.wanted()
        _, raw = read_with_shards(base)
        have = {rid: ResultRow.from_json(r) for rid, r in raw.items()}

        def finished(it) -> bool:  # noqa: ANN001
            first = have.get(f"{it.id}|first")
            return first is not None and (self.spec.budget_retry is None or not out_of_budget(first)
                                          or f"{it.id}|retry" in have)

        return [it for it in self.wanted() if not finished(it)]

    def run(self, sctx: StepContext) -> None:
        self.run_group([self], sctx)

    @staticmethod
    def run_group(bodies: list[EvalBody], sctx: StepContext,
                  on_done: Callable[[EvalBody], None] = lambda b: None) -> None:
        """Run eval nodes of one arm and speed knobs on its loaded models in one decode stream; ``on_done(body)``
        runs as each node's last row lands."""
        from kvt.evals.run import EvalWork, run_works
        from kvt.models.placement import LayoutError

        first = bodies[0]
        arm = first.arm()
        if arm is None:
            raise RuntimeError(f"{first.node.key}: the arm's map / control does not exist yet")

        def finished(b: EvalBody) -> None:
            b.score_inline()
            on_done(b)

        planned = max((b.tokens for b in bodies if b.tokens is not None), default=None)
        needs = {} if planned is None else {b.node.key: b.needs(b.todo()) for b in bodies}
        size = None if planned is None else max([planned, *(t for d in needs.values() for t in d.values())])
        from kvt.dist import tp

        if tp.active and size is not None and planned is not None and size > planned:   # TP layouts never refuse
            sctx.log(f"{first.node.key}: items need up to {size} tokens, more than the {planned} planned; tensor "
                     f"parallel cannot check a bigger layout, so running the items within {planned}")
            size = planned
        try:
            loaded = first.loaded(arm, sctx.speed, size)
        except LayoutError as e:
            if size == planned:
                raise
            sctx.log(f"{first.node.key}: items need up to {size} tokens, more than the {planned} planned, and that "
                     f"layout does not fit this step's GPUs ({e}): running the items within {planned} first")
            size = planned
            loaded = first.loaded(arm, sctx.speed, size)

        over = {k: {i for i, t in d.items() if t > size} for k, d in needs.items()}   # type: ignore[operator]

        batch = {b.node.key: b.batch_ids() for b in bodies}

        def ids(b: EvalBody) -> tuple[str, ...]:
            mine = batch[b.node.key]
            return tuple(it.id for it in b.wanted() if it.id not in over.get(b.node.key, ())
                         and (mine is None or it.id in mine))

        works = [EvalWork(b.spec, b.items, b.n, b.shard, b.n_shards,  # type: ignore[arg-type]
                          on_done=lambda b=b: finished(b), tokens=b.tokens, ids=ids(b))
                 for b in bodies]
        for b, w in zip(bodies, works, strict=True):
            if b.items == "eval":      # n answered (target n), k skipped per pair
                pairs = [str(p) for p in b.args.get("pairs", [b.args["pair"]])]   # type: ignore[union-attr]
                sets = {p: pair_items_of(b.ctx, b.spec, p, b.n) for p in pairs}
                sctx.log(f"{b.spec.id}: {len(w.ids or ())} items here; " + "; ".join(
                    f"{p}: n={len(k)} of {b.n}{' per stratum' if b.spec.strata else ''}, {s} skipped beyond its "
                    "window or refused by its endpoint"
                    for p, (k, s) in sets.items()))
        try:
            run_works(works, arm, loaded, models=first.models(), speed=sctx.speed, rules=first.ctx.rules)
        finally:   # exported files never outlive their decode, failed or stopped
            freed = getattr(getattr(loaded, "generator", None), "freed", 0)
            for b in bodies:
                b.drop_export(sctx.log, freed=freed)
        for b in bodies:
            b.score_inline()
        left = sum(map(len, over.values()))
        if left:
            raise ValueError(f"{first.node.key}: {left} wanted item(s) need more than {size} tokens, the most this "
                             "step's GPUs hold: not run (kvt run re-plans it from the item lengths; else a bigger pod)")

    def items_by_id(self) -> dict:
        """The eval's items on this node's item set, by id."""
        return {it.id: it for it in eval_items_of(self.ctx, self.spec, self.items)}

    def score_inline(self) -> None:
        """Score this node's rows here when its scorer is pure Python and it is unsharded; a failure is logged and
        left to the score node."""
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
        """The key of this node's inline-scored score node, else None."""
        from kvt.scoring.base import inline_scorer

        if (self.spec.scorer is None or self.shard is not None or self.items != "eval"
                or self.node.key.kind not in ("eval", "native") or not inline_scorer(self.spec.scorer)):
            return None
        return StepKey("score", f"{self.spec.scorer}/{self.node.key.kind}/{self.node.key.name}")

    def streams_with(self, other: object, speed: SpeedConfig, other_speed: SpeedConfig) -> bool:
        """Whether ``other`` can share this node's decode stream (same arm and speed knobs, another result file)."""
        return (type(other) is type(self) and isinstance(other, EvalBody) and speed == other_speed
                and "choice" not in (self.spec.mode, other.spec.mode) and other.arm() == self.arm()
                and other.outputs() != self.outputs())

    # -- exported prefixes (args ``prefixes = "exported"``)
    def exported(self) -> Path | None:
        """The directory of the prefix files this node decodes from (its export steps wrote them with the vLLM server
        down), else None."""
        arm = self.arm()
        if self.args.get("prefixes") != "exported" or arm is None:
            return None
        return _export_dir(self, arm)

    def index_path(self) -> Path | None:
        """This node's phase record in its export directory."""
        from kvt.gen.vllm import EXPORT_INDEX

        d = self.exported()
        return None if d is None else d / EXPORT_INDEX.format(phase=self.node.phase)

    def batch_ids(self) -> frozenset[str] | None:
        """The items of the current export batch (None: every item, nothing was left for a later batch)."""
        from kvt.gen.vllm import read_index

        path = self.index_path()
        if path is None:
            return None
        idx = read_index(path)
        if not idx.get("deferred"):
            return None
        return frozenset(i for i, f in idx["files"].items() if (path.parent / f).is_file())

    def kept(self, d: Path) -> frozenset[str]:
        """Prefix files in export directory ``d`` that another phase's record names for items outside this node (a
        screen decode keeps the files of documents whose full-pass items are still to come)."""
        from kvt.gen.vllm import EXPORT_INDEX, read_index

        mine = {it.id for it in self.wanted()}
        out: set[str] = set()
        for idx in d.glob(EXPORT_INDEX.format(phase="*")):
            if idx.name != EXPORT_INDEX.format(phase=self.node.phase):
                out |= {f for item, f in read_index(idx)["files"].items() if item not in mine}
        return frozenset(out)

    def drop_export(self, say: Callable[[str], None] = log.info, freed: int = 0) -> int:
        """Delete this node's exported files left after its decode (a failed or stopped one too; another phase's
        files stay), and its record once its rows are done; returns the bytes deleted here."""
        from kvt.dist import tp

        path = self.index_path()
        if path is None or not tp.is_main or not path.parent.is_dir():
            return 0
        from kvt.gen.vllm import EXPORT_INDEX, read_index

        d, keep, gone = path.parent, self.kept(path.parent), 0
        for f in set(read_index(path)["files"].values()) - keep:
            try:
                gone += (d / f).stat().st_size
                (d / f).unlink()
            except FileNotFoundError:
                continue
        if self.done():
            path.unlink(missing_ok=True)
            if not list(d.glob(EXPORT_INDEX.format(phase="*"))):   # no phase left: the directory goes
                import shutil

                shutil.rmtree(d, ignore_errors=True)
        say(f"vLLM export: {self.node.key} freed {(gone + freed) / 1e9:.2f} GB of prefix files under {d} "
            f"({freed / 1e9:.2f} GB as rows landed, {gone / 1e9:.2f} GB left over)")
        return gone

    def loaded(self, arm, speed: SpeedConfig, tokens: int | None = None) -> Loaded:  # noqa: ANN001 - an ArmId
        """The arm's models: those this process holds for the same arm and knobs, else a fresh load; plus a
        generator when this eval generates."""
        from kvt.evals.run import load_arm
        from kvt.gen.local import LocalGenerator

        held = _HELD.get("arm")
        size = tokens if tokens is not None else self.tokens
        if size is not None:   # one load serves every later node of the arm in this process
            size = max([size, *(t for a, t in _HELD.get("batch", ()) if a == arm)])   # type: ignore[attr-defined]
        files = self.exported()
        if held is None or held[0] != (arm, speed, files) or (size or 0) > (_HELD.get("tokens") or 0):
            release_arm()
            _HELD["arm"] = ((arm, speed, files), load_arm(self.spec, arm, self.pair, models=self.models(), speed=speed,
                                                          rules=self.ctx.rules, devices=local_devices(), tokens=size,
                                                          exported=files))
            _HELD["tokens"] = size     # a held load serves any later eval of the arm needing no more tokens
        loaded: Loaded = _HELD["arm"][1]   # type: ignore[index]
        if files is not None:
            loaded.generator.keep = self.kept(files)   # type: ignore[union-attr]
        if loaded.generator is None and self.spec.mode != "choice" and loaded.decoder is not None:
            loaded.generator = LocalGenerator.from_adapter(loaded.decoder, speed=speed, loop=self.ctx.rules.loop)
        return loaded


def _export_dir(body: EvalBody, arm: Any) -> Path:
    """The export directory of ``body``'s result on its arm's vLLM server (:func:`kvt.gen.vllm.export_dir`)."""
    from kvt.gen.vllm import export_dir

    stem = EvalBody.result_key(body)
    assert stem is not None and arm.backend.server is not None
    return export_dir(arm.backend.server, stem)


@dataclass
class ExportBody(EvalBody):
    """The mapped-prefix files of one vLLM-decoded eval node (args ``prefixes = "exported"``): the source alone (HF,
    tensor parallel allowed, or its ``source_backend`` server) builds them with the receiver's server DOWN into a
    pod-local export directory, one batch at a time (:class:`kvt.gen.vllm.PrefixExporter`); the eval node then
    decodes them with the server up. Done = every unfinished item has its file, or the batch filled the store."""

    def outputs(self) -> tuple[str, ...]:
        return ()          # pod-local scratch, never pushed

    def result_key(self) -> str | None:
        return None

    def exported(self) -> Path | None:
        arm = self.arm()
        return None if arm is None else _export_dir(self, arm)

    def done(self) -> bool:
        from kvt.gen.vllm import read_index

        todo = self.todo()
        if not todo:   # every row landed: nothing to export (the pod-local directory may be gone)
            return True
        path = self.index_path()
        if path is None or not path.is_file():
            return False
        idx = read_index(path)
        have = [it for it in todo if it.id in idx["files"] and (path.parent / idx["files"][it.id]).is_file()]
        return len(have) == len(todo) or (bool(idx.get("deferred")) and bool(have))

    def streams_with(self, other: object, speed: SpeedConfig, other_speed: SpeedConfig) -> bool:
        """Whether ``other`` can share this export's process (same arm and knobs, another export record)."""
        return (type(other) is type(self) and isinstance(other, ExportBody) and speed == other_speed
                and other.arm() == self.arm() and other.index_path() != self.index_path())

    def run(self, sctx: StepContext) -> None:
        self.run_group([self], sctx)

    @staticmethod
    def run_group(bodies: list[EvalBody], sctx: StepContext,  # type: ignore[override]
                  on_done: Callable[[EvalBody], None] = lambda b: None) -> None:
        """Export the nodes of one arm on one load of its source (one eval at a time); refuses while the receiver's
        server is up (it holds the GPUs, and its decode would race the files)."""
        import gc
        import time

        from kvt.dist import tp
        from kvt.evals.run import EXPORT_SERVED, EvalWork, load_export, run_works
        from kvt.gen.vllm import PrefixExporter, ServerStateError, server_up
        from kvt.gen.vllm_slots import bind_dir
        from kvt.store import atomic

        first = bodies[0]
        arm = first.arm()
        if arm is None:
            raise RuntimeError(f"{first.node.key}: the arm's map does not exist yet")
        srv = arm.backend.server
        if server_up(srv.name):
            raise ServerStateError(f"{first.node.key}: vLLM server {srv.name} is up; this export runs with it down "
                                   f"(scripts/vllm_serve.sh stop {srv.name}; the runner switches it)")
        planned = [b.tokens for b in bodies if b.tokens is not None]
        needs = [t for b in bodies for t in b.needs(b.todo()).values()] if planned else []
        size = max([*planned, *needs]) if planned else None
        t0 = time.time()
        loaded = load_export(first.spec, arm, first.pair, models=first.models(), speed=sctx.speed,
                             rules=first.ctx.rules, devices=local_devices(), tokens=size)
        sctx.log(f"vLLM export: {arm.label} source loaded in {time.time() - t0:.0f}s "
                 f"({'server ' + arm.source_backend.server.name if arm.source_backend else 'hf'}); "
                 f"{len(bodies)} eval node(s), {srv.name} down")
        try:
            for b in bodies:
                d, index = b.exported(), b.index_path()
                assert d is not None and index is not None and isinstance(b, ExportBody)
                err = None
                if tp.is_main:   # a directory of another map's prefixes is never read
                    d.mkdir(parents=True, exist_ok=True)
                    try:
                        bind_dir(d, {"result": EvalBody.result_key(b), "arm": arm.label, "map": arm.map_digest})
                    except SystemExit as e:
                        err = str(e)
                    atomic.write_json_atomic(d / EXPORT_SERVED, dict(loaded.served or {}))
                if (err := tp.agree_obj(err)) is not None:
                    raise ValueError(err)
                assert loaded.decoder is not None
                gen = PrefixExporter(d, loaded.decoder, chunk=srv.build_chunk, index=index,
                                     cap=int(srv.export_gb * 2**30), write=tp.is_main, log=sctx.log)
                loaded.generator = gen
                works = [EvalWork(b.spec, b.items, b.n, b.shard, b.n_shards, tokens=b.tokens,
                                  ids=tuple(it.id for it in b.wanted()))]
                t0 = time.time()
                run_works(works, arm, loaded, models=b.models(), speed=sctx.speed, rules=b.ctx.rules)
                loaded.decoder = gen.receiver
                sctx.log(f"vLLM export: {b.node.key}: {len(gen.built)} files in {time.time() - t0:.0f}s, "
                         f"{gen.deferred} documents left for the next batch -> {d}")
                on_done(b)
        finally:
            del loaded
            gc.collect()
            from kvt.stats.capture import free_device_memory

            free_device_memory()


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
        self.score_lenient(sctx.log)

    def score_lenient(self, say: Callable[[str], None]) -> None:
        """Write the scorer's format-lenient side score (``kvt.scoring.base.LENIENT``) when it has one; never fails."""
        from kvt.scoring.base import LENIENT
        from kvt.scoring.score import score_result

        got = self._paths()
        if self.spec.scorer not in LENIENT or got is None:
            return
        try:
            s = score_result(self.spec, got[0], items=self.items_by_id(), rules=self.ctx.rules, lenient=True)
            say(f"score {s.scorer}: {s.rows} rows, {s.new} new, {s.pending} pending")
        except Exception as e:  # noqa: BLE001 - a side score never fails the strict step
            say(f"score {LENIENT[self.spec.scorer]} failed: {e!r}")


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


# -- plot
@dataclass
class PlotBody(_Body):
    """One plot over every artifact its pairs have; done when its files exist and were drawn over the current deps
    and output keys (``plan_deps``)."""

    def __post_init__(self) -> None:
        self.cfg = next(p for p in self.ctx.pipeline.plots if p.name == str(self.args["plot"]))
        self.phase = self.node.phase or "full"

    def _rel(self, ext: str) -> str:
        from kvt import paths

        return paths.run_plot_rel(self.ctx.pipeline.name, self.cfg.name, self.phase, ext)   # type: ignore[arg-type]

    def outputs(self) -> tuple[str, ...]:
        split = self._rel("png").removesuffix(".png") + "-withbreakdown"
        return (self._rel("png"), self._rel("json"), self._rel("csv"), f"{split}.png", f"{split}.csv")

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
        """Compute and draw the plot over existing results; ``record`` stamps ``plan_deps`` (runner draws only)."""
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
    """A plot's body without planning the DAG (never stamps ``plan_deps``)."""
    from kvt.pipeline.base import Resources
    from kvt.pipeline.dag import Node, StepSpec

    if plot not in {p.name for p in ctx.pipeline.plots}:
        raise KeyError(f"no [[plots]] {plot!r} in pipeline {ctx.pipeline.name}")
    spec = StepSpec(kind="plot", phase=phase, out="", extent={}, args={"plot": plot})  # type: ignore[arg-type]
    node = Node(StepKey("plot", f"{plot}/{phase}"), (), phase, spec,  # type: ignore[arg-type]
                Resources(gpus=0, cpu_threads=1, host_ram_gb=1.0), label="", ctx=ctx)
    return PlotBody(node, ctx)


# -- scorer envs
@dataclass
class ScorerEnvBody(_Body):
    """A harness scorer's environment (hot only)."""

    def outputs(self) -> tuple[str, ...]:
        return ()

    def done(self) -> bool:
        from kvt.scoring.harness import default_env

        return (default_env(str(self.args["scorer"])) / "LOCK").exists()

    def run(self, sctx: StepContext) -> None:
        from kvt.scoring.harness import ensure

        sctx.log(f"scorer env {self.args['scorer']}: lock {ensure(str(self.args['scorer']))}")


STEP_KINDS: dict[str, StepKindInfo] = {
    "weights": StepKindInfo("pinned weights + tokenizer of one model into its own HF cache (hot only); done = the "
                            "snapshot is cached", _weights),
    "scorer_env": StepKindInfo("one harness scorer's environment (_hot/scorer_envs/<scorer>@<version>); done = built",
                               ScorerEnvBody),
    "answers": StepKindInfo("receiver answer set (policy/<receiver>/<answers_key>/); done = rows >= n; resumes per row",
                            AnswersBody),
    "traces": StepKindInfo("receiver traces on a bench's task_train / task_val items (results/<traces eval>/...); "
                           "done = rows >= n; resumes per row", EvalBody),
    "stats": StepKindInfo("stage-1 moments (stats/<pair>/<stats_key>/); done = record exists; resumes every N docs",
                          lambda node, ctx: FitBody(node, ctx, stats_only=True)),
    "fit": StepKindInfo("one map: stage 1 (+ stage 2) -> maps/<pair>/<run_key>/; done = record exists; resumes at "
                        "every held-out check", FitBody),
    "control": StepKindInfo("one A+LoRA control -> controls/<pair>/<control_key>/; done = record exists",
                            ControlBody),
    "native": StepKindInfo("native / qonly arm rows (results/<eval>/native/<model>/); done = rows >= n; per row",
                           EvalBody),
    "eval": StepKindInfo("mapped / control arm rows (results/<eval>/<mapped|control>/<pair>/); done = rows >= n",
                         EvalBody),
    "export": StepKindInfo("mapped-prefix files of a vLLM-decoded eval node (pod-local), built with its server down; "
                           "done = a file per unfinished item, or a full batch; resumes per document", ExportBody),
    "score": StepKindInfo("score file of one result file (<result>.scores/<scorer>.jsonl); done = no pending row "
                          "among the first n", ScoreBody),
    "plot": StepKindInfo("one plot of the pipeline (runs/<p>/plots/<plot>-<phase>[-withbreakdown|-bybucket].png "
                         "+ .csv)",
                         PlotBody),
}


# -- kvt step
def _owner_pid() -> int:
    """The pid the runner launched: this process, or the ``torchrun`` parent of this rank."""
    import os

    from kvt.dist import tp

    return os.getppid() if tp.active else os.getpid()


def _stream_mates(p: Any, node: Node, led: Any, ran: set[str]) -> list[Node]:
    """Further runner-assigned nodes sharing ``node``'s decode stream, in DAG order (rank 0's choice under TP)."""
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
    """``runner.step_context`` with rank 0's speed knobs and attempt on every rank; logs on rank 0 only."""
    from kvt.dist import tp
    from kvt.pipeline.runner import step_context

    sctx = step_context(node, p.ctx, led, log_fn=print if tp.is_main else lambda s: None)
    if tp.active:
        sctx.speed, sctx.attempt = tp.agree_obj((sctx.speed, sctx.attempt))
    return sctx


def _allow_slow(ctx: PlanContext, node: Node | None) -> None:
    """``kvt.slow`` takes the step's ``[speed] allow_slow`` (also when run by hand, without the runner's env)."""
    from kvt import slow
    from kvt.pipeline.runner import node_speed

    if node is not None:
        slow.configure(node_speed(ctx, node, ctx.pipeline).allow_slow)


def _fast_path_report() -> None:
    """The step log's ``fast paths:`` line and slow-path file entry: every kernel verdict of this process."""
    from kvt import slow
    from kvt.models import kernels

    verdicts = kernels.report()
    if verdicts:
        print("fast paths: " + json.dumps(verdicts), flush=True)
        slow.write({"verdicts": verdicts})


def run_step(pipeline: Path, key: str, *, from_runner: bool, gpus: Gpus | None = None) -> int:
    """``kvt step <key> --pipeline P``: run the node, then any further same-arm nodes the runner assigned this
    process on the loaded models. Returns 0, ``OOM_EXIT`` on CUDA OOM, else 1; under TP rank 0 alone does ledger I/O."""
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
    _allow_slow(p.ctx, node)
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
                    else:   # generate evals of one arm: one decode stream
                        by_body = {id(n.body()): n for n in group}
                        type(node.body()).run_group([n.body() for n in group],  # type: ignore[misc]
                                                    _rank_context(node, p, led),
                                                    on_done=lambda b, by=by_body: mark_done(by[id(b)]))
                except Exception as e:
                    oom = is_oom(e)
                    if not (oom or from_runner):
                        raise
                    print(f"{node.key}: {'out of memory' if oom else 'failed'}:\n{traceback.format_exc()}", flush=True)
                    rc = OOM_EXIT if oom else rc or 1
                    # halve only these nodes' auto knobs; every rank marks them (a rank OOM exits via torchrun)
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
        _fast_path_report()
    if not from_runner and main:
        print(f"push: {sync.push([*p.node(key).outputs(), *p.node(key).resume_rels()])} files")
        if prev is None or prev.get("released"):    # not this pod's runner's claim: give it back
            writer.release(p.ctx.pipeline.name, paths.pod_id())
    return rc
