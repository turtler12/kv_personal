"""Fit one map of a pair: stage 1 -> stage 2 -> ``maps/<pair>/<run_key>/{map.safetensors, record.json}``.

:func:`fit_inputs` resolves everything the keys need on CPU (configs, the shared tokenizer, the doc selection, the
upstream artifact keys), so the DAG's ``stats`` / ``fit`` / ``eval`` bodies agree on ``stats_key`` and ``run_key``
before any model loads. :func:`fit` then runs the plug-ins of ``kvt.methods`` (registries, no kind switch here).

**Resume** (every unit owned by a content key, ``resume/<owner>/<job>/``):

* moments: ``capture_moments`` saves every ``SpeedConfig.moments_checkpoint_docs`` docs (owner ``stats_key``); the
  final moments are the durable ``stats/<pair>/<stats_key>/`` artifact, shared by every nu variant and by the ``stats``
  step;
* stage 1: the plug-in's own checkpoint (select_k per (k, doc), NRMSE per doc), then the finished base map is kept in
  the same job dir, owned by ``FitInputs.stage1_key`` (what stage 1 is a function of: no stage-2 field), so a crash in
  stage 2 never refits stage 1 and neither does a recipe that changes only stage 2 (lr, loss terms, stoppers, ...);
* stage 2: the plug-in's checkpoint at every held-out check (fields = base digest + data sha: other inputs start
  clean).

**Resolved once.** :func:`fit_inputs` is memoised per :class:`~kvt.pipeline.dag.PlanContext` (every eval, score and
plot node of a map shares one resolution), and the doc set is cached on hot disk by content (:func:`doc_set`), so a
new process (``kvt step``, the next ``kvt run``) never re-encodes the pool.

The answer set a selfstudy recipe trains on is :func:`answer_set`: the planned set (``index_rule = "prompt_order"``)
unless a stored set of the same receiver, prompt content, cap and backend already exists (a migrated set keeps its own
seed index rule), so migrated sets are cache hits.
"""

from __future__ import annotations

import json
import socket
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from kvt import paths
from kvt.config.keys import h16, job_key, plain, run_key, stats_key
from kvt.config.schema import (
    BackendId,
    CorpusData,
    DocRules,
    DocSetConfig,
    MethodConfig,
    ModelSpec,
    PairConfig,
    SelfStudyData,
    SpeedConfig,
    TraceData,
)
from kvt.store import atomic

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

    from kvt.data.base import DocSet, PromptSet
    from kvt.gen.base import AnswerSetHeader
    from kvt.maps.artifact import SlotMap
    from kvt.models.base import CacheSpec, ModelAdapter, Routing
    from kvt.pipeline.dag import PlanContext
    from kvt.stats.base import FeatureGroup, Moments
    from kvt.train.base import Stage2Data, StopSignal

RECORD_FORMAT = "kvt-map-record-v1"
STATS_RECORD_FORMAT = "kvt-stats-record-v1"
INDEX_RULE = "prompt_order"
BASE_MAP = "stage1_map.safetensors"
BASE_RECORD = "stage1_record.json"
STAGE1_FORMAT = "kvt-stage1-v1"
DOCSET_FORMAT = "kvt-docset-v1"
DOCSET_CODE = ("kvt.data.base", "kvt.data.corpora", "kvt.data.sources", "kvt.models.chat")
"""The modules a doc set is computed by (:func:`doc_set` keys their source)."""


# ------------------------------------------------------------------------------------------------- shared helpers
def provenance(started: str) -> dict[str, object]:
    """Where and with what an artifact was made (recorded, never keyed)."""
    import torch
    import transformers

    return {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "gpus": torch.cuda.device_count(), "tf": transformers.__version__,
            "torch": torch.__version__.split("+")[0], "host": socket.gethostname(), "started": started,
            "finished": now()}


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def answer_set(ctx: PlanContext, pair: PairConfig, cap: int, tok: PreTrainedTokenizerBase,
               pset: PromptSet) -> AnswerSetHeader:
    """The answer set of a selfstudy recipe (module doc): an existing set of the receiver with the same prompt
    content, cap and backend (the pair's declared backend or its legacy answers set), else the planned new one."""
    from kvt.gen.answers import header_from_json, plan_header

    recv = ctx.models[pair.receiver]
    backend = ctx.backend(pair.backends.answers)
    planned = plan_header(recv, backend, prompt_set=pset.name, prompt_sha=pset.sha, cap=cap,
                          index_rule=INDEX_RULE, rules=ctx.rules, tok=tok)
    backends = [plain(backend.identity())]
    if pair.backends.legacy.get("answers"):
        backends.append(plain(BackendId.legacy_set(pair.backends.legacy["answers"], ctx.endpoints).identity()))
    root = paths.hot(paths.policy_rel(recv.name, planned.answers_key)).parent
    found = []
    for head in sorted(root.glob("*/header.json")) if root.is_dir() else ():
        h = header_from_json(json.loads(head.read_text()))
        if h.answers_key == planned.answers_key:
            return h
        same = (h.prompt_sha, h.cap, plain(h.receiver_identity)) == (pset.sha, cap, plain(recv.identity()))
        if same and plain(h.backend) in backends:
            found.append(h)
    return found[0] if found else planned


def config_context(pairs: tuple[str, ...]) -> PlanContext:
    """A plan context of the repo configs for ``pairs`` without a pipeline (``kvt smoke`` / ``kvt perf``)."""
    from kvt.config import load
    from kvt.pipeline.dag import PlanContext

    return PlanContext(pipeline=None, path=None, pairs={p: load.load_pair(p) for p in pairs},   # type: ignore[arg-type]
                       models=load.load_models(), evals=load.load_evals(), endpoints=load.load_endpoints(),
                       prompts=load.load_prompt_sets(), rules=load.load_globals())


# ------------------------------------------------------------------------------------------------- inputs
@dataclass
class FitInputs:
    """Everything the keys of one map depend on, resolved on CPU (tokenizer files and data pins only)."""

    ctx: PlanContext
    pair: PairConfig
    name: str
    method: MethodConfig
    src: ModelSpec
    tgt: ModelSpec
    tok: PreTrainedTokenizerBase
    docs: DocSet
    src_cache: CacheSpec
    tgt_cache: CacheSpec
    route: Routing
    groups: tuple[FeatureGroup, ...]
    schemes: dict[str, str]
    stats_key: str | None
    stage1_key: str
    stage2_inputs: dict[str, str | None] | None
    run_key: str
    answers: AnswerSetHeader | None = None
    pset: PromptSet | None = None
    extra: dict[str, object] = field(default_factory=dict)

    @property
    def resume_jobs(self) -> dict[str, tuple[str, str]]:
        """kind -> (owner key, job key) of every resume unit of this fit."""
        jobs = {k: (o, job_key(k, o, {})) for k, o in (("stage1", self.stage1_key), ("stage2", self.run_key))}
        if self.stats_key is not None:
            jobs["moments"] = (self.stats_key, job_key("moments", self.stats_key, {}))
        return jobs

    def resume_rels(self) -> tuple[str, ...]:
        return tuple(paths.resume_rel(o, j) for o, j in self.resume_jobs.values())


def _traces_keys(ctx: PlanContext, data: TraceData, recv: ModelSpec) -> dict[str, str | None]:
    from kvt.evals.traces import receiver_arm, result_path

    spec = ctx.evals.evals[data.traces_eval]
    return {k: result_path(spec, receiver_arm(recv), {recv.name: recv}, part, rules=ctx.rules).stem
            for k, part in (("train", "task_train"), ("val", "task_val"))}


def _code_digest(*modules: str) -> str:
    """sha256 (16 hex) of the source files of ``modules``: a derived-data cache keyed by its inputs AND the code that
    derives it (an edit to that code is a miss, never a stale hit)."""
    import importlib

    return h16([atomic.sha256_file(Path(importlib.import_module(m).__file__)) for m in modules])  # type: ignore[arg-type]


def _data_digest(cfg: DocSetConfig) -> str:
    """The content identity of a doc source: a pool pin's manifest (it lists the sha256 ``read_pin`` checks), the task
    file's sha256; an hf source names an immutable revision."""
    if cfg.source == "pool":
        return atomic.sha256_file(paths.hot(paths.data_manifest_rel(cfg.name)))
    if cfg.source == "task":
        from kvt.evals.benches.sources import raw_file

        return atomic.sha256_file(raw_file(f"taskdata/{cfg.name}-v1.json"))
    return ""


def doc_set(ctx: PlanContext, cfg: DocSetConfig, src: ModelSpec, tgt: ModelSpec,
            tok: PreTrainedTokenizerBase) -> DocSet:
    """``kvt.data.corpora.stage1_docs`` once per content: per plan context, then from ``_hot/tokcache/docset-<key>
    .npz`` (hot only, never pushed). The key = the doc-set config, globals ``docs``, the tokenizer digest, both
    models' ``seq_prefix`` and the receiver's chat format, the source data's identity and the selection code; the
    file holds the selected ids and the doc-set sha, so a hit neither encodes the pool nor re-hashes its tokens."""
    from kvt.evals.benches.sources import tokenizer_digest

    key = h16({"format": DOCSET_FORMAT, "docs": cfg, "rules": ctx.rules.docs, "tokenizer": tokenizer_digest(tok),
               "seq_prefix": [list(src.seq_prefix), list(tgt.seq_prefix)],
               "chat": [tgt.chat, dict(tgt.chat_options)], "data": _data_digest(cfg),
               "code": _code_digest(*DOCSET_CODE)})
    return ctx.cached(("docset", key), lambda: _cached_doc_set(key, cfg, src, tgt, tok, ctx.rules.docs))


def _cached_doc_set(key: str, cfg: DocSetConfig, src: ModelSpec, tgt: ModelSpec, tok: PreTrainedTokenizerBase,
                    rules: DocRules) -> DocSet:
    import io

    import numpy as np

    from kvt.data.base import Doc, DocSet
    from kvt.data.corpora import stage1_docs

    path = paths.tokcache_dir() / f"docset-{key}.npz"
    if path.exists():
        z = np.load(io.BytesIO(bytes(atomic.read_bytes(path))))
        meta = json.loads(str(z["meta"]))
        ids, ends = z["ids"].tolist(), z["ends"].tolist()
        docs = [Doc(id=i, ids=tuple(ids[a:b]), family=f)
                for (i, f), a, b in zip(meta["docs"], [0, *ends[:-1]], ends, strict=True)]
        n = meta["n_train"]
        return DocSet(spec=meta["spec"], train=tuple(docs[:n]), select=tuple(docs[n:]), sha=meta["sha"])
    ds = stage1_docs(cfg, src, tgt, tok, rules)
    every = (*ds.train, *ds.select)
    meta = {"format": DOCSET_FORMAT, "spec": ds.spec, "sha": ds.sha, "n_train": len(ds.train),
            "docs": [[d.id, d.family] for d in every]}
    buf = io.BytesIO()
    np.savez(buf, ids=np.fromiter((t for d in every for t in d.ids), dtype=np.int32),
             ends=np.cumsum([len(d.ids) for d in every], dtype=np.int64), meta=np.array(json.dumps(meta)))
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic.write_bytes_atomic(path, buf.getvalue())
    return ds


def fit_inputs(ctx: PlanContext, pair_name: str, map_name: str) -> FitInputs:
    """Resolve the doc set, routing, feature groups and every upstream key of map ``map_name`` (module doc), once per
    plan context."""
    return ctx.cached(("fit_inputs", pair_name, map_name), lambda: _fit_inputs(ctx, pair_name, map_name))


def _fit_inputs(ctx: PlanContext, pair_name: str, map_name: str) -> FitInputs:
    from functools import partial

    from kvt.data.base import tokens_sha
    from kvt.data.corpora import corpus_docs
    from kvt.methods.base import stage1_plugin
    from kvt.models.base import feature_groups, routing
    from kvt.models.registry import adapter_class, cache_spec
    from kvt.stats.base import MOMENTS_SCHEME

    pair = ctx.pairs[pair_name]
    entry = pair.maps[map_name]
    if entry.legacy_run_key is not None:
        raise ValueError(f"{pair_name}:{map_name} is a read-only legacy map ({entry.legacy_run_key}); never fitted")
    m = entry.method
    src, tgt = ctx.models[pair.source], ctx.models[pair.receiver]
    tok = ctx.tokenizer(tgt.name)
    docs = doc_set(ctx, m.stage1.docs, src, tgt, tok)
    src_cls, tgt_cls = adapter_class(src.adapter), adapter_class(tgt.adapter)
    src_cache, tgt_cache = (ctx.cached(("cache_spec", s.name), partial(cache_spec, s)) for s in (src, tgt))
    route = routing(src_cls, tgt_cls, src_cache, tgt_cache)
    groups = feature_groups(route, src_cache)
    schemes = {"source": src_cls.SLOT_SCHEME, "receiver": tgt_cls.SLOT_SCHEME}
    s1 = stage1_plugin(m.stage1.kind)
    skey = None
    if s1.stats == "moments":
        skey = stats_key(source=src, receiver=tgt, docs_sha=docs.sha, stride=m.stage1.docs.stride,
                         context_len=m.stage1.docs.context_len, groups=groups, target_cov=s1.target_cov,
                         scheme=MOMENTS_SCHEME, slot_schemes=schemes, rules=ctx.rules)
    s1key = h16({"format": STAGE1_FORMAT, "stage1": m.stage1, "source": src.identity(), "receiver": tgt.identity(),
                 "slot_schemes": schemes, "docs_sha": docs.sha, "stats_key": skey,
                 "globals": ctx.rules.part("docs", "fit")})
    inputs: dict[str, str | None] | None = None
    answers = pset = None
    extra: dict[str, object] = {}
    s2 = m.stage2
    if s2 is not None:
        data = s2.data
        if isinstance(data, SelfStudyData):
            pset = ctx.prompt_set(data.prompts)
            stored = getattr(s2, "cont", None) is not None and s2.cont.source == "stored"
            answers = answer_set(ctx, pair, data.answers_cap, tok, pset) if stored else None
            inputs = {"answers": None if answers is None else answers.answers_key, "prompts": pset.sha}
        elif isinstance(data, TraceData):
            inputs = _traces_keys(ctx, data, tgt)
        elif isinstance(data, CorpusData):
            train, held = corpus_docs(data, src, tgt, tok, docs, ctx.rules.docs)
            extra["corpus"] = (train, held)
            inputs = {"docs": tokens_sha((*train, *held))}
        else:
            raise ValueError(f"unknown stage-2 data kind {data.kind!r}")
    rkey = run_key(method=m, source=src, receiver=tgt, docs_sha=docs.sha, stage2_inputs=inputs, slot_schemes=schemes,
                   rules=ctx.rules)
    return FitInputs(ctx=ctx, pair=pair, name=map_name, method=m, src=src, tgt=tgt, tok=tok, docs=docs,
                     src_cache=src_cache, tgt_cache=tgt_cache, route=route, groups=groups, schemes=schemes,
                     stats_key=skey, stage1_key=s1key, stage2_inputs=inputs, run_key=rkey, answers=answers, pset=pset,
                     extra=extra)


# ------------------------------------------------------------------------------------------------- models
class Models:
    """Source and receiver on the pair's fit layout, loaded on first use (one load per process). ``devices``
    overrides the layout (CPU runs)."""

    def __init__(self, fi: FitInputs, speed: SpeedConfig, *, train: bool, devices: tuple[str, ...] | None) -> None:
        self.fi, self.speed, self.train, self.devices = fi, speed, train, devices
        self._pair: tuple[ModelAdapter, ModelAdapter] | None = None

    def __call__(self) -> tuple[ModelAdapter, ModelAdapter]:
        if self._pair is None:
            from kvt.models import registry
            from kvt.models.base import Placement
            from kvt.models.placement import placement_for

            lay = self.fi.pair.layout.fit

            def place(role: str) -> Placement:
                return Placement(self.devices) if self.devices else placement_for(lay, role)   # type: ignore[arg-type]

            src = registry.load(self.fi.src, place("source"), speed=self.speed)
            tgt = registry.load(self.fi.tgt, place("receiver"), train=self.train, speed=self.speed)
            self._pair = (src, tgt)
        return self._pair


# ------------------------------------------------------------------------------------------------- moments
def moments(fi: FitInputs, models: Callable[[], tuple[ModelAdapter, ModelAdapter]], *, speed: SpeedConfig,
            log: Callable[[str], None]) -> Moments:
    """The durable moments of ``fi`` (loaded when present, else captured resumably and saved with their record)."""
    from kvt.methods.base import stage1_plugin
    from kvt.stats.capture import capture_moments
    from kvt.stats.moments import load_moments, moments_device, save_moments
    from kvt.store.checkpoint import Checkpoint

    assert fi.stats_key is not None
    path = paths.hot(paths.stats_moments_rel(fi.pair.name, fi.stats_key))
    src, tgt = models()   # resident first: moments_device sizes against the memory the models leave
    if path.exists():   # onto the device a fresh pass would accumulate on, so the solves run there too
        return load_moments(path, device=moments_device(speed, path.stat().st_size))
    started = now()
    owner, job = fi.resume_jobs["moments"]
    d = fi.method.stage1.docs
    ckpt = Checkpoint(job, {"docs": fi.docs.sha, "stride": d.stride}, owner=owner)
    m = capture_moments(src, tgt, fi.docs, fi.route, fi.groups, stride=d.stride,
                        target_cov=stage1_plugin(fi.method.stage1.kind).target_cov, ckpt=ckpt, speed=speed, log=log)
    key = save_moments(path, m, source=fi.src, receiver=fi.tgt, context_len=d.context_len, slot_schemes=fi.schemes,
                       rules=fi.ctx.rules, tgt=fi.tgt_cache)
    if key != fi.stats_key:
        raise RuntimeError(f"moments key {key} != planned stats_key {fi.stats_key}")
    atomic.write_json_atomic(paths.hot(paths.stats_record_rel(fi.pair.name, key)),
                             {"format": STATS_RECORD_FORMAT, "stats_key": key, "pair": fi.pair.name,
                              "docs": d.spec_str(), "docs_sha": fi.docs.sha, "n_docs": m.n_docs,
                              "provenance": provenance(started)})
    return m


# ------------------------------------------------------------------------------------------------- stage 2 data
def stage2_data(fi: FitInputs) -> Stage2Data:
    """The stage-2 examples of ``fi`` from its resolved upstream artifacts (``kvt.data.kinds`` builders)."""
    from kvt.data import examples
    from kvt.gen.answers import read_answers

    s2 = fi.method.stage2
    assert s2 is not None
    data, recv = s2.data, fi.tgt
    if isinstance(data, SelfStudyData):
        assert fi.pset is not None
        if fi.answers is None:
            return examples.selfstudy_prompts(data, fi.pset, recv, fi.tok)
        return examples.selfstudy_examples(data, s2.cont, fi.pset, fi.answers, read_answers(fi.answers), recv, fi.tok)
    if isinstance(data, TraceData):
        from kvt.evals.protocol import build_prompt
        from kvt.evals.traces import load_traces, task_items

        spec, rules = fi.ctx.evals.evals[data.traces_eval], fi.ctx.rules
        assert fi.stage2_inputs is not None
        return examples.trace_examples(
            data, s2.cont, rules.traces, lambda it: build_prompt(spec, it, recv, fi.tok, qonly=False),
            task_items(spec, "task_train", data.n_train, rules=rules),
            task_items(spec, "task_val", data.n_heldout, rules=rules),
            load_traces(spec, recv, "task_train", n=data.n_train, rules=rules),
            load_traces(spec, recv, "task_val", n=data.n_heldout, rules=rules), recv, fi.tok,
            train_key=str(fi.stage2_inputs["train"]), val_key=str(fi.stage2_inputs["val"]))
    train, held = fi.extra["corpus"]     # type: ignore[misc]
    return examples.corpus_examples(data, s2.cont, train, held)


def _teacher(speed: SpeedConfig, tgt: ModelAdapter, data: Stage2Data):  # noqa: ANN202 - a TeacherCache
    from kvt.train.teacher import memo_for

    rows = sum(len(e.cont) for e in (*data.train, *data.heldout))
    return memo_for(speed, device=tgt.input_device, receiver=tgt.spec.name,
                    need_bytes=rows * len(tgt.tok) * tgt.dtype.itemsize)


def _no_rollout(base: SlotMap, prompts: object) -> tuple:
    raise NotImplementedError("cont.source = 'student' (student rollouts) is not wired in kvt/fit.py yet; no preset "
                              "uses it")


# ------------------------------------------------------------------------------------------------- fit
def fit(fi: FitInputs, *, speed: SpeedConfig, stop: StopSignal, log: Callable[[str], None],
        devices: tuple[str, ...] | None = None) -> str:
    """Fit ``fi`` (resumable, module doc) and return its run_key; a map whose record exists is not refitted."""
    from kvt.maps.artifact import SlotMap
    from kvt.methods.base import Stage1Context, Stage2Context, stage1_plugin, stage2_plugin
    from kvt.models.registry import tokenizer_fingerprint
    from kvt.stats.capture import capture_set, free_device_memory
    from kvt.store.checkpoint import Checkpoint

    rkey, pair, m = fi.run_key, fi.pair, fi.method
    record_path = paths.hot(paths.map_record_rel(pair.name, rkey))
    if record_path.exists():
        log(f"fit {pair.name}:{fi.name}: map {rkey} exists")
        return rkey
    started = now()
    models = Models(fi, speed, train=m.stage2 is not None, devices=devices)
    owner, job1 = fi.resume_jobs["stage1"]
    ckpt1 = Checkpoint(job1, {"docs": fi.docs.sha}, owner=owner)
    base_path, base_rec = ckpt1.root / BASE_MAP, ckpt1.root / BASE_RECORD
    rec1 = json.loads(base_rec.read_text()) if base_rec.exists() else {}
    base = SlotMap.load(base_path) if rec1 else None
    if base is not None and rec1.get("digest") == base.digest():   # map and record of one writer (sibling fits race)
        log(f"stage 1 restored: {base.digest()}")
    else:
        cache: dict[str, object] = {}

        def moments_fn() -> Moments:
            if "m" not in cache:
                cache["m"] = moments(fi, models, speed=speed, log=log)
            return cache["m"]   # type: ignore[return-value]

        def captures_fn():  # noqa: ANN202
            s1c, (src, tgt) = m.stage1, models()
            return capture_set(src, tgt, fi.docs, stride=s1c.docs.stride, query_every=s1c.query_every,  # type: ignore[union-attr]
                               min_gap=s1c.min_gap, sinks=s1c.sinks, speed=speed, log=log)   # type: ignore[union-attr]

        s1ctx = Stage1Context(pair=pair, map_name=fi.name, method=m, src_spec=fi.src, tgt_spec=fi.tgt,
                              src_cache=fi.src_cache, tgt_cache=fi.tgt_cache, routing=fi.route, groups=fi.groups,
                              docs=lambda: fi.docs, moments=moments_fn, captures=captures_fn, models=models,
                              ckpt=ckpt1, speed=speed, log=log)
        t0 = time.time()
        base, rec1 = stage1_plugin(m.stage1.kind)().fit(m.stage1, s1ctx)
        rec1 = {**dict(rec1), "seconds": round(time.time() - t0, 3), "digest": base.digest()}
        base.save(base_path)
        atomic.write_json_atomic(base_rec, plain(rec1))
        log(f"stage 1 done in {rec1['seconds']}s: {base.digest()}")
        cache.clear()   # drop the moments (tens of GiB, maybe on the GPU) before stage 2 sizes its batches
        del s1ctx
        free_device_memory()
    final, rec2, data_notes = base, None, None
    if m.stage2 is not None:
        data = stage2_data(fi)
        data_notes = dict(data.notes)
        src, tgt = models()
        _, job2 = fi.resume_jobs["stage2"]
        ckpt2 = Checkpoint(job2, {"base": base.digest(), "data": data.sha}, owner=rkey)
        s2ctx = Stage2Context(pair=pair, map_name=fi.name, method=m, src=src, tgt=tgt, data=data,
                              teacher=_teacher(speed, tgt, data), rollout=_no_rollout, ckpt=ckpt2, speed=speed,
                              stop=stop, log=log)
        t0 = time.time()
        final, rec2 = stage2_plugin(m.stage2.kind)().train(m.stage2, base.to(tgt.input_device), s2ctx)
        rec2 = {**dict(rec2), "seconds": round(time.time() - t0, 3), "data": data_notes}
    trained = [m.stage1.docs.context_len] + ([m.stage2.data.context_len] if m.stage2 is not None else [])
    record = {"format": RECORD_FORMAT, "run_key": rkey, "pair": pair.name, "map_name": fi.name,
              "preset": pair.maps[fi.name].preset, "task": pair.maps[fi.name].task,
              "override": plain(pair.maps[fi.name].override), "method": plain(m), "source": plain(fi.src.identity()),
              "receiver": plain(fi.tgt.identity()),
              "train": {"source": plain(fi.src.train_identity()), "receiver": plain(fi.tgt.train_identity())},
              "slot_schemes": fi.schemes, "docs": m.stage1.docs.spec_str(), "docs_sha": fi.docs.sha,
              "stats_key": fi.stats_key, "stage2_inputs": fi.stage2_inputs,
              "tokenizer_fingerprint": tokenizer_fingerprint(fi.tok), "trained_max_tokens": max(trained),
              "rope": {a.spec.name: plain(getattr(a, "rope_provenance", None)) for a in models()},
              "stage1": plain(rec1), "stage2": plain(rec2), "speed": plain(speed),
              "provenance": provenance(started), "migrated_from": None}
    final = final.to("cpu").with_meta(run_key=rkey, map_name=fi.name, method=plain(m))
    final.save(paths.hot(paths.map_file_rel(pair.name, rkey)))
    record["digest"] = final.digest()
    atomic.write_json_atomic(record_path, record)
    log(f"fit {pair.name}:{fi.name}: map {rkey} digest {record['digest']}")
    return rkey


def map_ref(pair: PairConfig, name: str, run_key_: str) -> tuple[str, str] | None:
    """(directory key, digest) of a finished map (a legacy entry: its migrated map), or None when not fitted."""
    legacy = pair.maps[name].legacy_run_key
    rel = paths.legacy_map_record_rel(pair.name, legacy) if legacy else paths.map_record_rel(pair.name, run_key_)
    path = paths.hot(rel)
    if not path.exists():
        return None
    return (legacy or run_key_), str(json.loads(path.read_text())["digest"])


def load_record(path: Path) -> dict[str, object]:
    return json.loads(Path(path).read_text())
