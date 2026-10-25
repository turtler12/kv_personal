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

**Tensor parallelism** (``docs/TP.md``; a ``kvt step`` rank process, ``kvt.pipeline.tensor_parallel``): every rank
runs the whole fit on its head shard of the receiver (the source and every stage-1 solve are replicated, from moments
of the WHOLE receiver caches, ``kvt.stats.capture``; a stored stats file is mapped, so the ranks share one host copy,
:func:`moments`); each resume unit goes through
``kvt.train.parallel.MainCheckpoint`` (rank 0 saves shared state, each rank its own stage-2 columns); what exists on
disk is decided once for all ranks; rank 0 alone writes the base map, the stats file, the map and its record, and the
other ranks wait for those writes before returning. At world 1 nothing of this runs.
"""

from __future__ import annotations

import json
import socket
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from kvt import paths
from kvt.config.keys import h16, job_key, plain, run_key, stats_key
from kvt.config.schema import (
    CorpusData,
    DocRules,
    DocSetConfig,
    MethodConfig,
    ModelSpec,
    PairConfig,
    PromptSetConfig,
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
    from kvt.methods.base import Record, Stage1Context
    from kvt.models.base import CacheSpec, ModelAdapter, Routing
    from kvt.pipeline.dag import PlanContext
    from kvt.stats.base import FeatureGroup, Moments
    from kvt.store.checkpoint import Checkpoint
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
    content, cap and backend (the pair's declared backend), else the planned new one."""
    from kvt.gen.answers import header_from_json, plan_header

    recv = ctx.models[pair.receiver]
    backend = ctx.backend(pair.backends.answers)
    planned = plan_header(recv, backend, prompt_set=pset.name, prompt_sha=pset.sha, cap=cap,
                          index_rule=INDEX_RULE, rules=ctx.rules, tok=tok)
    backends = [plain(backend.identity())]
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


def config_context(pairs: tuple[str, ...], maps: tuple[str, ...] = ()) -> PlanContext:
    """A plan context of the repo configs for ``pairs`` (with the map recipes ``maps``) without a pipeline (``kvt
    smoke`` / ``kvt fit --stage1-only`` / ``kvt perf``)."""
    from kvt.config import load
    from kvt.pipeline.dag import PlanContext

    return PlanContext(pipeline=None, path=None, pairs={p: load.load_pair(p, maps=maps) for p in pairs},  # type: ignore[arg-type]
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
    tok_stats_keys: tuple[str, ...] = ()
    """A plain moments recipe: the stats keys of the token-feature recipes of the same docs (one per
    ``kvt.maps.tokfeat.KINDS``), whose moments hold its own as a sub-block (:func:`moments_files`)."""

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
        from kvt.data.sources import pin_manifest

        return atomic.sha256_file(pin_manifest(cfg.name))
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


def stage1_key(ctx: PlanContext, stage1: object, src: ModelSpec, tgt: ModelSpec, schemes: dict[str, str], docs_sha: str,
               skey: str | None) -> str:
    """The owner of a stage-1 resume unit: what stage 1 is a function of (no stage-2 field)."""
    return h16({"format": STAGE1_FORMAT, "stage1": stage1, "source": src.identity(), "receiver": tgt.identity(),
                "slot_schemes": schemes, "docs_sha": docs_sha, "stats_key": skey,
                "globals": ctx.rules.part("docs", "fit")})


def fit_inputs(ctx: PlanContext, pair_name: str, map_name: str) -> FitInputs:
    """Resolve the doc set, routing, feature groups and every upstream key of map ``map_name`` (module doc), once per
    plan context."""
    return ctx.cached(("fit_inputs", pair_name, map_name), lambda: _fit_inputs(ctx, pair_name, map_name))


def _fit_inputs(ctx: PlanContext, pair_name: str, map_name: str) -> FitInputs:
    from functools import partial

    from kvt.config.load import unfilled_slots
    from kvt.data.base import tokens_sha
    from kvt.data.corpora import corpus_docs
    from kvt.methods.base import stage1_plugin
    from kvt.models.base import feature_groups, routing
    from kvt.models.registry import adapter_class, cache_spec
    from kvt.stats.base import MOMENTS_SCHEME

    pair = ctx.pairs[pair_name]
    entry = pair.maps[map_name]
    m = entry.method
    unfilled = unfilled_slots(m)
    if unfilled:
        raise ValueError(f"{pair_name}:{map_name}: unfilled pair data slots {unfilled} (the pair TOML's [data])")
    src, tgt = ctx.models[pair.source], ctx.models[pair.receiver]
    tok = ctx.tokenizer(tgt.name)
    docs = doc_set(ctx, m.stage1.docs, src, tgt, tok)
    src_cls, tgt_cls = adapter_class(src.adapter), adapter_class(tgt.adapter)
    src_cache, tgt_cache = (ctx.cached(("cache_spec", s.name), partial(cache_spec, s)) for s in (src, tgt))
    if band(m) == "relative":
        route = routing(src_cls, tgt_cls, src_cache, tgt_cache)
    else:   # type bands (Gemma-4): the source's per-type feature slots, one group per attention type
        from kvt.models.gemma4 import type_band_inputs

        src_cache, route = type_band_inputs(src, src_cache, tgt_cache, f"{pair_name}:{map_name}")
    groups = feature_groups(route, src_cache)
    tokens = token_features(m)
    if tokens != "none":   # one shared block of exact token-identity features in every design (kvt.maps.tokfeat)
        from kvt.maps.tokfeat import hidden_size, with_tokens
        from kvt.models.registry import hf_config

        check_token_source(src.adapter, f"{pair_name}:{map_name}")
        hidden = ctx.cached(("hidden_size", src.name), lambda: hidden_size(hf_config(src)))
        groups = with_tokens(groups, tokens, hidden)
    schemes = {"source": src_cls.SLOT_SCHEME, "receiver": tgt_cls.SLOT_SCHEME}
    s1 = stage1_plugin(m.stage1.kind)
    skey, tok_keys = None, []

    def key(gs: tuple[FeatureGroup, ...]) -> str:
        return stats_key(source=src, receiver=tgt, docs_sha=docs.sha, stride=m.stage1.docs.stride,
                         context_len=m.stage1.docs.context_len, groups=gs, target_cov=s1.target_cov,
                         scheme=MOMENTS_SCHEME, slot_schemes=schemes, rules=ctx.rules)

    if s1.stats == "moments":
        skey = key(groups)
        if tokens == "none" and src.adapter in token_feature_adapters():   # moments holding these as a sub-block
            from kvt.maps.tokfeat import KINDS, hidden_size, with_tokens
            from kvt.models.registry import hf_config

            hidden = ctx.cached(("hidden_size", src.name), lambda: hidden_size(hf_config(src)))
            tok_keys = [key(with_tokens(groups, kind, hidden)) for kind in KINDS]
    s1key = stage1_key(ctx, m.stage1, src, tgt, schemes, docs.sha, skey)
    inputs: dict[str, str | None] | None = None
    answers = pset = None
    extra: dict[str, object] = {}
    s2 = m.stage2
    if s2 is not None:
        data = s2.data
        if isinstance(data, SelfStudyData):
            check_prompt_tokenizer(ctx.prompts[data.prompts], tok, f"{pair_name}:{map_name}")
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
                     extra=extra, tok_stats_keys=tuple(tok_keys))


def check_prompt_tokenizer(ps: PromptSetConfig, tok: PreTrainedTokenizerBase, where: str) -> None:
    """Runtime half of decision 4 for a prompt set: one whose provenance records the fingerprint of the tokenizer that
    counted it (``count_tokenizer.fingerprint``, every ``kvt.data.selfstudy_build`` set) is refused for another
    tokenizer (a set without one, e.g. generic-selfstudy-v1, is checked at plan time by its ``<id>@<rev>``)."""
    from kvt.data.sources import tok_fingerprint

    fp = ps.provenance.count_tokenizer.get("fingerprint")
    if fp is not None and fp != tok_fingerprint(tok):
        raise ValueError(f"{where}: prompt set {ps.name} was counted with tokenizer fingerprint {fp}, not the "
                         f"receiver's ({tok_fingerprint(tok)}): build the pair's own set (decision 4)")


def token_feature_adapters() -> tuple[str, ...]:
    """The source adapters whose stage-1 design may carry token features (``ModelAdapter.token_features``;
    ``kvt.maps.tokfeat``): GPU-validated on GQA; the Qwen3.5 hybrid (the token block joins every k / v / h group),
    MLA and Gemma-4 KV (``gemma4_kv``, D38) adapters CPU-exactness-tested only (2026-10-23; their canonical recipes stay the non-token ones until a GPU
    smoke, configs/recipes.toml)."""
    from kvt.models.registry import ADAPTERS, adapter_class

    return tuple(sorted(k for k in ADAPTERS if adapter_class(k).token_features))


def check_token_source(adapter: str, where: str) -> None:
    """Refuse ``stage1.token_features`` on a source adapter without ``token_features`` (an unknown one too), naming
    it."""
    ok = token_feature_adapters()
    if adapter not in ok:
        raise ValueError(f"{where}: stage1.token_features is implemented for source adapters {list(ok)} only, "
                         f"not {adapter!r}")


def token_features(m: MethodConfig) -> str:
    """The stage-1 ``token_features`` knob of ``m`` (``"none"`` for stage-1 kinds without it)."""
    return str(getattr(m.stage1, "token_features", "none"))


def band(m: MethodConfig) -> str:
    """The stage-1 ``band`` knob of ``m`` (``"relative"`` for stage-1 kinds without it)."""
    return str(getattr(m.stage1, "band", "relative"))


# ------------------------------------------------------------------------------------------------- models
class Models:
    """Source and receiver on the pair's layout (``kvt.models.placement.step_layout``), loaded on first use (one
    load per process), the source's token features switched on per the method (``kvt.maps.tokfeat``). ``devices``
    overrides the layout (CPU runs)."""

    def __init__(self, fi: FitInputs, speed: SpeedConfig, *, train: bool, devices: tuple[str, ...] | None,
                 step: Literal["stats", "fit"] = "fit") -> None:
        self.fi, self.speed, self.train, self.devices, self.step = fi, speed, train, devices, step
        self._pair: tuple[ModelAdapter, ModelAdapter] | None = None

    def __call__(self) -> tuple[ModelAdapter, ModelAdapter]:
        if self._pair is None:
            from kvt.models import registry
            from kvt.models.base import Placement
            from kvt.models.placement import step_need
            from kvt.pipeline.tensor_parallel import rank_layout

            fi = self.fi    # sized as the plan sized this step (kvt.pipeline.dag pair_gpus)
            tokens, work = step_need(fi.ctx.rules, fi.method, fi.src, fi.tgt, step=self.step,
                                     stats=fi.stats_key is not None)
            lay = None if self.devices else rank_layout(fi.src, fi.tgt, tokens, train=work)

            share = self.speed.receiver_first_share
            if lay is not None and share != "auto" and len(lay.receiver) > 1:
                from dataclasses import replace

                lay = replace(lay, first_share=float(share))   # GPU 0 also holds the map (speed only)

            def place(role: str) -> Placement:
                return Placement(self.devices) if lay is None else lay.placement(role)   # type: ignore[arg-type]

            src = registry.load(self.fi.src, place("source"), speed=self.speed)
            tgt = registry.load(self.fi.tgt, place("receiver"), train=self.train, speed=self.speed)
            from kvt.maps import tokfeat

            tokfeat.enable(src, token_features(self.fi.method))   # every source slot of this fit carries them
            if band(self.fi.method) != "relative":
                from kvt.models.gemma4 import enable_type_bands_for

                enable_type_bands_for(src, None)   # the per-type K/V + h slots (fit_inputs' groups read them)
            self._pair = (src, tgt)
        return self._pair


# ------------------------------------------------------------------------------------------------- moments
def moments_files(fi: FitInputs) -> list[Path]:
    """The hot stats files the stage 1 of ``fi`` can read, preferred first: its own, then those of the token-feature
    recipes of the same docs (a plain recipe: their moments hold its own as the sub-block without the shared token
    block, :func:`kvt.stats.moments.drop_shared`, so a plain recipe never needs its own stats pass beside them)."""
    assert fi.stats_key is not None
    return [paths.hot(paths.stats_moments_rel(fi.pair.name, k)) for k in (fi.stats_key, *fi.tok_stats_keys)]


def moments(fi: FitInputs, models: Callable[[], tuple[ModelAdapter, ModelAdapter]], *, speed: SpeedConfig,
            log: Callable[[str], None], keep: bool = True) -> Moments | None:
    """The durable moments of ``fi``, always solved from the stats FILE: loaded when present (:func:`moments_files`:
    its own, else the plain block of a token-feature recipe's), else captured resumably first and saved with their
    record by the background writer (``kvt.stats.capture.write_behind``); ``keep=False`` (the stats step: only the
    file is wanted) returns None.

    A fresh pass is captured with ``capture_moments(keep=False)``: sharded sums are gathered onto rank 0's host alone
    (the write), the whole host sums written as they are (no second host copy); once the file is written the
    accumulators are dropped and every rank maps the file. A fit in the capture's process held the gathered sums as
    ANONYMOUS memory on every rank through its solves (2026-10-24, E4B -> 31B at TP 2: 188 GB per rank, 407 GB of
    cgroup anon, a rank OOM-killed in the nu sweep); the mapping is one page-cache copy for every rank.

    The file is loaded after the models (no read overlapped with their host-staged load) from a private copy-on-write
    mapping (``kvt.store.atomic.map_bytes``; the hot root is local disk), not a private read: every rank of a
    tensor-parallel fit maps the same file, so the host holds ONE reclaimable page-cache copy of the moments instead
    of one anonymous copy per rank, and a GPU moments device copies straight from it. Bitwise the read file (so a
    same-process fit solves from bitwise the moments a later reload reads)."""
    from kvt.methods.base import stage1_plugin
    from kvt.stats.capture import capture_moments, free_device_memory, join_writes
    from kvt.stats.moments import drop_shared, load_moments, moments_device, save_moments
    from kvt.store.checkpoint import Checkpoint
    from kvt.train.parallel import agree, agree_flag, barrier, for_rank

    assert fi.stats_key is not None
    path = paths.hot(paths.stats_moments_rel(fi.pair.name, fi.stats_key))
    found = agree(next((str(p) for p in moments_files(fi) if p.exists()), ""))   # rank 0's pick (TP)
    if not agree_flag(found != "" and Path(found).exists()):
        src, tgt = models()
        started = now()
        owner, job = fi.resume_jobs["moments"]
        d = fi.method.stage1.docs
        ckpt = for_rank(Checkpoint(job, {"docs": fi.docs.sha, "stride": d.stride}, owner=owner))

        def save(host: Moments) -> None:
            key = save_moments(path, host, source=fi.src, receiver=fi.tgt, context_len=d.context_len,
                               slot_schemes=fi.schemes, rules=fi.ctx.rules, tgt=fi.tgt_cache)
            if key != fi.stats_key:
                raise RuntimeError(f"moments key {key} != planned stats_key {fi.stats_key}")
            atomic.write_json_atomic(paths.hot(paths.stats_record_rel(fi.pair.name, key)),
                                     {"format": STATS_RECORD_FORMAT, "stats_key": key, "pair": fi.pair.name,
                                      "docs": d.spec_str(), "docs_sha": fi.docs.sha, "n_docs": host.n_docs,
                                      "provenance": provenance(started)})

        capture_moments(src, tgt, fi.docs, fi.route, fi.groups, stride=d.stride,     # the sums: dropped here
                        target_cov=stage1_plugin(fi.method.stage1.kind).target_cov, ckpt=ckpt, speed=speed, log=log,
                        save=save, keep=False)
        join_writes(slots=False)     # the file (rank 0 writes it) ...
        barrier()                    # ... is on disk before any rank maps it
        free_device_memory()
        found = str(path)
    if not keep:
        return None
    models()    # resident first: moments_device sizes against the memory the models leave
    dev = moments_device(speed, Path(found).stat().st_size)   # where a fresh pass accumulates: solves run there
    # mapped, not read: the ranks of a tensor-parallel fit share one page-cache copy (atomic.map_bytes)
    m = load_moments(Path(found), device=dev, data=atomic.map_bytes(Path(found)))
    if found != str(path):    # a token-feature recipe's moments: this plain recipe's are their sub-block
        log(f"stats {fi.stats_key}: the plain block of token-feature moments {Path(found).parent.name}")
        m = drop_shared(m, fi.groups)
    return m


# ------------------------------------------------------------------------------------------------- stage 2 data
EXAMPLES_FORMAT = "kvt-examples-v1"
EXAMPLES_CODE = ("kvt.data.examples", "kvt.data.base", "kvt.data.prompts", "kvt.models.chat", "kvt.models.thinking",
                 "kvt.gen.answers", "kvt.config.keys", "kvt.fit", "kvt.store.rowlog")
"""The modules selfstudy / corpus examples are computed by (:func:`stage2_data` keys their source)."""


def stage2_data(fi: FitInputs) -> Stage2Data:
    """The stage-2 examples of ``fi`` (:func:`_build_stage2_data`), for selfstudy and corpus data once per content:
    ``_hot/tokcache/examples-<key>.npz`` (hot only) holds the examples, their sha and notes, so a later fit (an lr /
    loss / stopper edit, a restart) neither re-tokenizes the prompts nor re-hashes ~10M tokens. The key = the data and
    continuation configs, the upstream keys, the stored answer rows' sha256 (a set extended under its key is a miss),
    the receiver's identity and chat format, the tokenizer digest, the globals and the builder code
    (:data:`EXAMPLES_CODE`). Traces data (resumable result files) is built every time."""
    import io

    import numpy as np

    key = _examples_key(fi)
    path = None if key is None else paths.tokcache_dir() / f"examples-{key}.npz"
    if path is not None and path.exists():
        return _read_examples(np.load(io.BytesIO(bytes(atomic.read_bytes(path)))))
    data = _build_stage2_data(fi)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic.write_bytes_atomic(path, _examples_npz(data))
    return data


def _examples_key(fi: FitInputs) -> str | None:
    from kvt.evals.benches.sources import tokenizer_digest

    s2 = fi.method.stage2
    assert s2 is not None
    if isinstance(s2.data, SelfStudyData):
        assert fi.pset is not None
        rows = None if fi.answers is None else paths.hot(paths.answers_rows_rel(fi.answers.receiver,
                                                                             fi.answers.answers_key))
        src = {"prompts": fi.pset.sha, "rows": atomic.sha256_file(rows) if rows is not None and rows.exists() else ""}
    elif isinstance(s2.data, CorpusData):
        src = {}
    else:
        return None
    return h16({"format": EXAMPLES_FORMAT, "data": s2.data, "cont": getattr(s2, "cont", None), "src": src,
                "inputs": fi.stage2_inputs, "receiver": fi.tgt.identity(),
                "chat": [fi.tgt.chat, dict(fi.tgt.chat_options)], "tokenizer": tokenizer_digest(fi.tok),
                "rules": fi.ctx.rules, "code": _code_digest(*EXAMPLES_CODE)})


def _examples_npz(data: Stage2Data) -> bytes:
    """Every example field as flat int32 / bool arrays plus JSON meta (ids, flags, sha, notes)."""
    import io

    import numpy as np

    every = (*data.train, *data.heldout)
    seqs = {"prefix": [e.prefix for e in every], "cont": [e.cont for e in every],
            "source_prefix": [e.source_prefix or () for e in every]}
    arrays = {k: np.fromiter((t for q in v for t in q), dtype=np.int32) for k, v in seqs.items()}
    arrays.update({f"{k}_len": np.array([len(q) for q in v], dtype=np.int64) for k, v in seqs.items()})
    arrays["loss_rows"] = np.fromiter((b for e in every for b in e.loss_rows or ()), dtype=bool)
    meta = {"format": EXAMPLES_FORMAT, "kind": data.kind, "inputs_key": data.inputs_key, "sha": data.sha,
            "notes": plain(data.notes), "n_train": len(data.train),
            "examples": [[e.id, e.thinking, e.group, e.loss_rows is not None, e.source_prefix is not None]
                         for e in every]}
    buf = io.BytesIO()
    np.savez(buf, meta=np.array(json.dumps(meta)), **arrays)
    return buf.getvalue()


def _read_examples(z) -> Stage2Data:  # noqa: ANN001 - an np.load NpzFile
    from kvt.data.base import Example
    from kvt.train.base import Stage2Data

    meta = json.loads(str(z["meta"]))
    cols = {}
    for k in ("prefix", "cont", "source_prefix"):
        flat, ends = z[k].tolist(), z[f"{k}_len"].cumsum().tolist()
        cols[k] = [tuple(flat[a:b]) for a, b in zip([0, *ends[:-1]], ends, strict=True)]
    loss, at, out = z["loss_rows"].tolist(), 0, []
    for i, (eid, thinking, group, has_loss, has_src) in enumerate(meta["examples"]):
        rows = None
        if has_loss:
            rows, at = tuple(loss[at:at + len(cols["cont"][i])]), at + len(cols["cont"][i])
        out.append(Example(id=eid, prefix=cols["prefix"][i], cont=cols["cont"][i], thinking=thinking, group=group,
                           loss_rows=rows, source_prefix=cols["source_prefix"][i] if has_src else None))
    n = meta["n_train"]
    return Stage2Data(kind=meta["kind"], train=tuple(out[:n]), heldout=tuple(out[n:]), inputs_key=meta["inputs_key"],
                      sha=meta["sha"], notes=meta["notes"])


def _build_stage2_data(fi: FitInputs) -> Stage2Data:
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
    from kvt.train.batching import output_head
    from kvt.train.teacher import memo_for

    rows = sum(len(e.cont) for e in (*data.train, *data.heldout))
    return memo_for(speed, device=tgt.input_device, receiver=tgt.spec.name,
                    need_bytes=rows * output_head(tgt).weight.shape[1] * tgt.dtype.itemsize)   # [rows, d] hidden


def _no_rollout(base: SlotMap, prompts: object) -> tuple:
    raise NotImplementedError("cont.source = 'student' (student rollouts) is not wired in kvt/fit.py yet; no preset "
                              "uses it")


# ------------------------------------------------------------------------------------------------- stage 1
def _stage1_context(fi: FitInputs, models: Models, ckpt: Checkpoint, *, speed: SpeedConfig,
                    log: Callable[[str], None]) -> tuple[Stage1Context, Callable[[], None]]:
    """The stage-1 context of ``fi`` (moments loaded or captured once, on first use) and the call that drops its
    moments and frees their device memory."""
    from kvt.methods.base import Stage1Context
    from kvt.stats.capture import capture_set, free_device_memory

    cache: dict[str, object] = {}
    m = fi.method

    def moments_fn() -> Moments:
        if "m" not in cache:
            cache["m"] = moments(fi, models, speed=speed, log=log)
        return cache["m"]   # type: ignore[return-value]

    def captures_fn():  # noqa: ANN202
        s1c, (src, tgt) = m.stage1, models()
        return capture_set(src, tgt, fi.docs, stride=s1c.docs.stride, query_every=s1c.query_every,  # type: ignore[union-attr]
                           min_gap=s1c.min_gap, sinks=s1c.sinks, speed=speed, log=log)   # type: ignore[union-attr]

    def release() -> None:
        import gc

        cache.clear()
        gc.collect()    # nothing may keep the moments (or their file mapping) alive into stage 2
        free_device_memory()

    return Stage1Context(pair=fi.pair, map_name=fi.name, method=m, src_spec=fi.src, tgt_spec=fi.tgt,
                         src_cache=fi.src_cache, tgt_cache=fi.tgt_cache, routing=fi.route, groups=fi.groups,
                         docs=lambda: fi.docs, moments=moments_fn, captures=captures_fn, models=models, ckpt=ckpt,
                         speed=speed, log=log), release


def _save_base(ckpt: Checkpoint, base: SlotMap, rec: Record, *, seconds: float, digest: str,
               write: bool = True) -> dict[str, object]:
    """Write the finished base map and its record (with ``seconds`` and ``digest``) into the stage-1 resume unit
    (``write=False``: only the record, for a tensor-parallel rank other than 0)."""
    out = {**dict(rec), "seconds": round(seconds, 3), "digest": digest}
    if write:
        base.save(ckpt.root / BASE_MAP)
        atomic.write_json_atomic(ckpt.root / BASE_RECORD, plain(out))
    return out


NU_SWEEP_FORMAT = "kvt-nu-sweep-v1"


def check_nus(method: MethodConfig, groups: tuple[FeatureGroup, ...], src_cache: CacheSpec, nus: tuple[int, ...]
              ) -> None:
    """Refuse a nu list of :func:`nu_sweep` with a repeat or a nu outside [1, cap]: cap = the largest feature group's
    layer count (the relative band), or for ``band = "type_abs_depth"`` the source's layer count (each type's band
    reads min(nu, its own count), so "all" is one nu for every type, e.g. 35 on E2B whose sliding type has 28)."""
    if band(method) == "type_abs_depth":
        n_src, what = src_cache.n_layers, "the source's layer count; each type reads min(nu, its count)"
    else:
        n_src, what = max(len(g.layers) for g in groups), "the source's layer count"
    bad = [nu for nu in nus if not 1 <= nu <= n_src]
    if bad or not nus or len(set(nus)) != len(nus):
        raise ValueError(f"nu list {list(nus)}: each nu once, each in [1, {n_src}] ({what})")


def nu_sweep(fi: FitInputs, nus: tuple[int, ...], *, speed: SpeedConfig, log: Callable[[str], None],
             devices: tuple[str, ...] | None = None) -> Path:
    """Stage 1 of ``fi`` (a ``reldepth_ridge`` map) at every nu of ``nus`` (``kvt fit --stage1-only``): the nu-free
    moments once (the durable stats artifact when present on hot or durable), every nu solved from them, ONE held-out
    pass over the select docs for every band (:func:`kvt.methods.reldepth_ridge.sweep`: canonical boundary NLL + NRMSE),
    then ``table.json`` / ``table.md`` / ``knee.png`` in ``stats/<pair>/<stats_key>/nu-sweep-<key>/`` (returned). Each
    nu's base map is also written as the stage-1 resume unit of that nu's recipe, so a fit with the chosen nu restores
    its stage 1. Reusable per nu: each nu's solve (as soon as solved) and held-out scores are kept in that same unit
    (owner :func:`stage1_key` = stats key + recipe with that nu), so a later sweep with any nu list, or a fit of one
    nu, restores them (``kvt.methods.reldepth_ridge`` module doc). Resumable per select doc."""
    from dataclasses import replace

    from kvt.analysis.plot import render_nu_sweep
    from kvt.dist import tp
    from kvt.methods.reldepth_ridge import sweep
    from kvt.stats.capture import join_writes
    from kvt.store.checkpoint import Checkpoint
    from kvt.train.parallel import for_rank

    s1 = fi.method.stage1
    if s1.kind != "reldepth_ridge":
        raise ValueError(f"{fi.pair.name}:{fi.name}: a nu sweep needs a reldepth_ridge stage 1, not {s1.kind!r}")
    check_nus(fi.method, fi.groups, fi.src_cache, nus)
    assert fi.stats_key is not None
    keys = {nu: stage1_key(fi.ctx, replace(s1, nu=nu), fi.src, fi.tgt, fi.schemes, fi.docs.sha, fi.stats_key)
            for nu in nus}
    owner = h16({"format": NU_SWEEP_FORMAT, "stage1": [keys[nu] for nu in nus]})
    fields = {k: v for k, v in plain(s1).items() if k not in ("nu", "docs")}
    log(f"nu sweep {fi.pair.name}:{fi.name}: nu {list(nus)}; fixed {json.dumps(fields, sort_keys=True)}; docs "
        f"{s1.docs.spec_str()} ({len(fi.docs.train)} train / {len(fi.docs.select)} select, sha {fi.docs.sha}); "
        f"stats {fi.stats_key}")
    if tp.is_main:            # tensor parallel: rank 0 restores, the others wait (then agree on the hot file)
        _restore_stats(fi, log)
    tp.agree_min(0)
    models = Models(fi, speed, train=False, devices=devices)
    ckpt = for_rank(Checkpoint(job_key("stage1", owner, {}), {"docs": fi.docs.sha}, owner=owner))  # its held-out pass
    units = {nu: for_rank(Checkpoint(job_key("stage1", keys[nu], {}), {"docs": fi.docs.sha}, owner=keys[nu]))
             for nu in nus}   # each nu's stage-1 resume unit: its solve and scores live there (reused by later runs)
    ctx, release = _stage1_context(fi, models, ckpt, speed=speed, log=log)
    got = sweep(s1, nus, ctx, release=release, units=units.__getitem__)       # type: ignore[arg-type]
    rows = []
    for r in got:
        h = r.heldout
        nll = None if h.invalid is not None else sum(h.nlls) / len(h.nlls)
        rows.append({"nu": r.nu, "heldout_nll": nll, "nrmse": h.nrmse()["pooled"], "solve_s": round(r.solve_s, 3),
                     "nrmse_slots": {k: v for k, v in h.nrmse().items() if k != "pooled"}, "invalid": h.invalid,
                     "nrmse_train": r.rec["nrmse_train"], "solve_fallbacks": r.rec["solve_fallbacks"],
                     "intercept": r.rec["intercept"], "digest": h.digest, "stage1_key": keys[r.nu]})
    out = paths.hot(f"{paths.stats_rel(fi.pair.name, fi.stats_key)}/nu-sweep-{owner}")
    table = ["| nu | held-out NLL | NRMSE | solve s |", "|---|---|---|---|"] + [
        f"| {r['nu']} | {'invalid' if r['heldout_nll'] is None else format(r['heldout_nll'], '.5f')} | "
        f"{r['nrmse']:.5f} | {r['solve_s']:.2f} |" for r in rows]
    log("\n".join(table))
    if not tp.is_main:        # tensor parallel: rank 0 writes the tables and the stage-1 units
        return out
    out.mkdir(parents=True, exist_ok=True)
    meta = {"format": NU_SWEEP_FORMAT, "pair": fi.pair.name, "map": fi.name, "stage1": plain(s1), "nus": list(nus),
            "fixed": fields, "docs": s1.docs.spec_str(), "docs_sha": fi.docs.sha, "stats_key": fi.stats_key,
            "selection_docs": len(fi.docs.select), "select_stride": fi.ctx.rules.docs.select_stride,
            "loss": "mean held-out boundary NLL (kvt.methods.select_k), lower is better", "rows": rows,
            "provenance": provenance(now())}
    atomic.write_json_atomic(out / "table.json", meta)
    (out / "table.md").write_text("\n".join(table) + "\n")
    render_nu_sweep(rows, out / "knee.png", title=f"{fi.pair.name}:{fi.name} stage-1 nu sweep",
                    footer=f"fixed {json.dumps(fields, sort_keys=True)}; {s1.docs.spec_str()}; "
                           f"{len(fi.docs.select)} select docs at stride {fi.ctx.rules.docs.select_stride}; "
                           f"stats {fi.stats_key}")
    for r in got:     # each nu's base (read back from its parked candidates): the unit its recipe restores
        rec_path = units[r.nu].root / BASE_RECORD
        if (rec_path.is_file() and (units[r.nu].root / BASE_MAP).is_file()
                and json.loads(rec_path.read_text()).get("digest") == r.heldout.digest):
            continue      # written by an earlier sweep (or the fit) of this recipe
        _save_base(units[r.nu], r.map, r.rec, seconds=r.solve_s, digest=r.heldout.digest)
    join_writes(slots=False)     # the stats file, when this sweep captured the moments
    log(f"nu sweep written to {out}")
    return out


def _restore_stats(fi: FitInputs, log: Callable[[str], None]) -> None:
    """Copy the durable stats of ``fi`` to hot when only durable has them (``push_stats`` on; the sweep then loads)."""
    from kvt.store.sync import push_stats, restore_report

    assert fi.stats_key is not None
    rels = [paths.stats_moments_rel(fi.pair.name, fi.stats_key), paths.stats_record_rel(fi.pair.name, fi.stats_key)]
    if not push_stats() or paths.hot(rels[0]).exists():
        return
    try:
        if not paths.durable(rels[0]).exists():
            return
    except paths.RootNotSet:
        return
    rep = restore_report(rels)
    log(f"stats {fi.stats_key}: {len(rep.copied)} files restored from durable")


# ------------------------------------------------------------------------------------------------- fit
def fit(fi: FitInputs, *, speed: SpeedConfig, stop: StopSignal, log: Callable[[str], None],
        devices: tuple[str, ...] | None = None) -> str:
    """Fit ``fi`` (resumable, module doc) and return its run_key; a map whose record exists is not refitted."""
    from kvt.dist import tp
    from kvt.maps.artifact import SlotMap
    from kvt.methods.base import Stage2Context, stage1_plugin, stage2_plugin
    from kvt.models.registry import tokenizer_fingerprint
    from kvt.stats.capture import join_writes
    from kvt.store.checkpoint import Checkpoint
    from kvt.train.parallel import agree, agree_flag, agree_map, barrier, for_rank

    rkey, pair, m = fi.run_key, fi.pair, fi.method
    record_path = paths.hot(paths.map_record_rel(pair.name, rkey))
    if agree_flag(record_path.exists()):
        log(f"fit {pair.name}:{fi.name}: map {rkey} exists")
        return rkey
    started = now()
    models = Models(fi, speed, train=m.stage2 is not None, devices=devices)
    owner, job1 = fi.resume_jobs["stage1"]
    ckpt1 = for_rank(Checkpoint(job1, {"docs": fi.docs.sha}, owner=owner))
    base_path, base_rec = ckpt1.root / BASE_MAP, ckpt1.root / BASE_RECORD
    rec1 = json.loads(base_rec.read_text()) if base_rec.exists() else {}
    base = SlotMap.load(base_path) if rec1 else None
    digest = base.digest() if base is not None else None    # once per map: sha256 of ~2 GiB takes seconds
    restored = base is not None and rec1.get("digest") == digest   # map and record of one writer (sibling fits race)
    if agree_flag(restored and agree(digest) == digest):    # tensor parallel: every rank restored the same base
        log(f"stage 1 restored: {digest}")
    else:
        s1ctx, release = _stage1_context(fi, models, ckpt1, speed=speed, log=log)
        t0 = time.time()
        base, rec1 = stage1_plugin(m.stage1.kind)().fit(m.stage1, s1ctx)
        digest = base.digest()
        if not agree_flag(agree(digest) == digest):   # tensor parallel: solves differing in float noise -> rank 0's
            base, digest = agree_map(base), agree(digest)
            if base.digest() != digest:
                raise RuntimeError(f"stage-1 map broadcast from rank 0 has digest {base.digest()}, not {digest}")
        rec1 = _save_base(ckpt1, base, rec1, seconds=time.time() - t0, digest=digest, write=tp.is_main)
        log(f"stage 1 done in {rec1['seconds']}s: {digest}")
        release()   # drop the moments (tens of GiB, maybe on the GPU) before stage 2 sizes its batches
        del s1ctx
    final, rec2, data_notes = base, None, None
    if m.stage2 is not None:
        data = stage2_data(fi)
        data_notes = dict(data.notes)
        src, tgt = models()
        _, job2 = fi.resume_jobs["stage2"]
        ckpt2 = for_rank(Checkpoint(job2, {"base": digest, "data": data.sha}, owner=rkey))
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
    join_writes(slots=False)   # the stats file written behind stage 1 (kvt.fit.moments already waited for it)
    if tp.is_main:             # tensor parallel: rank 0 writes; the others wait for it below
        final = final.to("cpu").with_meta(run_key=rkey, map_name=fi.name, method=plain(m))
        final.save(paths.hot(paths.map_file_rel(pair.name, rkey)))
        record["digest"] = digest if m.stage2 is None else final.digest()   # no stage 2: final = base (same digest)
        atomic.write_json_atomic(record_path, record)
        log(f"fit {pair.name}:{fi.name}: map {rkey} digest {record['digest']}")
    barrier()
    return rkey


def map_ref(pair: PairConfig, run_key_: str) -> tuple[str, str] | None:
    """(run key, digest) of a finished map of ``pair``, or None when not fitted."""
    path = paths.hot(paths.map_record_rel(pair.name, run_key_))
    if not path.exists():
        return None
    return run_key_, str(json.loads(path.read_text())["digest"])


def load_record(path: Path) -> dict[str, object]:
    return json.loads(Path(path).read_text())
