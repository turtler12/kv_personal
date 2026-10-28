"""Fit one map of a pair: stage 1 -> stage 2 -> ``maps/<pair>/<run_key>/{map.safetensors, record.json}``.

:func:`fit_inputs` resolves every key on CPU before any model loads; :func:`fit` runs the ``kvt.methods`` plug-ins.
Moments, stage 1 (owned by ``stage1_key``, no stage-2 field) and stage 2 each resume from their own content-keyed
unit. Under tensor parallelism (``docs/TP.md``) rank 0 alone writes artifacts; the other ranks wait."""

from __future__ import annotations

import json
import socket
import time
from collections.abc import Callable, Mapping, Sequence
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
    VllmServer,
)
from kvt.store import atomic

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

    from kvt.data.base import DocSet, Example, PromptSet
    from kvt.gen.base import AnswerSetHeader
    from kvt.maps.artifact import SlotMap
    from kvt.maps.stored import SlotStore, StoredSource
    from kvt.methods.base import Record, Stage1Context
    from kvt.models.base import CacheSpec, ModelAdapter, Routing, Slots
    from kvt.pipeline.dag import PlanContext
    from kvt.stats.base import FeatureGroup, Moments
    from kvt.store.checkpoint import Checkpoint
    from kvt.train.base import Stage2Data, StopSignal

RECORD_FORMAT = "kvt-map-record-v1"
STATS_RECORD_FORMAT = "kvt-stats-record-v1"
INDEX_RULE = "prompt_order"
BASE_MAP, BASE_RECORD = paths.STAGE1_BASE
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
    """The answer set of a selfstudy recipe: an existing set of the receiver with the same prompt content, cap and
    backend, else the planned new one."""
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


def _kernel_verdicts() -> dict[str, str | None]:
    """This process's fast-path verdicts (``kvt.models.kernels.report``) for the map record."""
    from kvt.models import kernels

    return kernels.report()


def config_context(pairs: tuple[str, ...], maps: tuple[str, ...] = ()) -> PlanContext:
    """A plan context of the repo configs for ``pairs`` (and map recipes ``maps``) without a pipeline."""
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
    servers: Mapping[str, VllmServer] = field(default_factory=dict)
    """The vLLM server of each role (``receiver``, ``source``) the capture steps read (:func:`capture_servers`)."""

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
    """sha256 (16 hex) of the source files of ``modules``, so a code edit is a cache miss, never a stale hit."""
    import importlib

    return h16([atomic.sha256_file(Path(importlib.import_module(m).__file__)) for m in modules])  # type: ignore[arg-type]


def _data_digest(cfg: DocSetConfig) -> str:
    """Content identity of a doc source (pool manifest or task file sha256; hf sources pin a revision)."""
    if cfg.source == "pool":
        from kvt.data.sources import pin_manifest

        return atomic.sha256_file(pin_manifest(cfg.name))
    if cfg.source == "task":
        from kvt.evals.benches.sources import raw_file

        return atomic.sha256_file(raw_file(f"taskdata/{cfg.name}-v1.json"))
    return ""


def doc_set(ctx: PlanContext, cfg: DocSetConfig, src: ModelSpec, tgt: ModelSpec,
            tok: PreTrainedTokenizerBase) -> DocSet:
    """``stage1_docs`` once per content: per plan context, then from a hot ``tokcache`` npz keyed by config, tokenizer,
    chat format, data identity and selection code."""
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
    """Resolve the doc set, routing, feature groups and every upstream key of ``map_name``, once per plan context."""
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
    tgt_cache, tgt_scheme = state_cache(m, tgt_cls, tgt_cache, f"{pair_name}:{map_name}")
    if band(m) == "relative" or src_cls.typed_slots:
        route = routing(src_cls, tgt_cls, src_cache, tgt_cache)
    else:
        from kvt.models.gemma4 import type_band_inputs

        src_cache, route = type_band_inputs(src, src_cache, tgt_cache, f"{pair_name}:{map_name}")
    groups = feature_groups(route, src_cache)
    tokens = token_features(m)
    if tokens != "none":
        from kvt.maps.tokfeat import hidden_size, with_tokens
        from kvt.models.registry import hf_config

        check_token_source(src.adapter, f"{pair_name}:{map_name}")
        hidden = ctx.cached(("hidden_size", src.name), lambda: hidden_size(hf_config(src)))
        groups = with_tokens(groups, tokens, hidden)
    schemes = {"source": src_cls.SLOT_SCHEME, "receiver": tgt_scheme}
    s1 = stage1_plugin(m.stage1.kind)
    skey, tok_keys = None, []

    def key(gs: tuple[FeatureGroup, ...]) -> str:
        return stats_key(source=src, receiver=tgt, docs_sha=docs.sha, stride=m.stage1.docs.stride,
                         context_len=m.stage1.docs.context_len, groups=gs, target_cov=s1.target_cov,
                         scheme=MOMENTS_SCHEME, slot_schemes=schemes, rules=ctx.rules, train_rows=train_rows(m))

    if s1.stats == "moments":
        skey = key(groups)
        if tokens == "none" and src.adapter in token_feature_adapters():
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
    where = f"{pair_name}:{map_name}"
    servers = (capture_servers(ctx, pair, where) if train_rows(m) == "vllm" else
               capture_servers(ctx, pair, where, roles=("receiver",)) if teacher_rows(m) == "vllm" else {})
    return FitInputs(ctx=ctx, pair=pair, name=map_name, method=m, src=src, tgt=tgt, tok=tok, docs=docs,
                     src_cache=src_cache, tgt_cache=tgt_cache, route=route, groups=groups, schemes=schemes,
                     stats_key=skey, stage1_key=s1key, stage2_inputs=inputs, run_key=rkey, answers=answers, pset=pset,
                     extra=extra, tok_stats_keys=tuple(tok_keys), servers=servers)


def train_rows(m: MethodConfig) -> str:
    """``MethodConfig.train_rows`` of ``m``."""
    return str(getattr(m, "train_rows", "hf"))


def teacher_rows(m: MethodConfig) -> str:
    """Where stage 2's teacher hidden states come from: ``vllm`` under ``train_rows`` or ``stage2.teacher`` ``vllm``."""
    return "vllm" if train_rows(m) == "vllm" or getattr(m.stage2, "teacher", "hf") == "vllm" else "hf"


def capture_servers(ctx: PlanContext, pair: PairConfig, where: str,
                    roles: tuple[str, ...] = ("receiver", "source")) -> dict[str, VllmServer]:
    """The vLLM servers of ``roles`` a map's capture steps read: the receiver's ``backends.mapped``, the source's
    ``backends.source``; a ValueError when one is not a server of that model."""
    out = {}
    for role, field_, model in (("receiver", "mapped", pair.receiver), ("source", "source", pair.source)):
        if role not in roles:
            continue
        spec = getattr(pair.backends, field_)
        b = ctx.backend(spec)
        if b.server is None or b.server.model != model:
            raise ValueError(f"{where}: vLLM training rows read the {role}'s rows from a vLLM server of {model}; "
                             f"backends.{field_} is {spec!r}")
        out[role] = b.server
    return out


def check_prompt_tokenizer(ps: PromptSetConfig, tok: PreTrainedTokenizerBase, where: str) -> None:
    """Refuse a prompt set whose provenance records another tokenizer's fingerprint than ``tok``."""
    from kvt.data.sources import tok_fingerprint

    fp = ps.provenance.count_tokenizer.get("fingerprint")
    if fp is not None and fp != tok_fingerprint(tok):
        raise ValueError(f"{where}: prompt set {ps.name} was counted with tokenizer fingerprint {fp}, not the "
                         f"receiver's ({tok_fingerprint(tok)}): build the pair's own set (decision 4)")


def token_feature_adapters() -> tuple[str, ...]:
    """The source adapters whose stage-1 design may carry token features (``ModelAdapter.token_features``)."""
    from kvt.models.registry import ADAPTERS, adapter_class

    return tuple(sorted(k for k in ADAPTERS if adapter_class(k).token_features))


def check_token_source(adapter: str, where: str) -> None:
    """Refuse ``stage1.token_features`` on a source adapter without ``token_features``."""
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


def states(m: MethodConfig) -> str:
    """The stage-1 ``states`` knob of ``m`` (``"mapped"`` for stage-1 kinds without it)."""
    return str(getattr(m.stage1, "states", "mapped"))


def state_cache(m: MethodConfig, tgt_cls: type[ModelAdapter], cache: CacheSpec, where: str) -> tuple[CacheSpec, str]:
    """The receiver's cache spec and slot scheme under ``stage1.states``: ``masked`` marks its compressor-state slots
    (``STATE_SLOTS``) unmapped (no route, moments, solve or stage-2 adapter) and tags its ``MASKED_SCHEME``."""
    if states(m) != "masked":
        return cache, tgt_cls.SLOT_SCHEME
    masked = tuple(getattr(tgt_cls, "STATE_SLOTS", ()))
    if not masked:
        raise ValueError(f"{where}: stage1.states = 'masked' needs a receiver with compressor-state slots, not "
                         f"{tgt_cls.__name__}")
    from dataclasses import replace

    slots = tuple(replace(s, mapped=False) if s.name in masked else s for s in cache.slots)
    return replace(cache, slots=slots), str(tgt_cls.MASKED_SCHEME)  # type: ignore[attr-defined]


def unread_source(fi: FitInputs) -> frozenset[str]:
    """Source slots a masked-state map never reads (stored source items leave them out); empty when mapped."""
    if states(fi.method) != "masked":
        return frozenset()
    return frozenset(fi.src_cache.slot_names) - {s for srcs in fi.route.values() for s in srcs}


# ------------------------------------------------------------------------------------------------- models
class Models:
    """Source and receiver on the pair's layout, loaded on first use (once per process) with the method's token features
    switched on. ``devices`` overrides the layout (CPU runs). Two-phase (:func:`two_phase_on`): one model resident at a
    time; ``()`` gives the receiver beside a :class:`~kvt.maps.stored.StoredSource` of ``select`` / ``examples``."""

    def __init__(self, fi: FitInputs, speed: SpeedConfig, *, train: bool, devices: tuple[str, ...] | None,
                 step: Literal["stats", "fit"] = "fit") -> None:
        self.fi, self.speed, self.train, self.devices, self.step = fi, speed, train, devices, step
        self._pair: tuple[ModelAdapter, ModelAdapter] | None = None
        self._live: dict[str, ModelAdapter] = {}
        self.two_phase = two_phase_on(speed) or train_rows(fi.method) == "vllm"
        self.select: tuple[object, ...] = ()       # two-phase fit: held-out docs the source phase stores
        self.examples: tuple[Example, ...] = ()    # two-phase fit: stage-2 examples whose prefixes it stores
        self.log: Callable[[str], None] | None = None

    def _placement(self, role: Literal["source", "receiver"]):  # noqa: ANN202 - a Placement
        from kvt.dist import tp
        from kvt.models.base import Placement
        from kvt.models.placement import step_layout, step_need

        if self.devices:
            return Placement(self.devices)
        fi = self.fi
        tokens, work = step_need(fi.ctx.rules, fi.method, fi.src, fi.tgt, step=self.step,
                                 stats=fi.stats_key is not None)
        if self.two_phase and not tp.active:      # each model alone on the step's GPUs
            spec = fi.tgt if role == "receiver" else fi.src
            return step_layout(None, spec, tokens, train=work).placement("receiver")
        lay = step_layout(fi.src, fi.tgt, tokens, train=work)
        share = self.speed.receiver_first_share
        if share != "auto" and len(lay.receiver) > 1:
            from dataclasses import replace

            lay = replace(lay, first_share=float(share))  # speed only
        return lay.placement(role)

    def _load(self, role: Literal["source", "receiver"]) -> ModelAdapter:
        from kvt.models import registry

        if role not in self._live:
            if role == "receiver":
                self._live[role] = registry.load(self.fi.tgt, self._placement(role), train=self.train,
                                                 speed=self.speed)
            else:
                from kvt.maps import tokfeat

                src = registry.load(self.fi.src, self._placement(role), speed=self.speed)
                tokfeat.enable(src, token_features(self.fi.method))
                if band(self.fi.method) != "relative":
                    from kvt.models.gemma4 import enable_type_bands_for

                    enable_type_bands_for(src, None)
                self._live[role] = src
        return self._live[role]

    def alone(self, role: Literal["source", "receiver"]) -> ModelAdapter:
        """The live ``role`` model, the other one released first (two-phase)."""
        other = "receiver" if role == "source" else "source"
        if self.two_phase and other in self._live:
            self.release(other)
        return self._load(role)

    def release(self, role: Literal["source", "receiver"]) -> None:
        """Drop the live ``role`` model and free its memory."""
        import gc

        from kvt.stats.capture import free_device_memory

        self._pair = None
        self._live.pop(role, None)
        gc.collect()
        free_device_memory()

    def __call__(self) -> tuple[ModelAdapter, ModelAdapter]:
        if self._pair is None:
            if self.two_phase:
                src = source_phase(self)
                tgt = self.alone("receiver")
                self._pair = (src.on(tgt.input_device), tgt)      # type: ignore[assignment]
            else:
                self._pair = (self._load("source"), self._load("receiver"))
        return self._pair


def tp_main() -> bool:
    from kvt.dist import tp

    return tp.is_main


def two_phase_on(speed: SpeedConfig) -> bool:
    """Whether this step runs its models one at a time: the runner's plan (``KVT_TWO_PHASE``), else
    ``speed.two_phase`` is true."""
    env = paths.two_phase()
    return env if env is not None else speed.two_phase is True


def source_store(fi: FitInputs, speed: SpeedConfig) -> SlotStore:
    """The scratch store of a two-phase fit's source slots (held-out docs + stage-2 prefixes)."""
    from kvt.maps.stored import SlotStore

    rows = train_rows(fi.method)
    return SlotStore(paths.scratch_dir(speed.scratch_dir), "fit-source",
                     {"source": plain(fi.src.identity()), "tokens": token_features(fi.method), "band": band(fi.method),
                      "schemes": fi.schemes, "route": {k: list(v) for k, v in sorted(fi.route.items())},
                      "receiver": plain(fi.tgt.identity()), **({} if rows == "hf" else {"train_rows": rows})})


def source_phase(models: Models) -> StoredSource:
    """Two-phase fit, phase 1: the source alone stores the slots of ``models.select`` (the held-out pass's stride) and
    of every stage-2 prefix (only the rows the receiver reads); resumable per item, sized against the disk."""
    from kvt.maps.stored import doc_key, example_key
    from kvt.methods.ridge import stage1_rules
    from kvt.train.parallel import agree

    fi, speed, log = models.fi, models.speed, models.log or (lambda s: print(s, flush=True))
    store = source_store(fi, speed)
    stride = stage1_rules().docs.select_stride
    docs = {doc_key(d.ids, stride): tuple(d.ids) for d in models.select}    # type: ignore[attr-defined]
    seen: dict[str, tuple[int, ...]] = {}
    for e in models.examples:
        seen.setdefault(example_key(e.source_ids), tuple(e.source_ids))
    items = [(k, ids, stride) for k, ids in docs.items()] + [(k, ids, None) for k, ids in seen.items()]
    todo = agree([n for n, (k, _, _) in enumerate(items) if not store.has(k)])
    log(f"WARNING two-phase fit: source and receiver resident one at a time; {len(items)} source items "
        f"({len(docs)} held-out docs, {len(seen)} stage-2 prefixes), {len(todo)} to compute -> {store.dir}")
    if todo or not agree((store.dir / SOURCE_META).is_file()):
        if train_rows(fi.method) == "vllm":
            raise RuntimeError(f"two-phase fit: {len(todo)} source items missing in {store.dir}; train_rows 'vllm' "
                               "reads them from its capture step (prefixes), never from the HF source")
        fill_source(models.alone("source"), store, items, todo, _read_rows(fi), log, drop=unread_source(fi))
        models.release("source")
    return read_stored_source(store, fi.src, fi.src_cache, token_features(fi.method))


SOURCE_META, SOURCE_TABLE = "source.json", "table.safetensors"


def fill_source(src: ModelAdapter, store: SlotStore, items: Sequence[tuple[str, Sequence[int], int | None]],
                todo: Sequence[int], keep_of: Callable[[int], dict[str, int] | None],
                log: Callable[[str], None], drop: frozenset[str] = frozenset()) -> None:
    """Write ``items[todo]`` ((key, ids, held-out stride or None)) of the live ``src`` to ``store``, without the
    ``drop`` slots (collective under TP: a replicated source's ranks split the items, a sharded one's rank 0 writes)."""
    from kvt.dist import tp
    from kvt.stats.capture import free_device_memory
    from kvt.stats.gather import plan_of
    from kvt.train.parallel import agree, barrier

    if tp.is_main:
        store.open()
        write_source_meta(store, src)
    barrier()
    split = tp.active and plan_of(src) is None
    mine = [n for j, n in enumerate(todo) if not split or j % tp.world == tp.rank]
    t0, err = time.time(), ""
    for c, n in enumerate(mine):
        key, ids, st = items[n]
        got = {k: per for k, per in source_item(src, ids, st).items() if k not in drop}
        if split or tp.is_main:
            store.put(key, got, tokens=len(ids), keep=None if st is not None else keep_of(len(ids)))
            try:
                store.check_room(sum(len(items[m][1]) for m in mine[c + 1:]) * (tp.world if split else 1),
                                 "fit source slots")
            except RuntimeError as e:
                err = str(e)
        del got
        free_device_memory()
        if (err if split else agree(err)):    # a sharded source's ranks compute together: they stop together
            break
        if (c + 1) % 50 == 0 or c + 1 == len(mine):
            log(f"two-phase fit: source items {c + 1}/{len(mine)} on this rank, {time.time() - t0:.0f}s, "
                f"{store.written / 1e9:.1f} GB written")
    failed = -tp.agree_min(-int(bool(err))) if tp.active else int(bool(err))
    if failed:
        raise RuntimeError(err or "two-phase fit: another rank's source slots overflow the scratch disk")
    barrier()


def source_item(src: ModelAdapter, ids: Sequence[int], stride: int | None) -> Slots:
    """The source's slots of ``ids`` as stage 2 (``stride`` None) or the held-out pass (at ``stride``) reads them,
    without token features (re-attached on read)."""
    import torch

    from kvt.maps import bridge, tokfeat
    from kvt.stats.capture import doc_slots

    t = torch.tensor([list(ids)], dtype=torch.long)
    with torch.no_grad():
        got = bridge.source_slots(src, t.to(src.input_device)) if stride is None else doc_slots(src, t, stride=stride)
    kind = tokfeat.kind_of(src)
    return {s: per for s, per in got.items() if kind is None or s != tokfeat.KINDS[kind]}


def write_source_meta(store: SlotStore, src: ModelAdapter) -> None:
    """What a :class:`~kvt.maps.stored.StoredSource` needs of the live source: sizing, dtype, packing, RoPE record and
    its embedding table (token features)."""
    from kvt.maps import tokfeat

    f = getattr(src, "stage2_token_bytes", None)
    own = int(f("source")) if callable(f) else src.cache.bytes_per_token(src.dtype.itemsize)
    atomic.write_json_atomic(store.dir / SOURCE_META, {
        "own_bytes": own, "dtype": str(src.dtype).removeprefix("torch."), "packs": callable(getattr(src, "pack", None)),
        "rope": plain(getattr(src, "rope_provenance", None))})
    if tokfeat.kind_of(src) is not None:
        atomic.save_safetensors_atomic(store.dir / SOURCE_TABLE, {"table": tokfeat.table(src).detach()}, {})


def read_stored_source(store: SlotStore, spec: ModelSpec, cache: CacheSpec, tokens: str) -> StoredSource:
    """The :class:`~kvt.maps.stored.StoredSource` of ``store`` (on the CPU until ``.on(device)``)."""
    import torch

    from kvt.maps.stored import StoredSource

    meta = atomic.read_json(store.dir / SOURCE_META)
    assert isinstance(meta, dict)
    path = store.dir / SOURCE_TABLE
    table = atomic.load_safetensors(path)[0]["table"] if path.is_file() else None
    return StoredSource(spec, cache, store, dtype=getattr(torch, str(meta["dtype"])), device="cpu",
                        own_bytes=int(meta["own_bytes"]), tokens=tokens if table is not None else None, table=table,
                        rope=meta["rope"], can_pack=bool(meta["packs"]))


def _read_rows(fi: FitInputs) -> Callable[[int], dict[str, int] | None]:
    """Per prefix length the last rows of each source slot the receiver reads (None: all; a receiver without a
    layout-only build)."""
    from kvt.maps.stored import receiver_rows
    from kvt.models import registry

    try:
        light = registry.layout_only(fi.tgt, "cpu")
    except NotImplementedError:
        return lambda total: None
    return lambda total: receiver_rows(fi.route, light.slot_rows, total)


# ------------------------------------------------------------------------------------------------- moments
def moments_files(fi: FitInputs) -> list[Path]:
    """Hot stats files stage 1 of ``fi`` can read, preferred first: its own, then token-feature recipes' (whose moments
    hold the plain ones as a sub-block)."""
    assert fi.stats_key is not None
    return [paths.hot(paths.stats_moments_rel(fi.pair.name, k)) for k in (fi.stats_key, *fi.tok_stats_keys)]


def moments(fi: FitInputs, models: Callable[[], tuple[ModelAdapter, ModelAdapter]], *, speed: SpeedConfig,
            log: Callable[[str], None], keep: bool = True) -> Moments | None:
    """The durable moments of ``fi``, always solved from the stats FILE (captured resumably first when missing). The
    file is memory-mapped so tensor-parallel ranks share one page-cache copy; ``keep=False`` returns None."""
    from kvt.methods.base import stage1_plugin
    from kvt.stats.capture import capture_moments, free_device_memory, join_writes
    from kvt.stats.moments import drop_shared, load_moments, moments_device, save_moments
    from kvt.store.checkpoint import Checkpoint
    from kvt.train.parallel import agree, agree_flag, barrier, for_rank

    assert fi.stats_key is not None
    path = paths.hot(paths.stats_moments_rel(fi.pair.name, fi.stats_key))
    found = agree(next((str(p) for p in moments_files(fi) if p.exists()), ""))
    if not agree_flag(found != "" and Path(found).exists()):
        two = isinstance(models, Models) and models.two_phase
        started = now()
        owner, job = fi.resume_jobs["moments"]
        d = fi.method.stage1.docs
        ckpt = for_rank(Checkpoint(job, {"docs": fi.docs.sha, "stride": d.stride}, owner=owner))

        def save(host: Moments) -> None:
            key = save_moments(path, host, source=fi.src, receiver=fi.tgt, context_len=d.context_len,
                               slot_schemes=fi.schemes, rules=fi.ctx.rules, tgt=fi.tgt_cache,
                               train_rows=train_rows(fi.method))
            if key != fi.stats_key:
                raise RuntimeError(f"moments key {key} != planned stats_key {fi.stats_key}")
            atomic.write_json_atomic(paths.hot(paths.stats_record_rel(fi.pair.name, key)),
                                     {"format": STATS_RECORD_FORMAT, "stats_key": key, "pair": fi.pair.name,
                                      "docs": d.spec_str(), "docs_sha": fi.docs.sha, "n_docs": host.n_docs,
                                      "provenance": provenance(started)})

        cov = stage1_plugin(fi.method.stage1.kind).target_cov
        stores = []
        if two and train_rows(fi.method) == "vllm":
            stores = capture_stores(fi, speed)
            log(f"vLLM train rows: moments of the rows the capture steps stored, no model loaded "
                f"({', '.join(str(s.dir) for s in stores)})")
            capture_moments(None, None, fi.docs, fi.route, fi.groups, stride=d.stride, target_cov=cov, ckpt=ckpt,
                            speed=speed, log=log, save=save, keep=False, targets=stores[0], tgt_cache=fi.tgt_cache,
                            sources=stores[1])
        elif two:
            from kvt.stats.capture import fed_slots, heldout_store, store_heldout, store_targets, target_store

            store = target_store(paths.scratch_dir(speed.scratch_dir), fi.tgt, fi.docs, fi.route, fi.groups,
                                 stride=d.stride)
            stores = [store]
            log(f"WARNING two-phase stats: the receiver alone stores its targets, then the source alone adds the "
                f"moments ({store.dir})")
            store_targets(models.alone("receiver"), fi.docs, store, fed_slots(fi.route, fi.groups), stride=d.stride,
                          start=0, speed=speed, log=log)
            sel = fi.ctx.rules.docs.select_stride      # the held-out pass reads these instead of prefilling again
            store_heldout(models.alone("receiver"), fi.docs.select,
                          heldout_store(paths.scratch_dir(speed.scratch_dir), fi.tgt, fi.route, stride=sel),
                          set(fi.route), stride=sel, log=log)
            capture_moments(models.alone("source"), None, fi.docs, fi.route, fi.groups, stride=d.stride,
                            target_cov=cov, ckpt=ckpt, speed=speed, log=log, save=save, keep=False, targets=store,
                            tgt_cache=fi.tgt_cache)
        else:
            src, tgt = models()
            capture_moments(src, tgt, fi.docs, fi.route, fi.groups, stride=d.stride, target_cov=cov, ckpt=ckpt,
                            speed=speed, log=log, save=save, keep=False)
        join_writes()
        barrier()  # the file is on disk before any rank maps it
        if two and tp_main():
            for st in stores:
                st.clear()
            log(f"two-phase stats: stored rows removed from {', '.join(str(st.dir) for st in stores)}")
        free_device_memory()
        found = str(path)
    if not keep:
        return None
    models()  # moments_device sizes against what the models leave
    dev = moments_device(speed, Path(found).stat().st_size)
    m = load_moments(Path(found), device=dev, data=atomic.map_bytes(Path(found)))
    if found != str(path):
        log(f"stats {fi.stats_key}: the plain block of token-feature moments {Path(found).parent.name}")
        m = drop_shared(m, fi.groups)
    return m


# ------------------------------------------------------------------------------------------------- stage 2 data
EXAMPLES_FORMAT = "kvt-examples-v2"
EXAMPLES_CODE = ("kvt.data.examples", "kvt.data.base", "kvt.data.prompts", "kvt.models.chat", "kvt.models.thinking",
                 "kvt.gen.answers", "kvt.config.keys", "kvt.fit", "kvt.store.rowlog", "kvt.evals.protocol")
"""The modules selfstudy / corpus examples are computed by (:func:`stage2_data` keys their source)."""


def stage2_data(fi: FitInputs) -> Stage2Data:
    """The stage-2 examples of ``fi``; selfstudy and corpus data are cached once per content in a hot ``tokcache`` npz
    keyed by data, upstream keys, tokenizer and builder code. Traces data is rebuilt every time. Under TP rank 0
    builds or reads them and every rank gets rank 0's (ranks must run the same forwards)."""
    from kvt.dist import tp
    from kvt.train.parallel import agree

    data = agree(_stage2_data(fi) if tp.is_main else None)
    tp.lockstep_check("stage-2 examples", examples_summary(data))
    return data


def examples_summary(data: Stage2Data) -> tuple[object, ...]:
    """A compact digest input of ``data`` that every rank must share: meta, and per example its scalar fields,
    lengths and end tokens."""
    def one(e: Example) -> tuple[object, ...]:
        return (e.id, e.thinking, e.group, e.head, len(e.prefix), e.prefix[:1], e.prefix[-1:], len(e.cont),
                e.cont[-1:], None if e.loss_rows is None else sum(e.loss_rows),
                None if e.source_prefix is None else e.source_prefix[-1:])

    return data.kind, data.sha, data.inputs_key, len(data.train), h16([one(e) for e in (*data.train, *data.heldout)])


def _stage2_data(fi: FitInputs) -> Stage2Data:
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


def drop_lines(notes: Mapping[str, object], n_train: int, n_heldout: int, where: str = "") -> list[str]:
    """One line per non-empty ``dropped_<reason>`` / ``kept_<reason>`` list in ``notes`` (nested per part), against
    the kept counts."""
    out = []
    for k, v in notes.items():
        if isinstance(v, Mapping):
            out += drop_lines(v, n_train, n_heldout, f"{where}{k} ")
        elif k.startswith(("dropped_", "kept_")) and isinstance(v, list | tuple) and v:
            what = f"dropped as {k[8:]}" if k.startswith("dropped_") else f"kept with {k[5:]}"
            out.append(f"{where}{len(v)} rows {what} (kept {n_train} train / {n_heldout} held-out; "
                       f"first {', '.join(map(str, v[:3]))})")
    return out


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
            "examples": [[e.id, e.thinking, e.group, e.loss_rows is not None, e.source_prefix is not None, e.head]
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
    for i, (eid, thinking, group, has_loss, has_src, head) in enumerate(meta["examples"]):
        rows = None
        if has_loss:
            rows, at = tuple(loss[at:at + len(cols["cont"][i])]), at + len(cols["cont"][i])
        out.append(Example(id=eid, prefix=cols["prefix"][i], cont=cols["cont"][i], thinking=thinking, group=group,
                           loss_rows=rows, source_prefix=cols["source_prefix"][i] if has_src else None, head=head))
    n = meta["n_train"]
    return Stage2Data(kind=meta["kind"], train=tuple(out[:n]), heldout=tuple(out[n:]), inputs_key=meta["inputs_key"],
                      sha=meta["sha"], notes=meta["notes"])


def _build_stage2_data(fi: FitInputs) -> Stage2Data:
    """The stage-2 examples of ``fi`` from its resolved upstream artifacts."""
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
    return examples.corpus_examples(data, s2.cont, train, held, recv, fi.tok)


def _teacher(speed: SpeedConfig, tgt: ModelAdapter, data: Stage2Data, fi: FitInputs):  # noqa: ANN202 - a TeacherCache
    from kvt.train.batching import output_head
    from kvt.train.teacher import memo_for, vllm_memo_dir

    rows = sum(len(e.cont) for e in (*data.train, *data.heldout))
    pre = vllm_memo_dir(tgt.spec.name, fi.servers["receiver"]) if teacher_rows(fi.method) == "vllm" else None
    return memo_for(speed, device=tgt.input_device, receiver=tgt.spec.name,
                    need_bytes=rows * output_head(tgt).weight.shape[1] * tgt.dtype.itemsize, preloaded=pre)


def _no_rollout(base: SlotMap, prompts: object) -> tuple:
    raise NotImplementedError("cont.source = 'student' (student rollouts) is not wired in kvt/fit.py yet; no preset "
                              "uses it")


# ------------------------------------------------------------------------------------------------- stage 1
def _stage1_context(fi: FitInputs, models: Models, ckpt: Checkpoint, *, speed: SpeedConfig,
                    log: Callable[[str], None]) -> tuple[Stage1Context, Callable[[], None]]:
    """The stage-1 context of ``fi`` (moments loaded lazily) and the call that drops its moments."""
    from kvt.methods.base import Stage1Context
    from kvt.stats.capture import free_device_memory

    cache: dict[str, object] = {}
    m = fi.method

    def moments_fn() -> Moments:
        if "m" not in cache:
            cache["m"] = moments(fi, models, speed=speed, log=log)
        return cache["m"]   # type: ignore[return-value]

    def release() -> None:
        import gc

        cache.clear()
        gc.collect()    # nothing may keep the moments (or their file mapping) alive into stage 2
        free_device_memory()

    return Stage1Context(pair=fi.pair, map_name=fi.name, method=m, src_spec=fi.src, tgt_spec=fi.tgt,
                         src_cache=fi.src_cache, tgt_cache=fi.tgt_cache, routing=fi.route, groups=fi.groups,
                         docs=lambda: fi.docs, moments=moments_fn, models=models, ckpt=ckpt,
                         speed=speed, log=log), release


def _load_base(root: Path, log: Callable[[str], None]) -> tuple[SlotMap | None, dict[str, object]]:
    """The stage-1 base map + record under ``root``; (None, {}) when the record is absent or either is unreadable."""
    from kvt.maps.artifact import SlotMap

    if not (root / BASE_RECORD).exists():
        return None, {}
    try:
        rec = json.loads((root / BASE_RECORD).read_text())
        return SlotMap.load(root / BASE_MAP), dict(rec)
    except Exception as e:  # noqa: BLE001 - an unreadable base is solved again
        log(f"stage-1 base in {root} unreadable: {e!r}")
        return None, {}


def _save_base(ckpt: Checkpoint, base: SlotMap, rec: Record, *, seconds: float, digest: str,
               write: bool = True) -> dict[str, object]:
    """Write the base map and its record into the stage-1 resume unit (``write=False``: record only, for TP ranks other
    than 0)."""
    out = {**dict(rec), "seconds": round(seconds, 3), "digest": digest}
    if write:
        base.save(ckpt.root / BASE_MAP)
        atomic.write_json_atomic(ckpt.root / BASE_RECORD, plain(out))
    return out


NU_SWEEP_FORMAT = "kvt-nu-sweep-v1"


def check_nus(method: MethodConfig, groups: tuple[FeatureGroup, ...], src_cache: CacheSpec, nus: tuple[int, ...]
              ) -> None:
    """Refuse a :func:`nu_sweep` nu list with a repeat or a nu outside [1, cap] (cap = the largest group's layer count,
    or the source's layer count for ``type_abs_depth``)."""
    if band(method) == "type_abs_depth":
        n_src, what = src_cache.n_layers, "the source's layer count; each type reads min(nu, its count)"
    else:
        n_src, what = max(len(g.layers) for g in groups), "the source's layer count"
    bad = [nu for nu in nus if not 1 <= nu <= n_src]
    if bad or not nus or len(set(nus)) != len(nus):
        raise ValueError(f"nu list {list(nus)}: each nu once, each in [1, {n_src}] ({what})")


def nu_sweep(fi: FitInputs, nus: tuple[int, ...], *, speed: SpeedConfig, log: Callable[[str], None],
             devices: tuple[str, ...] | None = None) -> Path:
    """Stage 1 of a ``reldepth_ridge`` map at every nu of ``nus`` from one moments pass and one held-out pass; writes
    ``table.json`` / ``table.md`` / ``knee.png`` (returned dir). Each nu's base is stored as its recipe's stage-1
    unit."""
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
    if two_phase_on(speed):
        raise NotImplementedError(f"{fi.pair.name}:{fi.name}: a nu sweep scores boundary NLLs with both models "
                                  "resident; a two-phase pair has no nu sweep")
    assert fi.stats_key is not None
    keys = {nu: stage1_key(fi.ctx, replace(s1, nu=nu), fi.src, fi.tgt, fi.schemes, fi.docs.sha, fi.stats_key)
            for nu in nus}
    owner = h16({"format": NU_SWEEP_FORMAT, "stage1": [keys[nu] for nu in nus]})
    fields = {k: v for k, v in plain(s1).items() if k not in ("nu", "docs")}
    log(f"nu sweep {fi.pair.name}:{fi.name}: nu {list(nus)}; fixed {json.dumps(fields, sort_keys=True)}; docs "
        f"{s1.docs.spec_str()} ({len(fi.docs.train)} train / {len(fi.docs.select)} select, sha {fi.docs.sha}); "
        f"stats {fi.stats_key}")
    if tp.is_main:  # TP: rank 0 restores, the others wait
        _restore_stats(fi, log)
    tp.agree_min(0)
    models = Models(fi, speed, train=False, devices=devices)
    ckpt = for_rank(Checkpoint(job_key("stage1", owner, {}), {"docs": fi.docs.sha}, owner=owner))
    units = {nu: for_rank(Checkpoint(job_key("stage1", keys[nu], {}), {"docs": fi.docs.sha}, owner=keys[nu]))
             for nu in nus}  # each nu's stage-1 resume unit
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
    if not tp.is_main:  # TP: rank 0 writes the tables and stage-1 units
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
    for r in got:
        rec_path = units[r.nu].root / BASE_RECORD
        if (rec_path.is_file() and (units[r.nu].root / BASE_MAP).is_file()
                and json.loads(rec_path.read_text()).get("digest") == r.heldout.digest):
            continue
        _save_base(units[r.nu], r.map, r.rec, seconds=r.solve_s, digest=r.heldout.digest)
    join_writes()
    log(f"nu sweep written to {out}")
    return out


def _restore_stats(fi: FitInputs, log: Callable[[str], None]) -> None:
    """Copy the durable stats of ``fi`` to hot when only durable has them (``push_stats`` on)."""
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
    """Fit ``fi`` (resumable) and return its run_key; a map whose record exists is not refitted."""
    from kvt.dist import tp
    from kvt.methods.base import Stage2Context, stage1_plugin, stage2_plugin
    from kvt.models.registry import tokenizer_fingerprint
    from kvt.stats.capture import join_writes
    from kvt.store.checkpoint import Checkpoint
    from kvt.train.parallel import agree, agree_flag, agree_map, barrier, for_rank

    rkey, pair, m = fi.run_key, fi.pair, fi.method
    tp.lockstep_check("fit inputs", (rkey, pair.name, fi.name, sorted(fi.resume_jobs.items()), fi.stats_key))
    record_path = paths.hot(paths.map_record_rel(pair.name, rkey))
    if agree_flag(record_path.exists()):
        log(f"fit {pair.name}:{fi.name}: map {rkey} exists")
        return rkey
    started = now()
    models = Models(fi, speed, train=m.stage2 is not None, devices=devices)
    owner, job1 = fi.resume_jobs["stage1"]
    ckpt1 = for_rank(Checkpoint(job1, {"docs": fi.docs.sha}, owner=owner))
    had_base = agree_flag((ckpt1.root / BASE_RECORD).exists())
    base, rec1 = _load_base(ckpt1.root, log)
    digest = base.digest() if base is not None else None
    restored = agree_flag(base is not None and rec1.get("digest") == digest and agree(digest) == digest)  # races
    data = None
    if models.two_phase:      # the source phase stores what stage 1's held-out pass and stage 2 read
        models.log = log
        models.select = () if restored else tuple(fi.docs.select)
        if m.stage2 is not None:
            data = stage2_data(fi)
            models.examples = (*data.train, *data.heldout)
    if restored:
        log(f"stage 1 restored: {digest}")
    else:
        if had_base and fi.stats_key is not None and not agree_flag(any(p.exists() for p in moments_files(fi))):
            if tp.is_main:   # the runner may have skipped the stats for this base: drop it so it re-plans them
                (ckpt1.root / BASE_RECORD).unlink(missing_ok=True)
            raise RuntimeError(f"fit {pair.name}:{fi.name}: no usable stage-1 base in {ckpt1.root} and stats "
                               f"{fi.stats_key} are not on hot (run the stats step first)")
        s1ctx, release = _stage1_context(fi, models, ckpt1, speed=speed, log=log)
        t0 = time.time()
        base, rec1 = stage1_plugin(m.stage1.kind)().fit(m.stage1, s1ctx)
        digest = base.digest()
        if not agree_flag(agree(digest) == digest):  # TP: solves differ in float noise -> take rank 0's
            base, digest = agree_map(base), agree(digest)
            if base.digest() != digest:
                raise RuntimeError(f"stage-1 map broadcast from rank 0 has digest {base.digest()}, not {digest}")
        rec1 = _save_base(ckpt1, base, rec1, seconds=time.time() - t0, digest=digest, write=tp.is_main)
        log(f"stage 1 done in {rec1['seconds']}s: {digest}")
        release()  # free tens of GiB before stage 2 sizes its batches
        del s1ctx
    final, rec2, data_notes = base, None, None
    if m.stage2 is not None:
        data = data or stage2_data(fi)
        data_notes = dict(data.notes)
        for line in drop_lines(data_notes, len(data.train), len(data.heldout)):
            log(f"WARNING stage 2 data {pair.name}:{fi.name}: {line}")
        src, tgt = models()
        _, job2 = fi.resume_jobs["stage2"]
        ckpt2 = for_rank(Checkpoint(job2, {"base": digest, "data": data.sha, "examples": EXAMPLES_FORMAT}, owner=rkey))
        s2ctx = Stage2Context(pair=pair, map_name=fi.name, method=m, src=src, tgt=tgt, data=data,
                              teacher=_teacher(speed, tgt, data, fi), rollout=_no_rollout, ckpt=ckpt2, speed=speed,
                              stop=stop, log=log)
        t0 = time.time()
        base = base.to("cpu")  # TrainableMap puts only this rank's shard on the GPU
        final, rec2 = stage2_plugin(m.stage2.kind)().train(m.stage2, base, s2ctx)
        rec2 = {**dict(rec2), "seconds": round(time.time() - t0, 3), "data": data_notes,
                "examples": {"sha": data.sha, "format": EXAMPLES_FORMAT, "code": _code_digest(*EXAMPLES_CODE)}}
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
              "fast_paths": _kernel_verdicts(),
              "provenance": provenance(started), "migrated_from": None,
              **({"train_servers": {r: s.name for r, s in fi.servers.items()}} if fi.servers else {})}
    join_writes()
    if tp.is_main:  # TP: rank 0 writes; the others wait below
        final = final.to("cpu").with_meta(run_key=rkey, map_name=fi.name, method=plain(m))
        final.save(paths.hot(paths.map_file_rel(pair.name, rkey)))
        record["digest"] = digest if m.stage2 is None else final.digest()  # no stage 2: final = base
        atomic.write_json_atomic(record_path, record)
        log(f"fit {pair.name}:{fi.name}: map {rkey} digest {record['digest']}")
        if models.two_phase:
            from kvt.stats.capture import heldout_store

            source_store(fi, speed).clear()
            heldout_store(paths.scratch_dir(speed.scratch_dir), fi.tgt, fi.route,
                          stride=fi.ctx.rules.docs.select_stride, train_rows=train_rows(fi.method)).clear()
            log("two-phase fit: source slots and held-out receiver targets removed from scratch")
    barrier()
    return rkey


def map_ref(pair: PairConfig, run_key_: str) -> tuple[str, str] | None:
    """(run key, digest) of a finished map of ``pair``, or None when not fitted."""
    path = paths.hot(paths.map_record_rel(pair.name, run_key_))
    if not path.exists():
        return None
    return run_key_, str(json.loads(path.read_text())["digest"])


# ------------------------------------------------------------------------------------------------- vLLM training rows
CAPTURE_ROLES: dict[str, str] = {"targets": "receiver", "teacher": "receiver", "sources": "source",
                                 "prefixes": "source"}
"""Capture step role -> the server it reads: ``targets`` / ``sources`` feed the stats step (train docs at the moments'
stride), ``teacher`` / ``prefixes`` the fit (held-out docs at ``select_stride``; every stage-2 example's teacher
hidden states / source prefix)."""


def capture_stores(fi: FitInputs, speed: SpeedConfig) -> list[SlotStore]:
    """The stats side's (receiver targets, source slots) stores of a ``train_rows = "vllm"`` map."""
    from kvt.stats.capture import source_rows_store, target_store

    root, d, rows = paths.scratch_dir(speed.scratch_dir), fi.method.stage1.docs, train_rows(fi.method)
    return [target_store(root, fi.tgt, fi.docs, fi.route, fi.groups, stride=d.stride, train_rows=rows),
            source_rows_store(root, fi.src, fi.docs, fi.route, fi.groups, stride=d.stride,
                              tokens=token_features(fi.method), train_rows=rows)]


def stage1_restored(fi: FitInputs) -> bool:
    """Whether ``fi``'s stage-1 base is on hot (the fit skips stage 1 and its held-out pass)."""
    unit = paths.hot(paths.resume_rel(*fi.resume_jobs["stage1"]))
    return (unit / BASE_MAP).is_file() and (unit / BASE_RECORD).is_file()


def _capture_items(fi: FitInputs, data: Stage2Data | None) -> list[tuple[str, tuple[int, ...], int | None]]:
    """The fit side's source items (held-out docs unless stage 1 restores, stage-2 prefixes): (key, ids, stride)."""
    from kvt.maps.stored import doc_key, example_key

    sel = fi.ctx.rules.docs.select_stride
    items = [] if stage1_restored(fi) else [(doc_key(d.ids, sel), tuple(d.ids), sel) for d in fi.docs.select]
    seen: dict[str, tuple[int, ...]] = {}
    for e in () if data is None else (*data.train, *data.heldout):
        seen.setdefault(example_key(e.source_ids), tuple(e.source_ids))
    return list(dict.fromkeys(items)) + [(k, ids, None) for k, ids in seen.items()]


def _answers_ready(fi: FitInputs) -> bool:
    """Whether the stage-2 answer set the examples read is complete (stage-2 data is final)."""
    if fi.answers is None or fi.pset is None:
        return True
    from kvt.gen.answers import read_answers

    data = fi.method.stage2.data   # type: ignore[union-attr]
    have = read_answers(fi.answers)
    return all(r.id in have for r in fi.pset.rows[:data.n_heldout + data.n_train])   # type: ignore[union-attr]


def _fit_side(fi: FitInputs) -> Stage2Data | None:
    """The stage-2 data the fit side captures (None without a stage 2)."""
    return None if fi.method.stage2 is None else stage2_data(fi)


def capture_done(fi: FitInputs, role: str, speed: SpeedConfig) -> bool:
    """Whether capture ``role`` of ``fi`` has nothing left: its consumer is done, or every row it writes is stored."""
    from kvt.config.keys import teacher_key
    from kvt.maps.stored import doc_key
    from kvt.stats.capture import heldout_store, target_key
    from kvt.train.teacher import vllm_memo_dir

    if role in ("targets", "sources"):
        if any(p.exists() for p in moments_files(fi)):
            return True
        store = capture_stores(fi, speed)[role == "sources"]
        return all(store.has(target_key(i)) for i in range(len(fi.docs.train)))
    if paths.hot(paths.map_record_rel(fi.pair.name, fi.run_key)).exists():
        return True
    if not _answers_ready(fi):
        return False
    data = _fit_side(fi)
    if role == "prefixes":
        store = source_store(fi, speed)
        return (store.dir / SOURCE_META).is_file() and all(store.has(k) for k, _, _ in _capture_items(fi, data))
    sel = fi.ctx.rules.docs.select_stride
    held = heldout_store(paths.scratch_dir(speed.scratch_dir), fi.tgt, fi.route, stride=sel,
                         train_rows=train_rows(fi.method))
    if train_rows(fi.method) == "vllm" and not stage1_restored(fi) \
            and not all(held.has(doc_key(d.ids, sel)) for d in fi.docs.select):
        return False
    memo = vllm_memo_dir(fi.tgt.name, fi.servers["receiver"])
    every = () if data is None else (*data.train, *data.heldout)
    return all((memo / f"{teacher_key(receiver=fi.tgt, example_id=e.id, prefix=e.prefix, cont=e.cont)}"
                f".safetensors").is_file() for e in every)


def capture_rows(fi: FitInputs, role: str, *, speed: SpeedConfig, log: Callable[[str], None]) -> None:
    """Capture step ``role`` of a ``train_rows = "vllm"`` map, or the teacher of a ``stage2.teacher = "vllm"`` one
    (:data:`CAPTURE_ROLES`): the role's vLLM server (up) gives the rows, this process stores what is missing
    (resumable per doc / example); no model loaded."""
    from kvt.gen.vllm_source import VllmSource
    from kvt.maps import tokfeat
    from kvt.stats.capture import fed_slots, fed_sources, store_targets

    server = fi.servers[CAPTURE_ROLES[role]]
    spec = fi.tgt if CAPTURE_ROLES[role] == "receiver" else fi.src
    if role == "teacher":
        _capture_teacher(fi, server, speed=speed, log=log)
        return
    rows = VllmSource(server, spec)
    if CAPTURE_ROLES[role] == "source":
        tokfeat.enable(rows, token_features(fi.method))   # type: ignore[arg-type]
    t0 = time.time()
    try:
        if role in ("targets", "sources"):
            store = capture_stores(fi, speed)[role == "sources"]
            slots = fed_slots(fi.route, fi.groups) if role == "targets" else fed_sources(fi.route, fi.groups)
            store_targets(rows, fi.docs, store, slots, stride=fi.method.stage1.docs.stride, start=0,   # type: ignore[arg-type]
                          speed=speed, log=log)
        else:
            data = _fit_side(fi)
            store = source_store(fi, speed)
            items = _capture_items(fi, data)
            todo = [n for n, (k, _, _) in enumerate(items) if not store.has(k)]
            log(f"vLLM train rows: {len(todo)} of {len(items)} source items from {server.name} -> {store.dir}")
            fill_source(rows, store, items, todo, _read_rows(fi), log, drop=unread_source(fi))   # type: ignore[arg-type]
        log(f"vLLM train rows: {role} from {server.name} done in {time.time() - t0:.0f}s")
    finally:
        rows.close()


def _capture_teacher(fi: FitInputs, server: VllmServer, *, speed: SpeedConfig, log: Callable[[str], None]) -> None:
    """The receiver server's held-out doc targets (``train_rows = "vllm"``, unless stage 1 restores) and its final
    hidden states at every stage-2 example's continuation rows (train + held-out), into the teacher memo's disk tier
    (:func:`kvt.train.teacher.vllm_memo_dir`)."""
    import shutil

    from kvt.config.keys import teacher_key
    from kvt.gen.vllm_source import VllmSource, VllmTeacher
    from kvt.maps.stored import HEADROOM, doc_key
    from kvt.stats.capture import heldout_store, store_heldout
    from kvt.train.teacher import TeacherCache, vllm_memo_dir

    if train_rows(fi.method) == "vllm" and not stage1_restored(fi):
        sel = fi.ctx.rules.docs.select_stride
        held = heldout_store(paths.scratch_dir(speed.scratch_dir), fi.tgt, fi.route, stride=sel,
                             train_rows=train_rows(fi.method))
        rows = VllmSource(server, fi.tgt)
        try:
            store_heldout(rows, fi.docs.select, held, set(fi.route), stride=sel, log=log)   # type: ignore[arg-type]
        finally:
            rows.close()
        missing = [d.id for d in fi.docs.select if not held.has(doc_key(d.ids, sel))]
        if missing:
            raise RuntimeError(f"vLLM train rows: held-out targets of {len(missing)} docs do not fit {held.dir}")
    data = _fit_side(fi)
    if data is None:
        return
    memo_dir = vllm_memo_dir(fi.tgt.name, server)
    memo = TeacherCache(gpu_gb=0, host_gb=0, disk_dir=memo_dir)
    every = (*data.train, *data.heldout)
    keys = [teacher_key(receiver=fi.tgt, example_id=e.id, prefix=e.prefix, cont=e.cont) for e in every]
    todo = [n for n, k in enumerate(keys) if not (memo_dir / f"{k}.safetensors").is_file()]
    log(f"vLLM train rows: teacher hidden states of {len(todo)} of {len(every)} examples from {server.name} -> "
        f"{memo_dir}")
    from concurrent.futures import ThreadPoolExecutor, as_completed

    teacher, t0, written, rows_done = VllmTeacher(server, fi.tgt), time.time(), 0, 0
    teacher.connect()
    pool = ThreadPoolExecutor(max_workers=max(1, server.inflight), thread_name_prefix="kvt-vllm-teacher")
    futs = {pool.submit(teacher.hidden, [*every[n].prefix, *every[n].cont], len(every[n].prefix)): n for n in todo}
    left_rows = sum(len(every[n].cont) for n in todo)
    for c, fut in enumerate(as_completed(futs)):
        n = futs[fut]
        e = every[n]
        hidden = fut.result()
        if tuple(hidden.shape[:1]) != (len(e.cont),):
            raise RuntimeError(f"vLLM teacher {server.name}: {tuple(hidden.shape)} hidden rows for example {e.id}, "
                               f"want {len(e.cont)}")
        memo.put(keys[n], hidden)
        written, rows_done = written + hidden.numel() * hidden.element_size(), rows_done + len(e.cont)
        left = (left_rows - rows_done) * written / rows_done
        memo_dir.mkdir(parents=True, exist_ok=True)
        if left > (1 - HEADROOM) * shutil.disk_usage(memo_dir).free:
            raise RuntimeError(f"vLLM train rows: {left / 1e9:.1f} GB more teacher hidden states do not fit "
                               f"{memo_dir}")
        if (c + 1) % 50 == 0 or c + 1 == len(todo):
            log(f"vLLM train rows: teacher {c + 1}/{len(todo)} examples, {time.time() - t0:.0f}s, "
                f"{written / 1e9:.1f} GB")
    pool.shutdown(wait=True, cancel_futures=True)
    teacher.close()
    memo.flush()


def capture_disk(ctx: PlanContext, pair: PairConfig, m: MethodConfig, role: str) -> int:
    """Pod-local bytes capture ``role`` of ``m`` writes (an estimate from the configs: stored rows, block rows once per
    block, prefixes at their read rows, teacher rows at the receiver's hidden width), for ``kvt run --plan``."""
    from kvt.maps.stored import receiver_rows
    from kvt.maps.tokfeat import hidden_size
    from kvt.models import registry
    from kvt.models.base import routing

    src, tgt = ctx.models[pair.source], ctx.models[pair.receiver]
    s_cls, t_cls = registry.adapter_class(src.adapter), registry.adapter_class(tgt.adapter)
    caches = {r: ctx.cached(("cache_spec", s.name), lambda s=s: registry.cache_spec(s)) for r, s in
              (("source", src), ("receiver", tgt))}
    caches["receiver"], _ = state_cache(m, t_cls, caches["receiver"], pair.name)
    route = routing(s_cls, t_cls, caches["source"], caches["receiver"])
    lights = {r: registry.layout_only(s, "cpu") for r, s in (("source", src), ("receiver", tgt))}
    reads = {"receiver": set(route), "source": {s for v in route.values() for s in v}}

    def row_bytes(r: str, stride: int, rows: Mapping[str, int] | None = None, total: int = 1) -> float:
        """Bytes per stored row of role ``r`` at ``stride`` (block rows once per block; ``rows``: rows kept of a
        ``total``-token prefix, per slot)."""
        rates = lights[r].block_rates() if callable(getattr(lights[r], "block_rates", None)) else {}
        out = 0.0
        for s in caches[r].slots:
            if s.name not in reads[r]:
                continue
            share = 1.0 if rows is None else min(total, rows.get(s.name, total)) / total
            out += 2 * s.width * len(s.layers) * share * min(1.0, stride / rates.get(s.name, 1))
        return out

    d, sel = m.stage1.docs, ctx.rules.docs.select_stride
    tokens = token_features(m)
    if role == "targets":
        return int(d.n_train * -(-d.context_len // d.stride) * row_bytes("receiver", d.stride))
    if role == "sources":
        tok = 0 if tokens == "none" else 2 * 2 * hidden_size(registry.hf_config(src))
        return int(d.n_train * -(-d.context_len // d.stride) * (row_bytes("source", d.stride) + tok))
    s2 = m.stage2
    n2 = 0 if s2 is None else int(getattr(s2.data, "n_train", 0)) + int(getattr(s2.data, "n_heldout", 0) or 0)
    l2 = 0 if s2 is None else int(getattr(s2.data, "context_len", 0))
    r = "receiver" if role == "teacher" else "source"
    held = d.n_select * d.context_len * row_bytes(r, sel) if train_rows(m) == "vllm" else 0
    if role == "teacher":
        cont = 0 if s2 is None else int(getattr(getattr(s2, "cont", None), "length", 0) or l2)
        return int(held + n2 * cont * 2 * hidden_size(registry.hf_config(tgt)))
    keep = receiver_rows(route, lights["receiver"].slot_rows, l2) if l2 else {}
    return int(held + n2 * l2 * row_bytes("source", 1, keep, max(1, l2)))
