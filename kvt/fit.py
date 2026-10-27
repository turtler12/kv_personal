"""Fit one map of a pair: stage 1 -> stage 2 -> ``maps/<pair>/<run_key>/{map.safetensors, record.json}``.

:func:`fit_inputs` resolves every key on CPU before any model loads; :func:`fit` runs the ``kvt.methods`` plug-ins.
Moments, stage 1 (owned by ``stage1_key``, no stage-2 field) and stage 2 each resume from their own content-keyed
unit. Under tensor parallelism (``docs/TP.md``) rank 0 alone writes artifacts; the other ranks wait."""

from __future__ import annotations

import json
import math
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
)
from kvt.store import atomic

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

    from kvt.data.base import Doc, DocSet, PromptSet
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
    if band(m) == "relative":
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
    schemes = {"source": src_cls.SLOT_SCHEME, "receiver": tgt_cls.SLOT_SCHEME}
    s1 = stage1_plugin(m.stage1.kind)
    skey, tok_keys = None, []

    def key(gs: tuple[FeatureGroup, ...]) -> str:
        return stats_key(source=src, receiver=tgt, docs_sha=docs.sha, stride=m.stage1.docs.stride,
                         context_len=m.stage1.docs.context_len, groups=gs, target_cov=s1.target_cov,
                         scheme=MOMENTS_SCHEME, slot_schemes=schemes, rules=ctx.rules)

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
    return FitInputs(ctx=ctx, pair=pair, name=map_name, method=m, src=src, tgt=tgt, tok=tok, docs=docs,
                     src_cache=src_cache, tgt_cache=tgt_cache, route=route, groups=groups, schemes=schemes,
                     stats_key=skey, stage1_key=s1key, stage2_inputs=inputs, run_key=rkey, answers=answers, pset=pset,
                     extra=extra, tok_stats_keys=tuple(tok_keys))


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


# ------------------------------------------------------------------------------------------------- models
class Models:
    """Source and receiver on the pair's layout, loaded on first use (once per process) with the method's token features
    switched on. ``devices`` overrides the layout (CPU runs)."""

    def __init__(self, fi: FitInputs, speed: SpeedConfig, *, train: bool, devices: tuple[str, ...] | None,
                 step: Literal["stats", "fit"] = "fit") -> None:
        self.fi, self.speed, self.train, self.devices, self.step = fi, speed, train, devices, step
        self._pair: tuple[ModelAdapter, ModelAdapter] | None = None

    def __call__(self) -> tuple[ModelAdapter, ModelAdapter]:
        if self._pair is None:
            from kvt.models import registry
            from kvt.models.base import Placement
            from kvt.models.placement import step_layout, step_need

            fi = self.fi
            tokens, work = step_need(fi.ctx.rules, fi.method, fi.src, fi.tgt, step=self.step,
                                     stats=fi.stats_key is not None)
            lay = None if self.devices else step_layout(fi.src, fi.tgt, tokens, train=work)

            share = self.speed.receiver_first_share
            if lay is not None and share != "auto" and len(lay.receiver) > 1:
                from dataclasses import replace

                lay = replace(lay, first_share=float(share))  # speed only

            def place(role: str) -> Placement:
                return Placement(self.devices) if lay is None else lay.placement(role)   # type: ignore[arg-type]

            src = registry.load(self.fi.src, place("source"), speed=self.speed)
            tgt = registry.load(self.fi.tgt, place("receiver"), train=self.train, speed=self.speed)
            from kvt.maps import tokfeat

            tokfeat.enable(src, token_features(self.fi.method))
            if band(self.fi.method) != "relative":
                from kvt.models.gemma4 import enable_type_bands_for

                enable_type_bands_for(src, None)
            self._pair = (src, tgt)
        return self._pair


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

        capture_moments(src, tgt, fi.docs, fi.route, fi.groups, stride=d.stride,
                        target_cov=stage1_plugin(fi.method.stage1.kind).target_cov, ckpt=ckpt, speed=speed, log=log,
                        save=save, keep=False)
        join_writes()
        barrier()  # the file is on disk before any rank maps it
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

    return agree(_stage2_data(fi) if tp.is_main else None)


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


def _teacher(speed: SpeedConfig, tgt: ModelAdapter, data: Stage2Data):  # noqa: ANN202 - a TeacherCache
    from kvt.train.batching import output_head
    from kvt.train.teacher import memo_for

    rows = sum(len(e.cont) for e in (*data.train, *data.heldout))
    return memo_for(speed, device=tgt.input_device, receiver=tgt.spec.name,
                    need_bytes=rows * output_head(tgt).weight.shape[1] * tgt.dtype.itemsize)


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
    native, nocontext = boundary_baselines(models()[1], fi.docs.select, fi.tgt)
    rows = []
    for r in got:
        h = r.heldout
        nll = None if h.invalid is not None else sum(h.nlls) / len(h.nlls)
        params = sum(lm.W.numel() for lm in r.map.layers)
        rows.append({"nu": r.nu, "heldout_nll": nll, "nrmse": h.nrmse()["pooled"], "solve_s": round(r.solve_s, 3),
                     "nrmse_slots": {k: v for k, v in h.nrmse().items() if k != "pooled"}, "invalid": h.invalid,
                     "nrmse_train": r.rec["nrmse_train"], "solve_fallbacks": r.rec["solve_fallbacks"],
                     "intercept": r.rec["intercept"], "digest": h.digest, "stage1_key": keys[r.nu],
                     "nlls": None if h.invalid is not None else list(h.nlls), "map_params": params,
                     "gflop_per_token": 2 * params / 1e9})
    pick = sweep_stats(rows, native, nocontext)
    out = paths.hot(f"{paths.stats_rel(fi.pair.name, fi.stats_key)}/nu-sweep-{owner}")
    table = sweep_table(rows, native, nocontext, pick)
    log("\n".join(table))
    if not tp.is_main:  # TP: rank 0 writes the tables and stage-1 units
        return out
    out.mkdir(parents=True, exist_ok=True)
    meta = {"format": NU_SWEEP_FORMAT, "pair": fi.pair.name, "map": fi.name, "stage1": plain(s1), "nus": list(nus),
            "fixed": fields, "docs": s1.docs.spec_str(), "docs_sha": fi.docs.sha, "stats_key": fi.stats_key,
            "selection_docs": len(fi.docs.select), "select_stride": fi.ctx.rules.docs.select_stride,
            "loss": "mean held-out boundary NLL (kvt.methods.select_k), lower is better", "rows": rows,
            "receiver_native_nlls": native, "receiver_nocontext_nlls": nocontext, "rule": PICK_RULE, "rule_pick": pick,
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


PICK_RULE = "the smallest nu whose held-out NLL is within 1 paired SE (over the select docs) of the best nu's"


def boundary_baselines(tgt: ModelAdapter, docs: Sequence[Doc], spec: ModelSpec) -> tuple[list[float], list[float]]:
    """Per select doc, the receiver's own next-token NLL at the held-out boundary (native prefill of ``ids[:L-1]``)
    and with no context (``seq_prefix`` + ``ids[L-2]`` alone): the two ends a mapped boundary NLL sits between."""
    import torch
    import torch.nn.functional as F

    from kvt.models import chat

    pre = list(chat.seq_prefix_ids(spec, tgt.tok))
    native, nocontext = [], []
    for d in docs:
        ids = list(d.ids)
        last = torch.tensor([ids[-1]])
        for seq, out in ((ids[:-1], native), (pre + [ids[-2]], nocontext)):
            with torch.no_grad():
                lg = tgt.prefill(torch.tensor([seq]), logits_to_keep=1).logits[:, -1].float()
            out.append(float(F.cross_entropy(lg, last.to(lg.device))))
    return native, nocontext


def sweep_stats(rows: list[dict[str, object]], native: Sequence[float], nocontext: Sequence[float]) -> int | None:
    """Add each row's paired SE vs the best nu and its share of the context gain recovered; returns the
    :data:`PICK_RULE` nu (None without valid rows)."""
    valid = [r for r in rows if r["nlls"] is not None]
    if not valid:
        return None
    best = min(valid, key=lambda r: r["heldout_nll"])       # type: ignore[arg-type, return-value]
    nat, noc = sum(native) / len(native), sum(nocontext) / len(nocontext)
    for r in valid:
        diffs = [a - b for a, b in zip(r["nlls"], best["nlls"], strict=True)]   # type: ignore[arg-type]
        n = len(diffs)
        mean = sum(diffs) / n
        var = sum((x - mean) ** 2 for x in diffs) / (n - 1) if n > 1 else 0.0
        r["se_vs_best"] = math.sqrt(var / n)
        r["gain_recovered"] = (noc - r["heldout_nll"]) / (noc - nat) if noc != nat else None   # type: ignore[operator]
    ok = [r for r in valid if r["heldout_nll"] - best["heldout_nll"] <= r["se_vs_best"]]  # type: ignore[operator]
    return int(min(r["nu"] for r in ok))           # type: ignore[type-var, call-overload]


def sweep_table(rows: list[dict[str, object]], native: Sequence[float], nocontext: Sequence[float],
                pick: int | None) -> list[str]:
    """The nu-sweep table (markdown lines)."""
    def f(x: object, spec: str) -> str:
        return "-" if x is None else format(x, spec)

    lines = [f"receiver native boundary NLL {sum(native) / len(native):.4f}, no-context {sum(nocontext) / len(nocontext):.4f}"
             f" ({len(native)} select docs); rule: {PICK_RULE} -> nu {pick}", "",
             "| nu | held-out NLL | paired SE vs best | context gain recovered | NRMSE | map params (B) | GFLOP / token "
             "| solve s |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        nll = "invalid" if r["heldout_nll"] is None else format(r["heldout_nll"], ".5f")
        lines.append(f"| {r['nu']} | {nll} | {f(r.get('se_vs_best'), '.5f')} | {f(r.get('gain_recovered'), '.1%')} | "
                     f"{r['nrmse']:.5f} | {r['map_params'] / 1e9:.2f} | {r['gflop_per_token']:.1f} | "  # type: ignore[operator]
                     f"{r['solve_s']:.2f} |")
    return lines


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
    restored = base is not None and rec1.get("digest") == digest  # sibling fits race
    if agree_flag(restored and agree(digest) == digest):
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
        data = stage2_data(fi)
        data_notes = dict(data.notes)
        for line in drop_lines(data_notes, len(data.train), len(data.heldout)):
            log(f"WARNING stage 2 data {pair.name}:{fi.name}: {line}")
        src, tgt = models()
        _, job2 = fi.resume_jobs["stage2"]
        ckpt2 = for_rank(Checkpoint(job2, {"base": digest, "data": data.sha, "examples": EXAMPLES_FORMAT}, owner=rkey))
        s2ctx = Stage2Context(pair=pair, map_name=fi.name, method=m, src=src, tgt=tgt, data=data,
                              teacher=_teacher(speed, tgt, data), rollout=_no_rollout, ckpt=ckpt2, speed=speed,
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
              "provenance": provenance(started), "migrated_from": None}
    join_writes()
    if tp.is_main:  # TP: rank 0 writes; the others wait below
        final = final.to("cpu").with_meta(run_key=rkey, map_name=fi.name, method=plain(m))
        final.save(paths.hot(paths.map_file_rel(pair.name, rkey)))
        record["digest"] = digest if m.stage2 is None else final.digest()  # no stage 2: final = base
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
