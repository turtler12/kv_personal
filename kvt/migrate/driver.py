"""``kvt migrate plan | apply | verify [--only kinds]``: walk the manifest (``kvt/migrate/legacy.toml``) and the configs,
convert every legacy artifact behind the plots of record into the new tree on HOT disk (the push writer mirrors it to
durable), and write reports under ``<hot>/migration/``.

Kinds, in dependency order: ``answers`` -> ``maps`` (run keys name answer sets / trace result keys) -> ``stats`` ->
``traces`` (receiver trace rows and the eval-row targets of the controls, on the task splits) -> ``controls`` (their
data keys are those rows' result keys) -> ``results`` (needs map / control digests) -> ``scores``.

* **Legacy reads.** The legacy root (old ``/workspace/lambda_OT/kvt``) is never written. Every file read is first
  copied (``shutil.copy2``: the mtime is kept, old result discovery breaks ties on it) into the hot mirror
  ``<hot>/_hot/legacy/<relpath>``, one file at a time (one serial reader on the network volume); the gate's old
  collector runs over that mirror.
* **plan** locates every input (files, discovery picks, ambiguities) and the target keys it can compute without
  reading big files; **apply** converts and writes (an artifact already present with the same key is left as it is;
  rows already present are kept); **verify** re-reads what apply wrote and checks it against the legacy files (maps:
  digest + old apply on random inputs; answers / results / scores: row counts and keys; stats: geometry; controls:
  digest).
* **Reports.** ``migration/<action>-<kind>.json`` (one entry per artifact: status ``ok`` | ``missing`` |
  ``skipped`` | ``error`` + details) and ``migration/map_digests.json`` (maps: run key, digest, legacy digest;
  controls: control key, digest; answer sets: answers_key) which later kinds and the plot gate read.

Keys that need data (the stage-1 doc-set sha of a run key, the gold-target sha of a gold SFT control's data key) come
from the :class:`Resolver` (data pins + tokenizers on the pod) unless the manifest pins them.
"""

from __future__ import annotations

import fnmatch
import logging
import shutil
import traceback
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

from kvt import paths
from kvt.config import keys
from kvt.config.load import load_endpoints, load_evals, load_models, load_pair
from kvt.config.schema import (
    BackendId,
    EvalRegistry,
    EvalSpec,
    KLDistillConfig,
    LoraKLControl,
    MapEntry,
    ModelSpec,
    OpenRouterEndpoint,
    PairConfig,
    SelfStudyData,
    SftControl,
    TraceData,
)
from kvt.data.base import PromptSet
from kvt.evals.base import ArmId, BenchItem, ItemSet
from kvt.migrate import answers as A
from kvt.migrate import controls as C
from kvt.migrate import legacy as L
from kvt.migrate import maps as M
from kvt.migrate import results as R
from kvt.migrate import stats as S
from kvt.migrate.spec import Manifest, MapSource, Study, load_manifest
from kvt.models.base import CacheSpec, routing
from kvt.store.atomic import read_json, write_json_atomic

log = logging.getLogger(__name__)

KINDS = ("answers", "maps", "stats", "traces", "controls", "results", "scores")
ACTIONS = ("plan", "apply", "verify")
DIGESTS = "map_digests.json"
TRACE_SPLITS: tuple[ItemSet, ItemSet] = ("task_train", "task_val")


class MigrationError(RuntimeError):
    """A legacy artifact cannot be migrated (the report entry says why)."""


# ------------------------------------------------------------------------------------------------- legacy files
class LegacyFiles:
    """The read-only legacy root and its hot mirror (module doc). ``mirror=None`` reads the root in place (tests)."""

    def __init__(self, root: Path, mirror: Path | None) -> None:
        self.root = Path(root)
        self.mirror = None if mirror is None else Path(mirror)

    def _clean(self, rel: str) -> str:
        return paths._check_rel(str(rel)).as_posix()

    def exists(self, rel: str) -> bool:
        return (self.root / self._clean(rel)).exists()

    def file(self, rel: str) -> Path:
        """The (mirrored) path of a legacy file; FileNotFoundError when the legacy root lacks it."""
        rel = self._clean(rel)
        src = self.root / rel
        if self.mirror is None:
            if not src.is_file():
                raise FileNotFoundError(str(src))
            return src
        dst = self.mirror / rel
        if dst.is_file() and src.is_file() and dst.stat().st_size == src.stat().st_size:
            return dst
        if not src.is_file():
            raise FileNotFoundError(str(src))
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(f".{dst.name}.part")
        shutil.copy2(src, tmp)
        tmp.replace(dst)
        return dst

    def dir(self, rel: str, pattern: str = "*") -> Path:
        """Mirror the files of one legacy directory matching ``pattern`` (non-recursive); returns the local dir."""
        rel = self._clean(rel)
        src = self.root / rel
        if self.mirror is None:
            return src
        if src.is_dir():
            for p in sorted(src.iterdir()):
                if p.is_file() and fnmatch.fnmatch(p.name, pattern):
                    self.file(f"{rel}/{p.name}")
        return self.mirror / rel

    def glob(self, pattern: str) -> list[str]:
        """Relative paths under the root matching ``pattern`` (``Path.glob`` semantics; scoped by the caller)."""
        return sorted(p.relative_to(self.root).as_posix() for p in self.root.glob(self._clean(pattern)))

    def local_root(self) -> Path:
        return self.mirror if self.mirror is not None else self.root


# ------------------------------------------------------------------------------------------------- resolver
class Resolver(Protocol):
    """What the migration needs from data pins, tokenizers and bench loaders (pod: :class:`PodResolver`)."""

    def tokenizer(self, model: ModelSpec) -> Any: ...

    def prompt_set(self, name: str) -> PromptSet: ...

    def items(self, spec: EvalSpec, which: ItemSet) -> Sequence[BenchItem]: ...

    def bench(self, name: str) -> tuple[str, bool, str | None]:
        """(version, letter bench?, task-split stem)."""
        ...

    def cache_spec(self, model: ModelSpec) -> CacheSpec: ...

    def docs_sha(self, pair: PairConfig, entry: MapEntry, models: Mapping[str, ModelSpec]) -> str: ...

    def gold_key(self, pair: PairConfig, name: str, control: SftControl) -> str: ...


class PodResolver:
    """The real resolver: kvt.data / kvt.evals / kvt.models on the pod's data pins and pinned tokenizer files."""

    def __init__(self) -> None:
        self._toks: dict[str, Any] = {}

    def tokenizer(self, model: ModelSpec) -> Any:
        if model.name not in self._toks:
            from kvt.models.registry import load_tokenizer

            self._toks[model.name] = load_tokenizer(model)
        return self._toks[model.name]

    def prompt_set(self, name: str) -> PromptSet:
        from kvt.data.prompts import load_prompt_set

        return load_prompt_set(name)

    def items(self, spec: EvalSpec, which: ItemSet) -> Sequence[BenchItem]:
        from kvt.config.load import load_model
        from kvt.evals.benches import bench
        from kvt.evals.protocol import eval_items

        return eval_items(spec, bench(spec.bench), which, self.tokenizer(load_model(spec.filter_tokenizer)))

    def bench(self, name: str) -> tuple[str, bool, str | None]:
        from kvt.evals.benches import bench

        b = bench(name)
        return b.version, b.kind == "letter", b.task

    def cache_spec(self, model: ModelSpec) -> CacheSpec:
        from kvt.models.registry import cache_spec

        return cache_spec(model)

    def docs_sha(self, pair: PairConfig, entry: MapEntry, models: Mapping[str, ModelSpec]) -> str:
        """The stage-1 doc set of the recipe under the SOURCE model's tokenizer and raw-sequence prefix (the pair
        shares one tokenizer, DECISIONS #20)."""
        from kvt.data.sources import doc_source
        from kvt.models.chat import for_spec, seq_prefix_ids

        src = models[pair.source]
        tok = self.tokenizer(src)
        cfg = entry.method.stage1.docs
        source = doc_source(cfg.source, chat=for_spec(models[pair.receiver]) if cfg.source == "task" else None)
        return source.select(cfg, tok, seq_prefix_ids(src, tok)).sha

    def gold_key(self, pair: PairConfig, name: str, control: SftControl) -> str:
        raise MigrationError(f"{pair.name} control {name}: the gold-target data key needs the phase-3 gold builder; "
                             "pin it in the manifest (controls.<name>.data_key)")


# ------------------------------------------------------------------------------------------------- context
@dataclass
class Context:
    manifest: Manifest
    legacy: LegacyFiles
    out_root: Path
    resolver: Resolver
    action: str
    configs: Path | None = None
    reports: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    digests: dict[str, Any] = field(default_factory=dict)
    _models: dict[str, ModelSpec] | None = None
    _endpoints: dict[str, OpenRouterEndpoint] | None = None
    _evals: EvalRegistry | None = None
    _pairs: dict[str, PairConfig] = field(default_factory=dict)

    @property
    def models(self) -> dict[str, ModelSpec]:
        if self._models is None:
            self._models = load_models(root=self.configs)
        return self._models

    @property
    def endpoints(self) -> dict[str, OpenRouterEndpoint]:
        if self._endpoints is None:
            self._endpoints = load_endpoints(root=self.configs)
        return self._endpoints

    @property
    def evals(self) -> EvalRegistry:
        if self._evals is None:
            self._evals = load_evals(root=self.configs)
        return self._evals

    def pair(self, name: str) -> PairConfig:
        if name not in self._pairs:
            self._pairs[name] = load_pair(name, root=self.configs)
        return self._pairs[name]

    @property
    def writes(self) -> bool:
        return self.action == "apply"

    def report(self, kind: str, **entry: Any) -> None:
        self.reports.setdefault(kind, []).append(entry)
        lvl = logging.WARNING if entry.get("status") == "error" else logging.INFO
        log.log(lvl, "%s %s: %s", kind, entry.get("name"), entry.get("status"))

    def migration_dir(self) -> Path:
        return Path(self.out_root) / paths.migration_rel()

    def load_digests(self) -> None:
        p = self.migration_dir() / DIGESTS
        self.digests = read_json(p) if p.exists() else {}  # type: ignore[assignment]
        for k in ("maps", "controls", "answers"):
            self.digests.setdefault(k, {})

    def save_digests(self) -> None:
        if self.writes:
            write_json_atomic(self.migration_dir() / DIGESTS, self.digests)


def _guard(ctx: Context, kind: str, name: str, fn: Callable[[], dict[str, Any]]) -> None:
    """Run one artifact's step and record its report entry (an exception becomes an ``error`` entry)."""
    try:
        out = fn()
        ctx.report(kind, name=name, **{"status": "ok", **out})
    except FileNotFoundError as e:
        ctx.report(kind, name=name, status="missing", detail=str(e))
    except Exception as e:  # noqa: BLE001 - every failure is reported, the walk continues
        ctx.report(kind, name=name, status="error", detail=f"{type(e).__name__}: {e}",
                   trace=traceback.format_exc(limit=4))


# ------------------------------------------------------------------------------------------------- recipes
def _selfstudy(entry: MapEntry) -> SelfStudyData:
    s2 = entry.method.stage2
    if not isinstance(s2, KLDistillConfig) or not isinstance(s2.data, SelfStudyData):
        raise MigrationError(f"map preset {entry.preset} has no self-study stage 2")
    return s2.data


def _hf() -> BackendId:
    return BackendId(kind="hf")


def trace_target(ctx: Context, pair: PairConfig, eval_id: str, which: ItemSet) -> R.EvalTarget:
    """The receiver-native, local rows of ``eval_id`` on a task split (traces evals and eval-row targets)."""
    spec = ctx.evals.evals[eval_id]
    version, letter, _task = ctx.resolver.bench(spec.bench)
    items = ctx.resolver.items(spec, which)
    arm = ArmId(kind="native", label=f"native:{pair.receiver}", model=pair.receiver, backend=_hf())
    from kvt.models.chat import for_spec

    return R.EvalTarget(spec=spec, items_set=which, items=items, bench_version=version,
                        letter=letter and spec.mode == "generate", arm=arm, fmt=for_spec(ctx.models[pair.receiver]))


def trace_key(ctx: Context, pair: PairConfig, eval_id: str, which: ItemSet) -> str:
    """The result key of a task-split target WITHOUT loading items (keys never depend on items)."""
    spec = ctx.evals.evals[eval_id]
    version, _letter, _task = ctx.resolver.bench(spec.bench)
    arm = ArmId(kind="native", label=f"native:{pair.receiver}", model=pair.receiver, backend=_hf())
    return keys.result_key(spec=spec, bench_version=version, items=which, arm=keys.arm_fields(arm, ctx.models))


def split_keys(ctx: Context, pair: PairConfig, eval_id: str) -> str:
    """``canonical_json({"train": rkey, "val": rkey})`` (a TraceData / control data key)."""
    return keys.canonical_json({"train": trace_key(ctx, pair, eval_id, "task_train"),
                                "val": trace_key(ctx, pair, eval_id, "task_val")})


def stage2_inputs(ctx: Context, pair: PairConfig, name: str, entry: MapEntry, src: MapSource) -> str | None:
    s2 = entry.method.stage2
    if s2 is None:
        return None
    data = s2.data
    if isinstance(data, SelfStudyData):
        if src.answers is None:
            raise MigrationError(f"{pair.name} map {name}: a self-study recipe needs its answer set (answers = ...)")
        key = ctx.digests["answers"].get(src.answers)
        if key is None:
            key = answer_set(ctx, ctx.manifest.answer_set(src.answers)).header.answers_key
        return str(key)
    if isinstance(data, TraceData):
        return split_keys(ctx, pair, data.traces_eval)
    raise MigrationError(f"{pair.name} map {name}: corpus stage-2 data is not migrated")


# ------------------------------------------------------------------------------------------------- answers
def answer_set(ctx: Context, a: Any) -> A.MigratedSet:
    pair = ctx.pair(a.pair)
    data = _selfstudy(pair.maps[a.map])
    receiver = ctx.models[a.receiver]
    tok = ctx.resolver.tokenizer(receiver)
    ps = ctx.resolver.prompt_set(a.prompt_set)
    if a.format == "policy_store":
        d = ctx.legacy.dir(a.path, "*.json")
        return A.convert_group_stores(receiver=receiver, tok=tok, prompt_set=ps, store_dir=d, cap=data.answers_cap,
                                      sampling=data.answers_sampling,
                                      served={"revision": receiver.revision, **a.served})
    contract = ctx.legacy.file(a.path)
    ctx.legacy.file(f"{a.path}.manifest.json")
    return A.convert_glm_contract(receiver=receiver, tok=tok, prompt_set=ps, contract=contract,
                                  cap=data.answers_cap, sampling=data.answers_sampling, endpoints=ctx.endpoints,
                                  declared=pair.backends.legacy.get("answers"))


def do_answers(ctx: Context) -> None:
    for a in ctx.manifest.answers:
        def step(a: Any = a) -> dict[str, Any]:
            if ctx.action == "plan":
                if not ctx.legacy.exists(a.path):
                    raise FileNotFoundError(a.path)
                return {"source": a.path, "receiver": a.receiver}
            ms = answer_set(ctx, a)
            ctx.digests["answers"][a.name] = ms.header.answers_key
            out = {"answers_key": ms.header.answers_key, "rows": len(ms.rows), **dict(ms.report)}
            if ctx.writes:
                out["dir"] = str(A.write_set(ms, root=ctx.out_root))
            elif ctx.action == "verify":
                from kvt.gen.answers import ROWS_FORMAT
                from kvt.store.rowlog import read_rowlog

                base = Path(ctx.out_root) / paths.policy_rel(a.receiver, ms.header.answers_key)
                head, rows = read_rowlog(base / "rows.jsonl")
                want = {r.rid: keys.plain(r) for r in ms.rows}
                if head.get("format") != ROWS_FORMAT or set(rows) != set(want):
                    raise MigrationError(f"{base}: {len(rows)} stored rows, {len(want)} legacy rows")
                if any(rows[k] != v for k, v in want.items()):
                    raise MigrationError(f"{base}: stored rows differ from the legacy turns")
            return out

        _guard(ctx, "answers", a.name, step)


# ------------------------------------------------------------------------------------------------- maps
def find_in_store(ctx: Context, stores: Sequence[str], old_pair: str, digest: str) -> tuple[str, str | None]:
    """(mapper file, selection JSON or None) of the store slot holding ``digest`` (old ``<pair>/manifest.json``
    rows; the selection whose ``selected_digest`` is it)."""
    for store in stores:
        man_rel = f"{store}/{old_pair}/manifest.json"
        if not ctx.legacy.exists(man_rel):
            continue
        rows = read_json(ctx.legacy.file(man_rel))
        for row in rows if isinstance(rows, list) else []:
            if row.get("digest") == digest:
                file_rel = f"{store}/{old_pair}/{Path(row['path']).name}"
                sel = None
                for rel in ctx.legacy.glob(f"{store}/{old_pair}/selection-*.json"):
                    if rel.endswith(".config.json") or rel.endswith(".progress.json"):
                        continue
                    if (read_json(ctx.legacy.file(rel)) or {}).get("selected_digest") == digest:  # type: ignore[union-attr]
                        sel = rel
                return file_rel, sel
    raise FileNotFoundError(f"no mapper with digest {digest[:12]} in stores {list(stores)} for {old_pair}")


def legacy_digest_of_rows(ctx: Context, study: Study, pair: PairConfig, src: MapSource) -> set[str]:
    """The mapper digests the plotted legacy rows of this map carry (reason settings / cache components)."""
    found: set[str] = set()
    a, b = ctx.manifest.old_name(pair.source), ctx.manifest.old_name(pair.receiver)
    roots = [ctx.legacy.local_root() / r for r in study.reason]
    if src.cfg_on:
        for eid in _pair_eval_ids(ctx, pair):
            spec = ctx.evals.evals[eid]
            if spec.mode != "generate" or eid not in ctx.manifest.benches:
                continue
            bench = ctx.manifest.benches[eid]
            _mirror_reason(ctx, study, bench, a, b)
            picked = L.discover(roots, bench, a, b, first_max_new=int(spec.budget_first or 0)).get(f"A->B@{src.cfg_on}")
            if picked is not None and picked.first_settings.get("mapper_digest"):
                found.add(str(picked.first_settings["mapper_digest"]))
    return found


def _pair_eval_ids(ctx: Context, pair: PairConfig) -> list[str]:
    from kvt.analysis.plot import pair_evals

    return [e for e, _n in pair_evals(pair, ctx.evals)]


def _mirror_reason(ctx: Context, study: Study, bench: str, a: str, b: str, *, extra: Iterable[str] = ()) -> None:
    for r in study.reason:
        ctx.legacy.dir(f"{r}/{bench}/{a}-to-{b}", "*.jsonl")
        for m in dict.fromkeys((a, b, *extra)):
            ctx.legacy.dir(f"{r}/{bench}/native/{m}", "*.jsonl")


def identity_with(model: ModelSpec, overrides: Mapping[str, Any]) -> dict[str, object]:
    ident = model.identity()
    bad = set(overrides) - set(ident)
    if bad:
        raise MigrationError(f"trained identity overrides {sorted(bad)} are not identity fields")
    return {**ident, **{k: list(v) if isinstance(v, tuple) else v for k, v in overrides.items()}}


def do_maps(ctx: Context) -> None:
    for study in ctx.manifest.studies:
        pair = ctx.pair(study.pair)
        for name, src in study.maps.items():
            _guard(ctx, "maps", f"{pair.name}/{name}", lambda name=name, src=src, study=study, pair=pair:
                   _one_map(ctx, study, pair, name, src))


def _one_map(ctx: Context, study: Study, pair: PairConfig, name: str, src: MapSource) -> dict[str, Any]:
    if name not in pair.maps:
        raise MigrationError(f"{pair.name} has no map {name!r} in its config")
    entry = pair.maps[name]
    srcm, rcvm = ctx.models[pair.source], ctx.models[pair.receiver]
    old_pair = ctx.manifest.old_pair(pair.source, pair.receiver)
    selection = src.record
    row_digests = legacy_digest_of_rows(ctx, study, pair, src) if src.cfg_on else set()
    if src.file is not None:
        file_rel = src.file
    else:
        if len(row_digests) != 1:
            raise MigrationError(f"rows of {src.cfg_on} carry {len(row_digests)} mapper digests: {sorted(row_digests)}")
        file_rel, sel = find_in_store(ctx, src.store, old_pair, next(iter(row_digests)))
        selection = selection or sel
    if ctx.action == "plan":
        if not ctx.legacy.exists(file_rel):
            raise FileNotFoundError(file_rel)
        return {"legacy": file_rel, "selection": selection}
    legacy = L.read_map(ctx.legacy.file(file_rel))
    legacy_digest = legacy.digest()
    if row_digests and row_digests != {legacy_digest}:
        raise MigrationError(f"{file_rel}: digest {legacy_digest[:12]} != the plotted rows' {sorted(row_digests)}")
    sel_json = read_json(ctx.legacy.file(selection)) if selection else None
    notes = list(src.notes)
    if entry.legacy_run_key is not None:
        run_key, docs_sha, s2in = entry.legacy_run_key, src.docs_sha, None
        train_src = identity_with(srcm, src.trained.get("source", {}))
        train_rcv = identity_with(rcvm, src.trained.get("receiver", {}))
        notes.append("legacy_run_key map (DECISIONS #7): filed under the identities it was trained with; read-only")
    else:
        docs_sha = src.docs_sha or ctx.resolver.docs_sha(pair, entry, ctx.models)
        s2in = stage2_inputs(ctx, pair, name, entry, src)
        run_key = keys.run_key(method=entry.method, source=srcm, receiver=rcvm, docs_sha=docs_sha,
                               stage2_inputs=s2in)
        train_src, train_rcv = srcm.identity(), rcvm.identity()
        notes.append("trained on the legacy stage-1 doc set (old double Qwen-count filter; DECISIONS #34)")
    notes.append("legacy fits were unseeded: method.seed is the preset's value, not the fit's (SCHEMAS.md 7)")
    widths = None
    n_target = int(rcvm.geometry.get("layers", 0))
    try:
        spec = ctx.resolver.cache_spec(rcvm)
        widths = {s.name: s.width for s in spec.slots}
        n_target = spec.n_layers
    except Exception as e:  # noqa: BLE001 - geometry check only; the model TOML's layer count still applies
        notes.append(f"receiver cache spec unavailable ({type(e).__name__}); slot widths unchecked")
    meta = {"method": keys.plain(entry.method), "run_key": run_key, "map_name": name,
            "migrated_from": file_rel, "legacy_digest": legacy_digest}
    slotmap = M.convert(legacy, source=train_src, receiver=train_rcv, n_target_layers=n_target, widths=widths,
                        meta=meta, notes=notes)
    check = M.verify_apply(legacy, slotmap)
    if not check.ok:
        raise MigrationError(f"converted apply differs from the old apply: {dict(check.rel)}")
    digest = slotmap.digest()
    out_dir = Path(ctx.out_root) / paths.map_rel(pair.name, run_key)
    ctx.digests["maps"].setdefault(pair.name, {})[name] = {"run_key": run_key, "digest": digest,
                                                           "legacy_digest": legacy_digest, "legacy": file_rel}
    out = {"run_key": run_key, "digest": digest, "legacy_digest": legacy_digest, "apply_rel": dict(check.rel),
           "legacy": file_rel}
    if ctx.writes:
        if (out_dir / "record.json").exists():
            stored = read_json(out_dir / "record.json")
            if not isinstance(stored, dict) or stored.get("digest") != digest:
                raise MigrationError(f"{out_dir}: holds another map (digest {stored.get('digest')})")  # type: ignore[union-attr]
            return {**out, "note": "already migrated"}
        record = M.map_record(run_key=run_key, slotmap=slotmap, pair=pair.name, map_name=name, entry=entry,
                              source=train_src, receiver=train_rcv,
                              train={"source": srcm.train_identity(), "receiver": rcvm.train_identity()},
                              docs_sha=docs_sha, stage2_inputs=s2in, legacy=legacy, legacy_path=file_rel,
                              selection=sel_json if isinstance(sel_json, dict) else None,
                              legacy_run_hash=src.legacy_run_hash, notes=notes)
        M.write_map(out_dir, slotmap, record)
    elif ctx.action == "verify":
        from kvt.maps.artifact import SlotMap

        stored = SlotMap.load(out_dir / "map.safetensors")
        if stored.digest() != digest:
            raise MigrationError(f"{out_dir}: stored digest {stored.digest()} != converted {digest}")
        again = M.verify_apply(legacy, stored)
        if not again.ok:
            raise MigrationError(f"{out_dir}: stored map apply differs from the old apply {dict(again.rel)}")
    return out


# ------------------------------------------------------------------------------------------------- stats
def do_stats(ctx: Context) -> None:
    for s in ctx.manifest.stats:
        _guard(ctx, "stats", f"{s.pair}/{s.map}", lambda s=s: _one_stats(ctx, s))


def _one_stats(ctx: Context, s: Any) -> dict[str, Any]:
    pair = ctx.pair(s.pair)
    entry = pair.maps[s.map]
    hits = ctx.legacy.glob(s.state_dir)
    if len(hits) != 1:
        raise FileNotFoundError(f"{s.state_dir}: {len(hits)} matching legacy moment dirs")
    if ctx.action == "plan":
        return {"legacy": hits[0]}
    local = ctx.legacy.dir(hits[0])
    tensors, legacy_entry = L.read_glm_moments(local)
    srcm, rcvm = ctx.models[pair.source], ctx.models[pair.receiver]
    src_cache, tgt_cache = ctx.resolver.cache_spec(srcm), ctx.resolver.cache_spec(rcvm)
    route = routing(srcm.adapter, rcvm.adapter, src_cache, tgt_cache)
    src_entry = ctx.manifest.study(pair.name)
    pinned = src_entry.maps.get(s.map).docs_sha if src_entry and s.map in src_entry.maps else None
    docs_sha = pinned or ctx.resolver.docs_sha(pair, entry, ctx.models)
    docs = entry.method.stage1.docs
    m, groups = S.convert(tensors, legacy_entry, route=route, src_cache=src_cache, tgt_cache=tgt_cache,
                          docs_sha=docs_sha, stride=docs.stride)
    key = S.key_of(m, groups, source=srcm, receiver=rcvm, docs=docs)
    out_dir = Path(ctx.out_root) / paths.stats_rel(pair.name, key)
    out = {"stats_key": key, "legacy": hits[0], "n": next(iter(m.groups.values())).n, "n_docs": m.n_docs}
    if ctx.writes:
        if not (out_dir / "record.json").exists():
            S.write(out_dir, m, key=key, source=srcm, receiver=rcvm, docs=docs, tgt_cache=tgt_cache,
                    legacy_path=hits[0], legacy_entry=legacy_entry, notes=())
    elif ctx.action == "verify":
        from kvt.stats.moments import load_moments

        got = load_moments(out_dir / "moments.safetensors")
        g0, n0 = next(iter(got.groups.values())), next(iter(m.groups.values()))
        if g0.group != n0.group or g0.n != n0.n or not all(bool((g0.C[k] == n0.C[k]).all()) for k in n0.C):
            raise MigrationError(f"{out_dir}: stored moments differ from the converted legacy moments")
    return out


# ------------------------------------------------------------------------------------------------- traces
def task_targets(ctx: Context, pair: PairConfig) -> dict[str, str]:
    """eval id -> why it is needed, for every task-split target of the pair: traces evals of trace-stage-2 maps and
    lora_kl / sft traces controls, and the generate evals of ``eval_rows`` SFT controls."""
    out: dict[str, str] = {}
    for name, e in pair.maps.items():
        s2 = e.method.stage2
        if s2 is not None and isinstance(s2.data, TraceData):
            out.setdefault(s2.data.traces_eval, f"map:{name}")
    for name, c in pair.controls.items():
        if isinstance(c, LoraKLControl):
            out.setdefault(c.data.traces_eval, f"control:{name}")
        elif c.target != "gold" and c.target_eval is not None:
            out.setdefault(c.target_eval, f"control:{name}")
    return out


def do_traces(ctx: Context) -> None:
    for study in ctx.manifest.studies:
        pair = ctx.pair(study.pair)
        for eid, why in sorted(task_targets(ctx, pair).items()):
            for which in TRACE_SPLITS:
                _guard(ctx, "traces", f"{pair.name}/{eid}/{which}",
                       lambda eid=eid, which=which, why=why, study=study, pair=pair:
                       {"for": why, **_one_trace(ctx, study, pair, eid, which)})


def legacy_task_files(ctx: Context, study: Study, pair: PairConfig, eid: str, which: ItemSet) -> tuple[Path, Path | None]:
    """(first-pass file, retry file) of a task-split target (module doc of :mod:`kvt.migrate.results`)."""
    spec = ctx.evals.evals[eid]
    split = "train" if which == "task_train" else "val"
    override = study.traces.get(eid)
    if override is not None and which in override.files:
        return ctx.legacy.file(override.files[which]), None
    _version, _letter, task = ctx.resolver.bench(spec.bench)
    if task is None:
        raise MigrationError(f"{eid}: bench {spec.bench} has no task splits")
    a, b = ctx.manifest.old_name(pair.source), ctx.manifest.old_name(pair.receiver)
    bench_split = f"{task}_task_{split}"
    _mirror_reason(ctx, study, bench_split, a, b)
    roots = [ctx.legacy.local_root() / r for r in study.reason]
    if spec.mode == "traces":
        return L.trace_file(roots, bench_split, b, int(spec.budget_first or 0)), None
    picked = L.discover(roots, bench_split, a, b, first_max_new=int(spec.budget_first or 0)).get("B")
    if picked is None:
        raise FileNotFoundError(f"no {b} seed-0 first pass at {spec.budget_first} on {bench_split}")
    return picked.first, picked.retry


def _one_trace(ctx: Context, study: Study, pair: PairConfig, eid: str, which: ItemSet) -> dict[str, Any]:
    first, retry = legacy_task_files(ctx, study, pair, eid, which)
    if ctx.action == "plan":
        return {"first": str(first), "retry": str(retry) if retry else None,
                "result_key": trace_key(ctx, pair, eid, which)}
    t = trace_target(ctx, pair, eid, which)
    tok = ctx.resolver.tokenizer(ctx.models[pair.receiver])
    from kvt.models.chat import encode

    conv = R.convert_generated(t, first, retry, rule=R.ServedRule(revision=ctx.models[pair.receiver].revision),
                               retok=lambda text: encode(tok, text))
    if t.spec.mode == "traces":
        conv.rows = [r for r in conv.rows if r.pass_ == "first"]
    out = {"result_key": t.key(ctx.models), "first": str(first), "retry": str(retry) if retry else None,
           **conv.report}
    if ctx.writes:
        path, conflicts = R.write_rows(t, conv, ctx.models, root=ctx.out_root)
        out.update(path=str(path), conflicts=conflicts)
    elif ctx.action == "verify":
        _verify_rows(t, conv, ctx)
    return out


def _verify_rows(t: R.EvalTarget, conv: R.Converted, ctx: Context) -> None:
    from kvt.analysis.results import read_result

    head, rows = read_result(t.base(ctx.models, ctx.out_root))
    want = {r.rid for r in conv.rows}
    if head.get("result_key") != t.key(ctx.models) or set(rows) != want:
        raise MigrationError(f"{t.spec.id}/{t.arm.label}: {len(rows)} stored rows, {len(want)} legacy rows")


# ------------------------------------------------------------------------------------------------- controls
def control_data_key(ctx: Context, pair: PairConfig, name: str, cfg: LoraKLControl | SftControl,
                     pinned: str | None) -> str:
    if pinned is not None:
        return pinned
    if isinstance(cfg, LoraKLControl):
        return split_keys(ctx, pair, cfg.data.traces_eval)
    if cfg.target == "gold":
        return ctx.resolver.gold_key(pair, name, cfg)
    assert cfg.target_eval is not None
    return split_keys(ctx, pair, cfg.target_eval)


def do_controls(ctx: Context) -> None:
    for study in ctx.manifest.studies:
        pair = ctx.pair(study.pair)
        for name, src in study.controls.items():
            _guard(ctx, "controls", f"{pair.name}/{name}", lambda name=name, src=src, pair=pair: _one_control(ctx, pair, name, src))


def _one_control(ctx: Context, pair: PairConfig, name: str, src: Any) -> dict[str, Any]:
    if name not in pair.controls:
        raise MigrationError(f"{pair.name} has no control {name!r} in its config")
    cfg = pair.controls[name]
    srcm, rcvm = ctx.models[pair.source], ctx.models[pair.receiver]
    if isinstance(cfg, LoraKLControl):
        if src.lora is None:
            raise MigrationError(f"{name}: a lora_kl control needs a legacy lora entry")
        st_rel, js_rel = f"{src.lora}.lora.safetensors", f"{src.lora}.lora.json"
        legacy_rel = js_rel
    else:
        if src.sft is None:
            raise MigrationError(f"{name}: an sft control needs a legacy sft checkpoint dir")
        legacy_rel = src.sft
    if ctx.action == "plan":
        if not ctx.legacy.exists(legacy_rel):
            raise FileNotFoundError(legacy_rel)
        return {"legacy": legacy_rel}
    data_key = control_data_key(ctx, pair, name, cfg, src.data_key)
    ckey = keys.control_key(control=cfg, model=srcm, receiver=rcvm, data_key=data_key)
    notes = list(src.notes)
    if isinstance(cfg, LoraKLControl):
        rec_path = ctx.legacy.file(js_rel)
        weights = ctx.legacy.file(st_rel) if ctx.legacy.exists(st_rel) else None
        tensors, rec = C.convert_lora(cfg, weights=weights, record=rec_path)
    else:
        local = ctx.legacy.dir(src.sft)
        tensors, rec, extra = C.convert_sft(cfg, ckpt_dir=local)
        notes += extra
    out_dir = Path(ctx.out_root) / paths.control_rel(pair.name, ckey)
    out: dict[str, Any] = {"control_key": ckey, "legacy": legacy_rel, "tensors": len(tensors)}
    if ctx.writes:
        if (out_dir / "record.json").exists():
            digest = str(read_json(out_dir / "record.json")["digest"])  # type: ignore[index]
        else:
            digest = C.write_control(out_dir, cfg=cfg, tensors=tensors, control_key=ckey, pair=pair.name, name=name,
                                     source=srcm, receiver=rcvm, data_key=data_key, legacy_path=legacy_rel,
                                     legacy_record=rec, notes=notes)
        ctx.digests["controls"].setdefault(pair.name, {})[name] = {"control_key": ckey, "digest": digest}
        out["digest"] = digest
    elif ctx.action == "verify":
        from kvt.controls.finetune import load_control

        _structure, stored, digest = load_control(out_dir)
        if set(stored) != set(tensors) or any(not bool((stored[k] == tensors[k]).all()) for k in tensors):
            raise MigrationError(f"{out_dir}: stored tensors differ from the legacy checkpoint")
        out["digest"] = digest
    return out


# ------------------------------------------------------------------------------------------------- results
@dataclass(frozen=True)
class ResultJob:
    """One (pair, eval, arm) to migrate: the target and where its legacy rows are."""

    pair: str
    target: R.EvalTarget
    reason: tuple[Path, Path | None] | None       # (first, retry)
    cache: Mapping[str, Mapping[str, Any]] | None
    detail: Mapping[str, Any]


def artifacts(ctx: Context, pair: PairConfig) -> tuple[dict[str, Any], dict[str, Any]]:
    """The migrated maps / controls of a pair as ``kvt.evals.arms.ArtifactRef`` (from ``map_digests.json``)."""
    from kvt.evals.arms import ArtifactRef

    maps = {n: ArtifactRef(key=v["run_key"], digest=v["digest"]) for n, v in ctx.digests["maps"].get(pair.name, {}).items()}
    ctrls = {n: ArtifactRef(key=v["control_key"], digest=v["digest"])
             for n, v in ctx.digests["controls"].get(pair.name, {}).items()}
    return maps, ctrls


def pair_arms(ctx: Context, pair: PairConfig, spec: EvalSpec, maps: Mapping[str, Any],
              ctrls: Mapping[str, Any]) -> tuple[ArmId, ...]:
    """``resolve_arms`` over the pair restricted to the migrated maps / controls (arms matching nothing dropped)."""
    from kvt.evals.arms import resolve_arms
    from kvt.evals.base import ArmRef

    p = replace(pair, maps={n: e for n, e in pair.maps.items() if n in maps},
                controls={n: c for n, c in pair.controls.items() if n in ctrls})
    keep = []
    for text in p.evals.arms:
        ref = ArmRef.parse(text)
        if ref.kind == "map" and not any(ref.matches(n) for n in p.maps):
            continue
        if ref.kind == "control" and not any(ref.matches(n) for n in p.controls):
            continue
        keep.append(text)
    p = replace(p, evals=replace(p.evals, arms=tuple(keep)))
    return resolve_arms(p, spec, maps=maps, controls=ctrls, endpoints=ctx.endpoints, evals=ctx.evals)


def legacy_arm(ctx: Context, study: Study, pair: PairConfig, arm: ArmId) -> tuple[str, str, str]:
    """(old a_model, old b_model, old arm label) that old discovery uses for ``arm``."""
    a, b = ctx.manifest.old_name(pair.source), ctx.manifest.old_name(pair.receiver)
    if arm.kind in ("native", "qonly"):
        q = "q" if arm.kind == "qonly" else ""
        if arm.model == pair.receiver:
            return a, b, "B" + q
        if arm.model == pair.source:
            return a, b, "A" + q
        return ctx.manifest.old_name(arm.model), b, "A" + q   # an extra native (old --extra-native X: pair X-B)
    if arm.kind == "mapped":
        name = arm.label.split(":", 1)[1]
        src = study.maps.get(name)
        if src is None or src.cfg_on is None:
            raise MigrationError(f"{arm.label}: no legacy cfg_on in the manifest")
        return a, b, f"A->B@{src.cfg_on}"
    name = arm.label.split(":", 1)[1]
    c = study.controls.get(name)
    if c is None or c.cfg is None:
        raise MigrationError(f"{arm.label}: no legacy arm cfg in the manifest")
    return a, b, c.cfg


def choice_rows(ctx: Context, study: Study, pair: PairConfig, spec: EvalSpec, arm: ArmId) -> tuple[str, dict[str, Any]]:
    """(legacy cache file, selected rows) of a choice eval's arm (old ``analysis.qa_rows``: cache bench key
    ``<base>[_qonly][_abcd]<suffix>``; natives by model id, maps by arm label + the map's legacy digest)."""
    base = ctx.manifest.benches.get(spec.id)
    if base is None:
        raise MigrationError(f"{spec.id}: no old bench name in [benches]")
    split = spec.split == "ctx"
    key = base + ("_qonly" if arm.kind == "qonly" else "") + ("_abcd" if split else "") + study.choice_suffix
    if arm.kind in ("native", "qonly"):
        m = ctx.models[arm.model]
        rel = [f"{r}/native/{ctx.manifest.old_name(arm.model).replace('/', '_')}/{key}.json" for r in study.cache]
        want = L.cache_want(key, split, arm="native", model_id=m.hf_id)
    elif arm.kind == "mapped":
        name = arm.label.split(":", 1)[1]
        src = study.maps.get(name)
        if src is None or src.cfg_off is None:
            raise MigrationError(f"{arm.label}: no legacy cfg_off in the manifest")
        old_pair = ctx.manifest.old_pair(pair.source, pair.receiver)
        rel = [f"{r}/transfer/{old_pair}/{key}.json" for r in study.cache]
        label = ("A->B(ctx)" if split else "A->B") + f"@{src.cfg_off}"
        legacy_dig = ctx.digests["maps"][pair.name][name]["legacy_digest"]
        want = L.cache_want(key, split, arm=label, mapper_digest=legacy_dig)
    else:
        raise MigrationError(f"{spec.id}: control arms have no choice rows")
    for r in rel:
        if ctx.legacy.exists(r):
            rows = L.cache_rows(ctx.legacy.file(r), want)
            if rows:
                return r, rows
    raise FileNotFoundError(f"no cache rows for {arm.label} on {spec.id} in {rel}")


def result_jobs(ctx: Context, study: Study) -> Iterable[ResultJob | tuple[str, Exception]]:
    pair = ctx.pair(study.pair)
    maps, ctrls = artifacts(ctx, pair)
    a, b = ctx.manifest.old_name(pair.source), ctx.manifest.old_name(pair.receiver)
    for eid in _pair_eval_ids(ctx, pair):
        spec = ctx.evals.evals[eid]
        try:
            arms = pair_arms(ctx, pair, spec, maps, ctrls)
        except Exception as e:  # noqa: BLE001
            yield f"{pair.name}/{eid}", e
            continue
        for arm in arms:
            name = f"{pair.name}/{eid}/{arm.label}"
            try:
                yield _result_job(ctx, study, pair, spec, arm, a, b)
            except Exception as e:  # noqa: BLE001
                yield name, e


def _result_job(ctx: Context, study: Study, pair: PairConfig, spec: EvalSpec, arm: ArmId, a: str, b: str) -> ResultJob:
    version, letter, _task = ctx.resolver.bench(spec.bench)
    from kvt.models.chat import for_spec

    fmt = for_spec(ctx.models[arm.model])
    t = R.EvalTarget(spec=spec, items_set="eval", items=(), bench_version=version,
                     letter=letter and spec.mode == "generate", arm=arm, fmt=fmt)
    if spec.mode == "choice":
        rel, rows = choice_rows(ctx, study, pair, spec, arm)
        return ResultJob(pair=pair.name, target=t, reason=None, cache=rows, detail={"legacy": rel})
    bench = ctx.manifest.benches.get(spec.id)
    if bench is None:
        raise MigrationError(f"{spec.id}: no old bench name in [benches]")
    oa, ob, old_arm = legacy_arm(ctx, study, pair, arm)
    _mirror_reason(ctx, study, bench, oa, ob)
    roots = [ctx.legacy.local_root() / r for r in study.reason]
    picked = L.discover(roots, bench, oa, ob, first_max_new=int(spec.budget_first or 0)).get(old_arm)
    if picked is None:
        raise FileNotFoundError(f"no legacy {old_arm} first pass at {spec.budget_first} for {bench} ({oa}-to-{ob})")
    if arm.kind == "mapped":
        want = ctx.digests["maps"][pair.name][arm.label.split(":", 1)[1]]["legacy_digest"]
        if picked.first_settings.get("mapper_digest") != want:
            raise MigrationError(f"{picked.first}: mapper digest differs from the migrated map's legacy digest")
    detail = {"first": str(picked.first), "retry": str(picked.retry) if picked.retry else None,
              "losers": list(picked.losers), "mtime_ties": list(picked.ties)}
    if "api" in picked.first_settings:
        # the backend that served the file (its rows), not the pair's current pin
        conv = R.convert_generated(t, picked.first, picked.retry, rule=_served_rule(ctx, arm), retok=None,
                                   declared_legacy=pair.backends.legacy.get(f"native:{arm.model}"))
        t = replace(t, backend_identity=conv.report["backend"])  # type: ignore[arg-type]
    return ResultJob(pair=pair.name, target=t, reason=(picked.first, picked.retry), cache=None, detail=detail)


def _served_rule(ctx: Context, arm: ArmId) -> R.ServedRule:
    return R.ServedRule(revision=ctx.models[arm.model].revision, endpoints=ctx.endpoints, model=arm.model)


def do_results(ctx: Context, *, scores: bool) -> None:
    kind = "scores" if scores else "results"
    for study in ctx.manifest.studies:
        for job in result_jobs(ctx, study):
            if isinstance(job, tuple):
                name, e = job
                status = "missing" if isinstance(e, FileNotFoundError) else "error"
                ctx.report(kind, name=name, status=status, detail=f"{type(e).__name__}: {e}")
                continue
            name = f"{job.pair}/{job.target.spec.id}/{job.target.arm.label}"
            _guard(ctx, kind, name, lambda job=job: (_one_scores if scores else _one_result)(ctx, job))


def _convert_job(ctx: Context, job: ResultJob) -> tuple[R.EvalTarget, R.Converted]:
    t = replace(job.target, items=ctx.resolver.items(job.target.spec, "eval"))
    if job.cache is not None:
        return t, R.convert_choice(t, job.cache)
    assert job.reason is not None
    first, retry = job.reason
    conv = R.convert_generated(t, first, retry, rule=_served_rule(ctx, t.arm), retok=None,
                               declared_legacy=ctx.pair(job.pair).backends.legacy.get(f"native:{t.arm.model}"))
    return t, conv


def _one_result(ctx: Context, job: ResultJob) -> dict[str, Any]:
    out = {"result_key": job.target.key(ctx.models), **dict(job.detail)}
    if ctx.action == "plan":
        return out
    t, conv = _convert_job(ctx, job)
    out.update(conv.report)
    if ctx.writes:
        path, conflicts = R.write_rows(t, conv, ctx.models, root=ctx.out_root)
        out.update(path=str(path), conflicts=conflicts)
    elif ctx.action == "verify":
        _verify_rows(t, conv, ctx)
    return out


def _one_scores(ctx: Context, job: ResultJob) -> dict[str, Any]:
    spec = job.target.spec
    if spec.scorer is None:
        return {"status_detail": "no scorer (choice rows carry correct)"}
    if ctx.action == "plan":
        return {"scorer": spec.scorer}
    t, conv = _convert_job(ctx, job)
    base = t.base(ctx.models, ctx.out_root)
    if spec.scorer == "letter":
        if not ctx.writes:
            return {"scorer": "letter", "note": "re-scored by the letter scorer on apply"}
        from kvt.scoring.score import score_result

        summ = score_result(spec, base, items={it.id: it for it in t.items})
        return {"scorer": summ.scorer, "rows": summ.rows, "new": summ.new, "pending": summ.pending}
    assert job.reason is not None
    first, retry = job.reason
    lock = _legacy_lock(ctx, spec.scorer)
    ls = R.legacy_scorer(spec.scorer, lock=lock)
    files = {"first": first, **({"retry": retry} if retry else {})}
    for p in files.values():
        rule_path = ls.rule.path(p)
        rel = rule_path.relative_to(ctx.legacy.local_root()).as_posix() if ctx.legacy.mirror is not None else None
        if rel is not None and ctx.legacy.exists(rel):
            ctx.legacy.file(rel)
    rows, counts = R.convert_scores(conv.rows, files, ls)
    out = {"scorer": spec.scorer, "harness_lock": lock, **counts}
    if ctx.writes and rows:
        out["path"] = str(R.write_scores(base, t.key(ctx.models), ls, rows))
    return out


def _legacy_lock(ctx: Context, scorer: str) -> str | None:
    """The harness lock legacy score rows are filed under: ``[scorer_locks]`` of the manifest (BCB / MATH-500: the
    ``+env-<hash>`` of the plotted legacy key; DevEval: none unless pinned, its legacy key has no lock)."""
    return ctx.manifest.scorer_locks.get(scorer)


# ------------------------------------------------------------------------------------------------- entry
STEPS: dict[str, Callable[[Context], None]] = {
    "answers": do_answers, "maps": do_maps, "stats": do_stats, "traces": do_traces, "controls": do_controls,
    "results": lambda ctx: do_results(ctx, scores=False), "scores": lambda ctx: do_results(ctx, scores=True),
}


def run(action: str, only: Sequence[str] | None, *, manifest: Manifest | None = None, resolver: Resolver | None = None,
        out_root: Path | None = None, mirror: Path | None | bool = True, configs: Path | None = None) -> dict[str, Any]:
    """Run ``action`` over ``only`` kinds (default all, in dependency order); returns {kind: [report entries]} and
    writes ``migration/<action>-<kind>.json``. ``mirror`` True = ``<hot>/_hot/legacy``; a path; or False/None = read
    the legacy root in place."""
    if action not in ACTIONS:
        raise ValueError(f"action must be one of {ACTIONS}")
    kinds = [k for k in KINDS if only is None or k in only]
    unknown = sorted(set(only or ()) - set(KINDS))
    if unknown:
        raise ValueError(f"unknown kinds {unknown} (known: {list(KINDS)})")
    man = manifest or load_manifest()
    root = Path(out_root) if out_root is not None else paths.hot_root()
    if mirror is True:
        mirror_dir: Path | None = paths.hot_only() / "legacy"
    elif mirror in (False, None):
        mirror_dir = None
    else:
        mirror_dir = Path(mirror)  # type: ignore[arg-type]
    ctx = Context(manifest=man, legacy=LegacyFiles(man.legacy_root, mirror_dir), out_root=root,
                  resolver=resolver or PodResolver(), action=action, configs=configs)
    ctx.load_digests()
    for k in kinds:
        STEPS[k](ctx)
        if ctx.writes or action == "verify" or action == "plan":
            write_json_atomic(ctx.migration_dir() / f"{action}-{k}.json", ctx.reports.get(k, []))
        ctx.save_digests()
    return ctx.reports


def summary(reports: Mapping[str, Sequence[Mapping[str, Any]]]) -> str:
    """One line per kind: counts by status."""
    lines = []
    for k, entries in reports.items():
        by: dict[str, int] = {}
        for e in entries:
            by[str(e.get("status"))] = by.get(str(e.get("status")), 0) + 1
        lines.append(f"{k}: " + ", ".join(f"{s} {n}" for s, n in sorted(by.items())))
    return "\n".join(lines)


__all__ = ["ACTIONS", "KINDS", "Context", "LegacyFiles", "MigrationError", "PodResolver", "Resolver", "run",
           "summary"]
