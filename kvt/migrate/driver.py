"""``kvt migrate plan | apply | verify [--only kinds]`` and ``kvt migrate spot``: walk the manifest
(``kvt/migrate/legacy.toml``) and the configs, convert every legacy artifact behind the plots of record into the new
tree on HOT disk (the push writer mirrors it to durable), and write reports under ``<hot>/migration/``.

Kinds, in dependency order: ``data`` (prompt-set contexts pins from the legacy built prompt files) -> ``answers`` ->
``maps`` (records name their answer set) -> ``stats`` -> ``traces`` (receiver trace rows and the eval-row targets of
the controls, on the task splits) -> ``controls`` (their data keys are those rows' result keys) -> ``results`` (need
map / control digests) -> ``scores``.

* **Maps** are converted read-only into ``maps/legacy/<pair>/<id>/`` (``id`` = the legacy run hash) with a
  ``LEGACY.md`` listing how their recipe differs from the clean code (SPEC section 10); a pair entry naming the map
  by ``MapEntry.legacy_run_key`` loads it from there (plots, evals), the GLM map included. Answer sets, traces,
  controls, results and scores are re-keyed under the new keys so the plots of record are cache hits.
* **Dropped:** the FineWeb-based generic bars and big->small. Results are migrated only for the arms the pair configs
  resolve over the migrated maps / controls, and no config or manifest entry names either, so their rows are never
  read.
* **Legacy reads.** The legacy root is never written. Every file read is first copied (``shutil.copy2``: the mtime is
  kept, old result discovery breaks ties on it) into the hot mirror ``<hot>/_hot/legacy/<relpath>``, one file at a time
  (one serial reader on the network volume).
* **plan** locates every input and the target keys it can compute without reading big files; **apply** converts and
  writes (an artifact already present with the same key is left as it is; rows already present are kept); **verify**
  re-reads what apply wrote and checks it against the legacy files; **spot** recomputes the manifest's ``[[spot]]``
  plot numbers from the migrated tree with the new reader (SPEC section 10: a spot-check, no bitwise gate).
* **Reports.** ``migration/<action>-<kind>.json`` (one entry per artifact: status ``ok`` | ``missing`` | ``error`` +
  details) and ``migration/map_digests.json`` (maps: key, digest, legacy digest; controls: control key, digest;
  answer sets: answers_key + notes), which later kinds read.

Keys that need data (the stage-1 doc-set sha of migrated moments) come from the :class:`Resolver` (data pins +
tokenizers on the pod) unless the manifest pins them; a gold SFT control's data key must be pinned.
"""

from __future__ import annotations

import fnmatch
import json
import logging
import shutil
import traceback
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path
from typing import Any, Protocol

from kvt import paths
from kvt.config import keys
from kvt.config.load import load_endpoints, load_evals, load_globals, load_models, load_pair
from kvt.config.schema import (
    BackendId,
    EvalSpec,
    GlobalsConfig,
    LoraKLControl,
    ModelSpec,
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
from kvt.store.atomic import read_json, sha256_bytes, sha256_file, write_bytes_atomic, write_json_atomic

log = logging.getLogger(__name__)

KINDS = ("data", "answers", "maps", "stats", "traces", "controls", "results", "scores")
ACTIONS = ("plan", "apply", "verify", "spot")
DIGESTS = "map_digests.json"
TRACE_SPLITS: tuple[ItemSet, ItemSet] = ("task_train", "task_val")
MAP_NOTES = (
    "trained on the legacy stage-1 doc set (the old double Qwen-count filter at the recipe's context_len); the clean "
    "code selects with each model's own tokenizer (DECISIONS #34)",
    "unseeded legacy fit: the record's method.seed is the preset's value, not the fit's",
)
SELFSTUDY_NOTE = ("self-study prompts over the cap (counted with this receiver's tokenizer) were kept; the clean rule "
                  "skips and counts them (DECISIONS #35)")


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
        if not src.is_file():
            raise FileNotFoundError(str(src))
        if self.mirror is None:
            return src
        dst = self.mirror / rel
        if not (dst.is_file() and dst.stat().st_size == src.stat().st_size):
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

    def items(self, spec: EvalSpec, which: ItemSet, rules: GlobalsConfig) -> Sequence[BenchItem]: ...

    def bench(self, name: str) -> tuple[str, str | None]:
        """(version, task-split stem)."""
        ...

    def cache_spec(self, model: ModelSpec) -> CacheSpec: ...

    def docs_sha(self, pair: PairConfig, map_name: str, models: Mapping[str, ModelSpec]) -> str: ...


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

    def items(self, spec: EvalSpec, which: ItemSet, rules: GlobalsConfig) -> Sequence[BenchItem]:
        from kvt.config.load import load_model
        from kvt.evals.benches import bench
        from kvt.evals.protocol import eval_items

        tok = self.tokenizer(load_model(rules.items.filter_tokenizer))
        return eval_items(spec, bench(spec.bench), which, tok, rules=rules)

    def bench(self, name: str) -> tuple[str, str | None]:
        from kvt.evals.benches import bench

        b = bench(name)
        return b.version, b.task

    def cache_spec(self, model: ModelSpec) -> CacheSpec:
        from kvt.models.registry import cache_spec

        return cache_spec(model)

    def docs_sha(self, pair: PairConfig, map_name: str, models: Mapping[str, ModelSpec]) -> str:
        """The stage-1 doc set of the map's recipe under the SOURCE model's tokenizer and raw-sequence prefix."""
        from kvt.data.sources import doc_source
        from kvt.models.chat import for_spec, seq_prefix_ids

        src = models[pair.source]
        tok = self.tokenizer(src)
        cfg = pair.maps[map_name].method.stage1.docs
        source = doc_source(cfg.source, chat=for_spec(models[pair.receiver]) if cfg.source == "task" else None)
        return source.select(cfg, tok, seq_prefix_ids(src, tok)).sha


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
    _pairs: dict[str, PairConfig] = field(default_factory=dict)
    found: dict[tuple[Any, ...], dict[str, L.ArmFiles]] = field(default_factory=dict)

    @cached_property
    def models(self) -> dict[str, ModelSpec]:
        return load_models(root=self.configs)

    @cached_property
    def endpoints(self) -> dict[str, Any]:
        return load_endpoints(root=self.configs)

    @cached_property
    def evals(self) -> Any:
        return load_evals(root=self.configs)

    @cached_property
    def rules(self) -> GlobalsConfig:
        return load_globals(root=self.configs)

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
        ctx.report(kind, name=name, **{"status": "ok", **fn()})
    except FileNotFoundError as e:
        ctx.report(kind, name=name, status="missing", detail=str(e))
    except Exception as e:  # noqa: BLE001 - every failure is reported, the walk continues
        ctx.report(kind, name=name, status="error", detail=f"{type(e).__name__}: {e}",
                   trace=traceback.format_exc(limit=4))


def _hf_native(pair: PairConfig, model: str) -> ArmId:
    return ArmId(kind="native", label=f"native:{model}", model=model, backend=BackendId(kind="hf"))


def task_target(ctx: Context, pair: PairConfig, eval_id: str, which: ItemSet, *, items: bool) -> R.EvalTarget:
    """The receiver-native, local rows of ``eval_id`` on a task split (traces evals and eval-row targets); ``items``
    False keeps the key computable without loading items (keys never depend on them)."""
    spec = ctx.evals.evals[eval_id]
    version, _task = ctx.resolver.bench(spec.bench)
    return R.EvalTarget(spec=spec, items_set=which, bench_version=version, arm=_hf_native(pair, pair.receiver),
                        items=ctx.resolver.items(spec, which, ctx.rules) if items else (), rules=ctx.rules)


def split_keys(ctx: Context, pair: PairConfig, eval_id: str) -> str:
    """``canonical_json({"train": rkey, "val": rkey})`` (a control data key)."""
    return keys.canonical_json({s.removeprefix("task_"): task_target(ctx, pair, eval_id, s, items=False).key(ctx.models)
                                for s in TRACE_SPLITS})


# ------------------------------------------------------------------------------------------------- data
def _one_prompt_set(ctx: Context, p: Any) -> dict[str, Any]:
    """The contexts pin ``data/<pin>/`` of prompt set ``p.name`` from its legacy built rows (SCHEMAS.md section 13):
    the file must be the one the TOML's provenance names (sha256), and the TOML must reproduce every legacy prompt."""
    from kvt.config.load import load_prompts, to_dict
    from kvt.data.prompts import contexts_from_legacy
    from kvt.models.chat import for_spec

    cfg = load_prompts(p.name, root=ctx.configs)
    if ctx.action == "plan":
        if not ctx.legacy.exists(p.path):
            raise FileNotFoundError(p.path)
        return {"legacy": p.path, "pin": cfg.contexts.pin}
    src = ctx.legacy.file(p.path)
    sha, want = sha256_file(src), cfg.provenance.derived_from["sha256"]
    if sha != want:
        raise MigrationError(f"{p.path}: sha256 {sha[:12]} != the prompt set's provenance {want[:12]}")
    rows = contexts_from_legacy(cfg, L.read_lines(src), for_spec(ctx.models[p.head_model]).head)
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
    base = Path(ctx.out_root) / paths.data_rel(cfg.contexts.pin)
    out = {"pin": cfg.contexts.pin, "rows": len(rows), "sha256": sha256_bytes(payload)}
    if ctx.writes:
        write_bytes_atomic(base / cfg.contexts.file, payload)
        write_json_atomic(base / "MANIFEST.json", {
            "pin": cfg.contexts.pin, "provenance": to_dict(cfg.provenance), "created": R.now(),
            "files": [{"path": cfg.contexts.file, "size": len(payload), "sha256": out["sha256"]}],
            "source": f"kvt migrate: contexts_from_legacy({p.path}, sha256 {sha})"})
    elif ctx.action == "verify" and sha256_file(base / cfg.contexts.file) != out["sha256"]:
        raise MigrationError(f"{base}: the stored pin differs from the converted legacy rows")
    return out


# ------------------------------------------------------------------------------------------------- answers
def answer_set(ctx: Context, a: Any) -> A.MigratedSet:
    receiver = ctx.models[a.receiver]
    tok, ps = ctx.resolver.tokenizer(receiver), ctx.resolver.prompt_set(a.prompt_set)
    if a.format == "policy_store":
        return A.convert_group_stores(receiver=receiver, tok=tok, prompt_set=ps, store_dir=ctx.legacy.dir(a.path, "*.json"),
                                      rules=ctx.rules, served={"revision": receiver.revision, **a.served})
    contract = ctx.legacy.file(a.path)
    ctx.legacy.file(f"{a.path}.manifest.json")
    return A.convert_glm_contract(receiver=receiver, tok=tok, prompt_set=ps, contract=contract, rules=ctx.rules,
                                  endpoints=ctx.endpoints, declared=ctx.pair(a.pair).backends.legacy.get("answers"))


def _one_answers(ctx: Context, a: Any) -> dict[str, Any]:
    if ctx.action == "plan":
        if not ctx.legacy.exists(a.path):
            raise FileNotFoundError(a.path)
        return {"source": a.path, "receiver": a.receiver}
    ms = answer_set(ctx, a)
    h = ms.header
    ctx.digests["answers"][a.name] = {"answers_key": h.answers_key, "notes": list(h.notes)}
    out = {"answers_key": h.answers_key, "rows": len(ms.rows), **dict(ms.report)}
    if ctx.writes:
        out["dir"] = str(A.write_set(ms, root=ctx.out_root))
    elif ctx.action == "verify":
        from kvt.store.rowlog import read_rowlog

        base = Path(ctx.out_root) / paths.policy_rel(a.receiver, h.answers_key)
        _head, rows = read_rowlog(base / "rows.jsonl")
        if rows != {r.rid: keys.plain(r) for r in ms.rows}:
            raise MigrationError(f"{base}: stored rows differ from the legacy turns")
    return out


# ------------------------------------------------------------------------------------------------- maps
def find_in_store(ctx: Context, stores: Sequence[str], old_pair: str, digest: str) -> tuple[str, str | None]:
    """(mapper file, selection JSON or None) of the store slot holding ``digest`` (old ``<pair>/manifest.json`` rows;
    the selection whose ``selected_digest`` is it)."""
    for store in stores:
        man_rel = f"{store}/{old_pair}/manifest.json"
        if not ctx.legacy.exists(man_rel):
            continue
        rows = read_json(ctx.legacy.file(man_rel))
        for row in rows if isinstance(rows, list) else []:
            if row.get("digest") != digest:
                continue
            sel = None
            for rel in ctx.legacy.glob(f"{store}/{old_pair}/selection-*.json"):
                if not rel.endswith((".config.json", ".progress.json")) and \
                        (read_json(ctx.legacy.file(rel)) or {}).get("selected_digest") == digest:  # type: ignore[union-attr]
                    sel = rel
            return f"{store}/{old_pair}/{Path(row['path']).name}", sel
    raise FileNotFoundError(f"no mapper with digest {digest[:12]} in stores {list(stores)} for {old_pair}")


def _pair_eval_ids(ctx: Context, pair: PairConfig) -> list[str]:
    from kvt.analysis.plot import pair_evals

    return [e for e, _n in pair_evals(pair, ctx.evals)]


def _mirror_reason(ctx: Context, study: Study, bench: str, a: str, b: str) -> list[Path]:
    """Mirror the reason dirs old discovery reads for (bench, a, b); returns the local roots."""
    for r in study.reason:
        ctx.legacy.dir(f"{r}/{bench}/{a}-to-{b}", "*.jsonl")
        for m in dict.fromkeys((a, b)):
            ctx.legacy.dir(f"{r}/{bench}/native/{m}", "*.jsonl")
    return [ctx.legacy.local_root() / r for r in study.reason]


def discover(ctx: Context, study: Study, bench: str, a: str, b: str, budget: int | None) -> dict[str, L.ArmFiles]:
    """Old discovery's picks over the study's reason roots (once per bench, models and budget: every arm reads it)."""
    k = (study.reason, bench, a, b, int(budget or 0))
    if k not in ctx.found:
        ctx.found[k] = L.discover(_mirror_reason(ctx, study, bench, a, b), bench, a, b, first_max_new=k[-1])
    return ctx.found[k]


def row_digests(ctx: Context, study: Study, pair: PairConfig, src: MapSource) -> set[str]:
    """The mapper digests the plotted legacy rows of this map carry (reason settings)."""
    found: set[str] = set()
    a, b = ctx.manifest.old_name(pair.source), ctx.manifest.old_name(pair.receiver)
    for eid in _pair_eval_ids(ctx, pair) if src.cfg_on else ():
        spec = ctx.evals.evals[eid]
        if spec.mode != "generate" or eid not in ctx.manifest.benches:
            continue
        bench = ctx.manifest.benches[eid]
        picked = discover(ctx, study, bench, a, b, spec.budget_first).get(f"A->B@{src.cfg_on}")
        if picked is not None and picked.first_settings.get("mapper_digest"):
            found.add(str(picked.first_settings["mapper_digest"]))
    return found


def identity_with(model: ModelSpec, overrides: Mapping[str, Any]) -> dict[str, object]:
    ident = model.identity()
    bad = set(overrides) - set(ident)
    if bad:
        raise MigrationError(f"trained identity overrides {sorted(bad)} are not identity fields")
    return {**ident, **{k: list(v) if isinstance(v, tuple) else v for k, v in overrides.items()}}


def map_notes(ctx: Context, pair: PairConfig, name: str, src: MapSource) -> list[str]:
    """Every way the legacy map's recipe differs from the clean code (its LEGACY.md)."""
    notes = list(MAP_NOTES)
    s2 = pair.maps[name].method.stage2
    if s2 is not None and isinstance(s2.data, SelfStudyData):
        notes.append(SELFSTUDY_NOTE)
    if src.answers is not None:
        notes += ctx.digests["answers"].get(src.answers, {}).get("notes", [])
    for side, ov in src.trained.items():
        notes.append(f"filed under the {side} identity it was trained with: {keys.canonical_json(ov)}")
    return notes + list(src.notes)


def _one_map(ctx: Context, study: Study, pair: PairConfig, name: str, src: MapSource) -> dict[str, Any]:
    if name not in pair.maps:
        raise MigrationError(f"{pair.name} has no map {name!r} in its config")
    entry = pair.maps[name]
    if entry.legacy_run_key not in (None, src.id):
        raise MigrationError(f"{pair.name}/{name}: config legacy_run_key {entry.legacy_run_key} != manifest {src.id}")
    digests = row_digests(ctx, study, pair, src)
    file_rel, selection = src.file, src.record
    if file_rel is None:
        if not digests:
            raise FileNotFoundError(f"no plotted rows of {src.cfg_on} (the map was never evaluated)")
        if len(digests) != 1:
            raise MigrationError(f"rows of {src.cfg_on} carry {len(digests)} mapper digests: {sorted(digests)}")
        file_rel, sel = find_in_store(ctx, src.store, ctx.manifest.old_pair(pair.source, pair.receiver),
                                      next(iter(digests)))
        selection = selection or sel
    if ctx.action == "plan":
        if not ctx.legacy.exists(file_rel):
            raise FileNotFoundError(file_rel)
        return {"legacy": file_rel, "selection": selection}
    legacy = L.read_map(ctx.legacy.file(file_rel))
    legacy_digest = legacy.digest()
    if digests and digests != {legacy_digest}:
        raise MigrationError(f"{file_rel}: digest {legacy_digest[:12]} != the plotted rows' {sorted(digests)}")
    rcvm = ctx.models[pair.receiver]
    spec = ctx.resolver.cache_spec(rcvm)
    notes = map_notes(ctx, pair, name, src)
    slotmap = M.convert(legacy, source=identity_with(ctx.models[pair.source], src.trained.get("source", {})),
                        receiver=identity_with(rcvm, src.trained.get("receiver", {})), n_target_layers=spec.n_layers,
                        widths={s.name: s.width for s in spec.slots},
                        meta={"legacy_run_key": src.id, "map_name": name, "legacy_digest": legacy_digest},
                        notes=notes)
    check = M.verify_apply(legacy, slotmap)
    if not check.ok:
        raise MigrationError(f"converted apply differs from the old apply: {dict(check.rel)}")
    digest = slotmap.digest()
    out_dir = Path(ctx.out_root) / paths.legacy_map_rel(pair.name, src.id)
    ctx.digests["maps"].setdefault(pair.name, {})[name] = {"key": src.id, "digest": digest,
                                                           "legacy_digest": legacy_digest, "legacy": file_rel}
    out = {"key": src.id, "digest": digest, "legacy_digest": legacy_digest, "apply_rel": dict(check.rel),
           "legacy": file_rel}
    if ctx.writes:
        if (out_dir / "record.json").exists():
            stored = read_json(out_dir / "record.json")
            if not isinstance(stored, dict) or stored.get("digest") != digest:
                raise MigrationError(f"{out_dir}: holds another map")
            return {**out, "note": "already migrated"}
        sel_json = read_json(ctx.legacy.file(selection)) if selection else None
        ans = ctx.digests["answers"].get(src.answers, {}).get("answers_key") if src.answers else None
        record = M.map_record(legacy_run_key=src.id, slotmap=slotmap, pair=pair.name, map_name=name, entry=entry,
                              answers_key=ans, legacy=legacy, legacy_path=file_rel,
                              selection=sel_json if isinstance(sel_json, dict) else None, notes=notes)
        M.write_map(out_dir, slotmap, record)
    elif ctx.action == "verify":
        from kvt.maps.artifact import SlotMap

        stored = SlotMap.load(out_dir / "map.safetensors")
        if stored.digest() != digest or not M.verify_apply(legacy, stored).ok:
            raise MigrationError(f"{out_dir}: the stored map differs from the converted legacy map")
    return out


# ------------------------------------------------------------------------------------------------- stats
def _one_stats(ctx: Context, s: Any) -> dict[str, Any]:
    pair = ctx.pair(s.pair)
    hits = ctx.legacy.glob(s.state_dir)
    if len(hits) != 1:
        raise FileNotFoundError(f"{s.state_dir}: {len(hits)} matching legacy moment dirs")
    if ctx.action == "plan":
        return {"legacy": hits[0]}
    from kvt.models.registry import adapter_class
    from kvt.stats.moments import load_moments, moments_key

    tensors, entry = L.read_glm_moments(ctx.legacy.dir(hits[0]))
    srcm, rcvm = ctx.models[pair.source], ctx.models[pair.receiver]
    src_cache, tgt_cache = ctx.resolver.cache_spec(srcm), ctx.resolver.cache_spec(rcvm)
    docs = pair.maps[s.map].method.stage1.docs
    m, _groups = S.convert(tensors, entry, route=routing(srcm.adapter, rcvm.adapter, src_cache, tgt_cache),
                           src_cache=src_cache, tgt_cache=tgt_cache,
                           docs_sha=s.docs_sha or ctx.resolver.docs_sha(pair, s.map, ctx.models), stride=docs.stride)
    kw = {"source": srcm, "receiver": rcvm, "context_len": docs.context_len, "rules": ctx.rules,
          "slot_schemes": {"source": adapter_class(srcm.adapter).SLOT_SCHEME,
                           "receiver": adapter_class(rcvm.adapter).SLOT_SCHEME}}
    key = moments_key(m, **kw)  # type: ignore[arg-type]
    out_dir = Path(ctx.out_root) / paths.stats_rel(pair.name, key)
    if ctx.writes and not (out_dir / "record.json").exists():
        S.write(out_dir, m, tgt_cache=tgt_cache, legacy_path=hits[0], legacy_entry=entry, **kw)  # type: ignore[arg-type]
    elif ctx.action == "verify":
        got = load_moments(out_dir / "moments.safetensors")
        if any(not bool((got.groups[g].G == gm.G).all()) or got.groups[g].n != gm.n for g, gm in m.groups.items()):
            raise MigrationError(f"{out_dir}: stored moments differ from the converted legacy moments")
    return {"stats_key": key, "legacy": hits[0], "n_docs": m.n_docs}


# ------------------------------------------------------------------------------------------------- traces
def task_targets(pair: PairConfig) -> dict[str, str]:
    """eval id -> why it is needed, for every task-split target of the pair: traces evals of trace-stage-2 maps and
    lora_kl controls, and the target evals of non-gold SFT controls."""
    out: dict[str, str] = {}
    for name, e in pair.maps.items():
        s2 = e.method.stage2
        if s2 is not None and isinstance(s2.data, TraceData):
            out.setdefault(s2.data.traces_eval, f"map:{name}")
    for name, ce in pair.controls.items():
        c = ce.control
        if isinstance(c, LoraKLControl):
            out.setdefault(c.data.traces_eval, f"control:{name}")
        elif c.target != "gold" and c.target_eval is not None:
            out.setdefault(c.target_eval, f"control:{name}")
    return out


def legacy_task_files(ctx: Context, study: Study, pair: PairConfig, eid: str, which: ItemSet) -> tuple[Path, Path | None]:
    """(first-pass file, retry file) of a task-split target (module doc of :mod:`kvt.migrate.results`)."""
    spec = ctx.evals.evals[eid]
    override = study.traces.get(eid, {})
    if which in override:
        return ctx.legacy.file(override[which]), None
    _version, task = ctx.resolver.bench(spec.bench)
    if task is None:
        raise MigrationError(f"{eid}: bench {spec.bench} has no task splits")
    a, b = ctx.manifest.old_name(pair.source), ctx.manifest.old_name(pair.receiver)
    bench_split = f"{task}_task_{which.removeprefix('task_')}"
    if spec.mode == "traces":
        return L.trace_file(_mirror_reason(ctx, study, bench_split, a, b), bench_split, b, int(spec.budget_first or 0)), None
    picked = discover(ctx, study, bench_split, a, b, spec.budget_first).get("B")
    if picked is None:
        raise FileNotFoundError(f"no {b} seed-0 first pass at {spec.budget_first} on {bench_split}")
    return picked.first, picked.retry


def _one_trace(ctx: Context, study: Study, pair: PairConfig, eid: str, which: ItemSet) -> dict[str, Any]:
    first, retry = legacy_task_files(ctx, study, pair, eid, which)
    out = {"first": str(first), "retry": str(retry) if retry else None}
    if ctx.action == "plan":
        return {**out, "result_key": task_target(ctx, pair, eid, which, items=False).key(ctx.models)}
    t = task_target(ctx, pair, eid, which, items=True)
    tok = ctx.resolver.tokenizer(ctx.models[pair.receiver])
    from kvt.models.chat import encode

    conv = R.convert_generated(t, first, retry, rule=R.ServedRule(revision=ctx.models[pair.receiver].revision),
                               retok=lambda text: encode(tok, text))
    if t.spec.mode == "traces":
        conv.rows = [r for r in conv.rows if r.pass_ == "first"]
    return {**out, "result_key": t.key(ctx.models), **conv.report, **_store_rows(ctx, t, conv)}


def _store_rows(ctx: Context, t: R.EvalTarget, conv: R.Converted) -> dict[str, Any]:
    """apply: write the rows; verify: the stored file holds exactly them."""
    if ctx.writes:
        path, conflicts = R.write_rows(t, conv, ctx.models, root=ctx.out_root)
        return {"path": str(path), "conflicts": conflicts}
    if ctx.action == "verify":
        from kvt.analysis.results import read_result

        head, rows = read_result(t.base(ctx.models, ctx.out_root))
        if head.get("result_key") != t.key(ctx.models) or set(rows) != {r.rid for r in conv.rows}:
            raise MigrationError(f"{t.spec.id}/{t.arm.label}: {len(rows)} stored rows, {len(conv.rows)} legacy rows")
    return {}


# ------------------------------------------------------------------------------------------------- controls
def control_data_key(ctx: Context, pair: PairConfig, name: str, cfg: LoraKLControl | SftControl,
                     pinned: str | None) -> str:
    if pinned is not None:
        return pinned
    if isinstance(cfg, LoraKLControl):
        return split_keys(ctx, pair, cfg.data.traces_eval)
    if cfg.target == "gold" or cfg.target_eval is None:
        raise MigrationError(f"{pair.name} control {name}: pin the gold-target data key (controls.<name>.data_key)")
    return split_keys(ctx, pair, cfg.target_eval)


def _one_control(ctx: Context, pair: PairConfig, name: str, src: Any) -> dict[str, Any]:
    if name not in pair.controls:
        raise MigrationError(f"{pair.name} has no control {name!r} in its config")
    cfg = pair.controls[name].control
    lora = isinstance(cfg, LoraKLControl)
    if lora != (src.lora is not None):
        raise MigrationError(f"{name}: a {cfg.kind} control needs a legacy {'lora' if lora else 'sft'} entry")
    legacy_rel = f"{src.lora}.lora.json" if lora else src.sft
    if ctx.action == "plan":
        if not ctx.legacy.exists(legacy_rel):
            raise FileNotFoundError(legacy_rel)
        return {"legacy": legacy_rel}
    srcm, rcvm = ctx.models[pair.source], ctx.models[pair.receiver]
    data_key = control_data_key(ctx, pair, name, cfg, src.data_key)
    ckey = keys.control_key(control=cfg, model=srcm, receiver=rcvm, data_key=data_key, rules=ctx.rules)
    notes = list(src.notes)
    if lora:
        st_rel = f"{src.lora}.lora.safetensors"
        tensors, rec = C.convert_lora(cfg, weights=ctx.legacy.file(st_rel) if ctx.legacy.exists(st_rel) else None,
                                      record=ctx.legacy.file(legacy_rel))
    else:
        tensors, rec, extra = C.convert_sft(cfg, ckpt_dir=ctx.legacy.dir(src.sft))  # type: ignore[arg-type]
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

        _structure, stored, out["digest"] = load_control(out_dir)
        if set(stored) != set(tensors) or any(not bool((stored[k] == tensors[k]).all()) for k in tensors):
            raise MigrationError(f"{out_dir}: stored tensors differ from the legacy checkpoint")
    return out


# ------------------------------------------------------------------------------------------------- results
@dataclass(frozen=True)
class ResultJob:
    """One (pair, eval, arm) to migrate: the target (no items yet) and where its legacy rows are."""

    pair: str
    target: R.EvalTarget
    reason: tuple[Path, Path | None] | None       # (first, retry)
    cache: Mapping[str, Mapping[str, Any]] | None
    detail: Mapping[str, Any]


def artifacts(ctx: Context, pair: PairConfig) -> tuple[dict[str, Any], dict[str, Any]]:
    """The migrated maps / controls of a pair as ``kvt.evals.arms.ArtifactRef`` (from ``map_digests.json``)."""
    from kvt.evals.arms import ArtifactRef

    maps = {n: ArtifactRef(key=v["key"], digest=v["digest"]) for n, v in ctx.digests["maps"].get(pair.name, {}).items()}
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
    for text in p.arms:
        ref = ArmRef.parse(text)
        entries = p.maps if ref.kind == "map" else p.controls if ref.kind == "control" else None
        if entries is None or any(ref.matches(n) for n in entries):
            keep.append(text)
    return resolve_arms(replace(p, arms=tuple(keep)), spec, maps=maps, controls=ctrls, endpoints=ctx.endpoints,
                        evals=ctx.evals)


def legacy_arm(ctx: Context, study: Study, pair: PairConfig, arm: ArmId) -> tuple[str, str, str]:
    """(old a_model, old b_model, old arm label) that old discovery uses for ``arm``."""
    a, b = ctx.manifest.old_name(pair.source), ctx.manifest.old_name(pair.receiver)
    name = arm.label.split(":", 1)[1]
    if arm.kind in ("native", "qonly"):
        q = "q" if arm.kind == "qonly" else ""
        if arm.model == pair.receiver:
            return a, b, "B" + q
        if arm.model == pair.source:
            return a, b, "A" + q
        return ctx.manifest.old_name(arm.model), b, "A" + q   # an extra native (old --extra-native X: pair X-B)
    cfg = study.maps[name].cfg_on if arm.kind == "mapped" and name in study.maps else None
    cfg = f"A->B@{cfg}" if cfg else (study.controls[name].cfg if name in study.controls else None)
    if cfg is None:
        raise MigrationError(f"{arm.label}: no legacy arm cfg in the manifest")
    return a, b, cfg


def choice_rows(ctx: Context, study: Study, pair: PairConfig, spec: EvalSpec, arm: ArmId) -> tuple[str, dict[str, Any]]:
    """(legacy cache file, selected rows) of a choice eval's arm (old ``analysis.qa_rows``: cache bench key
    ``<base>[_qonly][_abcd]<suffix>``; natives by model id, maps by arm label + the map's legacy digest)."""
    base = ctx.manifest.benches.get(spec.id)
    if base is None:
        raise MigrationError(f"{spec.id}: no old bench name in [benches]")
    split = spec.split == "ctx"
    key = base + ("_qonly" if arm.kind == "qonly" else "") + ("_abcd" if split else "") + study.choice_suffix
    if arm.kind in ("native", "qonly"):
        rel = [f"{r}/native/{ctx.manifest.old_name(arm.model).replace('/', '_')}/{key}.json" for r in study.cache]
        want = L.cache_want(key, split, arm="native", model_id=ctx.models[arm.model].hf_id)
    elif arm.kind == "mapped":
        name = arm.label.split(":", 1)[1]
        cfg = study.maps[name].cfg_off if name in study.maps else None
        if cfg is None:
            raise MigrationError(f"{arm.label}: no legacy cfg_off in the manifest")
        rel = [f"{r}/transfer/{ctx.manifest.old_pair(pair.source, pair.receiver)}/{key}.json" for r in study.cache]
        want = L.cache_want(key, split, arm=("A->B(ctx)" if split else "A->B") + f"@{cfg}",
                            mapper_digest=ctx.digests["maps"][pair.name][name]["legacy_digest"])
    else:
        raise MigrationError(f"{spec.id}: control arms have no choice rows")
    for r in rel:
        if ctx.legacy.exists(r):
            rows = L.cache_rows(ctx.legacy.file(r), want)
            if rows:
                return r, rows
    raise FileNotFoundError(f"no cache rows for {arm.label} on {spec.id} in {rel}")


def _result_job(ctx: Context, study: Study, pair: PairConfig, spec: EvalSpec, arm: ArmId) -> ResultJob:
    version, _task = ctx.resolver.bench(spec.bench)
    t = R.EvalTarget(spec=spec, items_set="eval", items=(), bench_version=version, arm=arm, rules=ctx.rules)
    if spec.mode == "choice":
        rel, rows = choice_rows(ctx, study, pair, spec, arm)
        return ResultJob(pair=pair.name, target=t, reason=None, cache=rows, detail={"legacy": rel})
    bench = ctx.manifest.benches.get(spec.id)
    if bench is None:
        raise MigrationError(f"{spec.id}: no old bench name in [benches]")
    oa, ob, old_arm = legacy_arm(ctx, study, pair, arm)
    picked = discover(ctx, study, bench, oa, ob, spec.budget_first).get(old_arm)
    if picked is None:
        raise FileNotFoundError(f"no legacy {old_arm} first pass at {spec.budget_first} for {bench} ({oa}-to-{ob})")
    if arm.kind == "mapped" and picked.first_settings.get("mapper_digest") != \
            ctx.digests["maps"][pair.name][arm.label.split(":", 1)[1]]["legacy_digest"]:
        raise MigrationError(f"{picked.first}: mapper digest differs from the migrated map's legacy digest")
    if "api" in picked.first_settings:   # the backend that served the file, not the pair's current pin
        conv = R.convert_generated(t, picked.first, picked.retry, rule=_served_rule(ctx, arm), retok=None,
                                   declared_legacy=pair.backends.legacy.get(f"native:{arm.model}"))
        t = replace(t, backend_identity=conv.report["backend"])  # type: ignore[arg-type]
    return ResultJob(pair=pair.name, target=t, reason=(picked.first, picked.retry), cache=None,
                     detail={"first": str(picked.first), "retry": str(picked.retry) if picked.retry else None,
                             "losers": list(picked.losers), "mtime_ties": list(picked.ties)})


def _served_rule(ctx: Context, arm: ArmId) -> R.ServedRule:
    return R.ServedRule(revision=ctx.models[arm.model].revision, endpoints=ctx.endpoints, model=arm.model)


def _convert_job(ctx: Context, job: ResultJob) -> tuple[R.EvalTarget, R.Converted]:
    t = replace(job.target, items=ctx.resolver.items(job.target.spec, "eval", ctx.rules))
    if job.cache is not None:
        return t, R.convert_choice(t, job.cache, source=str(job.detail["legacy"]))
    first, retry = job.reason  # type: ignore[misc]
    return t, R.convert_generated(t, first, retry, rule=_served_rule(ctx, t.arm), retok=None,
                                  declared_legacy=ctx.pair(job.pair).backends.legacy.get(f"native:{t.arm.model}"))


def _one_result(ctx: Context, job: ResultJob) -> dict[str, Any]:
    out = {"result_key": job.target.key(ctx.models), **dict(job.detail)}
    if ctx.action == "plan":
        return out
    t, conv = _convert_job(ctx, job)
    return {**out, **conv.report, **_store_rows(ctx, t, conv)}


def _one_scores(ctx: Context, job: ResultJob) -> dict[str, Any]:
    spec = job.target.spec
    if spec.scorer is None:
        return {"detail": "no scorer"}
    if ctx.action == "plan":
        return {"scorer": spec.scorer}
    t, conv = _convert_job(ctx, job)
    base = t.base(ctx.models, ctx.out_root)
    if spec.scorer == "letter":   # the old readers re-parsed letters at read time; so does the new letter scorer
        if not ctx.writes:
            return {"scorer": "letter", "detail": "re-scored by the letter scorer on apply"}
        from kvt.scoring.score import score_result

        summ = score_result(spec, base, items={it.id: it for it in t.items}, rules=ctx.rules)
        return {"scorer": summ.scorer, "rows": summ.rows}
    lock = ctx.manifest.scorer_locks.get(spec.scorer)
    ls = R.legacy_scorer(spec.scorer, lock=lock)
    files = {p: f for p, f in zip(("first", "retry"), job.reason or (), strict=False) if f is not None}
    for f in files.values():   # mirror the score files next to their mirrored result files
        rule_path = ls.rule.path(f)
        if ctx.legacy.mirror is not None:
            rel = rule_path.relative_to(ctx.legacy.local_root()).as_posix()
            if ctx.legacy.exists(rel):
                ctx.legacy.file(rel)
    rows, counts = R.convert_scores(conv.rows, files, ls)
    out = {"scorer": spec.scorer, "harness_lock": lock, **counts}
    if ctx.writes and rows:
        out["path"] = str(R.write_scores(base, t.key(ctx.models), ls, rows, ctx.rules))
    return out


def do_results(ctx: Context, *, scores: bool) -> None:
    """One report entry per (pair, eval, arm) the pair resolves over the migrated maps / controls."""
    kind, one = ("scores", _one_scores) if scores else ("results", _one_result)
    for study in ctx.manifest.studies:
        pair = ctx.pair(study.pair)
        maps, ctrls = artifacts(ctx, pair)
        for eid in _pair_eval_ids(ctx, pair):
            spec = ctx.evals.evals[eid]
            try:
                arms = pair_arms(ctx, pair, spec, maps, ctrls)
            except Exception as e:  # noqa: BLE001 - reported, the walk continues
                ctx.report(kind, name=f"{pair.name}/{eid}", status="error", detail=f"{type(e).__name__}: {e}")
                continue
            for arm in arms:
                _guard(ctx, kind, f"{pair.name}/{eid}/{arm.label}",
                       lambda s=study, p=pair, e=spec, a=arm: one(ctx, _result_job(ctx, s, p, e, a)))


# ------------------------------------------------------------------------------------------------- spot-check
def _one_spot(ctx: Context, s: Any) -> dict[str, Any]:
    """The arm's bar on the migrated tree (new reader, first ``n`` items) vs the plotted number of record."""
    from kvt.analysis.results import item_list_of, values

    pair, spec = ctx.pair(s.pair), ctx.evals.evals[s.eval]
    arm = next((a for a in pair_arms(ctx, pair, spec, *artifacts(ctx, pair)) if a.label == s.arm), None)
    if arm is None:
        raise MigrationError(f"{s.pair}: arm {s.arm} is not migrated for {s.eval}")
    wanted = item_list_of(ctx.resolver.items(spec, "eval", ctx.rules)).prefix(s.n)
    v = values(spec, arm, wanted=wanted, models=ctx.models, rules=ctx.rules,
               bench_version=ctx.resolver.bench(spec.bench)[0], root=ctx.out_root)
    mean = sum(v.values.values()) / len(v.values) if v.values else None
    out = {"want": s.mean, "got": mean, "n": len(v.values), "want_n": s.n, "source": s.source}
    if mean is None or len(v.values) != s.n or abs(mean - s.mean) > ctx.manifest.spot_tol:
        raise MigrationError(f"spot-check failed: {out}")
    return out


# ------------------------------------------------------------------------------------------------- entry
def _per_study(kind: str, fn: Callable[[Context, Study, PairConfig, str, Any], dict[str, Any]],
               items: Callable[[Study], Mapping[str, Any]]) -> Callable[[Context], None]:
    def step(ctx: Context) -> None:
        for study in ctx.manifest.studies:
            pair = ctx.pair(study.pair)
            for name, src in items(study).items():
                _guard(ctx, kind, f"{pair.name}/{name}", lambda s=study, p=pair, n=name, x=src: fn(ctx, s, p, n, x))
    return step


def _traces(ctx: Context) -> None:
    for study in ctx.manifest.studies:
        pair = ctx.pair(study.pair)
        for eid, why in sorted(task_targets(pair).items()):
            for which in TRACE_SPLITS:
                _guard(ctx, "traces", f"{pair.name}/{eid}/{which}", lambda s=study, p=pair, e=eid, w=which, y=why:
                       {"for": y, **_one_trace(ctx, s, p, e, w)})


def _each(kind: str, entries: Callable[[Manifest], Iterable[Any]], name: Callable[[Any], str],
          fn: Callable[[Context, Any], dict[str, Any]]) -> Callable[[Context], None]:
    def step(ctx: Context) -> None:
        for x in entries(ctx.manifest):
            _guard(ctx, kind, name(x), lambda x=x: fn(ctx, x))
    return step


SPOT = _each("spot", lambda m: m.spots, lambda s: f"{s.pair}/{s.eval}/{s.arm}", _one_spot)
STEPS: dict[str, Callable[[Context], None]] = {
    "data": _each("data", lambda m: m.prompt_sets, lambda p: p.name, _one_prompt_set),
    "answers": _each("answers", lambda m: m.answers, lambda a: a.name, _one_answers),
    "maps": _per_study("maps", _one_map, lambda s: s.maps),
    "stats": _each("stats", lambda m: m.stats, lambda s: f"{s.pair}/{s.map}", _one_stats),
    "traces": _traces,
    "controls": _per_study("controls", lambda ctx, _s, p, n, x: _one_control(ctx, p, n, x), lambda s: s.controls),
    "results": lambda ctx: do_results(ctx, scores=False),
    "scores": lambda ctx: do_results(ctx, scores=True),
}


def run(action: str, only: Sequence[str] | None, *, manifest: Manifest | None = None, resolver: Resolver | None = None,
        out_root: Path | None = None, mirror: Path | None | bool = True, configs: Path | None = None) -> dict[str, Any]:
    """Run ``action`` over ``only`` kinds (default all, in dependency order; ``spot`` ignores them); returns {kind:
    [report entries]} and writes ``migration/<action>-<kind>.json``. ``mirror`` True = ``<hot>/_hot/legacy``; a path;
    or False/None = read the legacy root in place."""
    if action not in ACTIONS:
        raise ValueError(f"action must be one of {ACTIONS}")
    unknown = sorted(set(only or ()) - set(KINDS))
    if unknown:
        raise ValueError(f"unknown kinds {unknown} (known: {list(KINDS)})")
    man = manifest or load_manifest()
    mirror_dir = paths.hot_only() / "legacy" if mirror is True else (Path(mirror) if mirror else None)
    ctx = Context(manifest=man, legacy=LegacyFiles(man.legacy_root, mirror_dir),
                  out_root=Path(out_root) if out_root is not None else paths.hot_root(),
                  resolver=resolver or PodResolver(), action=action, configs=configs)
    ctx.load_digests()
    steps = {"spot": SPOT} if action == "spot" else {k: STEPS[k] for k in KINDS if only is None or k in only}
    for k, step in steps.items():
        step(ctx)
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
