"""The migration manifest (``kvt/migrate/legacy.toml``): WHICH legacy artifacts back the plots of record and where they
live, relative to the read-only legacy root. Everything else (keys, layouts, recipes) comes from ``configs/``.

Sections:

* ``legacy_root`` (absolute; the old ``/workspace/lambda_OT/kvt``) and ``[models]`` (new model name -> old registry
  name, e.g. ``qwen3-8b = "8B"``: old result dirs, pair strings and policy store keys use the old names).
* ``[benches]``: new eval id -> the old bench name of its result files (``quality_think = "quality_d50q10_think"``;
  choice evals: the cache bench base, ``<base>_abcd`` for letter-format long QA, + the study's ``choice_suffix``).
* ``[[studies]]`` (one per pair): ``reason`` / ``cache`` roots (searched as one union, like the old pods' overlaid
  roots), ``choice_suffix`` (Mistral ``_bos``), ``[studies.maps.<name>]`` (``file`` | ``store`` + the legacy arm cfgs
  ``cfg_on`` / ``cfg_off`` whose rows the plot read, ``answers`` = the answer set the recipe names, ``docs_sha`` /
  ``record`` / ``legacy_run_hash`` / ``trained`` identity overrides, ``notes``) and ``[studies.controls.<name>]``
  (``lora`` = ``<root>/<name>`` of an old ``.lora.{safetensors,json}`` pair, ``sft`` = an old sft_small checkpoint dir,
  ``data_key`` override, ``cfg`` = the legacy arm ``A@lora:<name>`` / ``A@sft:<name>``), ``[studies.traces.<eval>]``
  (explicit legacy trace files per split, e.g. the ``policy_answers/<M>/task-zebralogic`` copies).
* ``[[answers]]``: one answer set each (``format`` ``policy_store`` | ``glm_contract``, ``path``, the receiver, the
  prompt set, the pair + map whose recipe names it, ``served``).
* ``[scorer_locks]``: scorer -> the harness lock its plotted legacy score rows are filed under (BCB / MATH-500: the
  old ``+env-<hash>`` key suffix; a scorer without an entry gets none).
* ``[[stats]]``: legacy moments dirs (``state_dir``, a glob that must match exactly one dir) with the pair + map whose
  stage-1 doc set keys them.
* ``[[plots]]``: the plots of record of the bitwise gate (:class:`PlotOfRecord`).
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_MANIFEST = Path(__file__).with_name("legacy.toml")


class ManifestError(ValueError):
    """The migration manifest is malformed."""


def _need(d: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in d:
        raise ManifestError(f"{where}: missing {key!r}")
    return d[key]


def _strs(v: Any, where: str) -> tuple[str, ...]:
    if isinstance(v, str):
        return (v,)
    if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
        raise ManifestError(f"{where}: expected a string or a list of strings")
    return tuple(v)


def _check_keys(d: Mapping[str, Any], allowed: set[str], where: str) -> None:
    bad = sorted(set(d) - allowed)
    if bad:
        raise ManifestError(f"{where}: unknown key(s) {bad}")


@dataclass(frozen=True)
class MapSource:
    file: str | None                    # explicit legacy mapper file
    store: tuple[str, ...]              # mapper stores searched by digest (<store>/<old pair>/manifest.json)
    record: str | None                  # legacy selection / record JSON (kept in the new record)
    cfg_on: str | None                  # legacy reason arm cfg ("rc-..." | "file:<name>")
    cfg_off: str | None                 # legacy evaluate-benchmark arm cfg
    answers: str | None                 # [[answers]] name the recipe trains on
    docs_sha: str | None                # pinned stage-1 doc-set sha (else the resolver computes it)
    legacy_run_hash: str | None
    trained: Mapping[str, Mapping[str, Any]]   # "source" / "receiver" -> identity field overrides (legacy_run_key maps)
    notes: tuple[str, ...]


@dataclass(frozen=True)
class ControlSource:
    lora: str | None
    sft: str | None
    cfg: str | None
    data_key: str | None
    notes: tuple[str, ...]


@dataclass(frozen=True)
class TraceSource:
    files: Mapping[str, str]            # "task_train" / "task_val" -> legacy result file


@dataclass(frozen=True)
class Study:
    pair: str
    reason: tuple[str, ...]
    cache: tuple[str, ...]
    choice_suffix: str
    maps: Mapping[str, MapSource]
    controls: Mapping[str, ControlSource]
    traces: Mapping[str, TraceSource]


@dataclass(frozen=True)
class AnswerSource:
    name: str
    format: str                         # policy_store | glm_contract
    path: str
    receiver: str
    prompt_set: str
    pair: str
    map: str
    served: Mapping[str, str]


@dataclass(frozen=True)
class StatsSource:
    pair: str
    map: str
    state_dir: str


@dataclass(frozen=True)
class PlotOfRecord:
    """One plot of record for the bitwise gate: the OLD command (``tool`` in ``~/kvt_ref/tools``, ``argv``, the old
    ``KVT_*`` roots in ``env``; ``{mirror}``, ``{tmp}`` and ``{overlay:<name>}`` are substituted) and the NEW plot
    (``kind`` pair | ladder, ``pair`` or ``source`` + ``receivers`` + ``map``, the job's ``maps`` / ``controls``);
    ``arms`` = old row arm -> new bar arm label, ``groups`` = old ``<regime>/<bench>`` -> eval id where [benches] does
    not decide it. ``overlay`` = name -> legacy roots merged (first root wins) into one directory of links to their
    mirrored files, as the old pods assembled one local root from several study dirs; ``fetch`` = extra legacy files
    (globs) the old command reads besides result files (selection JSONs, run-config records)."""

    name: str
    tool: str
    argv: tuple[str, ...]
    env: Mapping[str, str]
    kind: str
    pair: str | None
    source: str | None
    receivers: tuple[str, ...]
    map: str | None
    maps: tuple[str, ...]
    controls: tuple[str, ...]
    arms: Mapping[str, str]
    groups: Mapping[str, str]
    overlay: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    fetch: tuple[str, ...] = ()


@dataclass(frozen=True)
class Manifest:
    legacy_root: Path
    models: Mapping[str, str]
    benches: Mapping[str, str]
    studies: tuple[Study, ...]
    answers: tuple[AnswerSource, ...]
    stats: tuple[StatsSource, ...]
    scorer_locks: Mapping[str, str] = field(default_factory=dict)
    plots: tuple[PlotOfRecord, ...] = ()
    path: Path | None = None

    def old_name(self, model: str) -> str:
        if model not in self.models:
            raise ManifestError(f"[models] has no old name for {model!r}")
        return self.models[model]

    def old_pair(self, source: str, receiver: str) -> str:
        return f"{self.old_name(source)}-to-{self.old_name(receiver)}"

    def study(self, pair: str) -> Study | None:
        return next((s for s in self.studies if s.pair == pair), None)

    def answer_set(self, name: str) -> AnswerSource:
        for a in self.answers:
            if a.name == name:
                return a
        raise ManifestError(f"no [[answers]] named {name!r}")


def _map(d: Mapping[str, Any], where: str) -> MapSource:
    _check_keys(d, {"file", "store", "record", "cfg_on", "cfg_off", "answers", "docs_sha", "legacy_run_hash",
                    "trained", "notes"}, where)
    if ("file" in d) == ("store" in d):
        raise ManifestError(f"{where}: give exactly one of file / store")
    trained = d.get("trained", {})
    if not isinstance(trained, Mapping) or not set(trained) <= {"source", "receiver"}:
        raise ManifestError(f"{where}: trained = {{source = {{...}}, receiver = {{...}}}}")
    return MapSource(file=d.get("file"), store=_strs(d["store"], where) if "store" in d else (),
                     record=d.get("record"), cfg_on=d.get("cfg_on"), cfg_off=d.get("cfg_off"),
                     answers=d.get("answers"), docs_sha=d.get("docs_sha"), legacy_run_hash=d.get("legacy_run_hash"),
                     trained={k: dict(v) for k, v in trained.items()}, notes=_strs(d.get("notes", []), where))


def _control(d: Mapping[str, Any], where: str) -> ControlSource:
    _check_keys(d, {"lora", "sft", "cfg", "data_key", "notes"}, where)
    if ("lora" in d) == ("sft" in d):
        raise ManifestError(f"{where}: give exactly one of lora / sft")
    return ControlSource(lora=d.get("lora"), sft=d.get("sft"), cfg=d.get("cfg"), data_key=d.get("data_key"),
                         notes=_strs(d.get("notes", []), where))


def _study(d: Mapping[str, Any], i: int) -> Study:
    where = f"studies[{i}]"
    _check_keys(d, {"pair", "reason", "cache", "choice_suffix", "maps", "controls", "traces"}, where)
    traces = {}
    for e, t in (d.get("traces") or {}).items():
        if not isinstance(t, Mapping) or not set(t) <= {"task_train", "task_val"}:
            raise ManifestError(f"{where}.traces.{e}: task_train / task_val files")
        traces[e] = TraceSource(files=dict(t))
    return Study(pair=_need(d, "pair", where), reason=_strs(d.get("reason", []), where),
                 cache=_strs(d.get("cache", []), where), choice_suffix=str(d.get("choice_suffix", "")),
                 maps={k: _map(v, f"{where}.maps.{k}") for k, v in (d.get("maps") or {}).items()},
                 controls={k: _control(v, f"{where}.controls.{k}") for k, v in (d.get("controls") or {}).items()},
                 traces=traces)


def load_manifest(path: Path | None = None) -> Manifest:
    """Parse and validate the manifest (default: ``kvt/migrate/legacy.toml``)."""
    path = Path(path) if path is not None else DEFAULT_MANIFEST
    with path.open("rb") as f:
        d = tomllib.load(f)
    _check_keys(d, {"legacy_root", "models", "benches", "scorer_locks", "studies", "answers", "stats", "plots"},
                str(path))
    root = Path(_need(d, "legacy_root", str(path)))
    if not root.is_absolute():
        raise ManifestError(f"{path}: legacy_root must be absolute")
    answers = []
    for i, a in enumerate(d.get("answers", [])):
        where = f"answers[{i}]"
        _check_keys(a, {"name", "format", "path", "receiver", "prompt_set", "pair", "map", "served"}, where)
        if a.get("format") not in ("policy_store", "glm_contract"):
            raise ManifestError(f"{where}: format must be policy_store or glm_contract")
        answers.append(AnswerSource(name=_need(a, "name", where), format=a["format"], path=_need(a, "path", where),
                                    receiver=_need(a, "receiver", where), prompt_set=_need(a, "prompt_set", where),
                                    pair=_need(a, "pair", where), map=_need(a, "map", where),
                                    served=dict(a.get("served", {}))))
    stats = []
    for i, s in enumerate(d.get("stats", [])):
        where = f"stats[{i}]"
        _check_keys(s, {"pair", "map", "state_dir"}, where)
        stats.append(StatsSource(pair=_need(s, "pair", where), map=_need(s, "map", where),
                                 state_dir=_need(s, "state_dir", where)))
    studies = tuple(_study(s, i) for i, s in enumerate(d.get("studies", [])))
    plots = []
    for i, p in enumerate(d.get("plots", [])):
        where = f"plots[{i}]"
        _check_keys(p, {"name", "tool", "argv", "env", "kind", "pair", "source", "receivers", "map", "maps",
                        "controls", "arms", "groups", "overlay", "fetch"}, where)
        if p.get("kind") not in ("pair", "ladder"):
            raise ManifestError(f"{where}: kind must be pair or ladder")
        plots.append(PlotOfRecord(name=_need(p, "name", where), tool=_need(p, "tool", where),
                                  argv=_strs(p.get("argv", []), where), env=dict(p.get("env", {})), kind=p["kind"],
                                  pair=p.get("pair"), source=p.get("source"),
                                  receivers=_strs(p.get("receivers", []), where), map=p.get("map"),
                                  maps=_strs(p.get("maps", []), where), controls=_strs(p.get("controls", []), where),
                                  arms=dict(p.get("arms", {})), groups=dict(p.get("groups", {})),
                                  overlay={k: _strs(v, where) for k, v in (p.get("overlay") or {}).items()},
                                  fetch=_strs(p.get("fetch", []), where)))
    names = [a.name for a in answers]
    if len(set(names)) != len(names):
        raise ManifestError(f"{path}: duplicate [[answers]] names")
    for s in studies:
        for m, ms in s.maps.items():
            if ms.answers is not None and ms.answers not in names:
                raise ManifestError(f"{path}: {s.pair} map {m} names unknown answer set {ms.answers!r}")
    return Manifest(legacy_root=root, models=dict(d.get("models", {})), benches=dict(d.get("benches", {})),
                    studies=studies, answers=tuple(answers), stats=tuple(stats),
                    scorer_locks=dict(d.get("scorer_locks", {})), plots=tuple(plots), path=path)
