"""The migration manifest (``kvt/migrate/legacy.toml``): WHICH legacy artifacts back the plots of record and where they
live, relative to the read-only legacy root. Keys, recipes and layouts come from ``configs/``; nothing here is hashed.

Sections:

* ``legacy_root`` (absolute; the old ``/workspace/lambda_OT/kvt``) and ``[models]`` (new model name -> old registry
  name: old result dirs, pair strings and policy store keys use the old names).
* ``[benches]``: eval id -> the old bench name of its result files (choice evals: the cache bench base).
* ``[[prompt_sets]]``: legacy built prompt files converted into the prompt set's contexts pin (``name`` of
  ``configs/prompts``, ``path``, ``head_model`` = the model whose chat head the legacy prefixes open with).
* ``[[studies]]`` (one per pair): ``reason`` / ``cache`` roots in priority order (one union, like the old pods'
  overlaid roots: a file under several roots is read from the first), ``choice_suffix`` (Mistral ``_bos``), ``store``
  (the default mapper stores of its maps), ``[studies.maps.<name>]`` (``file`` | ``store``, ``id`` = the legacy run
  hash ``rc-<12 hex>`` naming ``maps/legacy/<pair>/<id>/``, default ``cfg_on``; the legacy arm cfgs ``cfg_on`` /
  ``cfg_off`` whose rows the plot read, ``answers`` = the answer set it trained on, ``record`` = its selection JSON,
  ``trained`` = identity overrides, ``notes`` for its LEGACY.md), ``[studies.controls.<name>]`` (``lora`` | ``sft``,
  ``cfg`` = the legacy arm, ``data_key`` pin) and ``[studies.traces.<eval>]`` (explicit legacy trace files per
  split).
* ``[[answers]]``: one answer set each (``format`` ``policy_store`` | ``glm_contract``, ``path``, the receiver, the
  prompt set, the pair whose ``backends.legacy`` declares its endpoints, ``served``); its cap is the legacy one.
* ``[scorer_locks]``: scorer -> the harness lock its plotted legacy score rows are filed under.
* ``[[stats]]``: legacy GLM moments dirs (``state_dir``: a glob matching exactly one dir), the pair + map whose stage-1
  doc set keys them, ``docs_sha`` pin (else the pod resolver selects the doc set).
* ``[[spot]]`` + ``spot_tol``: the spot-check (SPEC section 10): plotted numbers of record (``pair``, ``eval``,
  ``arm``, ``mean``, ``n`` items, ``source`` = where the number is written) that the migrated tree must reproduce.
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


def _strs(v: Any, where: str) -> tuple[str, ...]:
    if isinstance(v, str):
        return (v,)
    if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
        raise ManifestError(f"{where}: expected a string or a list of strings")
    return tuple(v)


def _table(d: Any, where: str, required: set[str], optional: set[str]) -> dict[str, Any]:
    """``d`` checked: a table with every ``required`` key and no key outside ``required | optional``."""
    if not isinstance(d, Mapping):
        raise ManifestError(f"{where}: expected a table")
    missing, bad = sorted(required - set(d)), sorted(set(d) - required - optional)
    if missing or bad:
        raise ManifestError(f"{where}: missing {missing}, unknown {bad}")
    return dict(d)


def _one_of(d: Mapping[str, Any], a: str, b: str, where: str) -> None:
    if (a in d) == (b in d):
        raise ManifestError(f"{where}: give exactly one of {a} / {b}")


@dataclass(frozen=True)
class MapSource:
    id: str                             # legacy run hash "rc-<12 hex>": maps/legacy/<pair>/<id>/
    file: str | None                    # explicit legacy mapper file
    store: tuple[str, ...]              # mapper stores searched by digest (<store>/<old pair>/manifest.json)
    record: str | None                  # legacy selection / record JSON (kept in the new record)
    cfg_on: str | None                  # legacy reason arm cfg ("rc-..." | "file:<name>")
    cfg_off: str | None                 # legacy evaluate-benchmark arm cfg
    answers: str | None                 # [[answers]] name the recipe trained on
    trained: Mapping[str, Mapping[str, Any]]   # "source" / "receiver" -> identity field overrides
    notes: tuple[str, ...]


@dataclass(frozen=True)
class ControlSource:
    lora: str | None
    sft: str | None
    cfg: str | None
    data_key: str | None
    notes: tuple[str, ...]


@dataclass(frozen=True)
class Study:
    pair: str
    reason: tuple[str, ...]
    cache: tuple[str, ...]
    choice_suffix: str
    maps: Mapping[str, MapSource]
    controls: Mapping[str, ControlSource]
    traces: Mapping[str, Mapping[str, str]]   # eval -> "task_train" / "task_val" -> legacy result file


@dataclass(frozen=True)
class AnswerSource:
    name: str
    format: str                         # policy_store | glm_contract
    path: str
    receiver: str
    prompt_set: str
    pair: str
    served: Mapping[str, str]


@dataclass(frozen=True)
class PromptSetSource:
    name: str
    path: str
    head_model: str


@dataclass(frozen=True)
class StatsSource:
    pair: str
    map: str
    state_dir: str
    docs_sha: str | None = None


@dataclass(frozen=True)
class Spot:
    """One plotted number of record: ``mean`` of arm ``arm`` on eval ``eval`` over its first ``n`` items."""

    pair: str
    eval: str
    arm: str
    mean: float
    n: int
    source: str


@dataclass(frozen=True)
class Manifest:
    legacy_root: Path
    models: Mapping[str, str]
    benches: Mapping[str, str]
    studies: tuple[Study, ...]
    answers: tuple[AnswerSource, ...]
    stats: tuple[StatsSource, ...]
    prompt_sets: tuple[PromptSetSource, ...] = ()
    scorer_locks: Mapping[str, str] = field(default_factory=dict)
    spots: tuple[Spot, ...] = ()
    spot_tol: float = 0.0

    def old_name(self, model: str) -> str:
        if model not in self.models:
            raise ManifestError(f"[models] has no old name for {model!r}")
        return self.models[model]

    def old_pair(self, source: str, receiver: str) -> str:
        return f"{self.old_name(source)}-to-{self.old_name(receiver)}"


def _map(d: Any, where: str, store: tuple[str, ...]) -> MapSource:
    d = _table(d, where, set(), {"id", "file", "store", "record", "cfg_on", "cfg_off", "answers", "trained", "notes"})
    if "file" not in d and store:
        d = {"store": list(store), **d}
    _one_of(d, "file", "store", where)
    rid = str(d.get("id", d.get("cfg_on")))
    if not (rid.startswith("rc-") and len(rid) == 15):
        raise ManifestError(f"{where}: id must be 'rc-<12 hex>', got {rid!r}")
    trained = d.get("trained", {})
    if not isinstance(trained, Mapping) or not set(trained) <= {"source", "receiver"}:
        raise ManifestError(f"{where}: trained = {{source = {{...}}, receiver = {{...}}}}")
    return MapSource(id=rid, file=d.get("file"), store=_strs(d.get("store", []), where), record=d.get("record"),
                     cfg_on=d.get("cfg_on"), cfg_off=d.get("cfg_off"), answers=d.get("answers"),
                     trained={k: dict(v) for k, v in trained.items()}, notes=_strs(d.get("notes", []), where))


def _control(d: Any, where: str) -> ControlSource:
    d = _table(d, where, set(), {"lora", "sft", "cfg", "data_key", "notes"})
    _one_of(d, "lora", "sft", where)
    return ControlSource(lora=d.get("lora"), sft=d.get("sft"), cfg=d.get("cfg"), data_key=d.get("data_key"),
                         notes=_strs(d.get("notes", []), where))


def _study(d: Any, where: str) -> Study:
    d = _table(d, where, {"pair"}, {"reason", "cache", "choice_suffix", "store", "maps", "controls", "traces"})
    store = _strs(d.get("store", []), where)
    traces = {e: _table(t, f"{where}.traces.{e}", set(), {"task_train", "task_val"})
              for e, t in (d.get("traces") or {}).items()}
    return Study(pair=d["pair"], reason=_strs(d.get("reason", []), where), cache=_strs(d.get("cache", []), where),
                 choice_suffix=str(d.get("choice_suffix", "")),
                 maps={k: _map(v, f"{where}.maps.{k}", store) for k, v in (d.get("maps") or {}).items()},
                 controls={k: _control(v, f"{where}.controls.{k}") for k, v in (d.get("controls") or {}).items()},
                 traces=traces)


def load_manifest(path: Path | None = None) -> Manifest:
    """Parse and validate the manifest (default: ``kvt/migrate/legacy.toml``)."""
    path = Path(path) if path is not None else DEFAULT_MANIFEST
    with path.open("rb") as f:
        d = _table(tomllib.load(f), str(path), {"legacy_root"},
                   {"models", "benches", "scorer_locks", "prompt_sets", "studies", "answers", "stats", "spot",
                    "spot_tol"})
    root = Path(d["legacy_root"])
    if not root.is_absolute():
        raise ManifestError(f"{path}: legacy_root must be absolute")
    answers = []
    for i, a in enumerate(d.get("answers", [])):
        where = f"answers[{i}]"
        a = _table(a, where, {"name", "format", "path", "receiver", "prompt_set", "pair"}, {"served"})
        if a["format"] not in ("policy_store", "glm_contract"):
            raise ManifestError(f"{where}: format must be policy_store or glm_contract")
        answers.append(AnswerSource(**{**a, "served": dict(a.get("served", {}))}))
    stats = tuple(StatsSource(**_table(s, f"stats[{i}]", {"pair", "map", "state_dir"}, {"docs_sha"}))
                  for i, s in enumerate(d.get("stats", [])))
    prompt_sets = tuple(PromptSetSource(**_table(p, f"prompt_sets[{i}]", {"name", "path", "head_model"}, set()))
                        for i, p in enumerate(d.get("prompt_sets", [])))
    spots = tuple(Spot(**_table(s, f"spot[{i}]", {"pair", "eval", "arm", "mean", "n", "source"}, set()))
                  for i, s in enumerate(d.get("spot", [])))
    studies = tuple(_study(s, f"studies[{i}]") for i, s in enumerate(d.get("studies", [])))
    names = [a.name for a in answers]
    if len(set(names)) != len(names):
        raise ManifestError(f"{path}: duplicate [[answers]] names")
    for s in studies:
        for m, ms in s.maps.items():
            if ms.answers is not None and ms.answers not in names:
                raise ManifestError(f"{path}: {s.pair} map {m} names unknown answer set {ms.answers!r}")
    return Manifest(legacy_root=root, models=dict(d.get("models", {})), benches=dict(d.get("benches", {})),
                    studies=studies, answers=tuple(answers), stats=stats, prompt_sets=prompt_sets,
                    scorer_locks=dict(d.get("scorer_locks", {})), spots=spots, spot_tol=float(d.get("spot_tol", 0.0)))
