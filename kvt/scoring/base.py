"""The scorer registry: every CPU scorer an eval may name (``EvalSpec.scorer``), its module, its version and what it
needs. The version is a code constant here (never an env override; SCHEMAS.md section 9): it names the score file
``<result_key>.scores/<name>@<version>.jsonl`` (``kvt.config.keys.score_name``), so changing scoring means a new
version and new score files, never silently re-used rows. Each scorer module exposes ``NAME`` (= its registry key),
``VERSION`` (= ``SCORERS[NAME].version``) and a ``score(rows, items, *, harness, reply, **options)`` function decorated
with ``@register_scorer(NAME)`` (``kvt.evals.base.Scorer``); :func:`scorer_fn` imports the module and returns it.

``legacy_version`` = the old score-row key the plotted legacy scores carry (old ``SCORER_VERSION``, without the old
``+env-<hash>`` suffix, which becomes the per-row ``harness_lock``); ``kvt migrate`` maps those rows to this version.
``harness`` = the scorer runs in its own pinned environment (``_hot/scorer_envs/<name>@<version>``) whose lock hash is
recorded per score row (``harness_lock`` = the old 12-hex env hash: sorted dist-info names + sha256 of the worker file,
so a rebuilt environment reproduces the plotted legacy locks); ``endpoint`` = the pinned OpenRouter endpoint it calls
(paid: needs ``PipelineConfig.allow_paid``). A scorer's settings (workers, chunks, timeouts, judge budget) live in
``configs/globals.toml [scorers.<name>]`` (``GlobalsConfig.scorer(name)``), are passed as its ``options`` and are
recorded in the score file header (``"settings"``). No heavy imports: ``kvt run --plan`` and the config loader read this
table on CPU; a scorer module is imported only when it scores.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass
from types import ModuleType
from typing import TypeVar

F = TypeVar("F", bound=Callable[..., object])


@dataclass(frozen=True)
class ScorerInfo:
    name: str
    module: str
    version: str
    legacy_version: str | None
    harness: bool
    endpoint: str | None


SCORERS: dict[str, ScorerInfo] = {s.name: s for s in (
    # In-run letter parse (old reason._letter); re-scoring only, no legacy score files.
    ScorerInfo("letter", "kvt.scoring.letter", "v1", None, harness=False, endpoint=None),
    # DevEval repo harness; the plotted DevEval scores are "deveval-score-v2-clean" (old plot_1013_p1 --deveval-scorer).
    ScorerInfo("deveval", "kvt.scoring.deveval", "v2-clean", "deveval-score-v2-clean", harness=True, endpoint=None),
    # BigCodeBench harness; old key "bcb-score-v1+env-31ee2bc7f098" (old plot_1013_p1.BCB_KEY).
    ScorerInfo("bcb", "kvt.scoring.bcb", "v1", "bcb-score-v1", harness=True, endpoint=None),
    # math_verify in its own env; old key "math500-score-v1+env-9899c2d7a885" (old gen_math500.scorer_key).
    ScorerInfo("math500", "kvt.scoring.math500", "v1", "math500-score-v1", harness=True, endpoint=None),
    # QMSum key-fact recall judged by the pinned Gemini endpoint (old tools/qmsum_score.py SCORER_VERSION).
    ScorerInfo("qmsum_judge", "kvt.scoring.qmsum_judge", "v1", "qmsum-score-v1", harness=False,
               endpoint="qmsum-judge-gemini-2.5-flash"),
    # RULER string match (all / part) and OpenAI MRCR SequenceMatcher grade (fair-evals, 2026-10-22); no legacy scores.
    ScorerInfo("ruler", "kvt.scoring.ruler", "v1", None, harness=False, endpoint=None),
    ScorerInfo("mrcr", "kvt.scoring.mrcr", "v1", None, harness=False, endpoint=None),
    # LoCoMo: the official post-processing + per-category F1 of snap-research/locomo @ 3eb6f2c5 (2026-10-24).
    ScorerInfo("locomo", "kvt.scoring.locomo", "v1", None, harness=False, endpoint=None),
)}


def scorer_info(name: str) -> ScorerInfo:
    if name not in SCORERS:
        raise KeyError(f"unknown scorer {name!r} (known: {sorted(SCORERS)})")
    return SCORERS[name]


def inline_scorer(name: str) -> bool:
    """Pure Python (no harness, no endpoint): scored inside the eval step that wrote the rows."""
    info = scorer_info(name)
    return not info.harness and info.endpoint is None


def scorer_module(name: str) -> ModuleType:
    """The scorer's module (imported on demand; it may pull in scorer-only dependencies)."""
    return importlib.import_module(scorer_info(name).module)


_SCORE_FNS: dict[str, Callable[..., object]] = {}


def register_scorer(name: str) -> Callable[[F], F]:
    """Decorator of a scorer module's score function: ``name`` must be a :data:`SCORERS` entry whose ``module`` is the
    decorated function's module (one registry, so a scorer cannot be added without its version and needs)."""
    info = scorer_info(name)

    def deco(fn: F) -> F:
        if fn.__module__ != info.module:
            raise ValueError(f"scorer {name!r} is registered for {info.module}, not {fn.__module__}")
        if name in _SCORE_FNS and _SCORE_FNS[name] is not fn:
            raise ValueError(f"scorer {name!r} is registered twice")
        _SCORE_FNS[name] = fn
        return fn

    return deco


def scorer_fn(name: str) -> Callable[..., object]:
    """The registered score function of ``name`` (imports its module; checks the module's ``NAME`` / ``VERSION``)."""
    mod = scorer_module(name)
    info = scorer_info(name)
    if getattr(mod, "NAME", None) != name or getattr(mod, "VERSION", None) != info.version:
        raise ValueError(f"{info.module}: NAME / VERSION must be {name!r} / {info.version!r}")
    if name not in _SCORE_FNS:
        raise ValueError(f"{info.module} registers no score function (@register_scorer({name!r}))")
    return _SCORE_FNS[name]


def score_file_name(name: str) -> str:
    """``"<name>@<version>"`` of a registered scorer."""
    from kvt.config.keys import score_name

    return score_name(name, scorer_info(name).version)
