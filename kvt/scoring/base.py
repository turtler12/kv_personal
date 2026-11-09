"""The scorer registry: every CPU scorer an eval may name, its module, version and needs (no heavy imports).

The version is a code constant naming the score file ``<result_key>.scores/<name>@<version>.jsonl``: changing
scoring means a new version, never silently re-used rows. Each scorer module exposes ``NAME``, ``VERSION`` and a
``@register_scorer(NAME)`` ``score(rows, items, *, harness, reply, **options)``; settings come from
``configs/globals.toml [scorers.<name>]``.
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
    ScorerInfo("letter", "kvt.scoring.letter", "v1", None, harness=False, endpoint=None),
    # DevEval repo harness.
    ScorerInfo("deveval", "kvt.scoring.deveval", "v2-clean", "deveval-score-v2-clean", harness=True, endpoint=None),
    # BigCodeBench harness.
    ScorerInfo("bcb", "kvt.scoring.bcb", "v1", "bcb-score-v1", harness=True, endpoint=None),
    ScorerInfo("humaneval", "kvt.scoring.humaneval", "v1", None, harness=False, endpoint=None),
    ScorerInfo("mbpp", "kvt.scoring.mbpp", "v1", None, harness=False, endpoint=None),
    # math_verify in its own env.
    ScorerInfo("math500", "kvt.scoring.math500", "v1", "math500-score-v1", harness=True, endpoint=None),
    # QMSum key-fact recall judged by the pinned Gemini endpoint.
    ScorerInfo("qmsum_judge", "kvt.scoring.qmsum_judge", "v1", "qmsum-score-v1", harness=False,
               endpoint="qmsum-judge-gemini-2.5-flash"),
    # Text-proxy visual-state match, not the official generated-media CoW-Bench evaluator.
    ScorerInfo("cowtext_judge", "kvt.scoring.cowtext_judge", "v1", None, harness=False,
               endpoint="cowtext-judge-gemini-2.5-flash"),
    # RULER string match (all / part) and OpenAI MRCR SequenceMatcher grade.
    ScorerInfo("ruler", "kvt.scoring.ruler", "v1", None, harness=False, endpoint=None),
    ScorerInfo("mrcr", "kvt.scoring.mrcr", "v1", None, harness=False, endpoint=None),
    # LoCoMo: official post-processing + per-category F1 of snap-research/locomo @ 3eb6f2c5.
    ScorerInfo("locomo", "kvt.scoring.locomo", "v1", None, harness=False, endpoint=None),
    # GSM-Infinite official extraction + exact integer; DocMath-Eval normalize + compare_two_numbers.
    ScorerInfo("gsminf", "kvt.scoring.gsminf", "v1", None, harness=False, endpoint=None),
    ScorerInfo("docmath", "kvt.scoring.docmath", "v1", None, harness=False, endpoint=None),
)}


# Format-lenient side scores (not an eval's scorer): scorer -> its lenient score file ``<name>@<version>``.
LENIENT: dict[str, str] = {"math500": "math500_lenient@v1"}


def scorer_info(name: str) -> ScorerInfo:
    if name not in SCORERS:
        raise KeyError(f"unknown scorer {name!r} (known: {sorted(SCORERS)})")
    return SCORERS[name]


def inline_scorer(name: str) -> bool:
    """Pure Python (no harness, no endpoint): scored inside the eval step that wrote the rows."""
    info = scorer_info(name)
    return not info.harness and info.endpoint is None


def scorer_module(name: str) -> ModuleType:
    """The scorer's module (imported on demand)."""
    return importlib.import_module(scorer_info(name).module)


_SCORE_FNS: dict[str, Callable[..., object]] = {}


def register_scorer(name: str) -> Callable[[F], F]:
    """Decorator of a scorer module's score function; ``name`` must be a :data:`SCORERS` entry for that module."""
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
    """The registered score function of ``name`` (imports its module; checks its ``NAME`` / ``VERSION``)."""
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
