"""Scorer environments (the registry's ``harness = True`` scorers: DevEval, BigCodeBench, MATH-500's math_verify):
where each lives, how it is built (:mod:`kvt.scoring.harness.scripts`, run by the runner's ``scorer_env`` step, once
per pod) and its **lock hash**, recorded on every score row (``ScoreRow.harness_lock``) and in the score file header.

Layout: ``env = _hot/scorer_envs/<scorer>@<version>/`` (``kvt.paths.scorer_env_dir``) holds ``venv/`` (the
environment's interpreter: ``env/venv/bin/python``), the harness files (DevEval ``harness/``, BCB ``bigcodebench/``),
``LOCK`` (the lock hash at build time) and ``work/`` / ``tmp/`` (harness scratch).

Lock hash (:func:`env_hash`, the old ``gen_bcb.env_hash`` / ``gen_math500.env_hash`` formula, unchanged so a rebuilt
environment reproduces the plotted legacy keys ``bcb-score-v1+env-31ee2bc7f098`` / ``math500-score-v1+env-
9899c2d7a885``): sha256 over the sorted ``*.dist-info`` directory names (package + version) of the venv, a newline, and
the sha256 hex of the runner file (BCB / math_verify: the worker script of :mod:`kvt.scoring.workers`, kept byte-equal
to the old ``tools/*_worker.py``; DevEval: the harness's ``pass_k.py``), first 12 hex chars. A score file written under
one lock refuses rows under another (its header pins ``harness_lock``), and plots refuse mixed locks within a plotted
set (critic #21).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from kvt import paths
from kvt.scoring.base import score_file_name, scorer_info
from kvt.scoring.harness import scripts

__all__ = ["HARNESSES", "Harness", "HarnessMismatch", "WORKERS_DIR", "default_env", "env_hash", "ensure", "lock",
           "python_of"]

WORKERS_DIR = Path(__file__).resolve().parent.parent / "workers"
BCB_ENV_PIN = "bcb-env"          # data pin: the frozen BCB helper freeze + the plotted keys (old /root/rs/bcb_env)
RAW_PIN = "eval-raw"


class HarnessMismatch(RuntimeError):
    """The environment's lock hash differs from the pinned / recorded one."""


@dataclass(frozen=True)
class Harness:
    """One scorer environment: ``runner(env)`` = the file whose sha enters the lock; ``script(env)`` = its bash
    builder; ``legacy_key`` = the key field of the ``bcb-env`` pin's ``KEYS.json`` holding the plotted
    ``<version>+env-<lock>`` (None: no pinned expectation)."""

    scorer: str
    runner: Callable[[Path], Path]
    script: Callable[[Path], str]
    legacy_key: str | None


def _raw(sub: str) -> Path:
    return paths.hot(paths.data_rel(RAW_PIN)) / sub


def _pin(name: str) -> Path:
    return paths.hot(paths.data_rel(name))


HARNESSES: dict[str, Harness] = {h.scorer: h for h in (
    Harness("deveval", runner=lambda env: env / "harness" / "pass_k.py",
            script=lambda env: scripts.deveval_script(env, _raw("deveval")), legacy_key=None),
    Harness("bcb", runner=lambda env: WORKERS_DIR / "bcb_worker.py",
            script=lambda env: scripts.bcb_script(env, _pin(BCB_ENV_PIN)), legacy_key="bcb_key"),
    Harness("math500", runner=lambda env: WORKERS_DIR / "math_verify_worker.py",
            script=scripts.math500_script, legacy_key="math500_key"),
)}


def default_env(scorer: str) -> Path:
    """``_hot/scorer_envs/<scorer>@<version>``."""
    return paths.scorer_env_dir(score_file_name(scorer))


def python_of(env: Path) -> Path:
    """The environment's interpreter (NOT resolved: uv links it to the base interpreter, the venv is its parent's
    parent)."""
    return Path(env) / "venv" / "bin" / "python"


def env_hash(python: Path, runner: Path) -> str:
    """The lock hash (module doc) of the venv owning ``python`` and the runner file."""
    venv = Path(python).parent.parent
    dists = sorted(p.name for p in venv.glob("lib/python*/site-packages/*.dist-info"))
    if not dists:
        raise RuntimeError(f"{venv}: no installed distributions (scorer environment not built?)")
    runner_sha = hashlib.sha256(Path(runner).read_bytes()).hexdigest()
    return hashlib.sha256(("\n".join(dists) + "\n" + runner_sha).encode()).hexdigest()[:12]


def lock(scorer: str, env: Path) -> str:
    """The current lock hash of ``scorer``'s environment ``env``."""
    h = HARNESSES[scorer]
    return env_hash(python_of(env), h.runner(env))


def expected_lock(scorer: str) -> str | None:
    """The plotted legacy lock of ``scorer`` from the ``bcb-env`` pin's ``KEYS.json`` (None when not pinned)."""
    key = HARNESSES[scorer].legacy_key
    path = _pin(BCB_ENV_PIN) / "KEYS.json"
    if key is None or not path.exists():
        return None
    value = str(json.loads(path.read_text())[key])
    return value.split("+env-", 1)[1] if "+env-" in value else None


def ensure(scorer: str, env: Path | None = None, *, rebuild: bool = False) -> str:
    """Build ``scorer``'s environment unless it is built (``env/LOCK`` present and equal to the recomputed lock), check
    the lock against the pinned legacy lock when there is one, and return it (pod only: installs packages)."""
    info = scorer_info(scorer)
    if not info.harness:
        raise ValueError(f"scorer {scorer!r} has no harness environment")
    env = Path(env) if env is not None else default_env(scorer)
    marker = env / "LOCK"
    if marker.exists() and not rebuild:
        have = lock(scorer, env)
        if marker.read_text().strip() == have:
            return have
    env.mkdir(parents=True, exist_ok=True)
    script = env / "build.sh"
    script.write_text(HARNESSES[scorer].script(env))
    subprocess.run(["bash", str(script)], check=True)
    have = lock(scorer, env)
    want = expected_lock(scorer)
    if want is not None and want != have:
        raise HarnessMismatch(f"{scorer}: environment lock {have} != the plotted legacy lock {want} (compare the "
                              f"venv's dist-info names with the bcb-env pin's lists)")
    marker.write_text(have + "\n")
    return have
