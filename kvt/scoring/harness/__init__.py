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
to the old ``tools/*_worker.py``; DevEval: the harness's ``pass_k.py``), first 12 hex chars. DevEval (which has no
plotted legacy lock to reproduce) also hashes, after one more newline, the inputs that change its results without
showing in the dist-info names (:func:`deveval_extra`): the sha256 of the local dependency time-pin file, the
repositories installed without it and the venv's interpreter version. A score file written under one lock refuses
rows under another (its header pins ``harness_lock``), and a plotted group with mixed locks is refused (critic #21).

Archives: a built environment (plus its base interpreter when that lives outside ``/usr`` and the hot root) is stored
once as ``<durable>/envs/scorer-<scorer>@<version>-<lock>.tar.zst`` (absolute paths, sidecar last); a new pod
extracts it to the same paths and keeps it only when the recomputed lock equals the archived ``LOCK``.
"""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import os
import shlex
import shutil
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from kvt import paths
from kvt.scoring.base import score_file_name, scorer_info
from kvt.scoring.harness import scripts

__all__ = ["HARNESSES", "Harness", "HarnessMismatch", "WORKERS_DIR", "archive_dir", "check_pinned", "default_env",
           "deveval_extra", "env_hash", "ensure", "lock", "python_of", "venv_python_version"]

log = logging.getLogger(__name__)

WORKERS_DIR = Path(__file__).resolve().parent.parent / "workers"
BCB_ENV_PIN = "bcb-env"          # data pin: the frozen BCB helper freeze + the plotted keys (old /root/rs/bcb_env)
RAW_PIN = "eval-raw"


class HarnessMismatch(RuntimeError):
    """The environment's lock hash differs from the pinned / recorded one."""


@dataclass(frozen=True)
class Harness:
    """One scorer environment: ``runner(env)`` = the file whose sha enters the lock; ``script(env)`` = its bash
    builder; ``legacy_key`` = the key field of the ``bcb-env`` pin's ``KEYS.json`` holding the plotted
    ``<version>+env-<lock>`` (None: no pinned expectation); ``extra(env)`` = further lock inputs (module doc)."""

    scorer: str
    runner: Callable[[Path], Path]
    script: Callable[[Path], str]
    legacy_key: str | None
    extra: Callable[[Path], Sequence[str]] = field(default=lambda env: ())


def _raw(sub: str) -> Path:
    return paths.hot(paths.data_rel(RAW_PIN)) / sub


def _pin(name: str) -> Path:
    return paths.hot(paths.data_rel(name))


def _venv_cfg(env: Path, keys: tuple[str, ...]) -> str:
    """The first of ``keys`` in ``env/venv/pyvenv.cfg``."""
    cfg = Path(env) / "venv" / "pyvenv.cfg"
    if not cfg.exists():
        raise RuntimeError(f"{cfg} missing (scorer environment not built?)")
    for line in cfg.read_text().splitlines():
        k, sep, v = line.partition("=")
        if sep and k.strip() in keys:
            return v.strip()
    raise RuntimeError(f"{cfg}: no {'/'.join(keys)}")


def venv_python_version(env: Path) -> str:
    """The interpreter version of ``env/venv`` from its ``pyvenv.cfg`` (``version`` or uv's ``version_info``)."""
    return _venv_cfg(env, ("version", "version_info"))


def deveval_extra(env: Path) -> tuple[str, ...]:
    """DevEval's further lock inputs (module doc)."""
    from kvt.scoring.deveval import UNPINNED_EGG_REPOS

    pin = Path(env) / "harness" / "constraints.txt"
    pin_sha = hashlib.sha256(pin.read_bytes()).hexdigest() if pin.exists() else "none"
    return (f"constraints {pin_sha}", "unpinned " + ",".join(sorted(UNPINNED_EGG_REPOS)),
            f"python {venv_python_version(env)}")


HARNESSES: dict[str, Harness] = {h.scorer: h for h in (
    Harness("deveval", runner=lambda env: env / "harness" / "pass_k.py",
            script=lambda env: scripts.deveval_script(env, _raw("deveval")), legacy_key=None, extra=deveval_extra),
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


def env_hash(python: Path, runner: Path, extra: Sequence[str] = ()) -> str:
    """The lock hash (module doc) of the venv owning ``python``, the runner file and ``extra`` inputs (none: the old
    formula, byte for byte)."""
    venv = Path(python).parent.parent
    dists = sorted(p.name for p in venv.glob("lib/python*/site-packages/*.dist-info"))
    if not dists:
        raise RuntimeError(f"{venv}: no installed distributions (scorer environment not built?)")
    runner_sha = hashlib.sha256(Path(runner).read_bytes()).hexdigest()
    text = "\n".join(dists) + "\n" + runner_sha + ("\n" + "\n".join(extra) if extra else "")
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def check_pinned(worker: Path, name: str, value: object) -> None:
    """Refuse a ``[scorers.<name>]`` setting that differs from the constant ``name`` of the byte-pinned ``worker``
    (the worker is inside the harness lock, so its value is fixed; globals states it so it is visible)."""
    tree = ast.parse(Path(worker).read_text())
    pinned = [ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
              and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)]
    if pinned != [value]:
        raise HarnessMismatch(f"{Path(worker).name}: {name} is pinned to {pinned}, globals says {value!r}")


def lock(scorer: str, env: Path) -> str:
    """The current lock hash of ``scorer``'s environment ``env`` (the one lock rule; migrated score files of a
    harness scorer compute theirs with it too)."""
    h = HARNESSES[scorer]
    return env_hash(python_of(env), h.runner(env), h.extra(env))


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
    if not marker.exists() and not rebuild and (got := _unstash(scorer, env)) is not None:
        return got
    env.mkdir(parents=True, exist_ok=True)
    script = env / "build.sh"
    script.write_text(HARNESSES[scorer].script(env))
    subprocess.run(["bash", str(script)], check=True,
                   env={k: v for k, v in os.environ.items() if not k.startswith("PYTHON")})   # nothing of kvt leaks in
    have = lock(scorer, env)
    want = expected_lock(scorer)
    if want is not None and want != have:
        raise HarnessMismatch(f"{scorer}: environment lock {have} != the plotted legacy lock {want} (compare the "
                              f"venv's dist-info names with the bcb-env pin's lists)")
    marker.write_text(have + "\n")
    _stash(env, have)
    return have


def archive_dir() -> Path:
    """``<durable>/envs`` (shared with the kvt env artifacts of scripts/venv)."""
    return paths.durable_root() / "envs"


def _archive_members(env: Path) -> list[str]:
    """``env`` and its venv's base interpreter install (unless under ``/usr`` or the hot root), relative to ``/``."""
    out = [env]
    base = Path(_venv_cfg(env, ("home",))).parent
    if not any(base.is_relative_to(r) for r in (Path("/usr"), paths.hot_root(), env)):
        out += dict.fromkeys([base, base.resolve()])
    return [str(p.relative_to("/")) for p in out]


def _stash(env: Path, have: str) -> None:
    """Store the freshly built ``env`` as ``<durable>/envs/scorer-<env name>-<lock>.tar.zst`` (one serial write)."""
    from kvt.store import atomic, sync

    dest = archive_dir() / f"scorer-{env.name}-{have}.tar.zst"
    local = env.parent / f".{dest.name}"
    try:
        sync.probe()
        if atomic.read_sidecar(dest) is not None:
            return
        rel = str(env.relative_to("/"))
        skip = " ".join(f"--exclude={shlex.quote(f'{rel}/{d}')}" for d in ("work", "tmp", "uv-cache"))
        members = " ".join(map(shlex.quote, _archive_members(env)))
        subprocess.run(f"tar -C / {skip} -cf - {members} | zstd -q -T0 -3 -f -o {shlex.quote(str(local))}",
                       shell=True, check=True, executable="/bin/bash")
        sha = atomic.sha256_file(local)
        with sync.io_stream():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(local, dest)
            atomic.write_sidecar(dest, sha)
        log.info("scorer env %s stored as %s", env.name, dest)
    except (OSError, subprocess.CalledProcessError, sync.DurableUnavailable) as e:
        log.warning("scorer env %s not stored on durable: %r", env.name, e)
    finally:
        local.unlink(missing_ok=True)


def _unstash(scorer: str, env: Path) -> str | None:
    """Extract the newest stored archive of ``env`` (the pinned lock's when there is one); its lock when the recomputed
    lock matches the archived ``LOCK``, else None (``env`` removed: the caller builds)."""
    from kvt.store import atomic, sync

    try:
        sync.probe()
        cands = sorted(archive_dir().glob(f"scorer-{env.name}-*.tar.zst"), key=lambda p: p.stat().st_mtime)
    except (OSError, sync.DurableUnavailable):
        return None
    want = expected_lock(scorer)
    cands = [c for c in cands if want is None or c.name.endswith(f"-{want}.tar.zst")]
    sha = atomic.read_sidecar(cands[-1]) if cands else None
    if sha is None:
        return None
    src = cands[-1]
    local = env.parent / f".{src.name}"
    try:
        shutil.rmtree(env, ignore_errors=True)
        env.parent.mkdir(parents=True, exist_ok=True)
        with sync.io_stream():
            ok = sync._copy_verified(src, local, sha, readers=sync.READERS)
        if ok:
            subprocess.run(f"zstd -dcq {shlex.quote(str(local))} | tar -x --skip-old-files -C /", shell=True,
                           check=True, executable="/bin/bash")
            subprocess.run([str(python_of(env)), "-c", ""], check=True, timeout=120)
            have = lock(scorer, env)
            if (env / "LOCK").read_text().strip() == have:
                log.info("scorer env %s restored from %s", env.name, src)
                return have
        log.warning("scorer env archive %s did not verify; building", src)
    except (OSError, RuntimeError, subprocess.SubprocessError) as e:
        log.warning("scorer env archive %s unusable (%r); building", src, e)
    finally:
        local.unlink(missing_ok=True)
    shutil.rmtree(env, ignore_errors=True)
    return None
