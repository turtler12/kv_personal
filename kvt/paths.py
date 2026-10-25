"""Every artifact path of kvt, and the ONLY reader of ``KVT_*`` variables: ``KVT_DURABLE`` / ``KVT_HOT`` (set by
``scripts/env.sh``), ``KVT_POD`` (the pod id, :func:`pod_id`), ``KVT_TP_LOCKSTEP`` (:func:`tp_lockstep`) and the tensor-parallel
plumbing / A-B switches (:func:`tp_timeout_s`, :func:`tp_source_sharded`, :func:`tp_split_source`,
:func:`fp8_kernel_dir_env`), and the one writer of Triton's ``TRITON_PTXAS_PATH`` (:func:`set_triton_ptxas`).

Code writes to hot (``$KVT_HOT``, local disk); the single push writer mirrors hot to durable (``$KVT_DURABLE``, the
geesefs volume) by relpath, and restore copies back by relpath. So every artifact is named by a *relpath* (``*_rel``
functions, POSIX strings, layout = scratchpads/cleanup/SCHEMAS.md section 1) and turned into a location with
:func:`hot` or :func:`durable`. ``<hot>/_hot/`` holds hot-only state (weights, venvs, captures, teacher logits,
tokcache, scorer envs, rate-limit locks, ledgers) and is never pushed; :func:`pushable` is the durable table.
Eval token tables (:func:`token_table`) live in ``<hot>/tokcache/`` and are durable, so a new pod never re-tokenizes.

The roots are read from the environment on every call (no caching), so tests can point them at temporary dirs.
"""

from __future__ import annotations

import os
import socket
from pathlib import Path, PurePosixPath
from typing import Literal

ENV_DURABLE = "KVT_DURABLE"
ENV_HOT = "KVT_HOT"
ENV_POD = "KVT_POD"
ENV_RUNPOD_POD = "RUNPOD_POD_ID"
ENV_CONFIGS = "KVT_CONFIGS"                      # a runner's config snapshot (set for its step processes)
ENV_TP_LOCKSTEP = "KVT_TP_LOCKSTEP"
ENV_TP_TIMEOUT = "KVT_TP_TIMEOUT_S"             # seconds a TP collective may wait (kvt.dist.group.timeout)
ENV_TP_SOURCE_SHARDED = "KVT_TP_SOURCE_SHARDED"  # runner -> rank processes: the plan's source sharding ("1" / "0")
ENV_MEM_SCALE = "KVT_MEM_SCALE"                  # runner -> step: 0.5 ** its OOMs (kvt.models.placement.mem_scale)
ENV_TP_SPLIT_SOURCE = "KVT_TP_SPLIT_SOURCE"      # "0": every rank prefills every replicated-source doc (A/B, exact)
ENV_FP8_KERNEL_DIR = "KVT_FP8_KERNEL_DIR"        # local finegrained-fp8 kernel snapshot (kvt.models.mla_dsa)
ENV_SLOT_CACHE = "KVT_SLOT_CACHE"                # "on": use the per-model slot cache (default off)
ENV_MEM_TRACE = "KVT_MEM_TRACE"                  # "1": stage-2 per-pack CUDA memory lines (kvt.train.memtrace)
ENV_MEM_HISTORY = "KVT_MEM_HISTORY"              # a directory: also allocator-history snapshots there
ENV_MEM_HISTORY_PACKS = "KVT_MEM_HISTORY_PACKS"  # snapshots after the first N packs (default 4)
ENV_TRITON_PTXAS = "TRITON_PTXAS_PATH"           # Triton's own: the ptxas it compiles with (kvt.models.kernels)
HOT_ONLY = "_hot"
SHM_WEIGHTS = Path("/dev/shm/hf-hub")   # ModelSpec.hf_cache == "shm": RAM-backed HF hub cache (small models)
ARM_KINDS = ("native", "mapped", "control")
WRITERS = "WRITERS"                    # <durable>/WRITERS/<pipeline>.json: per-pipeline pod claims
STATS_MOMENTS = "moments.safetensors"   # stats/<pair>/<key>/<this>: hot-only unless push_stats (pushable)
MOMENTS_CKPT = "moments"                # resume/<owner>/<job>/<this>/: kvt.stats.capture.CKPT_NAME (same rule)
LEGACY_MAPS = "legacy"                  # maps/legacy/<pair>/<rc-hash>/: migrated read-only maps (never a pair name)


class RootNotSet(RuntimeError):
    """``KVT_DURABLE`` / ``KVT_HOT`` is unset or not an absolute path."""


# ------------------------------------------------------------------------------------------------- roots
def _root(var: str) -> Path:
    value = os.environ.get(var, "")
    if not value:
        raise RootNotSet(f"${var} is not set (scripts/env.sh sets KVT_DURABLE and KVT_HOT)")
    path = Path(value)
    if not path.is_absolute():
        raise RootNotSet(f"${var} must be an absolute path, got {value!r}")
    return path


def durable_root() -> Path:
    """``$KVT_DURABLE`` (e.g. /workspace/kvt): the shared volume, written only by the push writer."""
    return _root(ENV_DURABLE)


def hot_root() -> Path:
    """``$KVT_HOT`` (e.g. /root/kvt): local disk; every step writes here."""
    return _root(ENV_HOT)


def hot_only() -> Path:
    """``<hot>/_hot``: weights, venvs, captures, teacher, tokcache, scorer_envs, ratelimit, ledger.sqlite, push.sqlite."""
    return hot_root() / HOT_ONLY


def pod_id() -> str:
    """The pod id: ``$KVT_POD``, else ``$RUNPOD_POD_ID``, else the host name."""
    pod = os.environ.get(ENV_POD, "") or os.environ.get(ENV_RUNPOD_POD, "") or socket.gethostname()
    return _seg(pod)


def tp_lockstep() -> bool:
    """``$KVT_TP_LOCKSTEP`` = 1: tensor-parallel rank processes run the ``kvt.dist.tp.lockstep`` debug checks (ranks
    compare values every rank must compute identically; off = no communication)."""
    return os.environ.get(ENV_TP_LOCKSTEP, "") == "1"


def tp_timeout_s() -> float | None:
    """``$KVT_TP_TIMEOUT_S``: seconds a tensor-parallel collective may wait for the other ranks (unset / empty: None,
    the caller's default, ``kvt.dist.group.TIMEOUT_S``)."""
    value = os.environ.get(ENV_TP_TIMEOUT, "")
    return float(value) if value else None


def tp_source_sharded() -> bool | None:
    """``$KVT_TP_SOURCE_SHARDED`` as the runner sets it for a tensor-parallel step's rank processes: True / False =
    the plan shards / replicates the source (``Layout.source_tp``); None when unset or not ``"0"`` / ``"1"`` (a
    hand-launched rank re-derives it, ``kvt.models.placement.rank_source_tp``)."""
    value = os.environ.get(ENV_TP_SOURCE_SHARDED)
    return None if value not in ("0", "1") else value == "1"


def mem_scale() -> float | None:
    """``$KVT_MEM_SCALE`` as the runner sets it for a step (in (0, 1]); None when unset or unreadable."""
    try:
        value = float(os.environ.get(ENV_MEM_SCALE, ""))
    except ValueError:
        return None
    return min(1.0, max(1e-3, value))


def tp_split_source() -> bool:
    """``$KVT_TP_SPLIT_SOURCE`` not ``"0"`` (default on): tensor-parallel stage 1 / stage 2 split a replicated
    source's prefills over the ranks and all-gather the slots (bitwise the same slots; ``"0"`` = every rank prefills
    every doc, the A/B reference)."""
    return os.environ.get(ENV_TP_SPLIT_SOURCE, "1") != "0"


def mem_trace() -> bool:
    """``$KVT_MEM_TRACE`` set and not ``"0"``: stage 2 logs per-pack CUDA memory (``kvt.train.memtrace``; off by
    default, measurement only)."""
    return os.environ.get(ENV_MEM_TRACE, "") not in ("", "0")


def mem_history() -> tuple[Path | None, int]:
    """(``$KVT_MEM_HISTORY`` as a directory or None, ``$KVT_MEM_HISTORY_PACKS`` default 4): where stage 2 writes
    CUDA allocator-history snapshots, and after how many packs (``kvt.train.memtrace``; measurement only)."""
    value = os.environ.get(ENV_MEM_HISTORY, "")
    return (Path(value) if value else None), int(os.environ.get(ENV_MEM_HISTORY_PACKS, "") or 4)


def slot_cache_on() -> bool:
    """``$KVT_SLOT_CACHE`` = ``"on"`` / ``"1"`` (default off): use the per-model slot cache (kvt.stats.slot_cache)."""
    return os.environ.get(ENV_SLOT_CACHE, "off").strip().lower() in ("on", "1")


def fp8_kernel_dir_env() -> str | None:
    """``$KVT_FP8_KERNEL_DIR``: a local ``kernels-community/finegrained-fp8`` snapshot dir (unset / empty: None)."""
    return os.environ.get(ENV_FP8_KERNEL_DIR) or None


def triton_ptxas() -> str | None:
    """``$TRITON_PTXAS_PATH`` (Triton's own variable, unset / empty: None): the ptxas Triton compiles with instead of
    the one bundled in its wheel (:func:`kvt.models.kernels.ensure_ptxas`)."""
    return os.environ.get(ENV_TRITON_PTXAS) or None


def set_triton_ptxas(path: str) -> None:
    """Set ``$TRITON_PTXAS_PATH`` for this process and every process it starts (Triton reads it at each compile, so
    kernels compiled after the call use ``path``). Speed only: the same kernels, compiled for this GPU."""
    os.environ[ENV_TRITON_PTXAS] = path


def repo_root() -> Path:
    """The checkout holding the ``kvt`` package (code tree, not a data root)."""
    return Path(__file__).resolve().parent.parent


def configs_dir() -> Path:
    """``$KVT_CONFIGS`` (a runner's config snapshot), else the repo's ``configs/`` directory."""
    snap = os.environ.get(ENV_CONFIGS, "")
    return Path(snap) if snap else repo_root() / "configs"


def _check_rel(rel: str) -> PurePosixPath:
    p = PurePosixPath(rel)
    if not rel or p.is_absolute() or any(part in ("", ".", "..") for part in rel.split("/")):
        raise ValueError(f"not a clean relative path: {rel!r}")
    return p


def hot(rel: str) -> Path:
    """Location of ``rel`` on hot disk."""
    return hot_root() / _check_rel(rel)


def durable(rel: str) -> Path:
    """Location of ``rel`` on the durable volume."""
    return durable_root() / _check_rel(rel)


DURABLE_TOPS = ("data", "policy", "maps", "controls", "results", "runs", "stats", "resume", "tokcache")
TOKEN_TABLES = "tokcache"
"""Top-level dirs that have durable copies (:func:`pushable` narrows ``policy``, ``stats`` and ``resume``)."""


def pushable(rel: str, *, stats: bool = False) -> bool:
    """Whether ``rel`` is durable (pushed and restored): ``data``, ``policy`` (not ``_raw/``), ``maps``,
    ``controls``, ``results``, ``runs``, ``stats/*/*/record.json`` (every stats file with ``stats``), resume A/B
    slot files (not ``moments`` slots unless ``stats``) and ``tokcache/*.json``; everything else is hot-only."""
    parts = _check_rel(rel).parts
    top = parts[0]
    if top == TOKEN_TABLES:
        return len(parts) == 2 and parts[1].endswith(".json")
    if top == "policy":
        return "_raw" not in parts
    if top == "stats":
        return stats or (len(parts) == 4 and parts[3] == "record.json")
    if top == "resume":
        return len(parts) == 6 and parts[4] in ("A", "B") and (stats or parts[3] != MOMENTS_CKPT)
    return top in DURABLE_TOPS


# ------------------------------------------------------------------------------------------------- relpaths
def _seg(s: str) -> str:
    """One path component: non-empty, no separators, not ``.`` / ``..``."""
    if not isinstance(s, str) or not s or s in (".", "..") or any(c in s for c in "/\\\0"):
        raise ValueError(f"bad path component {s!r}")
    return s


def _rel(*segs: str) -> str:
    return "/".join(_seg(s) for s in segs)


def _arm(arm_segment: str) -> str:
    """``ArmId.path_segment()``: ``native/<model>``, ``mapped/<pair>`` or ``control/<pair>``."""
    kind, _, name = arm_segment.partition("/")
    if kind not in ARM_KINDS:
        raise ValueError(f"bad arm segment {arm_segment!r} (native|mapped|control/<name>)")
    return _rel(kind, name)


def data_rel(pin: str) -> str:
    """``data/<pin>``: a pinned input (pool, prompt set, task splits, eval caches, filter tokenizer, ...)."""
    return _rel("data", pin)


def data_manifest_rel(pin: str) -> str:
    return f"{data_rel(pin)}/MANIFEST.json"


def policy_rel(receiver: str, answers_key: str) -> str:
    """``policy/<receiver>/<answers_key>``: one answer set."""
    return _rel("policy", receiver, answers_key)


def answers_header_rel(receiver: str, answers_key: str) -> str:
    return f"{policy_rel(receiver, answers_key)}/header.json"


def answers_index_rel(receiver: str, answers_key: str) -> str:
    """Row -> seed index map (only ever gains entries)."""
    return f"{policy_rel(receiver, answers_key)}/index_map.json"


def answers_rows_rel(receiver: str, answers_key: str) -> str:
    return f"{policy_rel(receiver, answers_key)}/rows.jsonl"


def stats_rel(pair: str, stats_key: str) -> str:
    """``stats/<pair>/<stats_key>``: final nu-free fp64 moments."""
    return _rel("stats", pair, stats_key)


def stats_moments_rel(pair: str, stats_key: str) -> str:
    return f"{stats_rel(pair, stats_key)}/{STATS_MOMENTS}"


def stats_record_rel(pair: str, stats_key: str) -> str:
    return f"{stats_rel(pair, stats_key)}/record.json"


def map_rel(pair: str, run_key: str) -> str:
    """``maps/<pair>/<run_key>``: one fitted SlotMap + its record."""
    if pair == LEGACY_MAPS:
        raise ValueError(f"{LEGACY_MAPS!r} is the legacy-map namespace, not a pair")
    return _rel("maps", pair, run_key)


def map_file_rel(pair: str, run_key: str) -> str:
    return f"{map_rel(pair, run_key)}/map.safetensors"


def map_record_rel(pair: str, run_key: str) -> str:
    return f"{map_rel(pair, run_key)}/record.json"


def legacy_map_rel(pair: str, legacy_run_key: str) -> str:
    """``maps/legacy/<pair>/<legacy_run_key>``: a migrated read-only map (``MapEntry.legacy_run_key``, DECISIONS #35)
    with ``map.safetensors``, ``record.json`` and ``LEGACY.md`` (how its recipe differs from the clean code)."""
    if not (legacy_run_key.startswith("rc-") and len(legacy_run_key) == 15):
        raise ValueError(f"legacy run key must be 'rc-<12 hex>', got {legacy_run_key!r}")
    return _rel("maps", LEGACY_MAPS, pair, legacy_run_key)


def legacy_map_file_rel(pair: str, legacy_run_key: str) -> str:
    return f"{legacy_map_rel(pair, legacy_run_key)}/map.safetensors"


def legacy_map_record_rel(pair: str, legacy_run_key: str) -> str:
    return f"{legacy_map_rel(pair, legacy_run_key)}/record.json"


def legacy_map_notes_rel(pair: str, legacy_run_key: str) -> str:
    """``LEGACY.md``: the recipe differences of a migrated map (doc filter, over-cap prompts, BOS, truncated answers)."""
    return f"{legacy_map_rel(pair, legacy_run_key)}/LEGACY.md"


def control_rel(pair: str, control_key: str) -> str:
    """``controls/<pair>/<control_key>``: one control checkpoint + its record."""
    return _rel("controls", pair, control_key)


def control_weights_rel(pair: str, control_key: str) -> str:
    return f"{control_rel(pair, control_key)}/weights.safetensors"


def control_record_rel(pair: str, control_key: str) -> str:
    return f"{control_rel(pair, control_key)}/record.json"


def result_rel(eval_id: str, arm_segment: str, result_key: str, shard: int | None = None) -> str:
    """``results/<eval_id>/<arm_segment>/<result_key>.jsonl`` or ``.shard<i>.jsonl``."""
    if shard is not None and (isinstance(shard, bool) or not isinstance(shard, int) or shard < 0):
        raise ValueError(f"bad shard {shard!r}")
    suffix = ".jsonl" if shard is None else f".shard{shard}.jsonl"
    return f"{_rel('results', eval_id)}/{_arm(arm_segment)}/{_seg(result_key)}{suffix}"


def scores_rel(eval_id: str, arm_segment: str, result_key: str, scorer: str) -> str:
    """``results/<eval_id>/<arm_segment>/<result_key>.scores/<scorer>.jsonl``; ``scorer`` = "<name>@<version>"."""
    name, at, version = scorer.partition("@")
    if not (name and at and version and "@" not in version):
        raise ValueError(f"scorer must be '<name>@<version>', got {scorer!r}")
    return f"{_rel('results', eval_id)}/{_arm(arm_segment)}/{_seg(result_key)}.scores/{_seg(scorer)}.jsonl"


def resume_rel(owner_key: str, job_key: str) -> str:
    """``resume/<owner_key>/<job_key>``: every checkpoint of one resume unit, grouped under the artifact key that owns
    it (stats_key / run_key / control_key), so a step lists and restores its own resume state (``Step.resume_rels``)."""
    return _rel("resume", owner_key, job_key)


def resume_slot_rel(owner_key: str, job_key: str, name: str, slot: Literal["A", "B"]) -> str:
    """``resume/<owner_key>/<job_key>/<name>/<A|B>``: one alternating checkpoint slot."""
    if slot not in ("A", "B"):
        raise ValueError(f"slot must be 'A' or 'B', got {slot!r}")
    return f"{resume_rel(owner_key, job_key)}/{_rel(name, slot)}"


def run_rel(pipeline: str) -> str:
    """``runs/<pipeline>``: runner output."""
    return _rel("runs", pipeline)


def run_events_rel(pipeline: str, pod: str) -> str:
    """``runs/<pipeline>/events.<pod>.jsonl``: one file per pod (a takeover never appends to another pod's file)."""
    return f"{run_rel(pipeline)}/events.{_seg(pod)}.jsonl"


def run_plan_rel(pipeline: str) -> str:
    """``runs/<pipeline>/plan.json``: the frozen plan (logical step ids, kinds, deps); ``--replan`` diffs against it."""
    return f"{run_rel(pipeline)}/plan.json"


def run_status_rel(pipeline: str) -> str:
    return f"{run_rel(pipeline)}/status.json"


def run_log_rel(pipeline: str, step_id: str, pod: str, attempt: int) -> str:
    """``runs/<pipeline>/logs/<step_id>/<pod>-<attempt>.log``; ``step_id`` = the logical id
    (``kvt.config.keys.step_id``, ``/``-separated segments)."""
    if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 0:
        raise ValueError(f"bad attempt {attempt!r}")
    return f"{run_rel(pipeline)}/logs/{_rel(*step_id.split('/'))}/{_seg(pod)}-{attempt}.log"


def run_plot_rel(pipeline: str, plot: str, phase: Literal["screen", "full"],
                 ext: Literal["png", "json", "csv"] = "png") -> str:
    """``runs/<pipeline>/plots/<plot>-<phase>.png`` (``.json``: every plotted number; ``.csv``: the tidy table)."""
    if phase not in ("screen", "full") or ext not in ("png", "json", "csv"):
        raise ValueError(f"bad plot phase / ext {phase!r} {ext!r}")
    return f"{run_rel(pipeline)}/plots/{_seg(plot)}-{phase}.{ext}"


def writer_rel(pipeline: str) -> str:
    """``WRITERS/<pipeline>.json``: the pod claim of one pipeline (pod id, heartbeat and the logical output keys it
    writes; ``kvt/store/writer.py``). Written straight to durable, never through hot + push."""
    return f"{WRITERS}/{_seg(pipeline)}.json"


def writer_path(pipeline: str) -> Path:
    """``<durable>/WRITERS/<pipeline>.json``."""
    return durable(writer_rel(pipeline))


def migration_rel() -> str:
    """``migration``: digest maps, verify reports and the bitwise gate report."""
    return "migration"


# ------------------------------------------------------------------------------------------------- hot only
def weights_cache(kind: Literal["shm", "disk"]) -> Path:
    """HF hub cache of a model (``ModelSpec.hf_cache``): ``shm`` = RAM (/dev/shm), ``disk`` = ``<hot>/_hot/weights``."""
    if kind == "shm":
        return SHM_WEIGHTS
    if kind == "disk":
        return hot_only() / "weights"
    raise ValueError(f"hf_cache must be 'shm' or 'disk', got {kind!r}")


def venv_dir() -> Path:
    return hot_only() / "venv"


def teacher_dir() -> Path:
    """Memoized receiver hidden states of stage-2 examples (``kvt.train.teacher``)."""
    return hot_only() / "teacher"


def teacher_path(receiver: str, teacher_key: str) -> Path:
    """``_hot/teacher/<receiver>/<teacher_key>.safetensors``."""
    return teacher_dir() / _seg(receiver) / f"{_seg(teacher_key)}.safetensors"


def tokcache_dir() -> Path:
    return hot_only() / "tokcache"


def token_table(name: str) -> Path:
    """``<hot>/tokcache/<name>`` (durable eval token table); adopts a copy left in ``_hot/tokcache/`` by older code."""
    path = hot(_rel(TOKEN_TABLES, name))
    old = tokcache_dir() / name
    if not path.exists() and old.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{name}.{os.getpid()}.adopt")
        tmp.write_bytes(old.read_bytes())
        os.replace(tmp, path)
    return path


def captures_dir() -> Path:
    """rwridge CaptureSets."""
    return hot_only() / "captures"


def scorer_envs_dir() -> Path:
    return hot_only() / "scorer_envs"


def scorer_env_dir(scorer: str) -> Path:
    """``_hot/scorer_envs/<scorer>@<version>``."""
    return scorer_envs_dir() / _seg(scorer)


def ledger_path() -> Path:
    """The runner's sqlite ledger."""
    return hot_only() / "ledger.sqlite"


def push_ledger_path() -> Path:
    """The push writer's sqlite ledger."""
    return hot_only() / "push.sqlite"


def push_lock_path() -> Path:
    """The one-I/O-stream flock of the push / restore writer."""
    return hot_only() / "push.lock"


def restore_displaced_dir() -> Path:
    """Hot files a restore replaced (``<relpath>.<unix ts>``; files over 100 MB are deleted instead)."""
    return hot_only() / "restore_displaced"


def setup_log_dir() -> Path:
    """``scripts/pod_setup.sh`` logs."""
    return hot_only() / "setup"


def runner_log_path() -> Path:
    """The detached runner's own log."""
    return hot_only() / "runner.log"


def ratelimit_dir() -> Path:
    """Hot-disk directory of the cross-process OpenRouter fcntl locks (critic #22)."""
    return hot_only() / "ratelimit"


def ratelimit_paths(endpoint: str) -> tuple[Path, Path]:
    """(``<endpoint>.lock``, ``<endpoint>.next``) of one OpenRouter endpoint's spacing limiter."""
    d = ratelimit_dir()
    return d / f"{_seg(endpoint)}.lock", d / f"{_seg(endpoint)}.next"
