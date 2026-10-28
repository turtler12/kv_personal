"""Every artifact path of kvt and the ONLY reader of ``KVT_*`` variables (and writer of ``TRITON_PTXAS_PATH``).
Code writes to hot (``$KVT_HOT``); the push writer mirrors hot to durable (``$KVT_DURABLE``) by relpath, so every
artifact is named by a POSIX relpath (``*_rel``) resolved with :func:`hot` / :func:`durable`. ``<hot>/_hot/`` is
never pushed; :func:`pushable` is the durable table. Roots are re-read on every call (tests point them at tmp dirs).
"""

from __future__ import annotations

import os
import socket
from pathlib import Path, PurePosixPath
from typing import Literal

ENV_DURABLE = "KVT_DURABLE"
ENV_HOT = "KVT_HOT"
ENV_POD = "KVT_POD"
ENV_OWNER = "KVT_OWNER"
ENV_RUNPOD_POD = "RUNPOD_POD_ID"
ENV_CONFIGS = "KVT_CONFIGS"
ENV_TP_LOCKSTEP = "KVT_TP_LOCKSTEP"
ENV_VLLM_RUN = "KVT_VLLM_RUN"
ENV_TP_TIMEOUT = "KVT_TP_TIMEOUT_S"
ENV_TP_SOURCE_SHARDED = "KVT_TP_SOURCE_SHARDED"
ENV_TWO_PHASE = "KVT_TWO_PHASE"
ENV_MEM_SCALE = "KVT_MEM_SCALE"                  # 0.5 ** the step's OOM count
ENV_FREE_RESERVE = "KVT_FREE_RESERVE_GB"         # GB per GPU a step leaves free (a vLLM server beside it)
ENV_TP_SPLIT_SOURCE = "KVT_TP_SPLIT_SOURCE"
ENV_FP8_KERNEL_DIR = "KVT_FP8_KERNEL_DIR"
ENV_MEM_TRACE = "KVT_MEM_TRACE"
ENV_MEM_HISTORY = "KVT_MEM_HISTORY"
ENV_MEM_HISTORY_PACKS = "KVT_MEM_HISTORY_PACKS"
ENV_SLOW_LOG = "KVT_SLOW_LOG"                    # the step's slow-path file (kvt.slow), set by the runner
ENV_ALLOW_SLOW = "KVT_ALLOW_SLOW"                # SpeedConfig.allow_slow of the step (comma-joined), set by the runner
ENV_SLOW_ANY = "KVT_ALLOW_FALLBACK"              # 1 = every slow path may run (kvt.slow)
ENV_TRITON_PTXAS = "TRITON_PTXAS_PATH"
HOT_ONLY = "_hot"
SHM_WEIGHTS = Path("/dev/shm/hf-hub")
ARM_KINDS = ("native", "mapped", "control")
WRITERS = "WRITERS"
STATS_MOMENTS = "moments.safetensors"   # hot-only unless push_stats
MOMENTS_CKPT = "moments"                # == kvt.stats.capture.CKPT_NAME
STAGE1_BASE = ("stage1_map.safetensors", "stage1_record.json")   # resume/<owner>/<job>/<file>: durable (kvt.fit)
STAGE2_CKPT = "stage2"                  # == kvt.methods.kl_distill.CKPT_NAME
LEGACY_MAPS = "legacy"                  # never a pair name


class RootNotSet(RuntimeError):
    """``KVT_DURABLE`` / ``KVT_HOT`` is unset or not an absolute path."""


# ---- roots
def _root(var: str) -> Path:
    value = os.environ.get(var, "")
    if not value:
        raise RootNotSet(f"${var} is not set (scripts/env.sh sets KVT_DURABLE and KVT_HOT)")
    path = Path(value)
    if not path.is_absolute():
        raise RootNotSet(f"${var} must be an absolute path, got {value!r}")
    return path


def durable_root() -> Path:
    """``$KVT_DURABLE``: the shared volume, written only by the push writer."""
    return _root(ENV_DURABLE)


def hot_root() -> Path:
    """``$KVT_HOT``: local disk; every step writes here."""
    return _root(ENV_HOT)


def hot_only() -> Path:
    """``<hot>/_hot``: hot-only state (weights, venvs, ledgers, ...), never pushed."""
    return hot_root() / HOT_ONLY


def pod_id() -> str:
    """The pod id: ``$KVT_POD``, else ``$RUNPOD_POD_ID``, else the host name."""
    pod = os.environ.get(ENV_POD, "") or os.environ.get(ENV_RUNPOD_POD, "") or socket.gethostname()
    return _seg(pod)


def run_owner() -> str:
    """The session owning a runner started here: ``$KVT_OWNER`` (``pod.sh up`` passes the registry's), else ""."""
    return os.environ.get(ENV_OWNER, "").strip()


def vllm_run_root() -> Path:
    """Run directories of this host's vLLM servers: ``$KVT_VLLM_RUN``, else ``/dev/shm/kvt_vllm``."""
    return Path(os.environ.get(ENV_VLLM_RUN, "") or "/dev/shm/kvt_vllm")


def tp_lockstep() -> bool:
    """``$KVT_TP_LOCKSTEP`` = 1: TP ranks run the ``kvt.dist.tp.lockstep`` debug checks."""
    return os.environ.get(ENV_TP_LOCKSTEP, "") == "1"


def tp_timeout_s() -> float | None:
    """``$KVT_TP_TIMEOUT_S``: seconds a TP collective may wait (unset / empty: None = caller's default)."""
    value = os.environ.get(ENV_TP_TIMEOUT, "")
    return float(value) if value else None


def tp_source_sharded() -> bool | None:
    """``$KVT_TP_SOURCE_SHARDED`` as set by the runner: True / False = plan shards / replicates the source;
    None when unset or not ``"0"`` / ``"1"``.
    """
    value = os.environ.get(ENV_TP_SOURCE_SHARDED)
    return None if value not in ("0", "1") else value == "1"


def two_phase() -> bool | None:
    """``$KVT_TWO_PHASE`` as set by the runner: True / False = the step runs its two models one at a time / together;
    None when unset or not ``"0"`` / ``"1"``."""
    value = os.environ.get(ENV_TWO_PHASE)
    return None if value not in ("0", "1") else value == "1"


def mem_scale() -> float | None:
    """``$KVT_MEM_SCALE`` as the runner sets it (in (0, 1]); None when unset or unreadable."""
    try:
        value = float(os.environ.get(ENV_MEM_SCALE, ""))
    except ValueError:
        return None
    return min(1.0, max(1e-3, value))


def free_reserve_gb() -> float:
    """``$KVT_FREE_RESERVE_GB`` as the runner sets it beside a vLLM server; 0 when unset or unreadable."""
    try:
        return max(0.0, float(os.environ.get(ENV_FREE_RESERVE, "")))
    except ValueError:
        return 0.0


def tp_split_source() -> bool:
    """``$KVT_TP_SPLIT_SOURCE`` not ``"0"`` (default on): TP stages split a replicated source's prefills over ranks
    and all-gather the slots (bitwise the same slots).
    """
    return os.environ.get(ENV_TP_SPLIT_SOURCE, "1") != "0"


def mem_trace() -> bool:
    """``$KVT_MEM_TRACE`` set and not ``"0"``: stage 2 logs per-pack CUDA memory."""
    return os.environ.get(ENV_MEM_TRACE, "") not in ("", "0")


def mem_history() -> tuple[Path | None, int]:
    """(``$KVT_MEM_HISTORY`` dir or None, ``$KVT_MEM_HISTORY_PACKS`` default 4): stage-2 allocator-history snapshots."""
    value = os.environ.get(ENV_MEM_HISTORY, "")
    return (Path(value) if value else None), int(os.environ.get(ENV_MEM_HISTORY_PACKS, "") or 4)


def fp8_kernel_dir_env() -> str | None:
    """``$KVT_FP8_KERNEL_DIR``: a local finegrained-fp8 kernel snapshot dir (unset / empty: None)."""
    return os.environ.get(ENV_FP8_KERNEL_DIR) or None


def slow_log() -> Path | None:
    """``$KVT_SLOW_LOG``: where this step appends its slow-path reports (unset / empty: None, log only)."""
    v = os.environ.get(ENV_SLOW_LOG)
    return Path(v) if v else None


def allow_slow() -> list[str]:
    """``$KVT_ALLOW_SLOW``: the step's ``[speed] allow_slow`` patterns (comma-joined; unset: none)."""
    return [p for p in os.environ.get(ENV_ALLOW_SLOW, "").split(",") if p]


def allow_fallback() -> bool:
    """``$KVT_ALLOW_FALLBACK`` = 1: every slow path may run."""
    return os.environ.get(ENV_SLOW_ANY) == "1"


def triton_ptxas() -> str | None:
    """``$TRITON_PTXAS_PATH`` (unset / empty: None): the ptxas Triton compiles with."""
    return os.environ.get(ENV_TRITON_PTXAS) or None


def set_triton_ptxas(path: str) -> None:
    """Set ``$TRITON_PTXAS_PATH`` for this process and its children (affects kernels compiled after the call)."""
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
    """Whether ``rel`` is durable (pushed and restored): ``data``, ``policy``, ``maps``, ``controls``, ``results``,
    ``runs``, stats records, resume slots, stage-1 bases and ``tokcache/*.json``; everything else is hot-only.
    """
    parts = _check_rel(rel).parts
    top = parts[0]
    if top == TOKEN_TABLES:
        return len(parts) == 2 and parts[1].endswith(".json")
    if top == "policy":
        return "_raw" not in parts
    if top == "stats":
        return stats or (len(parts) == 4 and parts[3] == "record.json")
    if top == "resume":
        if len(parts) == 4:
            return parts[3] in STAGE1_BASE
        return len(parts) == 6 and parts[4] in ("A", "B") and (stats or parts[3] != MOMENTS_CKPT)
    return top in DURABLE_TOPS


# ---- relpaths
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
    """``data/<pin>``: a pinned input."""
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


def control_rel(pair: str, control_key: str) -> str:
    """``controls/<pair>/<control_key>``: one control checkpoint + its record."""
    return _rel("controls", pair, control_key)


def control_record_rel(pair: str, control_key: str) -> str:
    return f"{control_rel(pair, control_key)}/record.json"


def result_rel(eval_id: str, arm_segment: str, result_key: str, shard: int | None = None) -> str:
    """``results/<eval_id>/<arm_segment>/<result_key>.jsonl`` or ``.shard<i>.jsonl``."""
    if shard is not None and (isinstance(shard, bool) or not isinstance(shard, int) or shard < 0):
        raise ValueError(f"bad shard {shard!r}")
    suffix = ".jsonl" if shard is None else f".shard{shard}.jsonl"
    return f"{_rel('results', eval_id)}/{_arm(arm_segment)}/{_seg(result_key)}{suffix}"


def resume_rel(owner_key: str, job_key: str) -> str:
    """``resume/<owner_key>/<job_key>``: one resume unit's checkpoints, grouped under the owning artifact key."""
    return _rel("resume", owner_key, job_key)


def run_rel(pipeline: str) -> str:
    """``runs/<pipeline>``: runner output."""
    return _rel("runs", pipeline)


def run_events_rel(pipeline: str, pod: str) -> str:
    """``runs/<pipeline>/events.<pod>.jsonl``: one file per pod."""
    return f"{run_rel(pipeline)}/events.{_seg(pod)}.jsonl"


def run_plan_rel(pipeline: str) -> str:
    """``runs/<pipeline>/plan.json``: the last plan; ``kvt run --plan`` diffs against it."""
    return f"{run_rel(pipeline)}/plan.json"


def run_status_rel(pipeline: str) -> str:
    return f"{run_rel(pipeline)}/status.json"


def run_log_rel(pipeline: str, step_id: str, pod: str, attempt: int) -> str:
    """``runs/<pipeline>/logs/<step_id>/<pod>-<attempt>.log``."""
    if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 0:
        raise ValueError(f"bad attempt {attempt!r}")
    return f"{run_rel(pipeline)}/logs/{_rel(*step_id.split('/'))}/{_seg(pod)}-{attempt}.log"


def run_slow_rel(log_rel: str) -> str:
    """The slow-path file beside step log ``log_rel`` (``...-<attempt>.slow.jsonl``)."""
    return log_rel.removesuffix(".log") + ".slow.jsonl"


def run_plot_rel(pipeline: str, plot: str, phase: Literal["screen", "full"],
                 ext: Literal["png", "json", "csv"] = "png") -> str:
    """``runs/<pipeline>/plots/<plot>-<phase>.png`` (+ ``.json`` / ``.csv``)."""
    if phase not in ("screen", "full") or ext not in ("png", "json", "csv"):
        raise ValueError(f"bad plot phase / ext {phase!r} {ext!r}")
    return f"{run_rel(pipeline)}/plots/{_seg(plot)}-{phase}.{ext}"


def writer_rel(pipeline: str) -> str:
    """``WRITERS/<pipeline>.json``: a pipeline's pod claim; written straight to durable, never via push."""
    return f"{WRITERS}/{_seg(pipeline)}.json"


def writer_path(pipeline: str) -> Path:
    """``<durable>/WRITERS/<pipeline>.json``."""
    return durable(writer_rel(pipeline))


# ---- hot only
def weights_cache(kind: Literal["shm", "disk"]) -> Path:
    """HF hub cache of a model: ``shm`` = /dev/shm, ``disk`` = ``<hot>/_hot/weights``."""
    if kind == "shm":
        return SHM_WEIGHTS
    if kind == "disk":
        return hot_only() / "weights"
    raise ValueError(f"hf_cache must be 'shm' or 'disk', got {kind!r}")


def teacher_dir() -> Path:
    """Memoized receiver hidden states of stage-2 examples (``kvt.train.teacher``)."""
    return hot_only() / "teacher"


def teacher_path(receiver: str, teacher_key: str) -> Path:
    """``_hot/teacher/<receiver>/<teacher_key>.safetensors``."""
    return teacher_dir() / _seg(receiver) / f"{_seg(teacher_key)}.safetensors"


def scratch_dir(where: str = "") -> Path:
    """Pod-local scratch of two-phase steps' slots (``speed.scratch_dir``; "" = ``<hot>/_hot/scratch``)."""
    return Path(where) if where else hot_only() / "scratch"


def tokcache_dir() -> Path:
    return hot_only() / "tokcache"


def token_table(name: str) -> Path:
    """``<hot>/tokcache/<name>`` (durable eval token table); adopts a copy left in ``_hot/tokcache/``."""
    path = hot(_rel(TOKEN_TABLES, name))
    old = tokcache_dir() / name
    if not path.exists() and old.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{name}.{os.getpid()}.adopt")
        tmp.write_bytes(old.read_bytes())
        os.replace(tmp, path)
    return path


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


def ratelimit_dir() -> Path:
    """Hot-disk dir of the cross-process OpenRouter fcntl locks."""
    return hot_only() / "ratelimit"


def ratelimit_paths(endpoint: str) -> tuple[Path, Path]:
    """(``<endpoint>.lock``, ``<endpoint>.next``) of one OpenRouter endpoint's limiter."""
    d = ratelimit_dir()
    return d / f"{_seg(endpoint)}.lock", d / f"{_seg(endpoint)}.next"
