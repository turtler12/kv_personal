"""Every artifact / step / resume key of kvt: ``h16`` = the first 16 hex chars of sha256 over the canonical JSON of a
small, explicit payload. The payload of each key is fixed by scratchpads/cleanup/SCHEMAS.md section 2.

Canonical JSON: dataclasses as objects of every field (the ``kind`` tags included), tuples / lists as lists, Mappings
as objects with string keys, ``sort_keys``, compact separators, ``ensure_ascii=False``, no NaN / inf, floats by
``repr``. Sets are refused (no stable order; callers sort).

What never enters a key: GPU model / count, transformers / torch versions, host, code commit, paths, ``n``,
``screen_n``, shards, batch sizes, any ``SpeedConfig`` knob, layouts, placements, retries and pair / map / control
names. They are recorded in headers and records instead. Every key builder walks its payload and refuses those
names (:data:`FORBIDDEN_FIELDS`), so a provenance mapping passed by mistake fails loudly instead of forking keys.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kvt.config.schema import ControlConfig, DocSetConfig, EvalSpec, MethodConfig, ModelSpec, Sampling
    from kvt.evals.base import ArmId, ItemSet
    from kvt.stats.base import FeatureGroup

FORBIDDEN_FIELDS = frozenset({"gpu", "gpus", "gpu_model", "tf", "transformers", "torch", "host", "code_commit",
                              "env", "served", "speed", "layout", "placement", "screen_n", "shard", "n_shards",
                              "retries"})
STEP_EXTENTS: dict[str, frozenset[str]] = {
    "eval": frozenset({"n", "phase"}), "native": frozenset({"n", "phase"}), "traces": frozenset({"n", "phase"}),
    "score": frozenset({"scorer", "n"}), "answers": frozenset({"rows"}), "plot": frozenset({"plot", "phase"}),
    "scorer_env": frozenset({"scorer"}), "parity": frozenset({"endpoint", "n"}),
    "stats": frozenset(), "fit": frozenset(), "control": frozenset(),
}
JOB_KINDS = frozenset({"moments", "captures", "select_k", "nrmse", "stage2", "attn_calib", "control"})
THINKING_RULES = frozenset({"toggle", "always", "never"})
ITEM_SETS = frozenset({"eval", "task_train", "task_val"})


class KeyPayloadError(ValueError):
    """A key payload is malformed or carries a field that must never be hashed."""


# ------------------------------------------------------------------------------------------------- canonical JSON
def _plain(o: object) -> object:
    if o is None or isinstance(o, bool | int | float | str):
        return o
    if is_dataclass(o) and not isinstance(o, type):
        return {f.name: _plain(getattr(o, f.name)) for f in fields(o)}
    if isinstance(o, Mapping):
        out: dict[str, object] = {}
        for k, v in o.items():
            if not isinstance(k, str):
                raise TypeError(f"canonical JSON needs string keys, got {k!r}")
            out[k] = _plain(v)
        return out
    if isinstance(o, list | tuple):
        return [_plain(x) for x in o]
    raise TypeError(f"not canonical-JSON serialisable: {type(o).__name__} {o!r}")


def plain(obj: object) -> object:
    """``obj`` as plain JSON values (dataclasses -> dicts, tuples -> lists, Mappings -> dicts)."""
    return _plain(obj)


def canonical_json(obj: object) -> str:
    """The one serialisation every key hashes (see module docstring)."""
    return json.dumps(_plain(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def h16(obj: object) -> str:
    """First 16 hex chars of sha256(canonical_json(obj))."""
    return hashlib.sha256(canonical_json(obj).encode()).hexdigest()[:16]


def _forbidden(o: object, where: str) -> None:
    if isinstance(o, Mapping):
        for k, v in o.items():
            if k in FORBIDDEN_FIELDS:
                raise KeyPayloadError(f"{where}.{k}: {k!r} must never be hashed (record it in a header instead)")
            _forbidden(v, f"{where}.{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o):
            _forbidden(v, f"{where}[{i}]")


def _key(payload: Mapping[str, object]) -> str:
    plain_payload = _plain(payload)
    _forbidden(plain_payload, "key")
    return h16(plain_payload)


# ------------------------------------------------------------------------------------------------- artifact keys
def answers_key(*, receiver: ModelSpec, prompt_set: str, prompt_sha: str, cap: int, sampling: Mapping[str, Sampling],
                thinking_rule: str, stop_ids: tuple[int, ...], seed_rule: Mapping[str, object],
                backend: Mapping[str, object]) -> str:
    """Key of an answer set (``policy/<receiver>/<answers_key>``). ``sampling`` keyed ``think`` / ``nothink``;
    ``stop_ids`` hashed sorted (a set); ``backend`` = ``BackendId.identity()`` or the migrated legacy multi-provider
    identity. Row count, index map, notes and provenance are NOT hashed, so extending a set keeps its key."""
    if not sampling or not set(sampling) <= {"think", "nothink"}:
        raise KeyPayloadError(f"sampling keys must be think / nothink, got {sorted(sampling)}")
    if thinking_rule not in THINKING_RULES:
        raise KeyPayloadError(f"thinking_rule must be one of {sorted(THINKING_RULES)}, got {thinking_rule!r}")
    if cap < 1:
        raise KeyPayloadError(f"cap must be >= 1, got {cap}")
    return _key({"format": "kvt-answers-v1", "receiver": receiver.identity(), "prompt_set": prompt_set,
                 "prompt_sha": prompt_sha, "cap": cap, "sampling": dict(sampling), "thinking_rule": thinking_rule,
                 "stop_ids": sorted(set(stop_ids)), "seed_rule": seed_rule, "backend": backend})


def stats_key(*, source: ModelSpec, receiver: ModelSpec, docs: DocSetConfig, docs_sha: str,
              groups: tuple[FeatureGroup, ...], target_cov: bool, scheme: str) -> str:
    """Key of stage-1 moments (``stats/<pair>/<stats_key>``). nu-free: the nu variants of a recipe share it."""
    return _key({"format": "kvt-stats-v1", "source": source.identity(), "receiver": receiver.identity(), "docs": docs,
                 "docs_sha": docs_sha, "groups": list(groups), "target_cov": target_cov, "scheme": scheme})


def run_key(*, method: MethodConfig, source: ModelSpec, receiver: ModelSpec, docs_sha: str,
            stage2_inputs: str | None) -> str:
    """Key of a fitted map (``maps/<pair>/<run_key>``): every method field + seed, both identities, both training
    identities, the stage-1 doc-set sha and ``stage2_inputs`` (answers_key | canonical {"train", "val"} trace result
    keys | corpus doc-set sha | None without stage 2)."""
    if method.stage2 is None and stage2_inputs is not None:
        raise KeyPayloadError("a method without stage 2 has no stage2_inputs")
    return _key({"format": "kvt-run-v1", "method": method, "source": source.identity(),
                 "receiver": receiver.identity(),
                 "train": {"source": source.train_identity(), "receiver": receiver.train_identity()},
                 "docs_sha": docs_sha, "stage2_inputs": stage2_inputs})


def arm_fields(arm: ArmId, models: Mapping[str, ModelSpec]) -> dict[str, object]:
    """The keyed fields of an arm: native / qonly ``{kind, model, backend}``; mapped ``{kind, map, source, receiver,
    map_dtype}``; control ``{kind, model, ckpt}``. ``models`` = ModelSpec by name. Labels and pair names are not keyed."""
    def ident(name: str | None) -> dict[str, object]:
        if name is None or name not in models:
            raise KeyPayloadError(f"arm {arm.label!r}: no ModelSpec for {name!r}")
        return models[name].identity()

    if arm.kind in ("native", "qonly"):
        return {"kind": arm.kind, "model": ident(arm.model), "backend": arm.backend.identity()}
    if arm.kind == "mapped":
        return {"kind": "mapped", "map": arm.map_digest, "source": ident(arm.source), "receiver": ident(arm.model),
                "map_dtype": arm.map_dtype}
    return {"kind": "control", "model": ident(arm.model), "ckpt": arm.ckpt_digest}


def result_key(*, spec: EvalSpec, bench_version: str, items: ItemSet, arm: Mapping[str, object]) -> str:
    """Key of a result RowLog (``results/<eval>/<arm_seg>/<result_key>.jsonl``): eval id, bench + version, item set,
    the hashed protocol (``EvalSpec.protocol()``) and :func:`arm_fields`. n / screen / shards / GPU never enter."""
    if items not in ITEM_SETS:
        raise KeyPayloadError(f"items must be one of {sorted(ITEM_SETS)}, got {items!r}")
    if items != "eval" and not spec.task_splits:
        raise KeyPayloadError(f"{spec.id}: items {items!r} needs an eval with task splits")
    if spec.mode == "traces" and items == "eval":
        raise KeyPayloadError(f"{spec.id}: traces protocol runs on task_train / task_val items")
    return _key({"format": "kvt-result-v1", "eval": spec.id, "bench": spec.bench, "bench_version": bench_version,
                 "items": items, "protocol": spec.protocol(), "arm": arm})


def control_key(*, control: ControlConfig, model: ModelSpec, receiver: ModelSpec, data_key: str) -> str:
    """Key of a control checkpoint (``controls/<pair>/<control_key>``): the control config, the trained source's
    identity + training identity, the receiver (teacher / traces) identity and the data key (= the control's
    ``Stage2Data.inputs_key``: canonical {"train", "val"} result keys of the target rows it reads (lora_kl traces; sft
    ``traces`` / ``eval_rows`` targets), or the gold-target sha)."""
    return _key({"format": "kvt-control-v1", "control": control, "model": model.identity(),
                 "receiver": receiver.identity(), "train": {"model": model.train_identity()}, "data_key": data_key})


def score_name(scorer: str, version: str) -> str:
    """``"<scorer>@<version>"`` (file name of a score RowLog; not hashed)."""
    for part in (scorer, version):
        if not part or any(c in part for c in "@/\\\0"):
            raise KeyPayloadError(f"bad scorer name / version {scorer!r} {version!r}")
    return f"{scorer}@{version}"


def teacher_key(*, receiver: ModelSpec, example_id: str, tokens_sha: str, teacher_topk: int | None) -> str:
    """Key of a persisted held-out teacher (``_hot/teacher/<receiver>/<teacher_key>.safetensors``)."""
    return _key({"receiver": receiver.identity(), "example": example_id, "tokens": tokens_sha,
                 "teacher_topk": teacher_topk})


# ------------------------------------------------------------------------------------------------- step / job keys
def step_key(kind: str, output_key: str, extent: Mapping[str, object]) -> str:
    """The DAG node digest (``StepKey.digest``): kind, its primary output key and its extent. Extent keys per kind are
    fixed (:data:`STEP_EXTENTS`: eval / native / traces {n, phase}; score {scorer, n}; answers {rows}; plot {plot,
    phase}; scorer_env {scorer}; parity {endpoint, n}; stats / fit / control {}), so batch or GPU knobs cannot leak in."""
    if kind not in STEP_EXTENTS:
        raise KeyPayloadError(f"unknown step kind {kind!r} (known: {sorted(STEP_EXTENTS)})")
    if set(extent) != STEP_EXTENTS[kind]:
        raise KeyPayloadError(f"step {kind!r} extent must have exactly {sorted(STEP_EXTENTS[kind])}, got {sorted(extent)}")
    return _key({"kind": kind, "out": output_key, "extent": extent})


def job_key(kind: str, owner_key: str, inputs: Mapping[str, object]) -> str:
    """A resume unit (``resume/<job_key>/``): kind, the owner key (stats_key / run_key / control_key) and the inputs
    the resumed state depends on (e.g. ``{"base": digest, "data": Stage2Data.sha}``)."""
    if kind not in JOB_KINDS:
        raise KeyPayloadError(f"unknown job kind {kind!r} (known: {sorted(JOB_KINDS)})")
    return _key({"kind": kind, "owner": owner_key, "inputs": inputs})
