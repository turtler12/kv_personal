"""Every artifact / step / resume key: ``h16`` = first 16 hex of sha256 over canonical JSON of an explicit payload.

Canonical JSON: dataclasses as objects (``KEY_NEUTRAL`` fields only when non-default), sorted keys, compact, no NaN;
sets refused. Run-irrelevant fields (GPU, versions, paths, ``n``, shards, speed knobs) are refused in artifact keys
(:data:`FORBIDDEN_FIELDS`). Each key hashes exactly the globals sections its artifact reads.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import fields, is_dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kvt.config.schema import ControlConfig, EvalSpec, GlobalsConfig, MethodConfig, ModelSpec, SamplingProfiles
    from kvt.evals.base import ArmId, ItemSet
    from kvt.stats.base import FeatureGroup

FORBIDDEN_FIELDS = frozenset({"gpu", "gpus", "gpu_model", "tf", "transformers", "torch", "host", "code_commit",
                              "env", "served", "speed", "layout", "placement", "screen_n", "shard", "n_shards",
                              "retries", "tensor_parallel"})
STEP_EXTENTS: dict[str, frozenset[str]] = {
    "eval": frozenset({"n", "phase", "shard"}), "native": frozenset({"n", "phase", "shard"}),
    "traces": frozenset({"n", "phase", "shard"}), "export": frozenset({"n", "phase", "shard"}),
    "score": frozenset({"scorer", "n"}), "answers": frozenset({"rows"}), "plot": frozenset({"plot", "phase"}),
    "scorer_env": frozenset({"scorer"}), "weights": frozenset(),
    "stats": frozenset(), "fit": frozenset(), "control": frozenset(),
}
JOB_KINDS = frozenset({"moments", "stage1", "stage2", "control"})
THINKING_RULES = frozenset({"toggle", "always", "never"})
ITEM_SETS = frozenset({"eval", "task_train", "task_val"})


class KeyPayloadError(ValueError):
    """A key payload is malformed or carries a field that must never be hashed."""


def _plain(o: object) -> object:
    if o is None or isinstance(o, bool | int | float | str):
        return o
    if is_dataclass(o) and not isinstance(o, type):
        return {f.name: _plain(getattr(o, f.name)) for f in fields(o)
                if not (f.metadata.get("key_neutral") and getattr(o, f.name) == f.default)}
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
    """The one serialisation every key hashes."""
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


def _schemes(slot_schemes: Mapping[str, str]) -> dict[str, str]:
    if set(slot_schemes) != {"source", "receiver"} or not all(isinstance(v, str) and v for v in slot_schemes.values()):
        raise KeyPayloadError(f"slot_schemes must map source and receiver to ModelAdapter.SLOT_SCHEME, "
                              f"got {dict(slot_schemes)!r}")
    return dict(slot_schemes)


def answers_key(*, receiver: ModelSpec, prompt_sha: str, cap: int, thinking_rule: str, stop_ids: tuple[int, ...],
                seed_rule: Mapping[str, object], index_rule: str, backend: Mapping[str, object],
                rules: GlobalsConfig) -> str:
    """Key of an answer set; ``prompt_sha`` = the prompt set's CONTENT sha. Row count is not hashed, so extending a set
    keeps its key."""
    if thinking_rule not in THINKING_RULES:
        raise KeyPayloadError(f"thinking_rule must be one of {sorted(THINKING_RULES)}, got {thinking_rule!r}")
    if cap < 1:
        raise KeyPayloadError(f"cap must be >= 1, got {cap}")
    if not index_rule:
        raise KeyPayloadError("index_rule must name the row -> seed index rule")
    return _key({"format": "kvt-answers-v2", "receiver": receiver.identity(), "prompt_sha": prompt_sha, "cap": cap,
                 "thinking_rule": thinking_rule, "stop_ids": sorted(set(stop_ids)), "seed_rule": seed_rule,
                 "index_rule": index_rule, "backend": backend,
                 "globals": rules.part("sampling", "reask", sampling=receiver.sampling)})


def stats_key(*, source: ModelSpec, receiver: ModelSpec, docs_sha: str, stride: int, context_len: int,
              groups: tuple[FeatureGroup, ...], target_cov: bool, scheme: str, slot_schemes: Mapping[str, str],
              rules: GlobalsConfig) -> str:
    """Key of stage-1 moments; ``docs_sha`` = token sha of the selected docs. nu-free: nu variants share it."""
    if stride < 1 or context_len < 1:
        raise KeyPayloadError(f"stride and context_len must be >= 1, got {stride}, {context_len}")
    return _key({"format": "kvt-stats-v3", "source": source.identity(), "receiver": receiver.identity(),
                 "docs_sha": docs_sha, "stride": stride, "context_len": context_len, "groups": list(groups),
                 "target_cov": target_cov, "scheme": scheme, "slot_schemes": _schemes(slot_schemes),
                 "globals": rules.part("docs")})


def run_globals(method: MethodConfig) -> tuple[str, ...]:
    """The globals sections a map reads: ``docs`` + ``fit``; + ``stage2`` with a stage 2; + ``traces`` on trace data."""
    st2 = method.stage2
    if st2 is None:
        return ("docs", "fit")
    return ("docs", "fit", "stage2", "traces") if st2.data.kind == "traces" else ("docs", "fit", "stage2")


def run_key(*, method: MethodConfig, source: ModelSpec, receiver: ModelSpec, docs_sha: str,
            stage2_inputs: Mapping[str, str | None] | None, slot_schemes: Mapping[str, str],
            rules: GlobalsConfig) -> str:
    """Key of a fitted map; ``stage2_inputs`` = the stage-2 data's ``inputs_key`` mapping (None iff no stage 2)."""
    if (method.stage2 is None) != (stage2_inputs is None):
        raise KeyPayloadError("stage2_inputs is set iff the method has a stage 2")
    return _key({"format": "kvt-run-v3", "method": method, "source": source.identity(),
                 "receiver": receiver.identity(),
                 "train": {"source": source.train_identity(), "receiver": receiver.train_identity()},
                 "slot_schemes": _schemes(slot_schemes), "docs_sha": docs_sha,
                 "stage2_inputs": None if stage2_inputs is None else dict(stage2_inputs),
                 "globals": rules.part(*run_globals(method))})


def arm_fields(arm: ArmId, models: Mapping[str, ModelSpec]) -> dict[str, object]:
    """The keyed fields of an arm (``models`` = ModelSpec by name); labels and pair names are not keyed."""
    def ident(name: str | None) -> dict[str, object]:
        if name is None or name not in models:
            raise KeyPayloadError(f"arm {arm.label!r}: no ModelSpec for {name!r}")
        return models[name].identity()

    if arm.kind in ("native", "qonly"):
        return {"kind": arm.kind, "model": ident(arm.model), "backend": arm.backend.identity()}
    if arm.kind == "mapped":
        out: dict[str, object] = {"kind": "mapped", "map": arm.map_digest, "source": ident(arm.source),
                                  "receiver": ident(arm.model), "map_dtype": arm.map_dtype, "native_head": True}
        if arm.native_slots is not None:   # experiment-only oracle; absent = every existing key unchanged
            out["native_slots"] = sorted(arm.native_slots)
        if arm.rerun_tag is not None:   # experiment-only rerun; absent = every existing key unchanged
            out["rerun_tag"] = arm.rerun_tag
        if arm.native_blend is not None:   # likewise: absent = the full native splice's key unchanged
            out["native_blend"] = arm.native_blend
        if arm.native_swap is not None:    # likewise
            out["native_swap"] = arm.native_swap
        if arm.native_mix is not None and arm.native_mix != 1.0:   # oracle blend; 1.0 = the plain oracle's key
            out["native_mix"] = float(arm.native_mix)
        if arm.native_op not in (None, "blend"):   # oracle swap op; blend = every earlier oracle key
            out["native_op"] = str(arm.native_op)
        if arm.native_tau not in (None, 1.0):
            out["native_tau"] = float(arm.native_tau)
        if arm.map_gain not in (None, 1.0):   # map-side gain; absent = every existing key unchanged
            out["map_gain"] = float(arm.map_gain)   # type: ignore[arg-type]
            out["map_gain_slots"] = sorted(arm.map_gain_slots or ())
        if arm.map_gain_layers is not None:   # per-layer map-side gains; absent = every existing key unchanged
            out["map_gain_slots"] = sorted(arm.map_gain_slots or ())
            out["map_gain_layers"] = [[int(k), round(float(g), 4)] for k, g in sorted(arm.map_gain_layers)]
        if arm.map_overlay is not None:   # map overlay (sha of its file); absent = every existing key unchanged
            out["map_overlay"] = str(arm.map_overlay)
        return out
    return {"kind": "control", "model": ident(arm.model), "ckpt": arm.ckpt_digest}


def result_globals(spec: EvalSpec) -> tuple[str, ...]:
    """The globals sections an eval reads."""
    gen = ("sampling", "loop") if spec.generates else ()
    return ("items", "evals", *gen, f"benches.{spec.bench}")


def result_key(*, spec: EvalSpec, bench_version: str, items: ItemSet, arm: Mapping[str, object],
               sampling: SamplingProfiles, rules: GlobalsConfig) -> str:
    """Key of a result RowLog; ``sampling`` = the DECODING model's profiles. n / shards / GPU never enter."""
    if items not in ITEM_SETS:
        raise KeyPayloadError(f"items must be one of {sorted(ITEM_SETS)}, got {items!r}")
    if items != "eval" and not spec.task_splits:
        raise KeyPayloadError(f"{spec.id}: items {items!r} needs an eval with task splits")
    if spec.mode == "traces" and items == "eval":
        raise KeyPayloadError(f"{spec.id}: traces protocol runs on task_train / task_val items")
    return _key({"format": "kvt-result-v2", "eval": spec.id, "bench": spec.bench, "bench_version": bench_version,
                 "items": items, "protocol": spec.protocol(), "arm": arm,
                 "globals": rules.part(*result_globals(spec), sampling=sampling)})


def control_key(*, control: ControlConfig, model: ModelSpec, receiver: ModelSpec, data_key: str,
                rules: GlobalsConfig) -> str:
    """Key of a control checkpoint; ``data_key`` = the control's ``Stage2Data.inputs_key``."""
    return _key({"format": "kvt-control-v2", "control": control, "model": model.identity(),
                 "receiver": receiver.identity(), "train": {"model": model.train_identity()}, "data_key": data_key,
                 "globals": rules.part("stage2", "traces")})


def score_name(scorer: str, version: str) -> str:
    """``"<scorer>@<version>"`` (file name of a score RowLog; not hashed)."""
    for part in (scorer, version):
        if not part or any(c in part for c in "@/\\\0"):
            raise KeyPayloadError(f"bad scorer name / version {scorer!r} {version!r}")
    return f"{scorer}@{version}"


def teacher_key(*, receiver: ModelSpec, example_id: str, prefix: Sequence[int], cont: Sequence[int]) -> str:
    """Key of a teacher hidden-state memo entry; nothing a loss chooses enters, so one entry serves every loss."""
    return _key({"format": "kvt-teacher-hidden-v1", "receiver": receiver.identity(), "example": example_id,
                 "tokens": h16([list(prefix), list(cont)])})


def step_key(kind: str, output_key: str, extent: Mapping[str, object]) -> str:
    """DAG node digest of kind, LOGICAL output key and extent; extent keys are fixed per kind (:data:`STEP_EXTENTS`)."""
    if kind not in STEP_EXTENTS:
        raise KeyPayloadError(f"unknown step kind {kind!r} (known: {sorted(STEP_EXTENTS)})")
    if set(extent) != STEP_EXTENTS[kind]:
        raise KeyPayloadError(f"step {kind!r} extent must have exactly {sorted(STEP_EXTENTS[kind])}, got {sorted(extent)}")
    return h16({"kind": kind, "out": output_key, "extent": _plain(extent)})


def step_id(kind: str, *segments: str) -> str:
    """A human-readable LOGICAL step id ``<kind>/<seg>/...``, also the path of the step's logs."""
    if kind not in STEP_EXTENTS:
        raise KeyPayloadError(f"unknown step kind {kind!r} (known: {sorted(STEP_EXTENTS)})")
    for s in segments:
        if not s or s in (".", "..") or any(c in s for c in "/\\\0"):
            raise KeyPayloadError(f"bad step id segment {s!r}")
    return "/".join((kind, *segments))


def job_key(kind: str, owner_key: str, inputs: Mapping[str, object]) -> str:
    """Key of a resume unit: kind, owner key and the inputs the resumed state depends on."""
    if kind not in JOB_KINDS:
        raise KeyPayloadError(f"unknown job kind {kind!r} (known: {sorted(JOB_KINDS)})")
    return _key({"kind": kind, "owner": owner_key, "inputs": inputs})
