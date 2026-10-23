"""Every artifact / step / resume key of kvt: ``h16`` = the first 16 hex chars of sha256 over the canonical JSON of a
small, explicit payload. The payload of each key is fixed by scratchpads/cleanup/SCHEMAS.md section 2.

Canonical JSON: dataclasses as objects of every field (the ``kind`` tags included; a ``KEY_NEUTRAL`` field only when
it differs from its no-op default, ``kvt.config.schema.KEY_NEUTRAL``), tuples / lists as lists, Mappings
as objects with string keys, ``sort_keys``, compact separators, ``ensure_ascii=False``, no NaN / inf, floats by
``repr``. Sets are refused (no stable order; callers sort).

What never enters an artifact key: GPU model / count, transformers / torch versions, host, code commit, paths, ``n``,
``screen_n``, shards, batch sizes, any ``SpeedConfig`` knob, layouts, placements, retries and pair / map / control
names. They are recorded in headers and records instead. Every artifact key builder walks its payload and refuses
those names (:data:`FORBIDDEN_FIELDS`), so a provenance mapping passed by mistake fails loudly instead of forking keys.
Step digests (:func:`step_key`) are DAG-node ids, not artifact keys: their extent is a fixed per-kind field set and may
name the shard.

Globals (SPEC section 2): every artifact key hashes exactly the ``configs/globals.toml`` sections its artifact reads
(``GlobalsConfig.part``; ``sampling`` = the sampler + the generating model's ``ModelSpec.sampling``): answers
``sampling`` + ``reask``; stats ``docs``; maps ``docs`` + ``fit`` (+ ``stage2`` with a stage 2, + ``traces`` on trace
data); results ``items`` + ``evals`` (+ ``sampling`` + ``loop`` when the eval generates, + ``benches.<bench>`` when
the bench has limits); controls ``stage2`` + ``traces`` (+ ``sft``). A change to a section re-keys exactly the
artifacts that read it.

Key stability (DECISIONS #18): configs are tagged unions without filler fields and loss terms are a map (absent =
off), so an additive variant (a new adapter, stopping rule, loss term or data kind) leaves every existing payload,
and so every existing key, unchanged.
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
    "traces": frozenset({"n", "phase", "shard"}),
    "score": frozenset({"scorer", "n"}), "answers": frozenset({"rows"}), "plot": frozenset({"plot", "phase"}),
    "scorer_env": frozenset({"scorer"}), "weights": frozenset(),
    "stats": frozenset(), "fit": frozenset(), "control": frozenset(),
}
# Resume units: ``stage1`` holds the select_k (per (k, doc)) and NRMSE (per doc) states of one stage-1 fit under their
# names; ``stage2`` the training state, held-out checks and chunked student rollouts; ``attn_calib`` its layer groups
# and snapshots.
JOB_KINDS = frozenset({"moments", "captures", "stage1", "stage2", "attn_calib", "control"})
THINKING_RULES = frozenset({"toggle", "always", "never"})
ITEM_SETS = frozenset({"eval", "task_train", "task_val"})


class KeyPayloadError(ValueError):
    """A key payload is malformed or carries a field that must never be hashed."""


# ------------------------------------------------------------------------------------------------- canonical JSON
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


def _schemes(slot_schemes: Mapping[str, str]) -> dict[str, str]:
    if set(slot_schemes) != {"source", "receiver"} or not all(isinstance(v, str) and v for v in slot_schemes.values()):
        raise KeyPayloadError(f"slot_schemes must map source and receiver to ModelAdapter.SLOT_SCHEME, "
                              f"got {dict(slot_schemes)!r}")
    return dict(slot_schemes)


# ------------------------------------------------------------------------------------------------- artifact keys
def answers_key(*, receiver: ModelSpec, prompt_sha: str, cap: int, thinking_rule: str, stop_ids: tuple[int, ...],
                seed_rule: Mapping[str, object], index_rule: str, backend: Mapping[str, object],
                rules: GlobalsConfig) -> str:
    """Key of an answer set (``policy/<receiver>/<answers_key>``). ``prompt_sha`` = the prompt set's CONTENT sha
    (``h16([[id, assembled_text, thinking], ...])``; the set's name is not hashed, so a renamed TOML keeps the key);
    ``stop_ids`` hashed sorted (a set); ``index_rule`` = the row -> seed index rule (it decides every row's sample
    stream); ``backend`` = ``BackendId.identity()`` (the legacy multi-provider identity for migrated sets); globals
    ``sampling`` (the sampler + the receiver's ``ModelSpec.sampling`` per thinking flag) + ``reask``. Row count, index
    map entries, notes and provenance are NOT hashed, so extending a set keeps its key."""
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
    """Key of stage-1 moments (``stats/<pair>/<stats_key>``): what the moments are a function of. ``docs_sha`` = the
    token sha of the selected docs (so selection spellings with identical docs, e.g. ``scan_limit`` or an empty vs an
    all-family quota, share the moments), the capture ``stride`` and ``context_len``, the feature groups, target
    covariances, the moments scheme, both adapters' slot schemes and globals ``docs``. nu-free: the nu variants of a
    recipe share it."""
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
    """Key of a fitted map (``maps/<pair>/<run_key>``): every method field + seed, both identities, both training
    identities, both adapters' slot schemes, the stage-1 doc-set sha and ``stage2_inputs`` = the stage-2 data kind's
    ``inputs_key`` mapping (``kvt/data/kinds.py``): selfstudy ``{"answers": answers_key | None (student
    continuations), "prompts": prompt_sha}``; traces ``{"train": result_key, "val": result_key}``; corpus
    ``{"docs": doc-set sha}``; None without stage 2; the globals sections of :func:`run_globals`."""
    if (method.stage2 is None) != (stage2_inputs is None):
        raise KeyPayloadError("stage2_inputs is set iff the method has a stage 2")
    return _key({"format": "kvt-run-v3", "method": method, "source": source.identity(),
                 "receiver": receiver.identity(),
                 "train": {"source": source.train_identity(), "receiver": receiver.train_identity()},
                 "slot_schemes": _schemes(slot_schemes), "docs_sha": docs_sha,
                 "stage2_inputs": None if stage2_inputs is None else dict(stage2_inputs),
                 "globals": rules.part(*run_globals(method))})


def arm_fields(arm: ArmId, models: Mapping[str, ModelSpec]) -> dict[str, object]:
    """The keyed fields of an arm: native / qonly ``{kind, model, backend}``; mapped ``{kind, map, source, receiver,
    map_dtype, native_head: true}`` (the D27 protocol: the receiver's own chat-head rows; a mapped key without it is
    a pre-D27 result, all-mapped prefix); control ``{kind,
    model, ckpt}``. ``models`` = ModelSpec by name. Labels and pair names are not keyed."""
    def ident(name: str | None) -> dict[str, object]:
        if name is None or name not in models:
            raise KeyPayloadError(f"arm {arm.label!r}: no ModelSpec for {name!r}")
        return models[name].identity()

    if arm.kind in ("native", "qonly"):
        return {"kind": arm.kind, "model": ident(arm.model), "backend": arm.backend.identity()}
    if arm.kind == "mapped":
        return {"kind": "mapped", "map": arm.map_digest, "source": ident(arm.source), "receiver": ident(arm.model),
                "map_dtype": arm.map_dtype, "native_head": True}
    return {"kind": "control", "model": ident(arm.model), "ckpt": arm.ckpt_digest}


def result_globals(spec: EvalSpec) -> tuple[str, ...]:
    """The globals sections an eval reads: ``items`` + ``evals``; + ``sampling`` + ``loop`` when it generates; +
    ``benches.<bench>`` (contributes only when the bench has limits)."""
    gen = ("sampling", "loop") if spec.generates else ()
    return ("items", "evals", *gen, f"benches.{spec.bench}")


def result_key(*, spec: EvalSpec, bench_version: str, items: ItemSet, arm: Mapping[str, object],
               sampling: SamplingProfiles, rules: GlobalsConfig) -> str:
    """Key of a result RowLog (``results/<eval>/<arm_seg>/<result_key>.jsonl``): eval id, bench + version, item set,
    the hashed protocol (``EvalSpec.protocol()``: templates included), the globals of :func:`result_globals` (a
    generating eval: with ``sampling`` = the DECODING model's profiles, ``ModelSpec.sampling`` of ``ArmId.model``) and
    :func:`arm_fields`. n / screen / fill order / shards / GPU never enter."""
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
    """Key of a control checkpoint (``controls/<pair>/<control_key>``): the control config, the trained source's
    identity + training identity, the receiver (teacher / traces) identity and the data key (= the control's
    ``Stage2Data.inputs_key``: canonical {"train", "val"} result keys of the target rows it reads (lora_kl traces; sft
    ``traces`` / ``eval_rows`` targets), or the gold-target sha); globals ``stage2`` + ``traces`` (+ ``sft``)."""
    sections = ("stage2", "traces", "sft") if control.kind == "sft" else ("stage2", "traces")
    return _key({"format": "kvt-control-v2", "control": control, "model": model.identity(),
                 "receiver": receiver.identity(), "train": {"model": model.train_identity()}, "data_key": data_key,
                 "globals": rules.part(*sections)})


def score_name(scorer: str, version: str) -> str:
    """``"<scorer>@<version>"`` (file name of a score RowLog; not hashed)."""
    for part in (scorer, version):
        if not part or any(c in part for c in "@/\\\0"):
            raise KeyPayloadError(f"bad scorer name / version {scorer!r} {version!r}")
    return f"{scorer}@{version}"


def teacher_key(*, receiver: ModelSpec, example_id: str, prefix: Sequence[int], cont: Sequence[int]) -> str:
    """Key of a teacher memo entry (``kvt.train.teacher``: the receiver's final hidden states at every continuation
    row, ``_hot/teacher/<receiver>/<teacher_key>.safetensors``): the format, the receiver identity, the example and its
    prefix / continuation tokens. Nothing a loss chooses (top-K, supervised rows) enters: one entry serves them all."""
    return _key({"format": "kvt-teacher-hidden-v1", "receiver": receiver.identity(), "example": example_id,
                 "tokens": h16([list(prefix), list(cont)])})


# ------------------------------------------------------------------------------------------------- step / job keys
def step_key(kind: str, output_key: str, extent: Mapping[str, object]) -> str:
    """The DAG node digest (``StepKey.digest``): kind, its primary LOGICAL output key (configs only, so the plan is
    stable before any fit finishes; the step body resolves the content keys) and its extent. Extent keys per kind are
    fixed (:data:`STEP_EXTENTS`: eval / native / traces {n, phase, shard}; score {scorer, n}; answers {rows}; plot
    {plot, phase}; scorer_env {scorer}; weights / stats / fit / control {}), so batch or
    GPU knobs cannot leak in. ``shard`` = ``[i, n_shards]`` or None. A plot's ``out`` = h16 of the sorted
    ``(result_key, scorer, n)`` it reads."""
    if kind not in STEP_EXTENTS:
        raise KeyPayloadError(f"unknown step kind {kind!r} (known: {sorted(STEP_EXTENTS)})")
    if set(extent) != STEP_EXTENTS[kind]:
        raise KeyPayloadError(f"step {kind!r} extent must have exactly {sorted(STEP_EXTENTS[kind])}, got {sorted(extent)}")
    return h16({"kind": kind, "out": output_key, "extent": _plain(extent)})


def step_id(kind: str, *segments: str) -> str:
    """A LOGICAL step id ``<kind>/<seg>/...`` (e.g. ``eval/qwen3-1.7b__qwen3-8b/map:sup1k/quality@off/screen``,
    ``fit/<pair>/<map>``, ``native/<model>/<eval>/<phase>``, ``plot/<plot>/<phase>``): human-readable, stable across a
    fit finishing, and the path of the step's logs (``kvt.paths.run_log_rel``)."""
    if kind not in STEP_EXTENTS:
        raise KeyPayloadError(f"unknown step kind {kind!r} (known: {sorted(STEP_EXTENTS)})")
    for s in segments:
        if not s or s in (".", "..") or any(c in s for c in "/\\\0"):
            raise KeyPayloadError(f"bad step id segment {s!r}")
    return "/".join((kind, *segments))


def job_key(kind: str, owner_key: str, inputs: Mapping[str, object]) -> str:
    """A resume unit (``resume/<owner_key>/<job_key>/``): kind, the owner key (stats_key / run_key / control_key) and
    the inputs the resumed state depends on (e.g. ``{"base": digest, "data": Stage2Data.sha}``)."""
    if kind not in JOB_KINDS:
        raise KeyPayloadError(f"unknown job kind {kind!r} (known: {sorted(JOB_KINDS)})")
    return _key({"kind": kind, "owner": owner_key, "inputs": inputs})
