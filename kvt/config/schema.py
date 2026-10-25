"""Every frozen config dataclass of kvt: models, OpenRouter endpoints, prompt sets, pairs, methods (stage 1 x stage 2),
controls, evals, speed knobs and pipelines. ``kvt/config/load.py`` builds these from TOML (``extends`` + dotted
overrides; unknown keys rejected), ``kvt/config/keys.py`` hashes their canonical JSON (sha256, 16 hex chars) and
``kvt/config/validate.py`` runs the cross-file checks of ``kvt run --plan``. The config kinds are documented for
users in ``docs/CONFIGS.md``; the on-disk layouts in ``scratchpads/cleanup/SCHEMAS.md``.

Rules that this module enforces:

* **Two layers** (SPEC section 2). :class:`GlobalsConfig` (``configs/globals.toml``) holds every shared rule, written
  once; the run configs (models, pairs, methods, controls, prompts, evals, pipelines) hold real choices only.
* **Nothing about a run is assumed.** Run-defining fields have NO defaults: a TOML that omits one fails to load.
  Defaults exist only for discriminator tags (``kind``), load mechanics, key-neutral or empty pair refinements and
  the non-hashed knobs (``SpeedConfig``). Every value that decides which data is used, how it is tokenized,
  truncated, filtered, ordered or supervised, or what the result is, is a field here or in the globals (hashed where
  it matters), a recorded provenance field of a pinned data file, a ``[speed]`` knob (numerics only) or a documented
  true constant (DECISIONS #33 / #42).
* **Additive variants never re-key** (DECISIONS #18). Choices with variants are tagged unions dispatched on ``kind``
  (stage 1, stage 2, data, adapters, stopping rules, loss terms, controls) with no filler fields: adding a variant or
  a loss term leaves every existing canonical JSON, and so every existing key, unchanged. Loss terms are a map: an
  absent term is off.
* **Containers are immutable.** Lists become tuples and tables become :class:`FrozenMap` in ``__post_init__``;
  an int given for a float field becomes a float (so ``lr = 1`` and ``lr = 1.0`` hash alike).
* **Every field is type-checked** against its annotation (Literal members included) at construction; cross-field
  rules of ONE config live in each class's ``_check``; rules across configs (pair x models x evals) live in
  ``kvt/config/validate.py``.
* Only stdlib types here (no torch, no kvt imports): configs are loadable on any CPU box.

The map from the old ``kvt/runconfig.py`` / CLI / ``KVT_*`` fields to these is SCHEMAS.md section 15.
"""

from __future__ import annotations

import functools
import re
import types
import typing
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, fields
from typing import Literal, TypeAlias, TypeVar

_V = TypeVar("_V")


class ConfigError(ValueError):
    """A config value is missing, mistyped or violates a cross-field rule."""


class FrozenMap(dict[str, _V]):
    """An immutable, hashable ``dict`` (TOML tables inside frozen configs). Subclasses ``dict`` so ``json.dumps`` and
    ``dataclasses.asdict`` treat it as a plain mapping; every mutator raises."""

    def _immutable(self, *_: object, **__: object) -> typing.NoReturn:
        raise TypeError("FrozenMap is immutable")

    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = __ior__ = _immutable  # type: ignore[assignment]

    def __hash__(self) -> int:  # type: ignore[override]
        return hash(frozenset(self.items()))

    def __reduce__(self) -> tuple[type, tuple[dict[str, _V]]]:
        return (FrozenMap, (dict(self),))

    def __copy__(self) -> FrozenMap[_V]:
        return self

    def __deepcopy__(self, memo: dict[int, object]) -> FrozenMap[_V]:
        return self


# ------------------------------------------------------------------------------------------------- validation
@functools.cache
def _hints(cls: type) -> dict[str, object]:
    return typing.get_type_hints(cls)


def _is_union(tp: object) -> bool:
    return typing.get_origin(tp) in (typing.Union, types.UnionType)


def _conforms(v: object, tp: object) -> bool:
    """Whether ``v`` matches annotation ``tp`` (after :func:`_coerce`)."""
    if tp is object:
        return True
    if tp is None or tp is type(None):
        return v is None
    origin, args = typing.get_origin(tp), typing.get_args(tp)
    if origin is Literal:
        return any(v == a and type(v) is type(a) for a in args)
    if _is_union(tp):
        return any(_conforms(v, a) for a in args)
    if tp is bool:
        return isinstance(v, bool)
    if tp is int:
        return isinstance(v, int) and not isinstance(v, bool)
    if tp is float:
        return isinstance(v, float)
    if tp is str:
        return isinstance(v, str)
    if origin is tuple:
        if not isinstance(v, tuple):
            return False
        if len(args) == 2 and args[1] is Ellipsis:
            return all(_conforms(x, args[0]) for x in v)
        return len(args) == len(v) and all(_conforms(x, a) for x, a in zip(v, args, strict=True))
    if origin in (Mapping, dict) or tp in (Mapping, dict):
        if not isinstance(v, Mapping):
            return False
        kt, vt = args if args else (object, object)
        return all(_conforms(k, kt) and _conforms(x, vt) for k, x in v.items())
    if isinstance(tp, type):
        return isinstance(v, tp)
    raise TypeError(f"unsupported annotation {tp!r}")


def _coerce(v: object, tp: object) -> object:
    """Containers to immutable types (list -> tuple, dict -> FrozenMap) and int -> float for float fields."""
    if _conforms(v, tp):
        if isinstance(v, Mapping) and not isinstance(v, FrozenMap):
            return FrozenMap(dict(v))
        return v
    origin, args = typing.get_origin(tp), typing.get_args(tp)
    if _is_union(tp):
        for a in args:
            c = _coerce(v, a)
            if _conforms(c, a):
                return c
        return v
    if tp is float and isinstance(v, int) and not isinstance(v, bool):
        return float(v)
    if origin is tuple and isinstance(v, list | tuple):
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_coerce(x, args[0]) for x in v)
        if len(args) == len(v):
            return tuple(_coerce(x, a) for x, a in zip(v, args, strict=True))
        return v
    if (origin in (Mapping, dict)) and isinstance(v, Mapping):
        kt, vt = args if args else (object, object)
        return FrozenMap({k: _coerce(x, vt) for k, x in v.items()})
    return v


class _Config:
    """Mixin for every config dataclass: coerce + type-check each field, then the class's cross-field ``_check``."""

    def __post_init__(self) -> None:
        hints = _hints(type(self))
        for f in fields(self):  # type: ignore[arg-type]
            tp = hints[f.name]
            v = getattr(self, f.name)
            c = _coerce(v, tp)
            if c is not v:
                object.__setattr__(self, f.name, c)
            if not _conforms(c, tp):
                raise ConfigError(f"{type(self).__name__}.{f.name} = {c!r} does not match {tp}")
        self._check()

    def _check(self) -> None:
        """Cross-field rules; raise :class:`ConfigError`."""

    def _require(self, ok: bool, msg: str) -> None:
        if not ok:
            raise ConfigError(f"{type(self).__name__}: {msg}")


def config_dataclass(cls: type) -> type:
    """``@dataclass(frozen=True, kw_only=True)`` for config classes (keyword-only: TOML order never matters)."""
    return dataclass(frozen=True, kw_only=True)(cls)


Auto: TypeAlias = Literal["auto"]
RopeConvention: TypeAlias = Literal["half", "none"]
MapDtype: TypeAlias = Literal["bf16", "fp32"]
SolveDtype: TypeAlias = Literal["float32", "float64"]
Supervise: TypeAlias = Literal["think", "answer", "both"]


# ------------------------------------------------------------------------------------------------- sampling
KEY_NEUTRAL = {"key_neutral": True}
"""Field metadata: the field is left out of the canonical JSON (``kvt.config.keys.plain``) while it holds its default,
the value that changes nothing, so adding such a field kept every existing key, header and request body."""


@config_dataclass
class Sampling(_Config):
    """One sampling profile, vLLM semantics (``kvt.engine.base.sample``): ``presence_penalty`` is subtracted from the
    logit of every token id the row has already GENERATED (not the prompt), then temperature, then the top-k logits,
    ``min_p`` (drop tokens below ``min_p`` x the top token's probability), softmax and top-p inside them; inverse CDF.
    ``min_p`` / ``presence_penalty`` = 0 are no-ops and :data:`KEY_NEUTRAL`. Greedy decoding is ``Sampling | None`` =
    None. Each model's profiles are its card's (:class:`SamplingProfiles`)."""

    temperature: float
    top_p: float
    top_k: int
    min_p: float = field(default=0.0, metadata=KEY_NEUTRAL)
    presence_penalty: float = field(default=0.0, metadata=KEY_NEUTRAL)

    def _check(self) -> None:
        self._require(self.temperature > 0 and 0 < self.top_p <= 1 and self.top_k >= 1 and 0 <= self.min_p < 1
                      and -2 <= self.presence_penalty <= 2, f"bad sampling {self}")


@config_dataclass
class SamplingProfiles(_Config):
    """A model's recommended sampling per thinking mode (``ModelSpec.sampling``; its card, cited in the model TOML,
    where every :class:`Sampling` field is written out): answer sets and student rollouts pick by the row's thinking
    flag (:meth:`for_thinking`), evals / traces by ``EvalSpec.sampling``."""

    think: Sampling
    nothink: Sampling

    def for_thinking(self, thinking: bool) -> Sampling:
        return self.think if thinking else self.nothink


@config_dataclass
class LoopConfig(_Config):
    """The loop detector (``globals.toml [loop]``; old ``reason.is_looping``): a tail repeating a period of
    ``min_period``..``max_period`` tokens ``repeats`` times, checked every ``check_every`` tokens; ``stop`` = end eval /
    traces rows there (answer sets and rollouts never stop). A looped row scores as a failure and is never retried."""

    min_period: int
    max_period: int
    repeats: int
    check_every: int
    stop: bool

    def _check(self) -> None:
        self._require(1 <= self.min_period <= self.max_period and self.repeats >= 2 and self.check_every >= 1,
                      f"bad loop detector {self}")


# ------------------------------------------------------------------------------------------------- models
@config_dataclass
class ModelSpec(_Config):
    """One pinned checkpoint (``configs/models/<name>.toml``).

    ``adapter`` names an entry of ``kvt.models.registry.ADAPTERS``; ``adapter_options`` = family options the adapter
    validates (``{}`` for every current model); both are identity. ``tokenizer_*`` / ``chat`` may name ANOTHER
    checkpoint's tokenizer and template so a pair sees identical ids (``ministral-3b`` uses the 128B's, critic #25;
    ``--plan`` refuses differing fingerprints, DECISIONS #20). ``seq_prefix`` = start tokens of RAW sequences only
    (stage-1 docs, raw choice prompts); chat formats own theirs; encoding uses ``add_special_tokens=False``.
    ``thinking`` (DECISIONS #23): ``toggle`` (Qwen3), ``always`` (GLM) or ``never`` (Mistral), read only by
    ``kvt.models.thinking``. ``rope`` = the RoPE convention of EVERY cache slot (``"none"`` without RoPE; ``"half"`` =
    half-split, incl. GLM's de-interleaved write). ``context_max`` = the REAL trained
    window (DECISIONS #32; Qwen3 32768, not its config's 40960). ``hf_cache`` = the weight cache root ``kvt/paths.py``
    derives (critic #20). ``sampling`` = the model's officially recommended profiles (every generation of this model
    uses them); not in :meth:`identity`: answer / result keys hash them with the globals ``sampling`` section
    (:meth:`GlobalsConfig.part`)."""

    name: str
    hf_id: str
    revision: str
    adapter: str                                # a key of kvt.models.registry.ADAPTERS (checked by load.py)
    adapter_options: Mapping[str, str | int | bool]
    tokenizer_id: str
    tokenizer_revision: str
    chat: str                                   # a format name in kvt/models/chat.py (checked by load.py)
    chat_options: Mapping[str, str]             # e.g. {"effort": "high"} (GLM-5)
    thinking: Literal["toggle", "always", "never"]
    seq_prefix: tuple[str, ...]                 # () | ("<s>",) | ("[gMASK]", "<sop>")
    weights: Literal["bf16", "fp8_dequant", "fp8_native"]
    fp8_bwd_dtype: Literal["bf16", "fp32"] | None   # fp8_native only: dtype of the FP8 input-grad backward
    rope: Mapping[str, RopeConvention]          # slot -> convention
    geometry: Mapping[str, int]                 # asserted at load, e.g. {"layers": 36, "kv_heads": 8, "head_dim": 128}
    context_max: int
    hf_cache: Literal["shm", "disk"]
    sampling: SamplingProfiles                  # the card's recommended sampling (hashed where generations are)
    weight_gb: float                            # resident weights as loaded, 1e9 B (GPU layouts; not identity)
    prefill_chunk: int | None                   # recommended prefill chunk; SpeedConfig.prefill_chunk="auto" uses it
    label: str | None = None                    # plot display name (None = name; not identity)
    skip_modules: tuple[str, ...] = ()          # modules not loaded (vision tower); load mechanics only
    weight_key_remap: Mapping[str, str] = field(default_factory=FrozenMap)   # checkpoint key prefix -> model prefix
    # The pinned OpenRouter endpoint (configs/openrouter.toml) serving THIS checkpoint unquantised, or None (not served
    # there): what a pair's [backends] "auto" resolves to (BackendsConfig). Not identity (the backend is keyed itself).
    openrouter: str | None = field(default=None, metadata=KEY_NEUTRAL)

    def _check(self) -> None:
        self._require(len(self.revision) >= 12, f"{self.name}: revision must be an immutable commit hash")
        self._require(len(self.tokenizer_revision) >= 12, f"{self.name}: tokenizer revision must be pinned")
        self._require((self.fp8_bwd_dtype is not None) == (self.weights == "fp8_native"),
                      f"{self.name}: fp8_bwd_dtype is set iff weights == 'fp8_native'")
        self._require(bool(self.rope), f"{self.name}: rope must name every cache slot")
        self._require(self.weight_gb > 0 and self.context_max > 0, f"{self.name}: weight_gb > 0, context_max > 0")
        self._require(self.prefill_chunk is None or self.prefill_chunk > 0, f"{self.name}: prefill_chunk > 0")

    def identity(self) -> dict[str, object]:
        """The run-defining fields (embedded in answers / stats / run / result keys). Excludes name, label, geometry,
        context_max, hf_cache, sampling (hashed with the globals ``sampling`` section where generations are), weight_gb,
        prefill_chunk, skip_modules, weight_key_remap, thinking (eval protocols and answer headers carry the resolved
        thinking) and fp8_bwd_dtype (training only: :meth:`train_identity`)."""
        return {"hf_id": self.hf_id, "revision": self.revision, "adapter": self.adapter,
                "adapter_options": dict(self.adapter_options), "tokenizer_id": self.tokenizer_id,
                "tokenizer_revision": self.tokenizer_revision, "chat": self.chat,
                "chat_options": dict(self.chat_options), "seq_prefix": list(self.seq_prefix),
                "weights": self.weights, "rope": dict(self.rope)}

    def train_identity(self) -> dict[str, object]:
        """Fields that change only gradients through this model (hashed into run_key / control_key, not elsewhere)."""
        return {"fp8_bwd_dtype": self.fp8_bwd_dtype}


@config_dataclass
class ReaskConfig(_Config):
    """OpenRouter re-asks (``globals.toml [reask]``; they decide which rows exist, so answer keys hash them): an empty
    answer is asked again and accepted from attempt ``empty_accept_from``; an ANSWER-SET turn cut at its budget that
    re-tokenises short of the cap is asked again with ``cut_extra`` more tokens, at most ``cut_rounds`` times."""

    empty_accept_from: int
    cut_extra: int
    cut_rounds: int

    def _check(self) -> None:
        self._require(self.empty_accept_from >= 1 and self.cut_extra >= 0 and self.cut_rounds >= 0, "bad re-ask rule")


@config_dataclass
class OpenRouterEndpoint(_Config):
    """A named, pinned OpenRouter endpoint (``configs/openrouter.toml``): requests send ``provider.order=[provider]``,
    ``allow_fallbacks=false`` and the quantization; the served dated slug is pinned from the first row and drift is
    refused. ``rpm`` / ``workers`` (rate mechanics) and ``legacy`` are not identity; a ``legacy`` endpoint only names the
    served endpoint of migrated rows and no pair backend may name it. Thinking (DECISIONS #23): ``thinking_modes`` =
    the modes the provider honours; ``reasoning_returned`` = whether the reasoning text comes back; ``effort`` = the
    effort sent (None = not sent). Thinking-on sends ``{**reasoning, "effort": effort}`` (``reasoning`` = the OTHER
    provider parameters; ``exclude = true`` means ``reasoning_returned = "none"``), thinking-off ``{"enabled": false}``;
    a served row in the wrong mode is ``ServedDrift``. Re-ask rules: ``GlobalsConfig.reask``. ``context`` /
    ``chars_per_token`` = OpenRouter's own pre-request gate (both or neither; not identity): it refuses, before the
    provider sees it, a request whose ESTIMATE ``ceil(message chars / chars_per_token) + max_tokens`` exceeds
    ``context`` ("This endpoint's maximum context length is ..."), although the provider's own count is our prompt ids;
    the D29 walk skips such items (``kvt.evals.lengths.endpoint_refused``)."""

    name: str
    model: str | None                # ModelSpec name it stands for; None = a scorer-only endpoint (the QMSum judge)
    slug: str                        # e.g. "z-ai/glm-5.3"
    provider: str                    # e.g. "z-ai"
    quantization: str                # e.g. "fp8"
    reasoning: Mapping[str, str | int | bool]   # other reasoning params, sent as is when thinking
    effort: str | None
    thinking_modes: tuple[Literal["on", "off"], ...]
    reasoning_returned: Literal["full", "summary", "none"]
    rpm: int
    workers: int
    legacy: bool = False             # read-only: names the served endpoint of migrated rows; never generates
    context: int | None = None       # OpenRouter's request gate (class doc); None = no gate known
    chars_per_token: float | None = None

    def _check(self) -> None:
        self._require(self.rpm >= 1 and self.workers >= 1, f"{self.name}: rpm and workers >= 1")
        self._require((self.context is None) == (self.chars_per_token is None)
                      and (self.context is None or (self.context > 0 and (self.chars_per_token or 0) > 0)),
                      f"{self.name}: context and chars_per_token are set together, both > 0")
        self._require(bool(self.thinking_modes) and len(set(self.thinking_modes)) == len(self.thinking_modes),
                      f"{self.name}: thinking_modes = a non-empty subset of on / off")
        self._require("effort" not in self.reasoning and "enabled" not in self.reasoning,
                      f"{self.name}: effort is its own field and enabled is set per request; not in reasoning")
        self._require(self.reasoning.get("exclude") is not True or self.reasoning_returned == "none",
                      f"{self.name}: reasoning.exclude = true means reasoning_returned = 'none'")

    def identity(self) -> dict[str, object]:
        return {"slug": self.slug, "provider": self.provider, "quantization": self.quantization,
                "reasoning": dict(self.reasoning), "effort": self.effort}


@config_dataclass
class BackendId(_Config):
    """Where generations come from: local HF (``"hf"``), a pinned OpenRouter endpoint (``"openrouter:<name>"``) or a
    MIGRATED legacy multi-provider set (``kind = "legacy"``, ``endpoints`` = the endpoints its rows mix, in the order
    the migration lists them; read-only: generation refuses it). Part of every native result
    key and of the answers key; the legacy identity is ``{"kind": "legacy-multi-provider", "endpoints": [identity,
    ...]}`` (SCHEMAS.md section 4)."""

    kind: Literal["hf", "openrouter", "legacy"]
    endpoint: OpenRouterEndpoint | None = None
    endpoints: tuple[OpenRouterEndpoint, ...] = ()

    def _check(self) -> None:
        self._require((self.endpoint is not None) == (self.kind == "openrouter"), "openrouter needs an endpoint")
        self._require((len(self.endpoints) >= 2) == (self.kind == "legacy"),
                      "a legacy multi-provider backend names >= 2 endpoints; other kinds none")

    def identity(self) -> dict[str, object]:
        if self.kind == "hf":
            return {"kind": "hf"}
        if self.kind == "legacy":
            return {"kind": "legacy-multi-provider", "endpoints": [e.identity() for e in self.endpoints]}
        assert self.endpoint is not None
        return {"kind": "openrouter", **self.endpoint.identity()}

    def spec_str(self) -> str:
        if self.kind == "legacy":
            return "legacy:" + "+".join(e.name for e in self.endpoints)
        return "hf" if self.endpoint is None else f"openrouter:{self.endpoint.name}"

    @classmethod
    def parse(cls, spec: str, endpoints: Mapping[str, OpenRouterEndpoint]) -> BackendId:
        """``"hf"`` | ``"openrouter:<endpoint name>"`` (resolved against ``configs/openrouter.toml``). Legacy sets are
        never parsed from a backend string: :meth:`legacy_set` builds them for migrated rows (``kvt.migrate``)."""
        if spec == "hf":
            return cls(kind="hf")
        kind, _, name = spec.partition(":")
        if kind != "openrouter" or name not in endpoints:
            raise ConfigError(f"unknown backend {spec!r} (endpoints: {sorted(endpoints)})")
        return cls(kind="openrouter", endpoint=endpoints[name])

    @classmethod
    def legacy_set(cls, names: Iterable[str], endpoints: Mapping[str, OpenRouterEndpoint]) -> BackendId:
        """The multi-provider backend of migrated rows mixing the endpoints ``names`` (``kvt.migrate``)."""
        names = tuple(names)
        missing = [n for n in names if n not in endpoints]
        if missing:
            raise ConfigError(f"legacy backend: unknown endpoints {missing}")
        return cls(kind="legacy", endpoints=tuple(endpoints[n] for n in names))


# ------------------------------------------------------------------------------------------------- prompt sets
@config_dataclass
class InstructionTemplate(_Config):
    """One instruction of a prompt-set family: ``text`` is a ``str.format`` template over the row's ``fill`` values
    (``{speaker}``, ``{topic}``); ``""`` = no instruction (the context alone)."""

    name: str
    text: str


@config_dataclass
class PromptFamily(_Config):
    """A family of a prompt set: its thinking flag (mapped through the receiver's thinking rule, DECISIONS #23) and its
    instruction templates IN ORDER (the order is the assignment index)."""

    thinking: bool
    templates: tuple[InstructionTemplate, ...]

    def _check(self) -> None:
        names = [t.name for t in self.templates]
        self._require(bool(names) and len(set(names)) == len(names), "templates: non-empty, unique names")


@config_dataclass
class TemplateAssign(_Config):
    """Which template a row gets: ``sha256_mod`` = ``int(sha256("\\0".join((salt, tag, row_id))).hexdigest(), 16) %
    len(family.templates)`` (old ``generic_data._pick``); ``missing_fill = "first"``: a template whose fill value is
    missing or empty in the row falls back to ``templates[0]`` (old speaker / topic rule)."""

    rule: Literal["sha256_mod"]
    salt: str
    tag: str
    missing_fill: Literal["first"]


@config_dataclass
class PromptAssembly(_Config):
    """The user-turn text of a row: ``template.format(context=..., instruction=...)``, or ``empty_instruction``
    when the instruction is ``""`` (old ``generic_data._prompt``: ``context + "\\n\\n" + instruction``). The chat
    format then wraps it (head + text + tail); the context is stored as built (no strip at assembly)."""

    template: str
    empty_instruction: str

    def _check(self) -> None:
        self._require("{context}" in self.template and "{instruction}" in self.template,
                      "template must place {context} and {instruction}")
        self._require("{context}" in self.empty_instruction and "{instruction}" not in self.empty_instruction,
                      "empty_instruction places {context} only")


@config_dataclass
class ContextPin(_Config):
    """The pinned contexts of a prompt set: ``data/<pin>/<file>`` rows ``{id, family, context, fill}`` (SCHEMAS.md
    section 13); the pin's ``MANIFEST.json`` holds the file sha (verified on load)."""

    pin: str
    file: str


@config_dataclass
class PromptSetProvenance(_Config):
    """How the pinned contexts were BUILT (recorded, never re-derived; DECISIONS #33 (b)). It mirrors the pin
    manifest's ``provenance`` block, which ``kvt/data/prompts.py`` checks against this table. ``context_cap`` = the
    contexts were cut to at most this many tokens of ``count_tokenizer["cut"]``; ``max_prompt`` = rows whose built
    prompt exceeded it were not built; ``count_tokenizer`` = role -> ``"<hf id>@<revision>"``; ``derived_from`` = the
    legacy file the rows were converted from (``file``, ``sha256``), or the builder and its inputs
    (``kvt/data/selfstudy_build.py``); ``rules`` = every other build rule, verbatim. ``context_len`` / ``answers_cap``
    (0 = not a length-parametric build, :data:`KEY_NEUTRAL`): a ``kvt.data.selfstudy_build`` set whose every whole
    prompt (receiver head + text + assistant-open tail) is <= ``context_len - answers_cap`` tokens."""

    context_cap: int
    max_prompt: int
    count_tokenizer: Mapping[str, str]
    derived_from: Mapping[str, str]
    rules: Mapping[str, str]
    context_len: int = field(default=0, metadata=KEY_NEUTRAL)
    answers_cap: int = field(default=0, metadata=KEY_NEUTRAL)


@config_dataclass
class PromptSetConfig(_Config):
    """``configs/prompts/<name>.toml`` (DECISIONS #16): a self-study prompt set with every instruction visible.

    ``kvt/data/prompts.py`` assembles row r of family f as ``assemble`` over (``contexts`` row r's context, the
    template ``assign`` picks from ``families[f].templates`` filled from the row's ``fill``), with thinking =
    ``families[f].thinking``. The set's identity is CONTENT only: ``prompt_sha = h16([[id, assembled_text, thinking],
    ...])`` in row order (SCHEMAS.md section 2), so an equivalent TOML spelled differently keeps every key and any
    change to a template, the rule or a context changes them. A new instruction mix (e.g. summarize only, or no
    instruction) is a new TOML, no code change."""

    name: str
    contexts: ContextPin
    families: Mapping[str, PromptFamily]
    assign: TemplateAssign
    assemble: PromptAssembly
    provenance: PromptSetProvenance

    def _check(self) -> None:
        self._require(bool(self.families), "a prompt set needs at least one family")


# ------------------------------------------------------------------------------------------------- stage 1
@config_dataclass
class DocSetConfig(_Config):
    """The stage-1 document set (``kvt/data/sources.py`` DocSource plug-ins; its token sha enters stats_key and run_key).

    ``source`` / ``name``:
      * ``pool`` / ``<pinned pool>`` (e.g. ``generic-mix-v1``): rows of a pinned JSONL pool in canonical selection-key
        order; a doc is eligible when the MODEL'S OWN tokenizer gives it at least ``context_len`` tokens (DECISIONS
        #34; doc sets may differ per pair).
      * ``hf`` / ``<dataset>@<revision>:<split>:<field>``: streamed text docs reaching ``context_len``.
      * ``task`` / ``<bench>``: the bench's task-train documents (opened with the receiver's chat head) at natural
        length (never truncated, at most ``context_len``) in doc-id order, stopping at the first doc that would push
        the token total over ``token_cap``; ``n_train`` / ``n_select`` = train / val docs.
    ``families``: per-family TRAIN quotas over the pool's ``family`` column (``{web = 200}`` = only web docs); empty =
    no family filter (key order over all families, the canonical generic-mix-v1 recipe: 40 per family by construction).
    With quotas, ``n_train == sum(quotas)`` and the ``n_select`` held-out docs are the next docs in key order among the
    listed families. ``scan_limit`` caps the pool rows scanned (0 = task sets, where it is unused). ``stride`` = capture
    stride (offset, truncation, held-out NRMSE stride and namespace: ``GlobalsConfig.docs``).
    """

    source: Literal["pool", "hf", "task"]
    name: str
    families: Mapping[str, int]
    n_train: int
    n_select: int
    context_len: int
    stride: int
    scan_limit: int
    token_cap: int

    def _check(self) -> None:
        self._require(self.n_train >= 1 and self.n_select >= 0, "n_train >= 1, n_select >= 0")
        self._require(self.context_len >= 1 and self.stride >= 1 and self.scan_limit >= 0,
                      "bad length/stride/scan")
        self._require((self.token_cap > 0) == (self.source == "task"), "token_cap > 0 iff source == 'task'")
        self._require(not self.families or self.source == "pool", "families quotas apply to pool sources only")
        self._require(not self.families or sum(self.families.values()) == self.n_train, "family quotas must sum to "
                      "n_train")

    def spec_str(self) -> str:
        return f"{self.source}:{self.name}"


@config_dataclass
class ReldepthRidgeConfig(_Config):
    """KVLingo stage 1: target layer t reads the ``nu`` source layers nearest c(t) = t*(S-1)/(T-1) (0 when T = 1; ties
    to the lower layer, so an even ``nu`` gives a band one layer lower on the left; ``routing()`` decides which slots);
    ridge with ``lam`` (scaling and solve dtype: ``GlobalsConfig.fit``), uncentered
    (``center=False``: the paper's no-bias map) or centered. ``intercept`` per TARGET slot
    (key ``"*"`` = every slot not listed): ``none``; ``fit`` (augmented ones column, also penalised); ``auto`` = fit
    both and keep the intercept only if its held-out NRMSE is strictly lower (GLM index, ``glm5_map.py:978-989``).

    ``k_gain`` (closed form, :data:`KEY_NEUTRAL` at ``"none"`` = the old solve bitwise): ``"variance"`` scales the
    mapped output of the receiver's ``k`` slot (never ``v``), per (target layer, kv head), by
    ``g = sqrt(Syy / (Syy - SSE))`` from the fit's own moments (``Syy`` = the head's sum of y^2, ``SSE`` its in-sample
    squared error, both summed over the head's columns), clipped to [1, 4]: undoes the regression's shrinkage
    (``sum yhat^2 ~ R^2 sum y^2``) so the mapped keys' second moment matches the receiver's (RoPE-free keys: the gain
    commutes with the RoPE applied after the map).
    ``token_features`` (2026-10-23; :data:`KEY_NEUTRAL`, so every key without it is unchanged): ``none``, or exact
    token-identity features appended to every target (slot, layer) design after its band's KV features
    (``kvt.maps.tokfeat``): ``embed_t_tm1`` = ``[E_src[id_t], E_src[id_{t-1}]]`` from the SOURCE's input embedding
    table (zeros for the previous token at a sequence start), one block shared by every target layer; position-free,
    so it joins the RoPE-free design. Every map application supplies it from the token ids (no receiver forward).
    Source adapters: ``gqa``, ``qwen3_5`` (the block joins every k / v / h group), ``mla_dsa`` and ``gemma4_kv``
    (``ModelAdapter.token_features``; any other is refused at plan time).
    ``embed_win`` = a causal window of those rows, ``[E_t, E_{t-1}, mean E_{t-2..t-5}, mean E_{t-6..t-13},
    mean E_{t-14..t-29}]`` (means over the lags inside the sequence, zeros when none; resets as ``embed_t_tm1``).
    ``band`` (2026-10-24; :data:`KEY_NEUTRAL`, so every key without it is unchanged): ``relative`` = the band above;
    ``type_abs_depth`` (Gemma-4 ``gemma4_kv`` sources, ``kvt.models.gemma4`` "type bands") = each receiver layer
    reads the ``nu`` source layers of its OWN attention type (sliding / full, each model's ``layer_types``) nearest
    its ABSOLUTE depth (source s at s / (L_src - 1), target t at t / (L_tgt - 1), over every layer incl. KV-shared
    ones; ties -> lower layer; ``nu`` capped at the type's layer count); a KV-owning source layer gives its own K / V,
    a KV-shared one its attention input h (``kvt.methods.reldepth_ridge.type_abs_depth_bands``)."""

    kind: Literal["reldepth_ridge"] = "reldepth_ridge"
    docs: DocSetConfig
    nu: int
    lam: float
    center: bool
    intercept: Mapping[str, Literal["none", "fit", "auto"]]
    k_gain: Literal["none", "variance"] = field(default="none", metadata=KEY_NEUTRAL)
    token_features: Literal["none", "embed_t_tm1", "embed_win"] = field(default="none", metadata=KEY_NEUTRAL)
    band: Literal["relative", "type_abs_depth"] = field(default="relative", metadata=KEY_NEUTRAL)

    def _check(self) -> None:
        self._require(self.nu >= 1 and self.lam > 0, "nu >= 1, lam > 0")
        self._require("*" in self.intercept, "intercept needs a '*' entry")
        self._require(self.k_gain == "none" or not self.center, "k_gain 'variance' applies to the uncentered map")

    def intercept_for(self, slot: str) -> Literal["none", "fit", "auto"]:
        return self.intercept.get(slot, self.intercept["*"])


@config_dataclass
class TopkRidgeConfig(_Config):
    """Ridge on the top-k source layers per target layer, ranked by the mean single-source R^2 over ``score_slots``
    (same-head ridge probes with ``score_lam``; a listed slot that cannot be scored is refused, never skipped; one layer
    set for every slot); every k in ``k_candidates`` fitted (centered (x_mean / y_mean) when ``center``), then the k
    rule (``kvt/methods/select_k.py``, DECISIONS #36): on the ``n_select`` held-out stage-1 docs map the source's cache
    of [0, L-2), let the receiver decode token L-2 and take the NLL of token L-1; a candidate with a non-finite doc NLL
    is invalid. Lambda scaling, ties, the k rule and the solve dtype: ``GlobalsConfig.fit``."""

    kind: Literal["topk_ridge"] = "topk_ridge"
    docs: DocSetConfig
    lam: float
    score_lam: float
    score_slots: tuple[str, ...]
    k_candidates: tuple[int, ...]
    center: bool

    def _check(self) -> None:
        self._require(self.lam > 0 and self.score_lam > 0 and bool(self.k_candidates), "lam, score_lam > 0; k grid")
        self._require(all(k >= 1 for k in self.k_candidates), "k >= 1")
        self._require(bool(self.score_slots) and len(set(self.score_slots)) == len(self.score_slots),
                      "score_slots: non-empty, unique")


@config_dataclass
class RecolorConfig(_Config):
    """HeteroFold stage 1: closed-form moment-matching (Recolor) per target layer over the fixed source neighbourhood
    {pi - radius, pi, pi + radius} (pi(t) = the relative depth rounded by ``GlobalsConfig.fit.align_round``, clipped
    and de-duplicated, so the edge layers read 2 layers); covariance floor ``jitter * (mean diag + jitter)``; needs target
    covariances (``Stage1.target_cov``) and no receiver capability (runs on MLA pairs too, DECISIONS #1)."""

    kind: Literal["recolor"] = "recolor"
    docs: DocSetConfig
    radius: int
    jitter: float

    def _check(self) -> None:
        self._require(self.radius >= 0 and self.jitter > 0, "radius >= 0, jitter > 0")


@config_dataclass
class RwridgeConfig(_Config):
    """Retrieval-weighted ridge: ``TopkRidgeConfig``'s map with each sample weighted per (target layer, head) by the
    receiver's long-range attention mass (queries every ``query_every`` from ``min_gap``; keys t < ``sinks`` weigh 0),
    normalised to mean 1 over all samples, raised to ``gamma``, clipped to [clip_min, clip_max], renormalised. Same
    layer scoring (``score_slots``) and k rule as ``TopkRidgeConfig``."""

    kind: Literal["rwridge"] = "rwridge"
    docs: DocSetConfig
    lam: float
    score_lam: float
    score_slots: tuple[str, ...]
    k_candidates: tuple[int, ...]
    gamma: float
    clip_min: float
    clip_max: float
    min_gap: int
    query_every: int
    sinks: int

    def _check(self) -> None:
        self._require(self.lam > 0 and self.score_lam > 0 and bool(self.k_candidates), "lam, score_lam > 0; k grid")
        self._require(bool(self.score_slots) and len(set(self.score_slots)) == len(self.score_slots),
                      "score_slots: non-empty, unique")
        self._require(0 < self.clip_min <= self.clip_max, "0 < clip_min <= clip_max")
        self._require(self.min_gap >= 1 and self.query_every >= 1 and self.sinks >= 0, "bad query geometry")
        self._require(self.docs.context_len > self.min_gap, "docs must be longer than min_gap")


Stage1Config: TypeAlias = ReldepthRidgeConfig | TopkRidgeConfig | RecolorConfig | RwridgeConfig


# ------------------------------------------------------------------------------------------------- stage 2 data
@config_dataclass
class SelfStudyData(_Config):
    """Generic stage 2 on a prompt set (``prompts`` = ``configs/prompts/<name>.toml``; its CONTENT sha, not the name,
    enters ``run_key`` / ``answers_key``): held-out = the first ``n_heldout`` rows, train = the next ``n_train``.

    ``mapped``: which part of the user turn is MAPPED (DECISIONS #19): ``context+instruction`` (legacy: chat head,
    context and instruction), ``context`` (chat head and context; the instruction native) or ``context_only`` (the
    mapping protocol D27, docs/CANONICAL_RECIPE.md section 2: the context alone; the source still reads the chat head
    before it, but the head's cache rows are the receiver's own, ``Example.head``, and the instruction is native; a
    chat-history row maps its prior turns with their markers, D28). ``prompt_cap``: a row whose prompt (start tokens + head + assembled text, receiver tokenizer) is longer
    is SKIPPED and counted (DECISIONS #35); ``prompt_cap + cont.length == context_len``. ``answers_cap`` (DECISIONS #5)
    = the generation cap of the answer set it trains on (tail + turn tokens); ``cont.length <= answers_cap``."""

    kind: Literal["selfstudy"] = "selfstudy"
    prompts: str
    mapped: Literal["context+instruction", "context", "context_only"]
    n_train: int
    n_heldout: int
    prompt_cap: int
    context_len: int
    answers_cap: int

    def _check(self) -> None:
        self._require(self.n_train >= 1 and self.n_heldout >= 1 and self.context_len >= 1, "bad sizes")
        self._require(1 <= self.prompt_cap < self.context_len, "1 <= prompt_cap < context_len")
        self._require(self.answers_cap >= 1, "answers_cap >= 1")


@config_dataclass
class TraceData(_Config):
    """Task stage 2 on the receiver's traces of ``task`` (bench): the rows of eval ``traces_eval`` (mode ``traces``)
    over the bench's task train / val splits; ``n_train`` / ``n_heldout`` = train / val ITEMS.

    ``trace_tokens`` is a TRAINING setting (DECISIONS #41): the loss runs over the first ``trace_tokens`` tokens of the
    saved traces, which are keyed by their own generation budget (``traces_eval.budget_first``); ``--plan`` refuses a
    budget below ``trace_tokens`` (+ ``GlobalsConfig.traces.think_margin`` when thinking). The row filters are
    ``GlobalsConfig.traces``."""

    kind: Literal["traces"] = "traces"
    task: str
    traces_eval: str
    n_train: int
    n_heldout: int
    context_len: int
    trace_tokens: int

    def _check(self) -> None:
        self._require(self.n_train >= 1 and self.n_heldout >= 1 and self.trace_tokens >= 1, "bad sizes")


@config_dataclass
class CorpusData(_Config):
    """Corpus stage 2: documents of a DocSource (same ``source`` / ``name`` / ``families`` / ``scan_limit`` meaning as
    :class:`DocSetConfig`) of ``context_len`` tokens; the held-out docs are the first ``n_heldout`` in key order, then
    the train docs; the supervised span is the document's own last ``cont.length`` tokens. ``doc_overlap`` vs the
    stage-1 docs: ``exclude`` = disjoint by doc id, ``allow`` = first docs in key order. ``prefix_mix`` = mixed
    mapped-prefix lengths (doc i uses P[i % len(P)]); ``pair_shuffle`` ``cross_doc`` = the null-map control (source doc
    i prefills doc (i + 1) mod n of its split while the student and teacher use doc i)."""

    kind: Literal["corpus"] = "corpus"
    source: Literal["pool", "hf"]
    name: str
    families: Mapping[str, int]
    n_train: int
    n_heldout: int
    context_len: int
    scan_limit: int
    doc_overlap: Literal["exclude", "allow"]
    prefix_mix: tuple[int, ...]
    pair_shuffle: Literal["none", "cross_doc"]

    def _check(self) -> None:
        self._require(self.n_train >= 1 and self.n_heldout >= 1 and self.context_len >= 1, "bad sizes")
        self._require(self.scan_limit >= 0, "scan_limit >= 0")


DataConfig: TypeAlias = SelfStudyData | TraceData | CorpusData


# ------------------------------------------------------------------------------------------------- stage 2 parts
@config_dataclass
class ContinuationConfig(_Config):
    """What is teacher-forced and supervised after the mapped prefix (``kvt/data/examples.py`` builds the one per-row
    loss mask, ``Example.loss_rows``, from these fields and ``ChatFormat.split_turn``; held-out KL uses the same mask).

    ``source``: ``stored`` = the receiver's stored turn (selfstudy: the answer set; traces: the trace rows);
    ``student`` = the base map's own rollout; ``document`` = the doc's own next tokens (corpus only).
    ``mode``: ``natural`` = each example's whole turn capped at ``length``; ``fixed`` = exactly ``length`` tokens.
    ``length`` counts the assistant-open tail too (selfstudy); traces: ``length == TraceData.trace_tokens``.

    Supervision (DECISIONS #15 / #19 / #39). A loss row is the receiver's next-token distribution AT a continuation
    token (the row convention: ``GlobalsConfig.stage2.rows``), and a row carries loss when the token it predicts lies
    in the supervised span:
      * ``supervise``: ``think`` = the reasoning block (open and close markers included); ``answer`` = the tokens after
        the block (a thinking-off turn: the whole turn); ``both`` = the whole continuation (assistant-open tail
        included: the legacy mask of every old recipe).
      * ``window``: ``turn_prefix`` = teacher-force the first ``length`` tokens and supervise the span inside them
        (legacy); ``span`` = teacher-force everything up to the span and take its first ``length`` tokens.
        ``both`` has one spelling: ``turn_prefix``.
      * ``supervise_question``: the receiver-native question tokens carry loss too (selfstudy only with ``mapped =
        "context"`` / ``"context_only"``). Legacy false (#39: traces supervise the rows predicting the first ``trace_tokens`` trace tokens,
        including the last prompt row that predicts trace[0]).
      * ``on_unclosed``: under ``answer``, a row whose think block never closed is dropped and counted or refused."""

    source: Literal["stored", "student", "document"]
    mode: Literal["natural", "fixed"]
    length: int
    supervise: Supervise
    window: Literal["turn_prefix", "span"]
    supervise_question: bool
    on_unclosed: Literal["drop", "error"]

    def _check(self) -> None:
        self._require(self.length >= 1, "length >= 1")
        self._require(self.supervise != "both" or self.window == "turn_prefix",
                      "supervise 'both' is spelled with window 'turn_prefix'")


@config_dataclass
class HeldoutConfig(_Config):
    """The held-out check of stage 2 (the checkpoint-selection signal; never a ranking of methods): every ``every``
    optimizer steps plus the final step (metric and the step-0 candidate: ``GlobalsConfig.stage2``); the best check
    wins, ties to the earliest. ``source``: ``same`` continuations as training, or ``student`` (the base map's
    rollouts; selfstudy only). ``path``: ``train_fp32`` (the training objective) or ``eval_dtype`` (the eval path)."""

    every: int
    source: Literal["same", "student"]
    path: Literal["train_fp32", "eval_dtype"]

    def _check(self) -> None:
        self._require(self.every >= 1, "every >= 1")


@config_dataclass
class LowRankAdapter(_Config):
    """W0 + (alpha / rank, or 1 when alpha is None) * A @ B per trainable target slot and layer; A ~ N(0, init_std^2),
    B = 0 (drawn up front per layer, key then value); folded into W. ``train_means`` also trains ``y_mean``. Which
    slots are trainable is the adapter's ``Slot.trainable`` (GLM's index slot is not)."""

    kind: Literal["lowrank"] = "lowrank"
    rank: int
    init_std: float
    alpha: float | None
    train_means: bool

    def _check(self) -> None:
        self._require(self.rank >= 1 and self.init_std > 0, "rank >= 1, init_std > 0")


@config_dataclass
class MlpAdapter(_Config):
    """Residual ``act(x_c @ U + b1) @ V`` of width ``hidden`` (U ~ N(0, init_std^2), b1 = 0, V = 0), carried in the
    SlotMap (``mlp.*`` tensors)."""

    kind: Literal["mlp"] = "mlp"
    hidden: int
    activation: Literal["gelu_erf"]
    init_std: float
    train_means: bool

    def _check(self) -> None:
        self._require(self.hidden >= 1 and self.init_std > 0, "hidden >= 1, init_std > 0")


@config_dataclass
class FullAdapter(_Config):
    """W itself trained from W0."""

    kind: Literal["full"] = "full"
    train_means: bool


AdapterConfig: TypeAlias = LowRankAdapter | MlpAdapter | FullAdapter


@config_dataclass
class KLTerm(_Config):
    """Final-logit KL per supervised row: ``forward`` = KL(teacher || student), ``reverse`` = KL(student || teacher);
    ``teacher_topk`` = the biased top-K teacher (None = exact full vocabulary).

    Copy-weighted KL (``copy_weight`` > 0; :func:`kvt.train.loss_terms.copy_rows`): a supervised row j (the
    distribution after ``cont[j]``, predicting ``cont[j + 1]``) is a COPY row when the ``copy_ngram`` tokens ending at
    the token it predicts (``(prefix + cont)[p + j + 2 - copy_ngram .. p + j + 1]``, ``p`` = prefix length; they may
    start inside the prefix) occur contiguously in the mapped ``prefix``; its weight is ``1 + copy_weight`` (1
    otherwise; the last row predicts past the continuation: never a copy row), and the example's value is the WEIGHTED
    mean over its rows (so ``reduce`` still averages examples). Coupling (one knob): the held-out selection KL (early
    stop / checkpoint pick) uses the same row weights. ``copy_weight = 0`` (default) is the old unweighted path
    bitwise; both fields are :data:`KEY_NEUTRAL` at their defaults (every existing key unchanged)."""

    kind: Literal["kl"] = "kl"
    weight: float
    divergence: Literal["forward", "reverse"]
    teacher_topk: int | None
    copy_weight: float = field(default=0.0, metadata=KEY_NEUTRAL)
    copy_ngram: int = field(default=2, metadata=KEY_NEUTRAL)

    def _check(self) -> None:
        self._require(self.weight > 0 and (self.teacher_topk is None or self.teacher_topk >= 1),
                      "weight > 0, teacher_topk >= 1")
        self._require(self.copy_weight >= 0 and self.copy_ngram >= 1, "copy_weight >= 0, copy_ngram >= 1")


@config_dataclass
class AttnOutTerm(_Config):
    """Per-layer attention-output MSE on every ``layer_every``-th layer (+ the last); needs ATTENTION_PROBS."""

    kind: Literal["attn_out"] = "attn_out"
    weight: float
    layer_every: int

    def _check(self) -> None:
        self._require(self.weight > 0 and self.layer_every >= 1, "weight > 0, layer_every >= 1")


@config_dataclass
class AttnMapTerm(_Config):
    """Per-layer attention-map KL on every ``layer_every``-th layer (+ the last); needs ATTENTION_PROBS."""

    kind: Literal["attn_map"] = "attn_map"
    weight: float
    layer_every: int

    def _check(self) -> None:
        self._require(self.weight > 0 and self.layer_every >= 1, "weight > 0, layer_every >= 1")


@config_dataclass
class HiddenTerm(_Config):
    """Per-layer hidden-state MSE on every ``layer_every``-th layer (+ the last); needs ATTENTION_PROBS."""

    kind: Literal["hidden"] = "hidden"
    weight: float
    layer_every: int

    def _check(self) -> None:
        self._require(self.weight > 0 and self.layer_every >= 1, "weight > 0, layer_every >= 1")


LossTermConfig: TypeAlias = KLTerm | AttnOutTerm | AttnMapTerm | HiddenTerm


@config_dataclass
class LossConfig(_Config):
    """Training loss = sum over ``terms`` of weight x term (``kvt/train/loss_terms`` registry). Each key is its term's
    ``kind``; an ABSENT term is off (so adding a term kind never re-keys an existing recipe). ``reduce``:
    ``example_mean`` = mean over each example's supervised rows, then over the examples of the step (legacy KVLingo);
    ``token_mean`` = mean over every supervised row of the step."""

    terms: Mapping[str, LossTermConfig]
    reduce: Literal["example_mean", "token_mean"]

    def _check(self) -> None:
        self._require(bool(self.terms), "at least one loss term")
        for k, t in self.terms.items():
            self._require(k == t.kind, f"loss term key {k!r} must equal its kind {t.kind!r}")

    @property
    def per_layer(self) -> bool:
        """Any per-layer term (every term but ``kl``) is on."""
        return any(k != "kl" for k in self.terms)


@config_dataclass
class OptimConfig(_Config):
    """AdamW (``weight_decay``; betas / eps and the example order: ``GlobalsConfig.stage2``); ``eff_batch`` examples
    per step; linear warmup over the first ``warmup_steps`` steps (written out; the old rule was ``max(1,
    int(warmup_frac * steps))``), then ``schedule`` (constant, or cosine to 0); gradients clipped to ``grad_clip``
    (global norm)."""

    steps: int
    eff_batch: int
    lr: float
    schedule: Literal["constant", "cosine"]
    warmup_steps: int
    weight_decay: float
    grad_clip: float

    def _check(self) -> None:
        self._require(self.steps >= 1 and self.eff_batch >= 1 and self.lr > 0, "steps, eff_batch >= 1; lr > 0")
        self._require(0 <= self.warmup_steps <= self.steps and self.weight_decay >= 0 and self.grad_clip > 0,
                      "bad optim (0 <= warmup_steps <= steps)")


@config_dataclass
class EarlyStop(_Config):
    """Stop after ``patience`` held-out checks without a new best (kl < best * (1 - min_delta)); keep the best
    (needs a constant learning-rate schedule)."""

    kind: Literal["early_stop"] = "early_stop"
    patience: int
    min_delta: float

    def _check(self) -> None:
        self._require(self.patience >= 1 and self.min_delta >= 0, "patience >= 1, min_delta >= 0")


@config_dataclass
class FixedBest(_Config):
    """Train the whole budget; keep the best held-out check (strictly lower wins)."""

    kind: Literal["fixed_best"] = "fixed_best"


StopConfig: TypeAlias = EarlyStop | FixedBest


@config_dataclass
class KLDistillConfig(_Config):
    """KVLingo stage 2 on ``kvt/train/loop.py``."""

    kind: Literal["kl_distill"] = "kl_distill"
    data: DataConfig
    cont: ContinuationConfig
    adapter: AdapterConfig
    loss: LossConfig
    optim: OptimConfig
    heldout: HeldoutConfig
    stop: StopConfig

    def _check(self) -> None:
        if isinstance(self.stop, EarlyStop):
            self._require(self.optim.schedule == "constant", "early_stop needs schedule 'constant'")
        self._require(self.heldout.source == "same" or isinstance(self.data, SelfStudyData),
                      "heldout.source 'student' needs selfstudy data")
        _check_data_cont(self, self.data, self.cont)


def _check_data_cont(owner: _Config, d: DataConfig, c: ContinuationConfig) -> None:
    """The data x continuation rules shared by every stage-2 config and control."""
    owner._require((d.kind == "corpus") == (c.source == "document"), "cont.source 'document' iff corpus data")
    if isinstance(d, CorpusData):
        owner._require(c.supervise == "both" and not c.supervise_question,
                       "corpus data: supervise 'both', no question (a document has no turn)")
    if isinstance(d, TraceData):
        owner._require(c.source == "stored" and c.mode == "natural" and c.length == d.trace_tokens,
                       "traces: cont = stored, natural, length == trace_tokens")
    if isinstance(d, SelfStudyData):
        owner._require(c.length <= d.answers_cap, f"cont.length {c.length} > answers_cap {d.answers_cap}")
        owner._require(d.prompt_cap + c.length == d.context_len,
                       f"prompt_cap {d.prompt_cap} + cont.length {c.length} != context_len {d.context_len}")
        owner._require(not c.supervise_question or d.mapped != "context+instruction",
                       "supervise_question needs a native instruction (mapped = 'context' / 'context_only')")


@config_dataclass
class AttnCalibConfig(_Config):
    """HeteroFold output-side calibration y0 + (y0 B) G per target layer x {k, v}; its own per-layer-group loop and
    post-hoc whole-map snapshot selection (``kvt/methods/attn_calib.py``, critic #2). Needs ATTENTION_OUTPUT.

    Data (DECISIONS #37): self-study (the same examples as KVLingo, so the two differ only in the objective), traces
    or corpus. ``queries``: ``native`` = every position the receiver processes itself after the mapped prefix;
    ``supervised`` = only the rows ``cont`` supervises. Corpus data queries each document's last ``tail_window``
    positions (None for the other kinds; a shorter document is refused, never clamped). ``cont`` = the continuation of
    the end-to-end held-out KL. Per-layer budget: ``item_views`` steps (traces, ``epochs = 1``), else ``n_train *
    epochs``, with linear warmup over ``warmup_steps``. B ~ N(0, init_std^2) (key then value), G = 0; loss = key KL +
    key output (normalised by d_model) + value (``value_eps`` floor). Whole-map snapshots every ``snapshot_every``
    per-layer steps (and step 0) are scored by ``select_metric`` (``layer_attn`` = per-layer held-out loss, ``e2e_kl``
    = end-to-end held-out KL through the eval path); ``stop`` picks among them."""

    kind: Literal["attn_calib"] = "attn_calib"
    data: SelfStudyData | TraceData | CorpusData
    cont: ContinuationConfig
    queries: Literal["native", "supervised"]
    rank: int
    epochs: int
    item_views: int
    tail_window: int | None
    lr: float
    weight_decay: float
    grad_clip: float
    init_std: float
    warmup_steps: int
    key_kl_weight: float
    key_out_weight: float
    value_eps: float
    snapshot_every: int
    select_metric: Literal["layer_attn", "e2e_kl"]
    stop: StopConfig

    def _check(self) -> None:
        self._require(self.rank >= 1 and self.epochs >= 1 and self.snapshot_every >= 1, "rank, epochs, snapshot >= 1")
        self._require(self.warmup_steps >= 0, "warmup_steps >= 0")
        _check_data_cont(self, self.data, self.cont)
        if isinstance(self.data, TraceData):
            self._require(self.item_views >= 1 and self.epochs == 1 and isinstance(self.stop, EarlyStop),
                          "traces: item_views >= 1, epochs 1, early_stop")
        else:
            self._require(self.item_views == 0, "selfstudy / corpus: item_views 0")
        if isinstance(self.data, CorpusData):
            self._require(self.tail_window is not None and self.tail_window >= 1 and self.queries == "native",
                          "corpus: tail_window >= 1, queries 'native'")
        else:
            self._require(self.tail_window is None, "tail_window applies to corpus data only")


Stage2Config: TypeAlias = KLDistillConfig | AttnCalibConfig


@config_dataclass
class MethodConfig(_Config):
    """One map recipe = stage 1 (+ optional stage 2) + seed. Any combination is legal when
    ``kvt.methods.base.check_capabilities`` passes for the pair's adapters."""

    seed: int
    stage1: Stage1Config
    stage2: Stage2Config | None

    def _check(self) -> None:
        if self.stage2 is not None and isinstance(self.stage2.data, TraceData):
            d = self.stage1.docs
            self._require(d.source == "task" and d.name == self.stage2.data.task,
                          "trace stage 2 needs stage1.docs = task:<same bench>")

    def task(self) -> str | None:
        """The bench this recipe is specific to (trace stage 2 or task stage-1 docs), else None."""
        if self.stage2 is not None and isinstance(self.stage2.data, TraceData):
            return self.stage2.data.task
        return self.stage1.docs.name if self.stage1.docs.source == "task" else None


# ------------------------------------------------------------------------------------------------- controls
@config_dataclass
class LoraKLControl(_Config):
    """A+LoRA control (old ``reason_sft --task``): a LoRA on the SOURCE model's ``targets`` linears (alpha / rank
    scale; A ~ N(0, init_std), B = 0), trained with the forward KL to the receiver native over the same trace items,
    supervision, steps, batch, lr and stopping as the task map; the source then generates alone."""

    kind: Literal["lora_kl"] = "lora_kl"
    task: str
    data: TraceData
    cont: ContinuationConfig
    rank: int
    alpha: float
    init_std: float
    targets: tuple[str, ...]
    optim: OptimConfig
    heldout: HeldoutConfig
    stop: StopConfig
    seed: int

    def _check(self) -> None:
        self._require(self.rank >= 1 and bool(self.targets) and self.data.task == self.task, "rank >= 1, targets, "
                      "data.task == task")
        if isinstance(self.stop, EarlyStop):
            self._require(self.optim.schedule == "constant", "early_stop needs schedule 'constant'")
        self._require(self.heldout.source == "same", "heldout.source 'same' (trace data)")
        _check_data_cont(self, self.data, self.cont)


@config_dataclass
class SftControl(_Config):
    """A+FT control (old ``sft_small train``): completion-only SFT of the SOURCE on the eval prompts of
    ``prompts_eval`` (its chat format and thinking flag) over the first ``n_train`` items of ``task``'s task-train
    split. Targets:

    * ``gold``: the bench reference answer (``target_eval`` None);
    * ``traces``: the receiver's rows of the traces-mode eval ``target_eval`` (old ``8b_s0`` on DevEval / QMSum: the
      task map's own first-pass traces);
    * ``eval_rows``: the receiver's rows of the generate-mode eval ``target_eval`` on the task splits, first pass +
      out-of-budget retry merged (old ``8b_think`` on thinking-on benches; old ``8b_s0`` + seed-0 retry on MATH-500 /
      BCB). Trained on as generated (``gen_ids``).

    ``supervise`` (DECISIONS #19, the same meaning as ``ContinuationConfig.supervise`` over the target turn; gold
    targets have no reasoning block: ``both``); ``on_unclosed`` as there. ``finished_only`` also drops out-of-budget
    targets. Loss: CE over the supervised target tokens (+ ``kd_weight`` x forward KL to the receiver native when
    ``kd``; teacher logits rounded to bf16). ``mode`` ``full``: rank / alpha / dropout 0; ``lora``: LoRA on
    ``targets``. AdamW; linear warmup over ``warmup_frac`` of the total steps (the total depends on the targets kept),
    then ``schedule``. Reduction, precision, LoRA init, warmup rounding, the per-epoch shuffle salt and the looped-target
    rule: ``GlobalsConfig.sft``; betas / eps: ``GlobalsConfig.stage2``. The kept checkpoint is the one after
    ``checkpoint_epoch`` epochs of that ``epochs``-epoch schedule (the old per-epoch checkpoint picked on val or by the
    fixed E*; CV folds dropped)."""

    kind: Literal["sft"] = "sft"
    task: str
    prompts_eval: str
    n_train: int
    mode: Literal["full", "lora"]
    target: Literal["gold", "traces", "eval_rows"]
    target_eval: str | None
    supervise: Supervise
    on_unclosed: Literal["drop", "error"]
    finished_only: bool
    kd: bool
    kd_weight: float
    rank: int
    alpha: float
    dropout: float
    targets: tuple[str, ...]
    lr: float
    epochs: int
    checkpoint_epoch: int
    eff_batch: int
    weight_decay: float
    grad_clip: float
    warmup_frac: float
    schedule: Literal["cosine", "constant"]
    seed: int

    def _check(self) -> None:
        self._require((self.target_eval is not None) == (self.target != "gold"), "target_eval iff target != gold")
        self._require(not (self.finished_only and self.target == "gold"), "finished_only applies to model targets")
        self._require(self.target != "gold" or self.supervise == "both", "gold targets supervise 'both'")
        if self.mode == "full":
            self._require(self.rank == 0 and self.alpha == 0 and self.dropout == 0 and not self.targets,
                          "full: rank 0, alpha 0, dropout 0, no targets")
        else:
            self._require(self.rank >= 1 and bool(self.targets), "lora: rank >= 1 and targets")
        self._require(self.kd or self.kd_weight == 0, "kd_weight needs kd")
        self._require(self.epochs >= 1 and self.eff_batch >= 1 and self.lr > 0 and self.n_train >= 1,
                      "epochs, eff_batch, n_train >= 1; lr > 0")
        self._require(1 <= self.checkpoint_epoch <= self.epochs, "1 <= checkpoint_epoch <= epochs")
        self._require(0 <= self.warmup_frac < 1 and self.weight_decay >= 0 and self.grad_clip > 0, "bad optim")


ControlConfig: TypeAlias = LoraKLControl | SftControl


# ------------------------------------------------------------------------------------------------- evals
@config_dataclass
class PromptTemplate(_Config):
    """Every text an eval shows the model and the answer rule it reads back (DECISIONS #16; ``kvt/evals/protocol.py``
    renders from it; hashed into ``EvalSpec.protocol()``). ``str.format`` templates over the record fields each bench
    loader documents:

    * ``context``: the span the source prefills under ``split = "ctx"`` (``""`` = no context: short QA);
    * ``question``: the question body (no answer cue, no options, no answer-format instruction);
    * ``answer_cue``: raw (choice) formats, appended after the question (and the lettered options);
    * ``option_line`` (``{letter}``, ``{option}``) and ``letters``: the listed options of option benches;
    * ``continuation`` (``{option}``): option_nll, the scored continuation of one option;
    * ``chat_instruction``: chat format, appended after the question (+ options); ``""`` = none;
    * ``strip_before_instruction``: chat format, strip the question + options before the instruction;
    * ``qonly_context``: choice formats of the qonly arm, the placeholder replacing the context (chat qonly drops the
      context instead);
    * ``chat_joiner``: chat format, between the stripped context and the stripped question (old ``reason.py``);
    * ``short_fallback``: a raw choice prompt of fewer than 2 tokens is re-encoded with this prefix;
    * ``answer_pattern``: letter benches, the answer regex (last case-insensitive match, upper-cased); None = free
      text (scored by the eval's scorer); ``boxed_fallback``: when it never matches, a leading letter inside the last
      ``\\boxed{}``."""

    context: str
    question: str
    answer_cue: str
    option_line: str
    letters: str
    continuation: str
    chat_instruction: str
    strip_before_instruction: bool
    qonly_context: str
    chat_joiner: str
    short_fallback: str
    answer_pattern: str | None
    boxed_fallback: bool


@config_dataclass
class EvalSpec(_Config):
    """One resolved eval: a DATASET (``configs/evals/*.toml`` table: bench, items, prompt, scoring) under one THINKING
    mode (``think``: ``"off"`` / ``"on"``, the dataset's ``[<dataset>.off]`` / ``[<dataset>.on]`` table), or its trace
    protocol (``mode = "traces"``, ``[<dataset>.traces]``, whose ``think`` is fixed). ``id`` = ``"<dataset>@<think>"``
    (``"<dataset>@traces"`` for the trace protocol): the name a job selects, the result directory and the ``eval`` of a
    result key. ``dataset`` / ``think`` are the two axes (the plot groups by ``dataset`` and labels ``think``);
    :attr:`thinking` = ``think == "on"``.

    ``mode``: ``choice`` (letters argmax / option-text NLL, first min wins; local HF only), ``generate`` (first pass at
    ``budget_first`` + out-of-budget retry at ``budget_retry`` (an item runs only when it fits its window with the
    full retry budget, ``kvt.evals.lengths``): only rows that ran out of
    budget and did not loop are retried, a retry replaces its first-pass row, a correct row must have stopped; retry
    rows have ``pass="retry"``), ``traces`` (receiver native rows on the bench's task train / val splits:
    ``budget_first`` only, no retry, looped rows dropped by consumers). ``split``: ``ctx`` = the source prefills the
    context piece and the receiver processes the question; ``full`` = the whole prompt is mapped (short QA).
    ``prompt`` = the templates and the answer rule. ``sampling`` = which ``ModelSpec.sampling`` profile (of the decoding
    model) a generating eval samples with (``think`` / ``nothink``; usually its thinking flag, but Mistral's
    visible-CoT ``zebralogic@off`` samples thinking-off with the ``think`` profile); None for choice. Sampler, loop
    detector, context cap, filter tokenizer and the other eval rules: ``GlobalsConfig`` (``sampling``, ``loop``,
    ``evals``, ``items``, ``benches``); the screen size: ``GlobalsConfig.runner``.

    ``order`` (DECISIONS #43) = the FILL order only (``bench`` canonical; ``round_robin`` = question 1 of every
    document, then 2, ...); rows are keyed by item id, so it is never hashed. :meth:`protocol` lists the hashed fields
    (``result_key`` adds the globals sections, bench version and arm). ``n`` = the items the eval holds (a record of
    the dataset's size; the eval-set size of a run is the D29 rule, ``JobConfig.n_for`` / ``kvt.evals.lengths``;
    traces: the largest train-item count a consumer may ask for). ``scorer``: a ``kvt.scoring.base.SCORERS`` name, or None = ``correct`` is final (choice) / never scored
    (traces). ``data`` = the data pins the eval reads. The dataset's two length tags (set on its table, the same for
    every mode; never hashed): ``input`` = its prompt / context length (the plot's short / long context section) and
    ``output`` = its output length with reasoning off (:attr:`output_len` = ``long`` with reasoning on; the plot's
    shading). ``plot_split`` (never
    hashed) = an item meta key whose values split the eval into one plot group each (RULER: ``category``)."""

    id: str
    dataset: str
    think: Literal["off", "on"]
    bench: str
    mode: Literal["choice", "generate", "traces"]
    format: Literal["letters", "option_nll", "chat"]
    split: Literal["ctx", "full"]
    budget_first: int | None
    budget_retry: int | None
    sampling: Literal["think", "nothink"] | None
    order: Literal["bench", "round_robin"]
    prompt: PromptTemplate
    n: int
    scorer: str | None
    score_after_think: bool
    label: str
    chance: float | None
    map_dtype: MapDtype
    seed: int
    task_splits: bool
    data: tuple[str, ...]
    input: Literal["short", "long"]
    output: Literal["short", "long"]
    plot_split: str | None = None

    def _check(self) -> None:
        self._require(self.n >= 1, f"{self.id}: n >= 1")
        want = f"{self.dataset}@{'traces' if self.mode == 'traces' else self.think}"
        self._require(self.id == want, f"eval id {self.id!r} != {want!r} (dataset@mode, dataset@traces)")
        if self.mode == "choice":
            self._require(self.format in ("letters", "option_nll") and self.budget_first is None
                          and self.budget_retry is None and self.sampling is None and self.scorer is None,
                          f"{self.id}: choice = letters|option_nll, no budgets or sampling, scored in run (scorer none)")
        else:
            self._require(self.format == "chat" and self.budget_first is not None and self.sampling is not None,
                          f"{self.id}: generate/traces = chat format, budget_first, sampling")
        if self.mode == "traces":
            self._require(self.budget_retry is None and self.task_splits and self.scorer is None,
                          f"{self.id}: traces = no retry, task splits, no scorer")
        if self.budget_retry is not None:
            self._require(self.budget_first is not None and self.budget_retry > self.budget_first,
                          f"{self.id}: budget_retry > budget_first")
        self._require(self.order == "bench" or self.format == "chat", f"{self.id}: round_robin is a chat-format order")
        self._require(self.input == "short" or self.split == "ctx", f"{self.id}: a long-input eval has a context piece "
                      "(split ctx)")

    @property
    def thinking(self) -> bool:
        """Thinking on (``think == "on"``)."""
        return self.think == "on"

    @property
    def generates(self) -> bool:
        """Generate / traces modes (they read the sampling and loop rules)."""
        return self.mode != "choice"

    @property
    def output_len(self) -> Literal["short", "long"]:
        """The eval's output length: ``long`` with reasoning on, else its dataset's ``output``."""
        return "long" if self.thinking else self.output

    def protocol(self) -> dict[str, object]:
        """The hashed protocol fields of the eval itself (``kvt.config.keys.result_key`` adds the globals)."""
        from kvt.config.keys import plain  # lazy: keys imports schema types for annotations only

        return {"mode": self.mode, "format": self.format, "split": self.split, "thinking": self.thinking,
                "budget_first": self.budget_first, "budget_retry": self.budget_retry, "sampling": self.sampling,
                "prompt": plain(self.prompt),
                "seed": self.seed, "score_after_think": self.score_after_think}


@config_dataclass
class EvalRegistry(_Config):
    """All evals (``configs/evals/*.toml``: every dataset x each of its modes, + its trace protocol), each dataset's
    thinking modes (``datasets``), and named suites (entries = datasets or pinned eval ids; names disjoint from
    datasets and eval ids)."""

    evals: Mapping[str, EvalSpec]
    datasets: Mapping[str, tuple[Literal["off", "on"], ...]]
    suites: Mapping[str, tuple[str, ...]]

    def _check(self) -> None:
        for k, e in self.evals.items():
            self._require(k == e.id and e.dataset in self.datasets, f"eval key {k!r} != id {e.id!r} or no dataset")
        for d, modes in self.datasets.items():
            self._require(bool(modes) and all(f"{d}@{m}" in self.evals for m in modes), f"dataset {d}: modes {modes}")
        for name, entries in self.suites.items():
            self._require(name not in self.datasets and name not in self.evals, f"suite {name!r} names a dataset")
            bad = [e for e in entries if not self._selectable(e)]
            self._require(not bad, f"suite {name}: not datasets or pinned evals {bad}")

    def _selectable(self, name: str) -> bool:
        return name in self.datasets or (name in self.evals and self.evals[name].mode != "traces")

    def select(self, names: Iterable[str], think: Iterable[str]) -> tuple[str, ...]:
        """Eval ids of ``names`` in order, duplicates dropped: a suite = its entries; a dataset = ``<dataset>@<m>`` for
        each mode ``m`` of ``think`` it supports (none of them: an error); a pinned eval ``<dataset>@<m>`` = itself.
        Trace protocols are never selected (recipes name them)."""
        think = tuple(think)
        out: list[str] = []
        unknown: list[str] = []
        for name in names:
            for entry in self.suites.get(name, (name,)):
                if entry in self.datasets:
                    got = [f"{entry}@{m}" for m in think if m in self.datasets[entry]]
                    if not got:
                        raise ConfigError(f"dataset {entry!r} has thinking modes {list(self.datasets[entry])}; "
                                          f"think = {list(think)} selects none (pin one: '{entry}@<mode>')")
                    out += got
                elif self._selectable(entry):
                    out.append(entry)
                else:
                    unknown.append(entry)
        if unknown:
            raise ConfigError(f"unknown evals / datasets / suites {unknown} (a trace protocol is never selected)")
        return tuple(dict.fromkeys(out))


# ------------------------------------------------------------------------------------------------- speed
@config_dataclass
class SpeedConfig(_Config):
    """Exact-only speed knobs: never hashed, never change results beyond float / GPU noise. ``"auto"`` = sized from
    free memory by the step; on OOM the runner halves only the knobs that are ``"auto"`` here (recipe fields never
    change). Pair-level values override pipeline-level ones (:meth:`over`)."""

    teacher_memo_gb: float | Auto = "auto"         # host RAM for the teacher-logit memo
    teacher_memo_gpu_gb: float | Auto = "auto"     # GPU tier of the teacher memo
    heldout_teacher_disk: bool = True              # persist held-out teachers on hot disk (restarts skip them)
    heldout_src_cache_gb: float | Auto = "auto"    # held-out source-prefill (mapped prefix) cache
    recompute: bool | Auto = "auto"                # recompute receiver layers in backward
    prefill_chunk: int | Auto = "auto"             # "auto" = ModelSpec.prefill_chunk (None = unchunked)
    moments_device: str | Auto = "auto"            # device of the fp64 moment accumulators ("cpu", "cuda:1", ...)
    moments_checkpoint_docs: int = 20              # stage-1 docs between moment checkpoints
    moments_shard: bool | Auto = "auto"            # TP only: spread fp64 moment sums that do not fit one GPU over
                                                   # the ranks (each rank 1/world, on its host); False = the
                                                   # one-device layout, replicated on every rank (as before)
    moments_gpu_shard: bool = False                # OPT-IN, not GPU-validated: sharded sums take GPU memory first
                                                   # (TP: each rank's own GPU; TP 1: the visible GPUs), the rest on
                                                   # the host; off = sums that do not fit one GPU live on the host
    moments_batch_docs: int | Auto = "auto"        # docs whose products are summed on the GPU before one add into
                                                   # host-resident sums (auto = from free GPU memory, <= 16)
    capture_docs_per_forward: int | Auto = "auto"  # equal-length docs per stage-1 capture forward
    calib_host_gb: float | Auto = "auto"           # host RAM of one attn_calib layer group (auto: min(256, 0.5 free))
    ckpt_every_s: int | Auto = "auto"              # min seconds between stage-2 resume saves (auto: every held-out check)
    option_batch: int | Auto = "auto"              # choice-mode options per forward
    ring_slots: int | Auto = "auto"                # decode slots of the generation engines
    cuda_graphs: bool | Auto = "auto"              # auto = on for dense single-GPU models
    receiver_first_share: float | Auto = "auto"    # training steps: the receiver's GPU-0 share on a multi-GPU layout
                                                   # (auto = pair_layout's; lower it when GPU 0 also holds a big map)
    rw_query_block: int = 256                      # rwridge sampled queries per softmax block
    tensor_parallel: int | Literal["auto", "off"] = "auto"
    """Head-sharded tensor parallelism of a model that does not fit one GPU (``docs/TP.md``): ``"auto"`` = the
    smallest power-of-2 degree that fits (``kvt.models.placement.tp_layout``; 1 = today's single-GPU path; the layer
    split when no degree fits), an int = that degree, ``"off"`` = the contiguous layer split (``pair_layout``). Speed
    only, never in a key. Default ``"auto"`` on branch tp since the 4x H200 GPU validation (docs/TP_VALIDATION.md:
    NCCL inside CUDA graphs, stage 2, evals within CI of the stored results); ``"off"`` restores the layer split."""

    def _check(self) -> None:
        tp = self.tensor_parallel
        self._require(not isinstance(tp, int) or tp >= 1, f"tensor_parallel must be >= 1, 'auto' or 'off', got {tp}")
        k = self.moments_batch_docs
        self._require(k == "auto" or (isinstance(k, int) and k >= 1),
                      f"moments_batch_docs must be >= 1 or 'auto', got {k}")
        md = self.moments_device   # "cpu": fp64 sums on the host (TP: sharded over the ranks' hosts, moments.plan_for)
        self._require(md == "auto" or (isinstance(md, str) and re.fullmatch(r"cpu|cuda(:\d+)?", md) is not None),
                      f"moments_device must be 'auto', 'cpu', 'cuda' or 'cuda:<n>', got {md!r}")

    def over(self, other: SpeedConfig) -> SpeedConfig:
        """``self`` with every field that ``other`` sets away from the class default taken from ``other``."""
        defaults = SpeedConfig()
        vals = {f.name: getattr(other, f.name) if getattr(other, f.name) != getattr(defaults, f.name)
                else getattr(self, f.name) for f in fields(self)}
        return SpeedConfig(**vals)

    def auto_fields(self) -> tuple[str, ...]:
        return tuple(f.name for f in fields(self) if getattr(self, f.name) == "auto")


# ------------------------------------------------------------------------------------------------- pairs
@config_dataclass
class BackendsConfig(_Config):
    """``answers`` = backend of the receiver's answer sets; ``natives`` = backend per model name for native / qonly
    arms (``"hf"`` | ``"openrouter:<endpoint>"``, never a legacy endpoint, | ``"auto"``); ``parity_n`` = rows of the
    optional, non-blocking parity report run by hand (``kvt.gen.parity``; 0 = none; it costs money, never planned).

    ``"auto"`` (pair TOML only; 2026-10-24 agent default, docs/CANONICAL_RECIPE.md decision log) is resolved when the
    pair loads (``kvt.config.load.load_pair``): ``"openrouter:<ModelSpec.openrouter>"`` when the model card names its
    pinned unquantised endpoint, else ``"hf"``; a loaded pair only holds the concrete strings (keys hash those).
    A native's backend applies to GENERATE evals: a CHOICE eval (option NLL needs prompt logprobs, which OpenRouter
    does not return) always scores the native locally on ``hf`` (:func:`kvt.evals.arms.native_backend`)."""

    answers: str
    natives: Mapping[str, str]
    parity_n: int = 0

    def _check(self) -> None:
        self._require(self.parity_n >= 0, "parity_n >= 0")


def _check_scope(owner: _Config, evals: object, task: str | None) -> None:
    owner._require(evals != "own_task" or task is not None, "evals 'own_task' needs a task-specific recipe")
    if isinstance(evals, tuple):
        owner._require(bool(evals) and len(set(evals)) == len(evals), "evals: a non-empty list without duplicates")


@config_dataclass
class MapEntry(_Config):
    """A named map recipe (``configs/recipes.toml``) resolved for one pair: method preset (+ ``task``, the row of a
    task template's per-bench table) + dotted overrides (recorded) -> the resolved ``method``.

    ``evals`` = the job evals this map's arm runs on (DECISIONS #21 / #30): ``selection`` = every eval of the job;
    ``own_task`` = the job's evals of the recipe's own bench (:meth:`MethodConfig.task`) whose thinking flag equals the
    recipe's traces eval (a stage-1-only task map: the bench's traces eval); or an explicit list (a subset of the job's
    evals, checked by ``kvt.config.validate``)."""

    preset: str
    task: str | None
    override: Mapping[str, object]
    method: MethodConfig
    evals: tuple[str, ...] | Literal["selection", "own_task"]

    def _check(self) -> None:
        _check_scope(self, self.evals, self.method.task())


@config_dataclass
class ControlEntry(_Config):
    """A named control recipe (DECISIONS #26; ``configs/recipes.toml``): control preset (``configs/controls/<preset>.toml``)
    + ``task`` + dotted overrides (recorded) -> the resolved ``control``; ``evals`` as :class:`MapEntry` (controls are
    task-specific: ``own_task`` = the job's evals of the control's bench with its prompts / traces eval's thinking
    flag)."""

    preset: str
    task: str
    override: Mapping[str, object]
    control: ControlConfig
    evals: tuple[str, ...] | Literal["selection", "own_task"]

    def _check(self) -> None:
        _check_scope(self, self.evals, self.control.task)


@config_dataclass
class PairData(_Config):
    """The pair's generic data pins (``[data]`` of ``configs/pairs/<pair>.toml``; lily-merge 2026-10-23, decision 4:
    nothing defaults to a Qwen tokenizer): ``pool`` = the stage-1 pool pin built with the pair's tokenizer and chat
    format, ``prompts`` = the stage-2 self-study prompt set built with it. They fill the presets' ``"{pool}"`` /
    ``"{prompts}"`` placeholders (``kvt.config.load.PAIR_SLOTS``); a recipe's own override still wins.
    ``kvt.config.validate.check_data_tokenizers`` refuses a pin counted with another tokenizer."""

    pool: str
    prompts: str


@config_dataclass
class PairConfig(_Config):
    """``configs/pairs/<source>__<receiver>.toml`` (``name`` = the file stem = the durable ``<pair>`` dir): ONLY what
    depends on the two models (SPEC section 2): ``source`` / ``receiver``, ``backends`` (where each model generates),
    ``data`` (:class:`PairData`: the pair's own pool and prompt-set pins, required in the TOML), ``map_override``
    (model-specific method rules, applied to every map: e.g. GLM's index-slot intercept) and ``speed`` (auto). Which evals,
    maps, controls and arms run is the pipeline job's (:class:`JobConfig`).

    ``maps`` / ``controls`` are derived, never written: the recipes a caller asked ``kvt.config.load.load_pair`` for
    (``configs/recipes.toml``), resolved for this pair (key-neutral: only the resolved method is hashed): preset (a task
    template filled with the entry's task row; ``"{pool}"`` / ``"{prompts}"`` filled from ``data``) -> ``map_override``
    -> the entry's ``override``. Plots name models by
    ``ModelSpec.label``."""

    name: str
    source: str
    receiver: str
    backends: BackendsConfig
    map_override: Mapping[str, object] = field(default_factory=FrozenMap)
    data: PairData | None = field(default=None, metadata=KEY_NEUTRAL)   # required in pair TOMLs (load_pair)
    maps: Mapping[str, MapEntry] = field(default_factory=FrozenMap)
    controls: Mapping[str, ControlEntry] = field(default_factory=FrozenMap)
    speed: SpeedConfig = field(default_factory=SpeedConfig)

    def _check(self) -> None:
        self._require(self.name == f"{self.source}__{self.receiver}", f"pair name must be '{self.source}__"
                      f"{self.receiver}'")
        self._require(self.source != self.receiver, "source != receiver")


# ------------------------------------------------------------------------------------------------- pipelines
@config_dataclass
class JobConfig(_Config):
    """One DAG job: a pair and what runs on it; natives, scores and plots follow. ``maps`` / ``controls`` = recipe
    names (``configs/recipes.toml``). WHICH EVALS = two separate axes (:meth:`eval_ids`, ``EvalRegistry.select``):
    ``evals`` = datasets, pinned evals ``"<dataset>@<mode>"`` and suite names; ``think`` = the thinking modes
    (``"off"`` / ``"on"``) each unpinned dataset runs in (those it supports). E.g. ``evals = ["screen6"]``,
    ``think = ["off"]``; ``["off", "on"]`` runs both modes; ``"zebralogic@on"`` pins one. A model that cannot think
    (or cannot stop) refuses the impossible mode at ``kvt run --plan``. Both may be left out: the job then takes the
    pipeline's (filled in by ``kvt.config.load.load_pipeline``). ``arms`` = WHAT runs on them (DECISIONS #25):
    ``native:source|receiver|<model>``, ``qonly:<same>``, ``map:<name>|<glob>``, ``control:<name>|<glob>`` (globs over
    this job's maps / controls); a map / control arm runs on the evals its entry's ``evals`` scope allows. ``natives``
    = the backend of each extra native model (not the pair's source / receiver). Answered items per eval =
    :meth:`n_for` (``n`` per eval id or dataset, else ``n_all``, else ``globals [runner] full_n``; D29). Left out:
    no maps / controls; arms = both natives, every map / control and ``qonly:receiver``."""

    pair: str
    maps: tuple[str, ...] = ()
    controls: tuple[str, ...] = ()
    evals: tuple[str, ...]
    think: tuple[Literal["off", "on"], ...]
    arms: tuple[str, ...]
    natives: Mapping[str, str] = field(default_factory=FrozenMap)
    n: Mapping[str, int] = field(default_factory=FrozenMap)
    n_all: int | None = None

    def _check(self) -> None:
        for what, v in (("evals", self.evals), ("think", self.think), ("arms", self.arms)):
            self._require(bool(v) and len(set(v)) == len(v), f"{what}: non-empty, no duplicates")
        for arm in self.arms:
            kind, _, what = arm.partition(":")
            self._require(kind in ("native", "qonly", "map", "control") and bool(what), f"bad arm {arm!r}")
        self._require(all(v >= 1 for v in self.n.values()) and (self.n_all is None or self.n_all >= 1), "n >= 1")

    def eval_ids(self, evals: EvalRegistry) -> tuple[str, ...]:
        """The job's eval ids in order (``EvalRegistry.select`` of ``evals`` under ``think``)."""
        return evals.select(self.evals, self.think)

    def n_for(self, spec: EvalSpec, full: int) -> int:
        """The answered items of ``spec`` (D29): ``n[id]`` or ``n[dataset]`` if set, else ``n_all`` if set, else
        ``full`` (``globals [runner] full_n``)."""
        return self.n.get(spec.id, self.n.get(spec.dataset, self.n_all if self.n_all is not None else full))


PlotArm: TypeAlias = Literal["natives", "generic", "task", "controls", "qonly"]


@config_dataclass
class PlotConfig(_Config):
    """One ``[[plots]]`` bar plot (``kvt.analysis.plot``): per eval, the bars of ``pairs`` side by side, each pair on
    its jobs' evals and arms. ``arms`` = which of those arms it draws: ``natives`` (source, receiver and the jobs'
    other natives), ``generic`` / ``task`` (generic / task-specific maps), ``controls``, ``qonly`` (the no-context
    line). One pair = a pair plot; one source into several receivers = a receiver ladder. Items (``kvt.evals.lengths``):
    every bar averages the target items that fit the window of EVERY plotted pair; ``max_prefill`` (tokens) keeps only
    items whose context piece is at most that long; ``common`` = every bar of a group on the items every arm has
    (default: each arm on every item it has, DECISIONS #38)."""

    name: str
    pairs: tuple[str, ...]
    arms: tuple[PlotArm, ...] = ("natives", "generic")
    max_prefill: int | None = None
    common: bool = False

    def _check(self) -> None:
        for what, v in (("pairs", self.pairs), ("arms", self.arms)):
            self._require(bool(v) and len(set(v)) == len(v), f"plot {self.name}: {what} non-empty, no duplicates")


@config_dataclass
class PipelineConfig(_Config):
    """``configs/pipelines/<name>.toml``: what ``kvt run`` builds. Phases are fixed: answers/traces || stats -> fit ->
    screen -> score -> plot -> full -> score -> plot; natives and controls are independent nodes. Runner cadences
    (push, heartbeat, stale) and plot statistics: ``GlobalsConfig.runner`` / ``.plot``.

    ``allow_paid`` (DECISIONS #4): paid OpenRouter calls need it set. Without it ``kvt run --plan`` refuses every step
    that would call OpenRouter: answer sets and native / qonly arms on an ``openrouter:`` backend, and
    the QMSum judge (``kvt.scoring.base.SCORERS[...].endpoint``). ``screen_n`` replaces ``GlobalsConfig.runner.screen_n``
    in this pipeline's screens (clipped to each eval's n; never hashed). ``gpus`` = the GPUs the pod has (``"auto"``:
    every visible CUDA device); each step's GPU count and placement derive from their memory
    (``kvt.models.placement.pair_layout``, printed by ``--plan``).

    **Which evals, which pass** (the way to iterate, docs/RUN.md): ``evals`` (datasets, pinned evals, suites) and
    ``think`` (thinking modes) that every job runs unless it sets its own (:class:`JobConfig`); ``pass_`` (TOML ``pass``; None = ``GlobalsConfig.runner.pass_``) =
    ``"screen"``: every selected eval's screen (its first ``screen_n`` items) + score + the screen plots; ``"full"``:
    the screens AND the full pass (every item) of every selected eval. A screen and the full pass of one (eval, arm,
    n) have the same step keys whatever pass or eval list planned them, so screen -> full adds only the full nodes and
    adding evals adds only their nodes.

    Left out: ``gpus`` auto, no paid calls, ``screen_n`` / ``pass`` / ``retries`` from globals ``[runner]``, one plot per
    pair (``kvt.config.load.load_pipeline``; configs/pipelines/example.toml)."""

    name: str
    gpus: int | Auto = "auto"
    retries: int
    retry_backoff_s: tuple[int, ...]
    allow_paid: bool = False
    screen_n: int | None = None
    jobs: tuple[JobConfig, ...]
    plots: tuple[PlotConfig, ...] = ()
    speed: SpeedConfig = field(default_factory=SpeedConfig)
    evals: tuple[str, ...] = ()
    think: tuple[Literal["off", "on"], ...] = ()
    pass_: Literal["screen", "full"] | None = None

    def _check(self) -> None:
        for what, v in (("evals", self.evals), ("think", self.think)):
            self._require(len(set(v)) == len(v), f"{what}: no duplicates")
        self._require((self.gpus == "auto" or self.gpus >= 0) and self.retries >= 0, "gpus, retries >= 0")
        self._require(len(self.retry_backoff_s) >= self.retries, "one backoff per retry")
        self._require(self.screen_n is None or self.screen_n >= 1, "screen_n >= 1")


# ------------------------------------------------------------------------------------------------- globals
# One class per ``configs/globals.toml`` section; the TOML comments give each value's provenance.
@config_dataclass
class DocRules(_Config):
    """Stage-1 / corpus documents: selection-key ``namespace``; ``truncate`` (head = a long doc keeps its first
    tokens); ``count_prefix`` (seq_prefix counts toward a doc's length); capture ``sample_offset``; the held-out NRMSE
    ``select_stride`` (decides intercept ``auto``); ``heldout`` (first = the first n_heldout in key order);
    ``corpus_identity`` (how ``doc_overlap = "exclude"`` compares docs)."""

    namespace: str
    truncate: Literal["head"]
    count_prefix: bool
    sample_offset: int
    select_stride: int
    heldout: Literal["first"]
    corpus_identity: Literal["doc_id"]

    def _check(self) -> None:
        self._require(self.sample_offset >= 0 and self.select_stride >= 1, "sample_offset >= 0, select_stride >= 1")


@config_dataclass
class ItemRules(_Config):
    """Eval items: sampling ``namespace`` (``str.format`` over the bench's sampling ``{name}``); ``train_cap``
    task-train items used. No tokenizer: eval item sets are tokenizer-free (lily-merge 2026-10-23 removed
    ``filter_tokenizer``; per-pair windows count in each model's own tokenizer, ``kvt.evals.lengths``)."""

    namespace: str
    train_cap: int

    def _check(self) -> None:
        self._require("{name}" in self.namespace and self.train_cap >= 1, "namespace places {name}; train_cap >= 1")


@config_dataclass
class FitRules(_Config):
    """Stage-1 solves: ``lam_scale`` (sum = lam on the summed Gram, effective lam / rows), ``solve_dtype``,
    ``layer_tie`` (equal-distance / equal-score source layers), Recolor's ``align_round``, the k rule and its tie
    (DECISIONS #36)."""

    lam_scale: Literal["sum"]
    solve_dtype: SolveDtype
    layer_tie: Literal["lower"]
    align_round: Literal["half_even"]
    k_rule: Literal["lowest_nll"]
    k_tie: Literal["smaller"]


@config_dataclass
class Stage2Rules(_Config):
    """Stage-2 and control training: loss ``rows`` (after_token = row j is the next-token distribution after
    ``cont[j]``, the after-end row included), example ``order`` (cyclic = ((step - 1) * eff_batch + j) % n_train),
    AdamW ``betas`` / ``eps``, the held-out metric and whether the step-0 base map is a candidate."""

    rows: Literal["after_token"]
    order: Literal["cyclic"]
    betas: tuple[float, float]
    eps: float
    heldout_metric: Literal["forward_kl"]
    heldout_at_step0: bool

    def _check(self) -> None:
        self._require(all(0 <= b < 1 for b in self.betas) and self.eps > 0, "bad betas / eps")


@config_dataclass
class TraceRules(_Config):
    """Task traces (DECISIONS #41): a consumer's traces eval needs ``budget_first >= trace_tokens`` (+
    ``think_margin`` when thinking); the row filters; ``strip_stop`` (thinking_off = trailing stop ids of finished rows
    are removed on thinking-off benches)."""

    think_margin: int
    drop_looped: bool
    drop_empty: bool
    keep_out_of_budget: bool
    strip_stop: Literal["thinking_off"]


@config_dataclass
class SftRules(_Config):
    """A+FT: loss ``reduce``, ``precision``, ``lora_init``, ``warmup_round`` (round_min1 = max(1, round(warmup_frac *
    total))), the per-epoch permutation seed ``Random(f"{shuffle_salt}|{seed}|{epoch}")``, ``drop_looped`` targets."""

    reduce: Literal["token_mean"]
    precision: Literal["fp32_master_bf16_autocast"]
    lora_init: Literal["kaiming_uniform_cpu"]
    warmup_round: Literal["round_min1"]
    shuffle_salt: str
    drop_looped: bool


@config_dataclass
class SamplingRules(_Config):
    """The sampler: continuous-v1 = :class:`Sampling` drawn by inverse CDF with one fp64 uniform per token from the
    per-item stream ``item_seed(seed, id, salt)``. The profiles are per model (``ModelSpec.sampling``)."""

    sampler: Literal["continuous-v1"]


@config_dataclass
class EvalRules(_Config):
    """Evals: ``context_cap`` (despite its section: the TRAINING-side sequence size of answers / traces steps,
    ``placement.stage_tokens``; evals never use it, ``kvt.evals.lengths``), ``retry_on``, ``option_score``, ``qonly_chat``
    (drop = a chat qonly prompt drops the context; choice formats use ``prompt.qonly_context``)."""

    context_cap: int
    retry_on: Literal["out_of_budget"]
    option_score: Literal["mean_nll"]
    qonly_chat: Literal["drop"]


@config_dataclass
class PlotStats(_Config):
    """Plot statistics: percentile bootstrap CIs (2.5 / 97.5, linear interpolation; ratio resamples with a zero
    denominator dropped) over ``n_boot`` resamples of whole clusters (doc = an item's document; items without one are
    their own cluster), seed ``boot_seed``. Gap recovered = sum(map - A) / sum(B - A) over the common items, shown only
    when B - A is significant / positive as required. ``require_retry_complete`` false = a missing retry scores its
    first-pass row and counts as pending."""

    n_boot: int
    boot_seed: int
    ci: Literal["percentile95"]
    cluster_by: Literal["doc"]
    gap_require_sig: bool
    gap_require_positive: bool
    require_retry_complete: bool


@config_dataclass
class RunnerRules(_Config):
    """Runner settings (never hashed): the eval sizes of the D29 rule (``kvt.evals.lengths``: ANSWERED items of a pair,
    walking the canonical order past items beyond the pair window): ``screen_n`` (100; a pipeline's ``screen_n``
    wins) = the first items of the full set, ``full_n`` (500; a job's ``n`` / ``n_all`` clip it), the default pass
    (``pass_``, TOML ``pass``: ``"screen"`` = screens only, ``"full"`` = screens and the full pass; a pipeline's
    ``pass`` wins; see :class:`PipelineConfig`), cadences, staleness; ``eval_window`` = an optional cap on the longest
    sequence (prompt + largest decode) an eval runs; None (the default) = every model's own ``context_max``, so windows
    are pair-dependent (``kvt.evals.lengths``: longer items are beyond the window, never truncated or dropped).
    ``push_stats`` (default false): stage-1 moments (``stats/<pair>/<key>/moments.safetensors`` and the mid-pass
    ``moments`` resume slots) go to / come from durable (``kvt.paths.pushable``); off = hot only, their
    ``record.json`` is still pushed, and a pod without them recaptures (cheaper than a 300 GB geesefs copy).
    ``retries`` / ``retry_backoff_s``: a pipeline's step retries when it sets none."""

    screen_n: int
    full_n: int
    pass_: Literal["screen", "full"]
    retries: int
    retry_backoff_s: tuple[int, ...]
    push_every_s: int
    push_moments_every_s: int
    push_resume_every_s: int
    push_stats: bool
    heartbeat_s: int
    stale_after_s: int
    eval_window: int | None

    def _check(self) -> None:
        self._require(1 <= self.heartbeat_s < self.stale_after_s, "1 <= heartbeat_s < stale_after_s")
        self._require(1 <= self.screen_n <= self.full_n, "1 <= screen_n <= full_n")
        self._require(self.eval_window is None or self.eval_window >= 1, "eval_window >= 1 or none")
        self._require(0 <= self.retries <= len(self.retry_backoff_s), "one backoff per retry")


Setting: TypeAlias = int | float | str | bool | tuple[int, ...]
BENCH_SIZE_KEYS = frozenset({"per_cell"})
"""``globals [benches.<id>]`` settings that only size the item set (the first ``per_cell`` of every cell in a fixed
salted order: a larger value appends items, never changes one), so they never enter a result key (D29: more items
are simply more rows of the same result file)."""


@config_dataclass
class GlobalsConfig(_Config):
    """``configs/globals.toml``: the shared rules every run uses (SPEC section 2), loaded once
    (``kvt.config.load.load_globals``). A key hashes only the sections its artifact reads (:meth:`part`;
    ``kvt/config/keys.py``). ``benches.<bench id>`` = that bench's limits (hashed into its result keys); ``scorers.<name>``
    = a scorer's settings (recorded in its score file header)."""

    docs: DocRules
    items: ItemRules
    fit: FitRules
    stage2: Stage2Rules
    traces: TraceRules
    sft: SftRules
    sampling: SamplingRules
    loop: LoopConfig
    evals: EvalRules
    reask: ReaskConfig
    plot: PlotStats
    runner: RunnerRules
    benches: Mapping[str, Mapping[str, Setting]]
    scorers: Mapping[str, Mapping[str, Setting]]

    def bench(self, bench: str) -> Mapping[str, Setting]:
        """The limits of ``bench`` (empty when it has none)."""
        return self.benches.get(bench, FrozenMap())

    def scorer(self, name: str) -> Mapping[str, Setting]:
        if name not in self.scorers:
            raise ConfigError(f"globals: no [scorers.{name}] table")
        return self.scorers[name]

    def part(self, *names: str, sampling: SamplingProfiles | None = None) -> dict[str, object]:
        """Sections for a key payload; ``"benches.<id>"`` / ``"scorers.<name>"`` pick one table (a bench without limits
        contributes nothing; :data:`BENCH_SIZE_KEYS` never enter: they size a prefix-stable item set, like ``n``). ``"sampling"`` = the sampler + ``sampling`` = the GENERATING model's profiles
        (``ModelSpec.sampling``), as one section ``{"sampler", "think", "nothink"}``."""
        out: dict[str, object] = {}
        for n in names:
            head, _, sub = n.partition(".")
            if n == "sampling":
                if sampling is None:
                    raise ConfigError("globals 'sampling' hashes the generating model's profiles: pass sampling=")
                out[n] = {"sampler": self.sampling.sampler, "think": sampling.think, "nothink": sampling.nothink}
            elif head == "benches" and sub:
                table = {k: v for k, v in self.benches.get(sub, {}).items() if k not in BENCH_SIZE_KEYS}
                if table:
                    out[n] = table
            elif head == "scorers" and sub:
                out[n] = self.scorer(sub)
            elif not sub and head in {f.name for f in fields(self)}:
                out[n] = getattr(self, n)
            else:
                raise ConfigError(f"globals: unknown section {n!r}")
        return out

