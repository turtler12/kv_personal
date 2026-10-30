"""Frozen config dataclasses of kvt: models, endpoints, prompt sets, pairs, methods, controls, evals, speed, globals.

Run-defining fields have no defaults; every field is type-checked at construction and containers are frozen (list ->
tuple, table -> FrozenMap). Variants are tagged unions on ``kind`` with no filler fields, so adding one never re-keys.
Stdlib only; loaded by ``kvt/config/load.py``, hashed by ``kvt/config/keys.py``."""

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
    """One sampling profile with vLLM semantics (``kvt.engine.base.sample``); ``min_p`` / ``presence_penalty`` = 0
    are no-ops. Greedy decoding is ``Sampling | None`` = None."""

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
    """A model's recommended sampling per thinking mode (from its card); pick with :meth:`for_thinking`."""

    think: Sampling
    nothink: Sampling

    def for_thinking(self, thinking: bool) -> Sampling:
        return self.think if thinking else self.nothink


@config_dataclass
class LoopConfig(_Config):
    """Loop detector: a tail repeating a ``min_period``..``max_period``-token period ``repeats`` times, checked every
    ``check_every`` tokens. A looped row scores as a failure."""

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
    """One pinned checkpoint (``configs/models/<name>.toml``). ``tokenizer_*`` / ``chat`` may name another
    checkpoint's so a pair sees identical ids; ``context_max`` = the real trained window."""

    name: str
    hf_id: str
    revision: str
    adapter: str                                # a key of kvt.models.registry.ADAPTERS (checked by load.py)
    adapter_options: Mapping[str, str | int | bool]
    tokenizer_id: str
    tokenizer_revision: str
    chat: str                                   # a format name in kvt/models/chat.py (checked by load.py)
    chat_options: Mapping[str, str]             # e.g. {"effort": "high"}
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
    # pinned unquantised OpenRouter endpoint; what [backends] "auto" resolves to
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
        """The run-defining fields hashed into answers / stats / run / result keys (no display, layout, sampling or
        training-only fields)."""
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
    """OpenRouter re-ask rules (hashed into answer keys): empty answers are re-asked until ``empty_accept_from``;
    budget-cut turns get ``cut_extra`` more tokens, at most ``cut_rounds`` times."""

    empty_accept_from: int
    cut_extra: int
    cut_rounds: int

    def _check(self) -> None:
        self._require(self.empty_accept_from >= 1 and self.cut_extra >= 0 and self.cut_rounds >= 0, "bad re-ask rule")


@config_dataclass
class OpenRouterEndpoint(_Config):
    """A pinned OpenRouter endpoint (``configs/openrouter.toml``): fixed provider, no fallbacks, served-slug drift
    refused. ``context`` / ``chars_per_token`` model OpenRouter's own pre-request length gate."""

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
    context: int | None = None       # OpenRouter's pre-request length gate; None = none known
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
class VllmServer(_Config):
    """A long-lived vLLM server of one model (``configs/vllm.toml``, ``scripts/vllm_serve.sh``): engine settings,
    client concurrency and the /dev/shm prefix-file cap. Serving only, never keyed."""

    name: str
    model: str                       # ModelSpec name it serves
    port: int
    devices: tuple[int, ...]         # GPU ids the server holds (tensor parallel over all of them)
    gpu_memory_utilization: float
    max_model_len: int
    inflight: int                    # requests in flight from one step
    shm_gb: float                    # prefix files of all steps on the server (a lone document of a step still runs)
    build_chunk: int                 # source tokens per mapped-prefix range
    attempts: int                    # tries per health check / request before the row stays pending
    max_num_seqs: int = 0            # 0 = vLLM's default
    engine_args: tuple[str, ...] = ()   # more `vllm serve` flags (speed only: MoE / attention backend, expert parallel)
    headroom_gb: float = 6.0         # per GPU kept free beside the server for its own transient allocations
    host: str = "127.0.0.1"
    injection_min_ratio: float = 0.95   # a mapped run fails when the server's injected-token counter rose by less
    #                                     than this fraction of the run's mapped prefix tokens
    export_dir: str = ""             # exported mapped-prefix files (docs/RUN.md): a local directory; "" = the largest
    #                                  free of /dev/shm and <hot>/_hot, read when each export batch starts
    export_gb: float = 0.0           # cap on one export batch's files; 0 = the store's free space

    def _check(self) -> None:
        self._require(bool(self.devices) and len(set(self.devices)) == len(self.devices), f"{self.name}: devices")
        self._require(0.0 < self.gpu_memory_utilization < 1.0, f"{self.name}: gpu_memory_utilization in (0, 1)")
        self._require(min(self.port, self.max_model_len, self.inflight, self.build_chunk, self.attempts) >= 1
                      and self.shm_gb > 0 and self.max_num_seqs >= 0 and self.headroom_gb >= 0,
                      f"{self.name}: sizes must be positive")
        self._require(0.0 < self.injection_min_ratio <= 1.0, f"{self.name}: injection_min_ratio in (0, 1]")
        self._require(not self.export_dir or self.export_dir.startswith("/"),
                      f"{self.name}: export_dir must be an absolute path or empty, got {self.export_dir!r}")
        self._require(self.export_gb >= 0, f"{self.name}: export_gb >= 0")

    @property
    def tp(self) -> int:
        return len(self.devices)

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"


@config_dataclass
class BackendId(_Config):
    """Where generations come from: local ``hf``, a pinned ``openrouter`` endpoint, or a ``vllm`` server of the same
    weights. ``identity()`` enters every native result key and the answers key; vLLM serves under the hf key (the
    engine is row provenance, ``served``)."""

    kind: Literal["hf", "openrouter", "vllm"]
    endpoint: OpenRouterEndpoint | None = None
    server: VllmServer | None = field(default=None, metadata=KEY_NEUTRAL)

    def _check(self) -> None:
        self._require((self.endpoint is not None) == (self.kind == "openrouter"), "openrouter needs an endpoint")
        self._require((self.server is not None) == (self.kind == "vllm"), "vllm needs a server")

    def identity(self) -> dict[str, object]:
        if self.kind in ("hf", "vllm"):
            return {"kind": "hf"}
        assert self.endpoint is not None
        return {"kind": "openrouter", **self.endpoint.identity()}

    def spec_str(self) -> str:
        if self.server is not None:
            return f"vllm:{self.server.name}"
        return "hf" if self.endpoint is None else f"openrouter:{self.endpoint.name}"

    @classmethod
    def parse(cls, spec: str, endpoints: Mapping[str, OpenRouterEndpoint],
              servers: Mapping[str, VllmServer] | None = None) -> BackendId:
        """Parse ``"hf"`` | ``"openrouter:<endpoint name>"`` | ``"vllm:<server name>"`` (``servers`` None: the repo's
        ``configs/vllm.toml``)."""
        if spec == "hf":
            return cls(kind="hf")
        kind, _, name = spec.partition(":")
        if kind == "vllm":
            if servers is None:
                from kvt.config.load import load_vllm_servers

                servers = load_vllm_servers()
            if name not in servers:
                raise ConfigError(f"unknown backend {spec!r} (vLLM servers: {sorted(servers)})")
            return cls(kind="vllm", server=servers[name])
        if kind != "openrouter" or name not in endpoints:
            raise ConfigError(f"unknown backend {spec!r} (endpoints: {sorted(endpoints)})")
        return cls(kind="openrouter", endpoint=endpoints[name])


# ------------------------------------------------------------------------------------------------- prompt sets
@config_dataclass
class InstructionTemplate(_Config):
    """One instruction: a ``str.format`` template over the row's ``fill`` values; ``""`` = no instruction."""

    name: str
    text: str


@config_dataclass
class PromptFamily(_Config):
    """A prompt-set family: its thinking flag and its instruction templates in order (the order is the assignment
    index)."""

    thinking: bool
    templates: tuple[InstructionTemplate, ...]

    def _check(self) -> None:
        names = [t.name for t in self.templates]
        self._require(bool(names) and len(set(names)) == len(names), "templates: non-empty, unique names")


@config_dataclass
class TemplateAssign(_Config):
    r"""Which template a row gets: ``sha256_mod`` = ``int(sha256("\0".join((salt, tag, row_id))).hexdigest(), 16) %
    len(templates)``; ``missing_fill = "first"`` falls back to ``templates[0]``."""

    rule: Literal["sha256_mod"]
    salt: str
    tag: str
    missing_fill: Literal["first"]


@config_dataclass
class PromptAssembly(_Config):
    """The user-turn text of a row: ``template.format(context=..., instruction=...)``, or ``empty_instruction`` when
    the instruction is ``""``; the context is used as stored."""

    template: str
    empty_instruction: str

    def _check(self) -> None:
        self._require("{context}" in self.template and "{instruction}" in self.template,
                      "template must place {context} and {instruction}")
        self._require("{context}" in self.empty_instruction and "{instruction}" not in self.empty_instruction,
                      "empty_instruction places {context} only")


@config_dataclass
class ContextPin(_Config):
    """The pinned contexts of a prompt set: ``data/<pin>/<file>`` rows ``{id, family, context, fill}``, sha-checked
    against the pin's manifest."""

    pin: str
    file: str


@config_dataclass
class PromptSetProvenance(_Config):
    """How the pinned contexts were built (recorded, never re-derived); mirrors the pin manifest's ``provenance``
    block, checked by ``kvt/data/prompts.py``."""

    context_cap: int
    max_prompt: int
    count_tokenizer: Mapping[str, str]
    derived_from: Mapping[str, str]
    rules: Mapping[str, str]
    context_len: int = field(default=0, metadata=KEY_NEUTRAL)
    answers_cap: int = field(default=0, metadata=KEY_NEUTRAL)


@config_dataclass
class PromptSetConfig(_Config):
    """A self-study prompt set (``configs/prompts/<name>.toml``). Its identity is content only (``prompt_sha`` over
    the assembled rows), so equivalent TOML spellings keep every key."""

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
    """The stage-1 document set (``kvt/data/sources.py``; its token sha enters stats_key and run_key). A doc is
    eligible at ``context_len`` tokens of the model's own tokenizer; ``families`` = optional train quotas."""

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
class AttnRefineConfig(_Config):
    """Stage-1 attention-output refinement of the receiver's attention slots ``k`` / ``v``
    (:mod:`kvt.methods.attn_refine`): from the ridge W, Adam on delta-W minimises per attention layer the relative MSE of
    ``softmax(q K_hat^T * scale) V_hat`` against the receiver's native attention output (pre-gate) under its own
    native queries, at ``queries_per_doc`` positions per doc stratified over ``[query_min, L)``. Train docs = the first
    ``n_docs`` stage-1 train docs, held-out = the first ``n_heldout`` select docs; the epoch (0 = the ridge) with the
    lowest mean held-out loss is kept (``patience`` epochs without a new best stop)."""

    n_docs: int = 32
    n_heldout: int = 4
    queries_per_doc: int = 512
    query_min: int = 1024
    epochs_max: int = 6
    patience: int = 2
    lr: float = 3e-4
    weight_decay_to_init: float = 0.0
    seed: int = 0

    def _check(self) -> None:
        self._require(self.n_docs >= 1 and self.n_heldout >= 1 and self.queries_per_doc >= 1 and self.query_min >= 0
                      and self.epochs_max >= 1 and self.patience >= 1 and self.lr > 0
                      and self.weight_decay_to_init >= 0, f"bad attn_refine {self}")


@config_dataclass
class ReldepthRidgeConfig(_Config):
    """KVLingo stage 1: target layer t ridge-regresses on the ``nu`` source layers of its ``band`` (nearest relative
    depth t*(S-1)/(T-1) by default), with optional intercept, ``k_gain`` and ``token_features``. New fields are
    :data:`KEY_NEUTRAL` at their defaults."""

    kind: Literal["reldepth_ridge"] = "reldepth_ridge"
    docs: DocSetConfig
    nu: int
    lam: float
    center: bool
    intercept: Mapping[str, Literal["none", "fit", "auto"]]
    k_gain: Literal["none", "variance"] = field(default="none", metadata=KEY_NEUTRAL)
    token_features: Literal["none", "embed_t_tm1", "embed_win"] = field(default="none", metadata=KEY_NEUTRAL)
    band: Literal["relative", "type_abs_depth"] = field(default="relative", metadata=KEY_NEUTRAL)
    target_rank: int | Mapping[str, int] | None = field(default=None, metadata=KEY_NEUTRAL)
    """Reduced-rank targets: each (slot, layer) predicted inside a rank-r basis of the receiver's own targets, RoPE
    dims kept full rank (``kvt.methods.reldepth_ridge.target_projector``). An int = r for every attention slot
    (recurrent-state slots full); a slot -> r mapping = exactly those slots; None = off."""
    target_basis: Literal["pca", "joint", "query"] = field(default="pca", metadata=KEY_NEUTRAL)
    """``pca``: one basis per (slot, layer) from the moments' target Gram. ``joint``: one basis per receiver layer over
    the named slots that read the same inputs (MLA-like latent; a slot with its own inputs gets its own), from the
    receiver's own slots over the first ``target_basis_docs`` train docs (every token)."""
    target_basis_docs: int = field(default=16, metadata=KEY_NEUTRAL)
    nu_slot: Mapping[str, int] | None = field(default=None, metadata=KEY_NEUTRAL)
    """Per target-slot band width overriding ``nu`` for the named slots, in the same units (blocks for a hybrid
    layer-type group, layers otherwise); e.g. ``{k = 8, v = 8}`` widens only the attention slots. None = ``nu`` for
    every slot."""
    attn_refine: AttnRefineConfig | None = field(default=None, metadata=KEY_NEUTRAL)
    """After the ridge, refine the attention slots ``k`` / ``v`` jointly for attention output under the receiver's
    native queries (:class:`AttnRefineConfig`); None = the ridge map."""
    route: Mapping[str, tuple[str, ...]] | None = field(default=None, metadata=KEY_NEUTRAL)
    """Stage-1 source route override: target slot -> the source slots it reads, replacing the adapter's ``ROUTES``
    for the named slots only (:func:`kvt.models.base.routing`); e.g. ``{k = ["h"], v = ["h"]}`` regresses Qwen3.5's
    attention k / v on the source DeltaNet feature h. None = the adapter's ``ROUTES``."""

    def _check(self) -> None:
        self._require(self.nu >= 1 and self.lam > 0, "nu >= 1, lam > 0")
        self._require(self.nu_slot is None or (bool(self.nu_slot) and all(
            isinstance(n, int) and n >= 1 for n in self.nu_slot.values())),
                      "nu_slot: a non-empty slot -> int >= 1 mapping, or unset")
        self._require(self.route is None or (bool(self.route) and all(
            bool(v) and all(isinstance(x, str) and x for x in v) for v in self.route.values())),
                      "route: a non-empty slot -> non-empty tuple of source slots mapping, or unset")
        self._require("*" in self.intercept, "intercept needs a '*' entry")
        self._require(self.k_gain == "none" or not self.center, "k_gain 'variance' applies to the uncentered map")
        tr = self.target_rank
        ranks = list(tr.values()) if isinstance(tr, Mapping) else [] if tr is None else [tr]
        self._require((tr is None or bool(ranks)) and all(isinstance(r, int) and r >= 1 for r in ranks),
                      "target_rank: an int >= 1, a non-empty slot -> int >= 1 mapping, or unset")
        self._require(self.target_rank is not None or self.target_basis == "pca", "target_basis needs target_rank")
        self._require(self.target_basis_docs >= 1, "target_basis_docs >= 1")
        self._require(self.target_basis != "joint" or isinstance(self.target_rank, Mapping),
                      "target_basis 'joint' needs a slot -> r target_rank (one r per layer's joint code)")
        self._require(self.target_rank is None or self.k_gain == "none",
                      "k_gain rescales key heads after the solve, off the target_rank basis: use one of the two")
        if self.target_basis == "query":
            raise NotImplementedError(
                "stage1.target_basis 'query' needs the receiver's per-layer query second moments (sum q q^T per key "
                "slot and layer, RoPE-free, grouped onto the KV heads) in the stage-1 moments; they hold only the "
                "targets' (yy_block): use 'pca'")

    def intercept_for(self, slot: str) -> Literal["none", "fit", "auto"]:
        return self.intercept.get(slot, self.intercept["*"])


Stage1Config: TypeAlias = ReldepthRidgeConfig


# ------------------------------------------------------------------------------------------------- stage 2 data
@config_dataclass
class SelfStudyData(_Config):
    """Generic stage 2 on a prompt set (its content sha is keyed): held-out = first ``n_heldout`` rows, train = next
    ``n_train``. Prompts over ``prompt_cap`` are skipped; ``prompt_cap + cont.length == context_len``."""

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
    """Task stage 2 on the receiver's traces of ``task`` (eval ``traces_eval``); the loss covers the first
    ``trace_tokens`` trace tokens, so the traces' budget must be at least that."""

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
    """Corpus stage 2: ``context_len``-token docs of a DocSource (as :class:`DocSetConfig`), supervised on each doc's
    last ``cont.length`` tokens. ``pair_shuffle = "cross_doc"`` is the null-map control."""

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
    """What is teacher-forced and supervised after the mapped prefix; builds one loss mask per row
    (``Example.loss_rows``), also used by the held-out KL."""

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
    """The stage-2 held-out check (checkpoint selection only): every ``every`` steps plus the final step; the best
    check wins, ties to the earliest."""

    every: int
    source: Literal["same", "student"]
    path: Literal["train_fp32", "eval_dtype"]

    def _check(self) -> None:
        self._require(self.every >= 1, "every >= 1")


@config_dataclass
class LowRankAdapter(_Config):
    """``W0 + (alpha / rank, or 1) * A @ B`` per trainable slot and layer; A ~ N(0, init_std^2), B = 0; folded into
    W."""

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
    """Final-logit KL per supervised row (``forward`` = KL(teacher || student)); ``teacher_topk`` None = exact full
    vocabulary. ``copy_weight`` > 0 up-weights rows whose n-gram occurs in the mapped prefix."""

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


@config_dataclass
class SlotMseTerm(_Config):
    """Per-layer relative MSE of the mapped prefix's attention ``k`` / ``v`` cache rows vs the receiver's own (chat-head
    rows excluded) on every ``layer_every``-th layer (+ the last), mean over layers x slots; needs ATTENTION_PROBS."""

    kind: Literal["slot_mse"] = "slot_mse"
    weight: float
    layer_every: int

    def _check(self) -> None:
        self._require(self.weight > 0 and self.layer_every >= 1, "weight > 0, layer_every >= 1")


LossTermConfig: TypeAlias = KLTerm | AttnOutTerm | AttnMapTerm | HiddenTerm | SlotMseTerm


@config_dataclass
class LossConfig(_Config):
    """Training loss = sum over ``terms`` of weight x term; an absent term is off, so adding a kind never re-keys.
    ``reduce`` = ``example_mean`` or ``token_mean``."""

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
    """AdamW: ``eff_batch`` examples per step, linear warmup over ``warmup_steps``, then ``schedule`` (constant or
    cosine to 0); gradients clipped to global norm ``grad_clip``."""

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
class ReconMlpConfig(_Config):
    """After stage 2, a residual MLP ``x -> act(act(x up + b1) mid + b2) down`` (last layer zero-init) on the slot maps
    of ``layers`` with W frozen, trained offline on pure slot-reconstruction MSE vs the receiver's native slots
    (``scripts/fixq_recon_mlp.py``). ``docs``: "bench" = long eval-split prompts of ``bench`` (no screen item);
    "stage1" = the map's own stage-1 DocSet (train docs fit, select docs early-stop; ``bench`` unused).
    ``hidden`` 0 = no MLP: the closed-form ridge refit toward W, W + dW, on the same rows."""

    layers: Literal["attn"] = "attn"
    hidden: int = 4096
    depth: int = 2
    bench: str = "gsminf@on"
    docs: Literal["bench", "stage1"] = field(default="bench", metadata=KEY_NEUTRAL)
    es_row_frac: float = field(default=1.0, metadata=KEY_NEUTRAL)
    n_train_items: int = 120
    n_es_items: int = 8
    row_frac: float = 0.25
    lr: float = 2e-4
    batch: int = 4096
    epochs_max: int = 8
    seed: int = 1

    def _check(self) -> None:
        self._require(self.hidden >= 0 and self.depth in (1, 2) and self.n_train_items >= 1 and self.n_es_items >= 1
                      and 0 < self.row_frac <= 1 and 0 < self.es_row_frac <= 1 and self.lr > 0 and self.batch >= 1 and self.epochs_max >= 1,
                      f"bad recon_mlp {self}")


@config_dataclass
class SlotGainConfig(_Config):
    """After stage 2, a per-(layer, kv head) centered gain on one slot map of ``layers``, folded into W / y_mean:
    y' = m + gamma (y - m), gamma = sqrt(native centered spread / mapped centered spread) clipped to ``clip``, means
    and spreads from the map's own stage-1 DocSet train docs (``scripts/fixq_kgain.py``)."""

    layers: Literal["attn"] = "attn"
    slot: Literal["k", "v"] = "k"
    rule: Literal["centered_spread"] = "centered_spread"
    clip: tuple[float, float] = (1.0, 4.0)
    docs: Literal["stage1"] = "stage1"
    row_frac: float = 0.25
    seed: int = 1

    def _check(self) -> None:
        self._require(len(self.clip) == 2 and 0 < self.clip[0] <= self.clip[1] and 0 < self.row_frac <= 1,
                      f"bad slot_gain {self}")


@config_dataclass
class KLDistillConfig(_Config):
    """KVLingo stage 2 (``kvt/train/loop.py``)."""

    kind: Literal["kl_distill"] = "kl_distill"
    data: DataConfig
    cont: ContinuationConfig
    adapter: AdapterConfig
    loss: LossConfig
    optim: OptimConfig
    heldout: HeldoutConfig
    stop: StopConfig
    recon_mlp: ReconMlpConfig | None = field(default=None, metadata=KEY_NEUTRAL)
    """A residual MLP on the attention-slot maps fitted after stage 2 (:class:`ReconMlpConfig`); None = none."""
    slot_gain: SlotGainConfig | None = field(default=None, metadata=KEY_NEUTRAL)
    """A centered per-head gain on one attention slot fitted after stage 2 (:class:`SlotGainConfig`); None = none."""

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


Stage2Config: TypeAlias = KLDistillConfig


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
    """A+LoRA control: a LoRA on the SOURCE model trained with forward KL to the receiver native on the task map's
    trace items and schedule; the source then generates alone."""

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


ControlConfig: TypeAlias = LoraKLControl


# ------------------------------------------------------------------------------------------------- evals
@config_dataclass
class PromptTemplate(_Config):
    """Every text an eval shows the model and the answer rule it reads back (``str.format`` templates over the
    bench's record fields); hashed into ``EvalSpec.protocol()``."""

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
    """One resolved eval: a dataset under one thinking mode (``id = "<dataset>@<think>"``) or its trace protocol
    (``"<dataset>@traces"``). Only the :meth:`protocol` fields are hashed."""

    id: str
    dataset: str
    think: Literal["off", "on"]
    bench: str
    mode: Literal["choice", "generate", "traces"]
    format: Literal["letters", "option_nll", "chat"]
    split: Literal["ctx", "full", "question"]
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
    plot_split: str | None = None   # item meta key: one -withbreakdown plot sub-group per value (not hashed)
    strata: str | None = None       # item meta key: n is per value of it (kvt.evals.lengths.pair_walk; not hashed)
    mapped_options: bool = False    # a multiple-choice eval whose options enter the mapped span on purpose (not
    #                                 hashed; tests/config/test_eval_spans.py)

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
        self._require(self.split != "question" or (self.mode == "generate" and self.input == "short"),
                      f"{self.id}: split question = a short-input generate eval (question + options mapped)")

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
    """All evals (every dataset x mode, + trace protocols), each dataset's thinking modes and named suites (names
    disjoint from datasets and eval ids)."""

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
        """Eval ids of ``names`` in order, deduplicated: a suite = its entries, a dataset = ``<dataset>@<m>`` per
        supported mode in ``think``. Trace protocols are never selected."""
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
    free memory by the step; pair values override pipeline ones (:meth:`over`)."""

    teacher_memo_gb: float | Auto = "auto"         # host RAM for the teacher-logit memo
    teacher_memo_gpu_gb: float | Auto = "auto"     # GPU tier of the teacher memo
    heldout_teacher_disk: bool = True              # persist held-out teachers on hot disk (restarts skip them)
    heldout_src_cache_gb: float | Auto = "auto"    # held-out source-prefill (mapped prefix) cache
    recompute: bool | Auto = "auto"                # recompute receiver layers in backward
    prefill_chunk: int | Auto = "auto"             # "auto" = ModelSpec.prefill_chunk (None = unchunked)
    moments_device: str | Auto = "auto"            # device of the fp64 moment accumulators ("cpu", "cuda:1", ...)
    moments_checkpoint_docs: int = 0               # stage-1 docs between moment checkpoints (0 = none mid-pass)
    moments_shard: bool | Auto = "auto"            # TP only: shard moment sums over the ranks' hosts; False = replicate
    moments_gpu_shard: bool = False                # opt-in, not GPU-validated: sharded sums on GPU first, then host
    moments_batch_docs: int | Auto = "auto"        # docs summed on GPU per host add (auto: from free GPU memory, <= 16)
    capture_docs_per_forward: int | Auto = "auto"  # equal-length docs per stage-1 capture forward
    calib_host_gb: float | Auto = "auto"           # unused (archived attn_calib); kept: pipeline digests hash it
    ckpt_every_s: int | Auto = "auto"              # min seconds between stage-2 resume saves (auto: per held-out check)
    option_batch: int | Auto = "auto"              # choice-mode options per forward
    ring_slots: int | Auto = "auto"                # decode slots of the generation engines
    cuda_graphs: bool | Auto = "auto"              # auto = on for dense single-GPU models
    allow_slow: tuple[str, ...] = field(default=(), metadata=KEY_NEUTRAL)
    """Slow paths a step may take (fnmatch over ``kvt.slow`` names, e.g. ``"eager decode"``, ``"kernel *"``); any
    other hot-path fallback fails the step (docs/FASTPATHS.md)."""
    receiver_first_share: float | Auto = "auto"    # training: the receiver's GPU-0 share on a multi-GPU layout
    rw_query_block: int = 256                      # unused (archived rwridge); kept: pipeline digests hash it
    tensor_parallel: int | Literal["auto", "off"] = "auto"
    """Tensor parallelism (``docs/TP.md``, ``kvt.models.placement.tp_layout``): ``"auto"`` = one GPU when the step fits
    one, else the smallest power-of-2 degree that fits, else the layer split (big-receiver fits: moldable, the degree
    picked at launch); an int = the fit steps' fixed degree (clamped to the pod's GPUs; other steps stay auto);
    ``"off"`` = the layer split. Speed only, never in a key."""

    def _check(self) -> None:
        tp = self.tensor_parallel
        self._require(not isinstance(tp, int) or tp >= 1, f"tensor_parallel must be >= 1, 'auto' or 'off', got {tp}")
        self._require(self.moments_checkpoint_docs >= 0, "moments_checkpoint_docs must be >= 0 (0 = none mid-pass)")
        k = self.moments_batch_docs
        self._require(k == "auto" or (isinstance(k, int) and k >= 1),
                      f"moments_batch_docs must be >= 1 or 'auto', got {k}")
        md = self.moments_device
        self._require(md == "auto" or (isinstance(md, str) and re.fullmatch(r"cpu|cuda(:\d+)?", md) is not None),
                      f"moments_device must be 'auto', 'cpu', 'cuda' or 'cuda:<n>', got {md!r}")

    def over(self, other: SpeedConfig) -> SpeedConfig:
        """``self`` with every field that ``other`` sets away from the class default taken from ``other``;
        ``allow_slow`` is the union of both (ordered, no repeats)."""
        defaults = SpeedConfig()
        vals = {f.name: getattr(other, f.name) if getattr(other, f.name) != getattr(defaults, f.name)
                else getattr(self, f.name) for f in fields(self)}
        vals["allow_slow"] = tuple(dict.fromkeys((*self.allow_slow, *other.allow_slow)))
        return SpeedConfig(**vals)

    def auto_fields(self) -> tuple[str, ...]:
        return tuple(f.name for f in fields(self) if getattr(self, f.name) == "auto")


# ------------------------------------------------------------------------------------------------- pairs
@config_dataclass
class BackendsConfig(_Config):
    """Generation backends: ``answers`` for the receiver's answer sets, ``natives`` per model (``"hf"`` |
    ``"openrouter:<endpoint>"`` | ``"vllm:<server>"`` | ``"auto"``, resolved at pair load), ``mapped`` for the mapped
    arms (``"hf"`` | ``"vllm:<server>"``), ``source`` for their source prefill (``"hf"`` | ``"vllm:<server>"`` of the
    source), ``prefixes`` how a vLLM-decoded mapped arm gets its prefixes (``"live"``: built beside the running server;
    ``"exported"``: export steps with the server down, then decode steps, docs/RUN.md). Choice evals always decode on
    ``hf``."""

    answers: str
    natives: Mapping[str, str]
    mapped: str = field(default="hf", metadata=KEY_NEUTRAL)
    source: str = field(default="hf", metadata=KEY_NEUTRAL)
    prefixes: Literal["live", "exported"] = field(default="live", metadata=KEY_NEUTRAL)


def _check_scope(owner: _Config, evals: object, task: str | None) -> None:
    owner._require(evals != "own_task" or task is not None, "evals 'own_task' needs a task-specific recipe")
    if isinstance(evals, tuple):
        owner._require(bool(evals) and len(set(evals)) == len(evals), "evals: a non-empty list without duplicates")


@config_dataclass
class MapEntry(_Config):
    """A named map recipe (``configs/recipes.toml``) resolved for one pair -> ``method``. ``evals`` = ``selection``
    (every job eval), ``own_task`` or an explicit subset."""

    preset: str
    task: str | None
    override: Mapping[str, object]
    method: MethodConfig
    evals: tuple[str, ...] | Literal["selection", "own_task"]

    def _check(self) -> None:
        _check_scope(self, self.evals, self.method.task())


@config_dataclass
class ControlEntry(_Config):
    """A named control recipe: control preset + ``task`` + recorded overrides -> ``control``; ``evals`` as in
    :class:`MapEntry`."""

    preset: str
    task: str
    override: Mapping[str, object]
    control: ControlConfig
    evals: tuple[str, ...] | Literal["selection", "own_task"]

    def _check(self) -> None:
        _check_scope(self, self.evals, self.control.task)


@config_dataclass
class PairData(_Config):
    """The pair's data pins (``[data]``): ``pool`` (stage 1) and ``prompts`` (stage 2), built with the pair's
    tokenizer and chat format; they fill the presets' ``"{pool}"`` / ``"{prompts}"``."""

    pool: str
    prompts: str


@config_dataclass
class PairConfig(_Config):
    """``configs/pairs/<source>__<receiver>.toml``: only what depends on the two models. ``maps`` / ``controls`` are
    derived at load, never written."""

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
ORACLE_SWAPS = ("norm", "dir", "norm_c", "dir_c", "scale")
"""``JobConfig.oracle_swap`` / ``ArmId.native_swap`` (experiment-only): per token and KV head, ``norm`` = the mapped
direction at the native norm, ``dir`` = the native direction at the mapped norm; ``_c`` = the same on the parts
centered by the per-head native mean of the piece; ``scale`` = ``tau`` times the mapped row (``JobConfig.oracle_tau``,
the native row unused) (``kvt.maps.bridge.swap_rows``)."""


@config_dataclass
class JobConfig(_Config):
    """One DAG job: a pair, its maps / controls (recipe names), evals (``evals`` x ``think``, :meth:`eval_ids`) and
    ``arms``. Unset ``evals`` / ``think`` come from the pipeline."""

    pair: str
    maps: tuple[str, ...] = ()
    controls: tuple[str, ...] = ()
    evals: tuple[str, ...]
    think: tuple[Literal["off", "on"], ...]
    arms: tuple[str, ...]
    natives: Mapping[str, str] = field(default_factory=FrozenMap)   # model -> native backend; overrides the pair's
    mapped: str | None = field(default=None, metadata=KEY_NEUTRAL)   # the mapped arms' backend; None = the pair's
    source_backend: str | None = field(default=None, metadata=KEY_NEUTRAL)   # their source prefill; None = the pair's
    prefixes: Literal["live", "exported"] | None = field(default=None, metadata=KEY_NEUTRAL)   # None = the pair's
    n: Mapping[str, int] = field(default_factory=FrozenMap)
    n_all: int | None = None
    oracle_native: tuple[str, ...] = ()   # experiment-only: each map arm also runs as map:<name>+nat<slots> with
                                          # these receiver slots from the receiver's own prefill (ArmId.native_slots)
    rerun_tag: str | None = field(default=None, metadata=KEY_NEUTRAL)   # experiment-only: each map arm runs instead as
    # map:<name>+rerun-<tag>, a result key of its own for an otherwise identical arm (e.g. a re-decode on another
    # engine, which is key-neutral); keyed through ArmId.rerun_tag, not the job
    oracle_blend: float | None = None     # experiment-only, with oracle_native: those slots become
                                          # native + e * (mapped - native) instead (ArmId.native_blend), 0 < e < 1
    oracle_swap: str | None = None        # experiment-only, with oracle_native: those slots swap one property of each
                                          # mapped row with the native row (ArmId.native_swap; ORACLE_SWAPS)
    oracle_tau: float | None = None       # experiment-only, oracle_swap "scale" (required there) or oracle_op "scale":
                                          # those slots become tau * mapped (ArmId.native_tau), tau > 0; None = 1.0
    oracle_mix: float = 1.0   # experiment-only: the oracle slots = mapped + mix * (native - mapped) (ArmId.native_mix)
    oracle_op: str = "blend"  # experiment-only (ArmId.native_op): blend | norm | dir | norm_c | dir_c | scale, per
                              # (token, head) swap of the mapped slot with the native one (kvt.maps.bridge.ORACLE_OPS)
    map_gain: float = 1.0     # experiment-only map-side gain (ArmId.map_gain): mapped rows of map_gain_slots *= gain
    map_gain_slots: tuple[str, ...] = ()   # its slots; native head rows stay unscaled (kvt.maps.bridge._apply_gain)
    map_gain_layers: Mapping[str, float] = field(default_factory=FrozenMap)   # experiment-only per-layer gains
                              # {receiver layer: gain} for map_gain_slots (ArmId.map_gain_layers); with map_gain 1.0
                              # only: listed layers * gain, unlisted layers unscaled
    map_overlay: str = ""     # experiment-only: path of a map overlay file (kvt.maps.overlay; ArmId.map_overlay)

    def _check(self) -> None:
        self._require(len(set(self.oracle_native)) == len(self.oracle_native), "oracle_native: no duplicates")
        self._require(self.rerun_tag is None or re.fullmatch(r"[a-z0-9_-]+", self.rerun_tag) is not None,
                      "rerun_tag: a non-empty [a-z0-9_-]+ string")
        self._require(self.rerun_tag is None or not self.oracle_native, "rerun_tag: not with oracle_native")
        self._require(self.oracle_blend is None or (bool(self.oracle_native) and 0 < self.oracle_blend < 1),
                      "oracle_blend: needs oracle_native and 0 < e < 1")
        self._require(self.oracle_swap is None or (bool(self.oracle_native) and self.oracle_swap in ORACLE_SWAPS
                                                   and self.oracle_blend is None),
                      f"oracle_swap: needs oracle_native, one of {ORACLE_SWAPS}, and no oracle_blend")
        self._require(self.oracle_swap != "scale" or self.oracle_tau is not None,
                      "oracle_tau: required with oracle_swap scale")
        self._require(self.oracle_tau is None or (self.oracle_tau > 0 and (
            "scale" in (self.oracle_swap, self.oracle_op) or (self.oracle_tau == 1.0 and self.oracle_swap is None))),
                      "oracle_tau: > 0, and only with oracle_swap / oracle_op scale")
        self._require((self.oracle_blend is None and self.oracle_swap is None)
                      or (self.oracle_mix == 1.0 and self.oracle_op == "blend"),
                      "oracle_blend / oracle_swap (fixq) not with oracle_mix / oracle_op (fixg): one family per job")
        self._require(self.rerun_tag is None or (self.oracle_blend is None and self.oracle_swap is None
                                                 and self.map_gain == 1.0 and not self.map_gain_layers
                                                 and not self.map_overlay),
                      "rerun_tag: not with oracle_blend / oracle_swap / map_gain / map_overlay")
        self._require(0 < self.oracle_mix <= 1 and (self.oracle_mix == 1.0 or bool(self.oracle_native)),
                      "oracle_mix: 0 < mix <= 1, and only with oracle_native")
        self._require(self.oracle_op in ("blend", "norm", "dir", "norm_c", "dir_c", "scale")
                      and (self.oracle_op == "blend" or (bool(self.oracle_native) and self.oracle_mix == 1.0)),
                      "oracle_op: blend | norm | dir | norm_c | dir_c | scale; not blend only with oracle_native, "
                      "mix 1")
        gained = self.map_gain != 1.0 or bool(self.map_gain_layers)
        self._require(self.map_gain > 0 and gained == bool(self.map_gain_slots)
                      and len(set(self.map_gain_slots)) == len(self.map_gain_slots),
                      "map_gain: > 0, and map_gain_slots (no duplicates) non-empty iff map_gain != 1 or "
                      "map_gain_layers")
        self._require(not self.map_gain_layers or (self.map_gain == 1.0 and all(
            k.isdigit() and v > 0 for k, v in self.map_gain_layers.items())),
                      "map_gain_layers: {layer index: gain > 0}, only with map_gain 1.0")
        self._require(not gained or not self.oracle_native,
                      "map_gain: not with oracle_native (one knob per arm)")
        self._require(not self.map_overlay or not self.oracle_native,
                      "map_overlay: not with oracle_native (one knob per arm)")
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
        """Answered items of ``spec``: ``n[id]`` or ``n[dataset]``, else ``n_all``, else ``full``."""
        return self.n.get(spec.id, self.n.get(spec.dataset, self.n_all if self.n_all is not None else full))


PlotArm: TypeAlias = Literal["natives", "generic", "task", "controls", "qonly"]


@config_dataclass
class PlotConfig(_Config):
    """One ``[[plots]]`` bar plot: per eval, the bars of ``pairs`` side by side on the items that fit every plotted
    pair's window; ``common`` = only items every arm has."""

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
    """``configs/pipelines/<name>.toml``: the jobs and plots ``kvt run`` builds. ``allow_paid`` gates every
    OpenRouter call; step keys do not depend on ``pass_``, so screen -> full only adds nodes."""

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
    """Stage-1 / corpus document rules: selection namespace, truncation, capture offset, held-out selection, corpus
    identity."""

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
    """Eval item rules: sampling ``namespace`` and ``train_cap``. Tokenizer-free: windows count in each model's own
    tokenizer."""

    namespace: str
    train_cap: int

    def _check(self) -> None:
        self._require("{name}" in self.namespace and self.train_cap >= 1, "namespace places {name}; train_cap >= 1")


@config_dataclass
class FitRules(_Config):
    """Stage-1 solve rules: lambda scaling, solve dtype, layer ties, ``align_round`` and the k rule (all hashed)."""

    lam_scale: Literal["sum"]
    solve_dtype: SolveDtype
    layer_tie: Literal["lower"]
    align_round: Literal["half_even"]
    k_rule: Literal["lowest_nll"]
    k_tie: Literal["smaller"]


@config_dataclass
class Stage2Rules(_Config):
    """Stage-2 / control training rules: loss ``rows`` (row j = distribution after ``cont[j]``), example ``order``,
    AdamW betas / eps, held-out metric."""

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
    """Task trace rules: a traces eval needs ``budget_first >= trace_tokens`` (+ ``think_margin`` when thinking); row
    filters."""

    think_margin: int
    drop_looped: bool
    drop_empty: bool
    keep_out_of_budget: bool
    strip_stop: Literal["thinking_off"]


@config_dataclass
class SftRules(_Config):
    """Retired A+FT rules; kept because plan control keys (``dag._Builder.control_out``) hash ``globals [sft]``."""

    reduce: Literal["token_mean"]
    precision: Literal["fp32_master_bf16_autocast"]
    lora_init: Literal["kaiming_uniform_cpu"]
    warmup_round: Literal["round_min1"]
    shuffle_salt: str
    drop_looped: bool


@config_dataclass
class SamplingRules(_Config):
    """The sampler: inverse CDF with one fp64 uniform per token from the per-item stream ``item_seed(seed, id,
    salt)``."""

    sampler: Literal["continuous-v1"]


@config_dataclass
class EvalRules(_Config):
    """Eval rules. ``context_cap`` is the TRAINING-side sequence size of answers / traces steps; evals never use it."""

    context_cap: int
    retry_on: Literal["out_of_budget"]
    option_score: Literal["mean_nll"]
    qonly_chat: Literal["drop"]


@config_dataclass
class PlotStats(_Config):
    """Plot statistics: percentile bootstrap CIs over ``n_boot`` resamples of whole document clusters; gap recovered
    = sum(map - A) / sum(B - A)."""

    n_boot: int
    boot_seed: int
    ci: Literal["percentile95"]
    cluster_by: Literal["doc"]
    gap_require_sig: bool
    gap_require_positive: bool
    require_retry_complete: bool
    anchor_min_evals: int   # a map within the receiver native's CI on this many evals at once is flagged


@config_dataclass
class RunnerRules(_Config):
    """Runner settings (never hashed): eval sizes (``screen_n``, ``full_n``), default ``pass_``, cadences,
    ``eval_window`` (None = each model's ``context_max``) and ``push_stats``."""

    screen_n: int
    full_n: int
    pass_: Literal["screen", "full"]
    retries: int
    retry_backoff_s: tuple[int, ...]
    push_every_s: int
    push_stats: bool
    heartbeat_s: int
    stale_after_s: int
    eval_window: int | None
    decode_floor_rows_per_min: float = field(default=0.5, metadata=KEY_NEUTRAL)
    """``kvt status`` alerts a decoding step whose rows/min since its start stays below this after
    ``decode_floor_after_s`` with rows still queued (0 = off)."""
    decode_floor_after_s: int = field(default=900, metadata=KEY_NEUTRAL)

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
    """``configs/globals.toml``: the shared rules every run uses. A key hashes only the sections its artifact reads
    (:meth:`part`)."""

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
        """Sections for a key payload: ``"benches.<id>"`` / ``"scorers.<name>"`` pick one table; ``"sampling"`` =
        sampler + the generating model's profiles. :data:`BENCH_SIZE_KEYS` never enter."""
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

