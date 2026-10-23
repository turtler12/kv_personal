"""Eval types: arm references (config) and resolved arm ids (keys + paths), the result row and the RowLog header of
result files. Owner: phase 1 (types); ``kvt/evals/*`` (agent H) implements prompts, arms, choice, generate, traces.

Result files: ``results/<eval_id>/<ArmId.path_segment()>/<result_key>.jsonl`` (+ ``.shard<i>.jsonl``), header line
first (:class:`ResultHeader`), then one :class:`ResultRow` JSON per line; rows dedup by ``rid`` (first wins), retry
rows have ``pass="retry"``; shards are unioned. Exact JSON: SCHEMAS.md.
"""

from __future__ import annotations

import fnmatch
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol

from kvt.config.schema import BackendId, MapDtype

if TYPE_CHECKING:
    from kvt.models.chat import Message
    from kvt.scoring.common import Reply

ArmKind = Literal["native", "qonly", "mapped", "control"]
ItemSet = Literal["eval", "task_train", "task_val"]
Pass = Literal["first", "retry"]
RESULTS_FORMAT = "kvt-results-v1"
SCORES_FORMAT = "kvt-scores-v1"


MAP_VARIANTS = ("nativehead",)
"""Suffixes of a map arm (``map:<name or glob>+<variant>``): ``nativehead`` = the receiver's cache rows of its chat
head come from its own prefill of the head ids, not from the map (``kvt.maps.bridge.HeadRows``; keyed only when set:
``ArmId.native_head``)."""


@dataclass(frozen=True)
class ArmRef:
    """An arm as written in ``JobConfig.arms``: ``native:source|receiver|<model>``, ``qonly:<same>``,
    ``map:<name or glob>[+<variant>...]`` (:data:`MAP_VARIANTS`), ``control:<name or glob>``. ``name`` is the entry
    name or glob alone; ``variants`` the map arm's suffixes in written order."""

    kind: Literal["native", "qonly", "map", "control"]
    name: str
    variants: tuple[str, ...] = ()

    @classmethod
    def parse(cls, s: str) -> ArmRef:
        kind, sep, name = s.partition(":")
        if not sep or not name or kind not in ("native", "qonly", "map", "control"):
            raise ValueError(f"bad arm {s!r} (native:|qonly:|map:|control:<name>)")
        variants: tuple[str, ...] = ()
        if kind == "map" and "+" in name:
            name, *rest = name.split("+")
            variants = tuple(rest)
            bad = [v for v in variants if v not in MAP_VARIANTS]
            if not name or bad or len(set(variants)) != len(variants):
                raise ValueError(f"bad arm {s!r}: map variants are +{'|+'.join(MAP_VARIANTS)}, each once")
        return cls(kind=kind, name=name, variants=variants)  # type: ignore[arg-type]

    def matches(self, name: str) -> bool:
        """Glob match for ``map:task_*`` / ``control:*``."""
        return fnmatch.fnmatchcase(name, self.name)

    def label(self, name: str) -> str:
        """The resolved arm label of entry ``name`` under this ref: ``<kind>:<name>`` + its variants."""
        return f"{self.kind}:{name}" + "".join(f"+{v}" for v in self.variants)

    def __str__(self) -> str:
        return self.label(self.name)


@dataclass(frozen=True, kw_only=True)
class ArmId:
    """A resolved arm. Keyed fields (``kvt.config.keys.result_key``): native / qonly = (model identity, backend
    identity); mapped = (map digest, source and receiver identity, map_dtype); control = (model identity, checkpoint
    digest). ``label`` (the config arm string) and ``pair`` are for display / paths only. ``map_run_key`` (mapped) /
    ``control_key`` (control) LOCATE the artifact (``maps/<pair>/<map_run_key>/``, ``controls/<pair>/<control_key>/``)
    and are never keyed: the digest is. ``native_head`` (mapped, ``map:<name>+nativehead``): the receiver's chat-head
    rows are its own (``kvt.maps.bridge.HeadRows``); keyed only when set, so a plain mapped arm's key is unchanged."""

    kind: ArmKind
    label: str
    model: str                         # decoding model: native/qonly the model, mapped the receiver, control the source
    backend: BackendId                 # native/qonly: the pair's declared backend; mapped/control: hf
    source: str | None = None          # mapped: the source model
    pair: str | None = None            # mapped / control: the pair name
    map_digest: str | None = None
    map_dtype: MapDtype | None = None
    map_run_key: str | None = None     # mapped: directory key of the map (path only, not keyed)
    ckpt_digest: str | None = None
    control_key: str | None = None     # control: directory key of the checkpoint (path only, not keyed)
    native_head: bool = False          # mapped: the receiver's own chat-head rows (keyed only when set)

    def __post_init__(self) -> None:
        mapped = (self.source, self.map_digest, self.map_dtype, self.map_run_key)
        control = (self.ckpt_digest, self.control_key)
        if self.kind == "mapped":
            ok = None not in mapped and self.pair is not None and control == (None, None)
        elif self.kind == "control":
            ok = mapped == (None,) * 4 and self.pair is not None and None not in control
        else:
            ok = mapped == (None,) * 4 and control == (None, None)
        ok = ok and (not self.native_head or self.kind == "mapped")
        if not ok or (self.kind in ("mapped", "control") and self.backend.kind != "hf"):
            raise ValueError(f"inconsistent ArmId {self}")

    @property
    def entry(self) -> str:
        """The map / control entry name of a mapped / control arm (its label without kind and variants)."""
        return ArmRef.parse(self.label).name

    def path_segment(self) -> str:
        """``native/<model>`` (native and qonly), ``mapped/<pair>``, ``control/<pair>``."""
        if self.kind in ("native", "qonly"):
            return f"native/{self.model}"
        return f"{self.kind}/{self.pair}"


@dataclass(frozen=True, kw_only=True)
class ResultRow:
    """One scored-or-scorable item of one pass. ``pass_`` serialises as ``"pass"``. Choice rows: ``pred`` / ``gold``
    letters or option index, ``correct``, ``option_nll`` (option_nll format) or ``option_mass`` (letters), no
    generation fields. Generate / traces rows: ``finish``, token counts, ``text``; ``correct`` from an in-run scorer
    (letter benches) or None (scored later); ``looped`` = out of budget and repeating; ``think_closed`` /
    ``think_tokens`` = ``ChatFormat.think_stats`` of the generated ids (closed = a close marker was generated; think
    tokens = the ids before it, or every id when none was; (False, 0) for a format without reasoning markers); ``context_tokens`` = tokens of the mapped / context piece (0 without context);
    ``sampler`` = ``kvt.engine.base.SAMPLER``; ``gen_ids`` on traces rows and on generate rows over task splits
    (both trained on as generated: traces, SFT ``eval_rows`` targets), never on eval-set rows; ``served`` =
    provenance (hf: revision, gpu, tf, torch; openrouter: dated slug, provider, quantization)."""

    id: str
    doc: str
    arm: str
    pass_: Pass
    pred: str | None
    gold: str | None
    correct: bool | None
    score: float | None
    finish: Literal["stop", "length", "error"] | None
    looped: bool
    think_closed: bool
    think_tokens: int
    gen_tokens: int
    prompt_tokens: int
    context_tokens: int
    max_new: int | None
    text: str | None
    gen_ids: tuple[int, ...] | None
    option_nll: tuple[float, ...] | None
    option_mass: float | None
    sampler: str | None
    served: Mapping[str, str] = field(default_factory=dict)

    @property
    def rid(self) -> str:
        """The RowLog dedup key: ``<id>|<pass>``."""
        return f"{self.id}|{self.pass_}"

    def to_json(self) -> dict[str, object]:
        d = asdict(self)
        d["pass"] = d.pop("pass_")
        d["rid"] = self.rid
        for k in ("gen_ids", "option_nll"):
            if d[k] is not None:
                d[k] = list(d[k])
        d["served"] = dict(self.served)
        return d

    @classmethod
    def from_json(cls, d: Mapping[str, object]) -> ResultRow:
        body = {k: v for k, v in d.items() if k not in ("rid", "pass")}
        body["pass_"] = d["pass"]
        for k in ("gen_ids", "option_nll"):
            if body.get(k) is not None:
                body[k] = tuple(body[k])  # type: ignore[arg-type]
        return cls(**body)  # type: ignore[arg-type]


@dataclass(frozen=True, kw_only=True)
class ResultHeader:
    """First line of a result RowLog (``{"header": {...}}``). ``protocol`` = ``EvalSpec.protocol()``; ``globals`` = the
    hashed globals sections (``kvt.config.keys.result_globals``); ``arm`` = the keyed arm fields (result_key input);
    ``env`` = {"gpu", "tf", "torch", "host"} of the writer (recorded, never
    keyed); ``served_pin`` = OpenRouter dated slug / provider / quantization pinned from the first row (drift refused);
    ``notes`` = free-text provenance, never keyed (a migrated file: which legacy files it came from and what was
    re-derived)."""

    format: str
    result_key: str
    eval_id: str
    bench: str
    bench_version: str
    items: ItemSet
    protocol: Mapping[str, object]
    arm: Mapping[str, object]
    arm_label: str
    shard: int | None
    n_shards: int
    code_commit: str
    env: Mapping[str, str]
    served_pin: Mapping[str, str] | None
    created: str
    globals: Mapping[str, object] = field(default_factory=dict)
    notes: tuple[str, ...] = ()


# ------------------------------------------------------------------------------------------------- benches
@dataclass(frozen=True, kw_only=True)
class BenchItem:
    """One eval / task item. ``doc`` = the clustering unit (paired doc-clustered bootstrap); ``context`` = the piece a
    ``ctx`` split maps ("" for short QA: the ``full`` split maps the whole prompt); ``options`` = choice options
    (letters / option texts); ``gold`` = the reference (letter, option index, answer text or reference code);
    ``history`` = a multi-turn item's prior turns (MRCR: real chat turns in the decoding model's format, the mapped
    piece; ``context`` is then ""; lily-merge decision 6d), the question its new final user turn."""

    id: str
    doc: str
    context: str
    question: str
    options: tuple[str, ...]
    gold: str
    meta: Mapping[str, str] = field(default_factory=dict)
    history: tuple[Message, ...] = ()


class Bench(Protocol):
    """A kept benchmark loader (``kvt/evals/benches``). ``version`` enters result_key; ``items`` is deterministic and
    tokenizer-free (no length filter); task splits exist when ``task_splits``."""

    name: str
    version: str
    task_splits: bool

    def items(self, which: ItemSet) -> Sequence[BenchItem]: ...

    def extract(self, text: str) -> str | None:
        """The answer named by ``text``, or None. ``text`` is ALREADY the answer part of the turn: the caller cut it
        with ``ChatFormat.strip_think`` and removed stop strings (``ChatFormat.strip_stops``); a bench never looks
        for reasoning markers."""
        ...

    def check(self, pred: str | None, item: BenchItem) -> bool | None:
        """In-run correctness (letter benches); None when a separate scorer decides."""
        ...


# ------------------------------------------------------------------------------------------------- scores
@dataclass(frozen=True, kw_only=True)
class ScoreRow:
    """One line of ``<result_key>.scores/<scorer>@<version>.jsonl``: keyed by (id, pass, text_sha) so a re-generated
    text is never matched to an old score. ``harness_lock`` = sha of the scorer environment lock (BCB / DevEval
    harness; None for pure-python scorers); a plotted set with mixed locks is refused (critic #21)."""

    id: str
    pass_: Pass
    text_sha: str
    scorer: str                      # "<name>@<version>"
    harness_lock: str | None
    correct: bool | None
    score: float | None
    detail: Mapping[str, object] = field(default_factory=dict)

    @property
    def rid(self) -> str:
        return f"{self.id}|{self.pass_}|{self.text_sha}"

    def to_json(self) -> dict[str, object]:
        d = asdict(self)
        d["pass"] = d.pop("pass_")
        d["rid"] = self.rid
        d["detail"] = dict(self.detail)
        return d


class Scorer(Protocol):
    """A CPU scorer step (``kvt/scoring/*``, a score function registered with ``kvt.scoring.base.register_scorer``);
    ``version`` is a code constant. ``reply`` = how the scored text is cut out of a stored generation
    (``kvt.scoring.common.Reply(fmt, thinking, after_think, answer_pattern, boxed_fallback)``, built by
    ``Reply.of(header, spec)``): the cut uses ``ResultRow.think_closed``, the one id-level split recorded at generation
    time (every producer of generate rows, OpenRouter and migrated rows included, fills it from
    ``ChatFormat.think_stats``), and ``ChatFormat.strip_think``. ``harness`` = the scorer environment (BCB / DevEval),
    whose 12-hex lock goes into ``ScoreRow.harness_lock``; ``options`` = scorer-specific keyword options, from
    ``globals.toml [scorers.<name>]`` (workers, chunks, timeouts, judge budget), recorded in the score header."""

    name: str
    version: str

    def score(self, rows: Sequence[ResultRow], items: Mapping[str, BenchItem], *, harness: Path | None,
              reply: Reply, **options: object) -> Iterator[ScoreRow]: ...

    def harness_lock(self, harness: Path | None) -> str | None:
        """The lock hash of the scorer environment at ``harness`` (None for pure-python scorers)."""
        ...
