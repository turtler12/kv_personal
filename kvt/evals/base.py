"""Eval types: arm references and resolved arm ids, result rows and the RowLog header, bench / scorer protocols.

Result files: ``results/<eval_id>/<ArmId.path_segment()>/<result_key>.jsonl`` (+ ``.shard<i>.jsonl``), header line
first, then one :class:`ResultRow` per line; rows dedup by ``rid`` (first wins) and shards are unioned.
"""

from __future__ import annotations

import fnmatch
import json
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol

from kvt.config.schema import ORACLE_SWAPS, BackendId, MapDtype

if TYPE_CHECKING:
    from kvt.models.chat import Message
    from kvt.scoring.common import Reply

ArmKind = Literal["native", "qonly", "mapped", "control"]
ItemSet = Literal["eval", "task_train", "task_val"]
Pass = Literal["first", "retry"]
RESULTS_FORMAT = "kvt-results-v1"
SCORES_FORMAT = "kvt-scores-v1"


@dataclass(frozen=True)
class ArmRef:
    """An arm as written in ``JobConfig.arms`` (``native:``, ``qonly:``, ``map:``, ``control:`` + name or glob)."""

    kind: Literal["native", "qonly", "map", "control"]
    name: str

    @classmethod
    def parse(cls, s: str) -> ArmRef:
        kind, sep, name = s.partition(":")
        if not sep or not name or kind not in ("native", "qonly", "map", "control"):
            raise ValueError(f"bad arm {s!r} (native:|qonly:|map:|control:<name>)")
        return cls(kind=kind, name=name)  # type: ignore[arg-type]

    def matches(self, name: str) -> bool:
        """Glob match for ``map:task_*`` / ``control:*``."""
        return fnmatch.fnmatchcase(name, self.name)

    def label(self, name: str) -> str:
        """``<kind>:<name>``."""
        return f"{self.kind}:{name}"

    def __str__(self) -> str:
        return self.label(self.name)


ORACLE_SEP = "+nat"
ORACLE_OPS = ("blend", "norm", "dir", "norm_c", "dir_c", "scale")
"""Experiment-only oracle swap ops (``ArmId.native_op``; implemented in ``kvt.maps.bridge._put_native``)."""
"""``map:<name>+nat<slots>``: the label of map ``name`` with ``native_slots`` (``JobConfig.oracle_native``)."""


GAIN_SEP = "*"
"""``map:<name>*<slots>@x<gain>``: the label of map ``name`` with a map-side gain (``JobConfig.map_gain``)."""


def gain_label(label: str, slots: tuple[str, ...], gain: float) -> str:
    """The label of mapped arm ``label`` with its mapped ``slots`` rows scaled by ``gain`` (``...*k_g@x1.5``)."""
    return f"{label}{GAIN_SEP}{''.join(slots)}@x{gain:g}"


def gain_layers_label(label: str, slots: tuple[str, ...], layers: tuple[tuple[int, float], ...]) -> str:
    """The label of mapped arm ``label`` with per-layer gains on its mapped ``slots`` rows (``...*k_g@xL<hash6>``,
    hash of the sorted (layer, gain rounded to 4 decimals) pairs)."""
    import hashlib

    h = hashlib.sha256(json.dumps([[int(k), round(float(g), 4)] for k, g in sorted(layers)]).encode()).hexdigest()
    return f"{label}{GAIN_SEP}{''.join(slots)}@xL{h[:6]}"


def oracle_label(label: str, slots: tuple[str, ...], mix: float | None = None, op: str | None = None,
                 tau: float | None = None, *, blend: float | None = None, swap: str | None = None) -> str:
    """The label of mapped arm ``label`` with receiver ``slots`` taken native. Two experiment-only oracle families
    (one per fixmaps track; each keeps its own result keys): Gemma ``mix`` < 1 blends toward native (``...@<mix>``),
    ``op`` not blend swaps per (token, head) (``...@<op>``, op scale ``...@x<tau>``); Qwen ``blend`` = ``native +
    blend * (mapped - native)`` (``...@e<blend>``), ``swap`` one property swapped (``bridge.swap_rows``; ``...@<swap>``,
    swap scale ``...@x<tau>``)."""
    out = f"{label}{ORACLE_SEP}{''.join(slots)}" + ("" if mix is None or mix == 1.0 else f"@{mix:g}")
    out += "" if blend is None else f"@e{blend:g}"
    if op == "scale" or swap == "scale":
        return out + f"@x{1.0 if tau is None else tau:g}"
    if swap is not None:
        return out + f"@{swap}"
    return out + ("" if op in (None, "blend") else f"@{op}")


RERUN_SEP = "+rerun-"
"""``map:<name>+rerun-<tag>``: the label of map ``name`` rerun under ``rerun_tag`` (``JobConfig.rerun_tag``)."""

RERUN_TAG = re.compile(r"[a-z0-9_-]+")
"""A valid ``rerun_tag``."""


def rerun_label(label: str, tag: str) -> str:
    """The label of mapped arm ``label`` rerun under ``tag`` (a result of its own, same arm otherwise)."""
    return f"{label}{RERUN_SEP}{tag}"


@dataclass(frozen=True, kw_only=True)
class ArmId:
    """A resolved arm (keyed by ``kvt.config.keys.arm_fields``); ``label``, ``pair`` and the run / control keys only
    locate or display it."""

    kind: ArmKind
    label: str
    model: str                         # the decoding model
    backend: BackendId                 # mapped: hf / vllm; control: hf
    source: str | None = None          # mapped only
    pair: str | None = None            # mapped / control only
    map_digest: str | None = None
    map_dtype: MapDtype | None = None
    map_run_key: str | None = None     # path only, not keyed
    ckpt_digest: str | None = None
    control_key: str | None = None     # path only, not keyed
    source_backend: BackendId | None = None   # mapped: where the source prefills (None = hf); serving, not keyed
    native_slots: tuple[str, ...] | None = None   # mapped, experiment-only oracle: receiver slots taken native; keyed
    rerun_tag: str | None = None   # mapped, experiment-only: a fresh result key for an otherwise identical arm; keyed
    native_blend: float | None = None   # with native_slots: those slots = native + e * (mapped - native); keyed if set
    native_swap: str | None = None      # with native_slots: one property of each mapped row swapped native; keyed if set
    native_mix: float | None = None   # oracle blend: slots = mapped + mix * (native - mapped); keyed unless None / 1.0
    native_op: str | None = None      # oracle swap op (kvt.maps.bridge.ORACLE_OPS); keyed unless None / "blend"
    native_tau: float | None = None   # op or swap "scale" (required with swap scale): slots = tau * mapped; keyed
                                      # unless None / 1.0
    map_gain: float | None = None     # mapped, experiment-only: mapped rows of map_gain_slots * gain (head rows
    map_gain_slots: tuple[str, ...] | None = None   # native, unscaled); keyed unless None / 1.0
    map_gain_layers: tuple[tuple[int, float], ...] | None = None   # mapped, experiment-only: per-layer gains of
                                      # map_gain_slots (sorted; unlisted layers unscaled); keyed unless None
    map_overlay: str | None = None    # mapped, experiment-only: overlay sha (kvt.maps.overlay); keyed unless None
    map_overlay_path: str | None = None   # its file; path only, not keyed

    def __post_init__(self) -> None:
        mapped = (self.source, self.map_digest, self.map_dtype, self.map_run_key)
        control = (self.ckpt_digest, self.control_key)
        if self.kind == "mapped":
            ok = None not in mapped and self.pair is not None and control == (None, None)
        elif self.kind == "control":
            ok = mapped == (None,) * 4 and self.pair is not None and None not in control
        else:
            ok = mapped == (None,) * 4 and control == (None, None)
        allowed = {"mapped": ("hf", "vllm"), "control": ("hf",)}.get(self.kind)
        if self.source_backend is not None and (self.kind != "mapped" or self.source_backend.kind == "openrouter"):
            ok = False
        if self.native_slots is not None and (self.kind != "mapped" or not self.native_slots):
            ok = False
        if self.rerun_tag is not None and (self.kind != "mapped" or not RERUN_TAG.fullmatch(self.rerun_tag)):
            ok = False
        if self.native_blend is not None and (self.native_slots is None or not 0 < self.native_blend < 1):
            ok = False
        if self.native_swap is not None:
            if self.native_slots is None or self.native_swap not in ORACLE_SWAPS or self.native_blend is not None:
                ok = False
        if self.native_mix is not None and (self.native_slots is None or not 0 < self.native_mix <= 1):
            ok = False
        if self.native_op not in (None, "blend") and (self.native_slots is None or self.native_mix not in (None, 1.0)
                                                      or self.native_op not in ORACLE_OPS):
            ok = False
        if self.map_gain not in (None, 1.0) and (self.kind != "mapped" or not self.map_gain > 0
                                                 or not self.map_gain_slots or self.native_slots is not None):
            ok = False
        if self.map_gain_layers is not None and (
                self.kind != "mapped" or self.map_gain not in (None, 1.0) or not self.map_gain_slots
                or self.native_slots is not None or not self.map_gain_layers
                or any(not g > 0 for _, g in self.map_gain_layers)
                or list(self.map_gain_layers) != sorted(dict(self.map_gain_layers).items())):
            ok = False
        if self.map_gain_slots is not None and self.map_gain in (None, 1.0) and self.map_gain_layers is None:
            ok = False
        if (self.map_overlay is None) != (self.map_overlay_path is None) or (
                self.map_overlay is not None and (self.kind != "mapped" or self.native_slots is not None)):
            ok = False
        if (self.native_blend is not None or self.native_swap is not None) and \
                (self.native_mix is not None or self.native_op is not None):
            ok = False   # one oracle family per arm (Qwen blend / swap or Gemma mix / op)
        if self.native_swap == "scale" and (self.native_tau is None or not self.native_tau > 0):
            ok = False
        if self.native_tau not in (None, 1.0) and ("scale" not in (self.native_op, self.native_swap)
                                                   or not self.native_tau > 0):
            ok = False
        if self.rerun_tag is not None and (self.native_slots is not None or self.map_gain_slots is not None
                                           or self.map_overlay is not None):
            ok = False
        if not ok or (allowed is not None and self.backend.kind not in allowed):
            raise ValueError(f"inconsistent ArmId {self}")

    @property
    def entry(self) -> str:
        """The arm's label without the kind (and without a rerun's ``+rerun-...`` or an oracle's ``+nat...`` suffix)."""
        name = ArmRef.parse(self.label).name
        if self.rerun_tag is not None:
            name = name.rsplit(RERUN_SEP, 1)[0]
        if self.map_gain_slots:
            name = name.rsplit(GAIN_SEP, 1)[0]
        if self.map_overlay is not None:
            from kvt.maps.overlay import LABEL_TAG

            return name.rsplit(LABEL_TAG, 1)[0]
        if self.map_gain_slots:
            return name
        return name.rsplit(ORACLE_SEP, 1)[0] if self.native_slots else name

    def path_segment(self) -> str:
        """``native/<model>`` (native and qonly), ``mapped/<pair>``, ``control/<pair>``."""
        if self.kind in ("native", "qonly"):
            return f"native/{self.model}"
        return f"{self.kind}/{self.pair}"


@dataclass(frozen=True, kw_only=True)
class ResultRow:
    """One scored-or-scorable item of one pass (``pass_`` serialises as ``"pass"``); ``think_*`` come from
    ``ChatFormat.think_stats``; ``gen_ids`` only on rows that are trained on, never on eval-set rows."""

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
    """First line of a result RowLog (``{"header": {...}}``); ``env``, ``served_pin`` and ``notes`` are recorded,
    never keyed."""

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


@dataclass(frozen=True, kw_only=True)
class BenchItem:
    """One eval / task item; ``doc`` = the bootstrap cluster, ``context`` = the mapped piece, or ``history`` = prior
    chat turns (then ``context`` is "")."""

    id: str
    doc: str
    context: str
    question: str
    options: tuple[str, ...]
    gold: str
    meta: Mapping[str, str] = field(default_factory=dict)
    history: tuple[Message, ...] = ()


class Bench(Protocol):
    """A benchmark loader; ``version`` enters result_key; ``items`` is deterministic and tokenizer-free."""

    name: str
    version: str
    task_splits: bool

    def items(self, which: ItemSet) -> Sequence[BenchItem]: ...

    def extract(self, text: str) -> str | None:
        """The answer named by ``text`` (already think- and stop-stripped), or None."""
        ...

    def check(self, pred: str | None, item: BenchItem) -> bool | None:
        """In-run correctness (letter benches); None when a separate scorer decides."""
        ...


@dataclass(frozen=True, kw_only=True)
class ScoreRow:
    """One score line, keyed by (id, pass, text_sha) so a re-generated text never matches an old score."""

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
    """A CPU scorer step; ``reply`` cuts the scored text out of a stored generation, ``options`` come from
    ``globals.toml [scorers.<name>]``."""

    name: str
    version: str

    def score(self, rows: Sequence[ResultRow], items: Mapping[str, BenchItem], *, harness: Path | None,
              reply: Reply, **options: object) -> Iterator[ScoreRow]: ...

    def harness_lock(self, harness: Path | None) -> str | None:
        """The lock hash of the scorer environment at ``harness`` (None for pure-python scorers)."""
        ...
