"""DocSource plug-ins (``DOC_SOURCES``): where stage-1 and corpus-mode stage-2 documents come from (``pool`` pinned
JSONL, ``hf`` streamed dataset, ``task`` task-split documents).

Records rank by a salted sha256 selection key; a doc is eligible when its content alone reaches ``context_len`` tokens
of the model's own tokenizer, so a ``seq_prefix`` never changes which docs are used. Corpus splits take held-out first,
so it does not move as ``n_train`` varies. Task docs are never truncated and must match the configured counts.
"""

from __future__ import annotations

import hashlib
import json
import weakref
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import islice
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from kvt import paths
from kvt.data.base import Doc, DocSet, DocSource
from kvt.data.tokcache import TokCache
from kvt.models.base import exactly_one_start
from kvt.models.chat import ChatFormat, encode, start_ids
from kvt.store.atomic import read_bytes, read_json, sha256_file

if TYPE_CHECKING:
    from pathlib import Path

    from transformers import PreTrainedTokenizerBase

    from kvt.config.schema import CorpusData, DocRules, DocSetConfig

__all__ = ["DOC_SOURCES", "HfSource", "HfSpec", "PoolSource", "Record", "TaskSource", "doc_source", "rank", "pin_manifest",
           "read_pin", "selection_key"]

Picked = list[tuple["Record", list[int]]]


# -- pins
def pin_manifest(pin: str) -> Path:
    """``data/<pin>/MANIFEST.json`` on hot disk; a missing one raises FileNotFoundError saying how to build or restore
    the pin."""
    man = paths.hot(paths.data_manifest_rel(pin))
    if man.is_file():
        return man
    blocked = None
    try:
        from kvt.data.pool import load_rules, natural_units_missing

        rules = load_rules()
        builds = {p: (m, name) for name, r in rules.items() for p, m in r.builds.items()}
        if pin in builds:
            blocked = natural_units_missing(rules[builds[pin][1]])
    except Exception:  # noqa: BLE001 -- the hint must never hide the missing pin
        builds = {}
    how = (f"build it once (CPU, the {builds[pin][0]} tokenizer): python -m kvt.data.pool build {pin} --rule "
           f"{builds[pin][1]} --cache-dir <HF hub cache>, then push data/{pin} to the durable root" if pin in builds
           else "restore it from the durable root (data/ is restored whole)")
    if blocked is not None:
        how += f"; it cannot be built yet: {blocked}"
    raise FileNotFoundError(f"{man} missing: data pin {pin!r} is not on hot disk; {how}")


def read_pin(pin: str, file: str | None = None) -> tuple[dict[str, Any], str, list[dict[str, Any]]]:
    """(manifest, file sha256, JSONL rows) of ``data/<pin>/``, size + sha256 checked, ``provenance`` required. Splits on
    ``b"\\n"`` only (``str.splitlines`` also breaks on U+2028 / U+0085, which JSON leaves unescaped)."""
    man = read_json(pin_manifest(pin))
    if not isinstance(man, dict) or man.get("pin") != pin or not isinstance(man.get("provenance"), dict):
        raise ValueError(f"data/{pin}/MANIFEST.json: not the manifest of pin {pin!r} with a provenance block")
    files = [f for f in man.get("files", [])
             if (f.get("path") == file if file else str(f.get("path")).endswith(".jsonl"))]
    if len(files) != 1:
        raise ValueError(f"pin {pin!r}: the manifest must list exactly one {file or '.jsonl'} file, got {files}")
    path = paths.hot(paths.data_rel(pin)) / files[0]["path"]
    sha = sha256_file(path)
    if sha != files[0]["sha256"] or path.stat().st_size != int(files[0]["size"]):
        raise ValueError(f"{path}: sha256 / size do not match the pin manifest")
    return man, sha, [json.loads(x) for x in bytes(read_bytes(path)).split(b"\n") if x.strip()]


_SHARED: dict[tuple[str, str | None], tuple[Any, tuple[dict[str, Any], str, list[dict[str, Any]]]]] = {}


def read_pin_shared(pin: str, file: str | None = None) -> tuple[dict[str, Any], str, list[dict[str, Any]]]:
    """:func:`read_pin`, parsed once per process while its manifest is unchanged. The rows are SHARED between callers:
    never mutate them."""
    man = pin_manifest(pin)
    st = man.stat()
    stamp = (str(man), st.st_size, st.st_mtime_ns)
    hit = _SHARED.get((pin, file))
    if hit is None or hit[0] != stamp:
        _SHARED[(pin, file)] = (stamp, read_pin(pin, file))
    return _SHARED[(pin, file)][1]


# -- shared rules
def selection_key(*, namespace: str, dataset_name: str, split: str, row: int, example_id: str, text: str,
                  text_sha256: str | None = None) -> str:
    """The canonical selection key of one record (stripped text); pass ``text_sha256`` when already known."""
    digest = text_sha256 or hashlib.sha256(text.encode("utf-8")).hexdigest()
    payload = "\0".join([namespace, dataset_name, split, str(row), str(example_id), digest])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Record:
    """One candidate document: stream position ``row``, stable ``id``, stripped ``text``, pool ``family`` and its
    canonical selection ``key``."""

    row: int
    id: str
    text: str
    family: str | None
    key: str


def rank(records: Iterable[Record]) -> list[Record]:
    """Records in canonical key order."""
    return sorted(records, key=lambda r: r.key)


def _records(rows: Iterable[Mapping[str, Any]], text_field: str, family_field: str | None,
             id_of: Callable[[int, Mapping[str, Any]], str], *, namespace: str, dataset_name: str, split: str
             ) -> list[Record]:
    out = []
    for row, rec in enumerate(rows):
        text = rec.get(text_field)
        if not isinstance(text, str) or not text.strip():
            continue
        rid = id_of(row, rec)
        out.append(Record(row=row, id=rid, text=text.strip(), family=rec.get(family_field) if family_field else None,
                          key=selection_key(namespace=namespace, dataset_name=dataset_name, split=split, row=row,
                                            example_id=rid, text=text.strip())))
    return out


class _Eligible:
    """Lazy eligibility in key order: yields (record, content ids) for records whose content reaches ``min_len``
    tokens. Counts known to the cache to be short are skipped without encoding; every encoding is recorded."""

    def __init__(self, ranked: Sequence[Record], tok: PreTrainedTokenizerBase, cache: TokCache, min_len: int) -> None:
        self.ranked, self.tok, self.cache, self.min_len = ranked, tok, cache, min_len

    def __iter__(self) -> Iterator[tuple[Record, list[int]]]:
        try:
            for r in self.ranked:
                n = self.cache.get(r.row, r.text)
                if n is not None and n < self.min_len:
                    continue
                ids = encode(self.tok, r.text)
                self.cache.put(r.row, r.text, len(ids))
                if len(ids) >= self.min_len:
                    yield r, ids
        finally:
            self.cache.flush()


def _take(elig: Iterable[tuple[Record, list[int]]], first: int, second: int, quotas: Mapping[str, int], *,
          quota_first: bool, exclude: frozenset[str] = frozenset()) -> tuple[Picked, Picked]:
    """The first ``first`` then the next ``second`` eligible docs in key order (``exclude`` skipped); family quotas
    apply to the ``first`` block (stage 1: train) or the ``second`` (corpus: train)."""
    if any(v < 0 for v in quotas.values()):
        raise ValueError(f"negative family quota in {dict(quotas)}")
    a: Picked = []
    b: Picked = []
    left = dict(quotas)
    for rec, ids in elig:
        if rec.id in exclude or (quotas and rec.family not in quotas):
            continue
        block = a if len(a) < first else b
        if quotas and (block is a) == quota_first:
            if left[rec.family] == 0:     # type: ignore[index]
                continue
            left[rec.family] -= 1         # type: ignore[index]
        block.append((rec, ids))
        if len(a) == first and len(b) == second:
            break                         # never pull (encode) a doc that is not used
    return a, b


_FINGERPRINTS: weakref.WeakKeyDictionary[object, str] = weakref.WeakKeyDictionary()


def tok_fingerprint(tok: PreTrainedTokenizerBase) -> str:
    """``registry.tokenizer_fingerprint`` of a loaded tokenizer, computed once per tokenizer object."""
    from kvt.models.registry import tokenizer_fingerprint

    if tok not in _FINGERPRINTS:
        _FINGERPRINTS[tok] = tokenizer_fingerprint(tok)
    return _FINGERPRINTS[tok]


class _RawSource:
    """Shared selection of the pool and hf sources: subclasses give ``_ranked`` records."""

    kind: ClassVar[str]

    def __init__(self, rules: DocRules, chat: ChatFormat) -> None:
        self.rules, self.chat = rules, chat

    def _ranked(self, name: str, scan_limit: int) -> tuple[str, list[Record]]:
        """(token-cache pin string, records of the first ``scan_limit`` rows in key order)."""
        raise NotImplementedError

    def _check_tokenizer(self, name: str, tok: PreTrainedTokenizerBase) -> None:
        """Refuse a source counted with another tokenizer than ``tok``; nothing to check by default."""

    def _pick(self, name: str, scan_limit: int, families: Mapping[str, int], tok: PreTrainedTokenizerBase,
              context_len: int, first: int, second: int, *, quota_first: bool, exclude: frozenset[str] = frozenset()
              ) -> tuple[Picked, Picked]:
        what = f"{self.kind}:{name} at {context_len} tokens in the first {scan_limit} rows"
        if scan_limit < 1:
            raise ValueError(f"{what}: scan_limit must be >= 1 (the rows scanned)")
        if families and sum(families.values()) != (first if quota_first else second):
            raise ValueError(f"{what}: family quotas {dict(families)} must sum to n_train")
        pin, ranked = self._ranked(name, scan_limit)
        self._check_tokenizer(name, tok)
        unknown = set(families) - {r.family for r in ranked}
        if unknown:
            raise ValueError(f"{what}: no family {sorted(unknown)}")
        a, b = _take(_Eligible(ranked, tok, TokCache(pin, tok), context_len), first, second, families,
                     quota_first=quota_first, exclude=exclude)
        if len(a) + len(b) < first + second:
            raise ValueError(f"{what}: only {len(a) + len(b)} eligible docs, {first + second} needed "
                             f"({len(exclude)} excluded)")
        return a, b

    def _docs(self, picked: Picked, prefix: Sequence[int], context_len: int) -> tuple[Doc, ...]:
        n = context_len - len(prefix) if self.rules.count_prefix else context_len
        if n < 1:
            raise ValueError(f"seq_prefix of {len(prefix)} tokens leaves no content in {context_len}")
        out = []
        for r, ids in picked:
            doc = (*prefix, *ids[:n])
            exactly_one_start(doc, prefix)
            out.append(Doc(id=r.id, ids=tuple(int(i) for i in doc), family=r.family))
        return tuple(out)

    def select(self, cfg: DocSetConfig, tok: PreTrainedTokenizerBase, seq_prefix_ids: tuple[int, ...]) -> DocSet:
        train, select = self._pick(cfg.name, cfg.scan_limit, cfg.families, tok, cfg.context_len, cfg.n_train,
                                   cfg.n_select, quota_first=True)
        return DocSet.of(cfg.spec_str(), self._docs(train, seq_prefix_ids, cfg.context_len),
                         self._docs(select, seq_prefix_ids, cfg.context_len))

    def corpus(self, cfg: CorpusData, tok: PreTrainedTokenizerBase, seq_prefix_ids: tuple[int, ...],
               exclude: frozenset[str]) -> tuple[tuple[Doc, ...], tuple[Doc, ...]]:
        held, train = self._pick(cfg.name, cfg.scan_limit, cfg.families, tok, cfg.context_len, cfg.n_heldout,
                                 cfg.n_train, quota_first=False, exclude=exclude)
        return self._docs(train, seq_prefix_ids, cfg.context_len), self._docs(held, seq_prefix_ids, cfg.context_len)


# -- pool
class PoolSource(_RawSource):
    """``pool`` docs: rows of ``data/<name>/`` in file order; the manifest's ``provenance.selection`` names the
    selection-key parameters."""

    kind: ClassVar[str] = "pool"

    def _check_tokenizer(self, name: str, tok: PreTrainedTokenizerBase) -> None:
        """Refuse a pool whose manifest records a different counting tokenizer (``provenance.count_tokenizer``)."""
        ct = read_json(pin_manifest(name))["provenance"].get("count_tokenizer")
        fp = ct.get("fingerprint") if isinstance(ct, dict) else None
        if fp is not None and fp != tok_fingerprint(tok):
            raise ValueError(f"pool pin {name!r} was counted with {ct.get('model') or ct.get('id')} (tokenizer "
                             f"fingerprint {fp}), not this pair's tokenizer ({tok_fingerprint(tok)}): build the pair's "
                             "own pool (configs/pools) and name it in the pair's [data] (decision 4)")

    def _ranked(self, name: str, scan_limit: int) -> tuple[str, list[Record]]:
        man, sha, rows = read_pin(name)
        sel = man["provenance"].get("selection")
        if not isinstance(sel, dict) or set(sel) != {"namespace", "dataset_name", "split"}:
            raise ValueError(f"pool pin {name!r}: provenance.selection must be {{namespace, dataset_name, split}}")
        if sel["namespace"] != self.rules.namespace:
            raise ValueError(f"pool pin {name!r} was built for namespace {sel['namespace']!r}, globals docs.namespace "
                             f"is {self.rules.namespace!r}")
        recs = _records(rows[:scan_limit], "text", "family", lambda _row, r: str(r["id"]),
                        namespace=self.rules.namespace, dataset_name=sel["dataset_name"], split=sel["split"])
        if len({r.id for r in recs}) != len(recs):
            raise ValueError(f"pool pin {name!r}: duplicate row ids")
        return f"pool:{name}@{sha}", rank(recs)


# -- hf
@dataclass(frozen=True)
class HfSpec:
    """A parsed ``<dataset>[/<config>]@<revision>:<split>:<text field>[:<id field>]`` (no id field: row index)."""

    dataset: str
    config: str | None
    revision: str
    split: str
    text_field: str
    id_field: str | None

    @classmethod
    def parse(cls, spec: str) -> HfSpec:
        head, at, rest = spec.partition("@")
        parts = rest.split(":")
        segs = head.split("/")
        if not at or len(parts) not in (3, 4) or not all(parts) or len(segs) not in (2, 3) or not all(segs):
            raise ValueError(f"bad hf doc source {spec!r}: want <org>/<dataset>[/<config>]@<revision>:<split>:<text "
                             "field>[:<id field>]")
        if len(parts[0]) < 12:
            raise ValueError(f"hf doc source {spec!r}: the revision must be an immutable commit hash")
        return cls(dataset="/".join(segs[:2]), config=segs[2] if len(segs) == 3 else None, revision=parts[0],
                   split=parts[1], text_field=parts[2], id_field=parts[3] if len(parts) == 4 else None)

    @property
    def dataset_name(self) -> str:
        """The dataset name in the selection key."""
        return self.dataset if self.config is None else f"{self.dataset}/{self.config}"


Loader = Callable[[HfSpec], Iterable[Mapping[str, Any]]]


def _stream(spec: HfSpec) -> Iterable[Mapping[str, Any]]:
    from datasets import load_dataset

    return load_dataset(spec.dataset, name=spec.config, split=spec.split, streaming=True, revision=spec.revision)


class HfSource(_RawSource):
    """``hf`` docs: the first ``scan_limit`` streamed records of a pinned HF dataset (``loader`` overrides in tests)."""

    kind: ClassVar[str] = "hf"

    def __init__(self, rules: DocRules, chat: ChatFormat, loader: Loader | None = None) -> None:
        super().__init__(rules, chat)
        self.loader = loader or _stream

    def _ranked(self, name: str, scan_limit: int) -> tuple[str, list[Record]]:
        spec = HfSpec.parse(name)
        def rid(row: int, r: Mapping[str, Any]) -> str:
            raw = r.get(spec.id_field) if spec.id_field else None
            return str(raw if raw is not None else row)

        return f"hf:{name}", rank(_records(islice(self.loader(spec), scan_limit), spec.text_field, None, rid,
                                           namespace=self.rules.namespace,
                                           dataset_name=spec.dataset_name, split=spec.split))


# -- task
def task_documents(bench: str, split: Literal["train", "val"]) -> list[tuple[str, str]]:
    """(doc_id, context) of every document of the split of ``taskdata/<bench>-v1.json``, sorted by doc_id (the file's
    ``stage1_docs`` when present, else ``docs``)."""
    from kvt.evals.benches.sources import raw_json

    rec = raw_json(f"taskdata/{bench}-v1.json")
    docs = rec.get("stage1_docs", rec["docs"])
    return sorted((str(d["doc_id"]), str(d["context"])) for d in docs if d["split"] == split)


class TaskSource:
    """``task`` docs: the decoding model's thinking-off chat head + context, untruncated; train docs taken while the
    running total stays <= ``token_cap``. ``seq_prefix`` does not apply."""

    kind: ClassVar[str] = "task"

    def __init__(self, rules: DocRules, chat: ChatFormat) -> None:
        self.rules, self.chat = rules, chat

    def _docs(self, bench: str, split: Literal["train", "val"], tok: PreTrainedTokenizerBase, *, max_tokens: int,
              token_cap: int | None) -> list[Doc]:
        start = start_ids(self.chat, tok)
        out, total = [], 0
        for doc_id, context in task_documents(bench, split):
            ids = encode(tok, self.chat.head + context.strip() + "\n\n")
            if len(ids) > max_tokens:
                raise ValueError(f"task:{bench} {split} document {doc_id} has {len(ids)} tokens > {max_tokens} "
                                 "(task documents are never truncated)")
            if token_cap is not None and total + len(ids) > token_cap:
                break
            exactly_one_start(ids, start)
            out.append(Doc(id=doc_id, ids=tuple(ids), family=None))
            total += len(ids)
        return out

    def select(self, cfg: DocSetConfig, tok: PreTrainedTokenizerBase, seq_prefix_ids: tuple[int, ...]) -> DocSet:
        train = self._docs(cfg.name, "train", tok, max_tokens=cfg.context_len, token_cap=cfg.token_cap)
        val = self._docs(cfg.name, "val", tok, max_tokens=cfg.context_len, token_cap=None)
        if len(train) != cfg.n_train or len(val) != cfg.n_select:
            raise ValueError(f"task:{cfg.name}: the task file gives {len(train)} train docs (within the "
                             f"{cfg.token_cap}-token cap) / {len(val)} val docs; the config says {cfg.n_train} / "
                             f"{cfg.n_select}")
        return DocSet.of(cfg.spec_str(), train, val)

    def corpus(self, cfg: CorpusData, tok: PreTrainedTokenizerBase, seq_prefix_ids: tuple[int, ...],
               exclude: frozenset[str]) -> tuple[tuple[Doc, ...], tuple[Doc, ...]]:
        raise ValueError("task documents are not a corpus-mode stage-2 source (CorpusData.source is pool | hf)")


# -- registry
DOC_SOURCES: dict[str, Callable[[DocRules, ChatFormat], DocSource]] = {
    "pool": PoolSource, "hf": HfSource, "task": TaskSource}


def doc_source(kind: str, rules: DocRules, chat: ChatFormat) -> DocSource:
    """The DocSource plug-in of ``kind`` with the globals ``docs`` rules and the decoding model's chat format."""
    if kind not in DOC_SOURCES:
        raise ValueError(f"unknown doc source {kind!r} (known: {sorted(DOC_SOURCES)})")
    return DOC_SOURCES[kind](rules, chat)
