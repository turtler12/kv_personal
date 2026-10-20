"""DocSource plug-ins: where stage-1 documents (and corpus-mode stage-2 documents) come from.

* ``pool`` (:class:`PoolSource`): a pinned JSONL pool ``data/<name>/`` (rows ``{"id", "text", "family", "n_tokens"}``)
  with per-family quotas. The canonical recipe is ``generic-mix-v1`` (families code / dialogue / web / puzzle / chat,
  48 docs each; with no quotas its key order gives 40 per family in the first 200 docs, by construction of the pool).
* ``hf`` (:class:`HfSource`): ``<dataset>[/<config>]@<revision>:<split>:<text field>[:<id field>]``, the rows of the
  first ``scan_limit`` streamed records (the one small builder replacing the deleted FineWeb code).
* ``task`` (:class:`TaskSource`): a bench's task-split documents (``taskdata/<bench>-v1.json`` of the ``eval-raw``
  pin) at natural length under a token cap.

Selection rules (the old ``kvt/calibration.py`` / ``kvt/data.py`` / ``kvt/task_corpus.py`` selection, one rule each):

* **Canonical key order** (pool, hf): each record's text is normalised by ``str.strip()`` (non-string or empty text is
  skipped) and ranked by ``sha256(namespace \\0 dataset \\0 split \\0 row \\0 id \\0 sha256(text))`` (hex), ``row`` = its
  0-based position in the record stream. A pool pin records its ``namespace`` / ``dataset_name`` / ``split`` in its
  MANIFEST (``selection``); an hf source uses ``dataset`` = ``<dataset>[/<config>]``, its split and
  :data:`HF_NAMESPACE`.
* **Eligibility** = the record's CONTENT reaches ``context_len`` tokens of the model's own tokenizer
  (``add_special_tokens=False``; DECISIONS #34). Counted lazily in key order through the token-count cache.
* **Raw sequences**: a selected doc is ``seq_prefix ids + content[:context_len - len(seq_prefix)]`` (``seq_prefix``
  counts toward ``context_len``; eligibility is on the content alone, so a prefix never changes which docs are used),
  checked with :func:`kvt.models.base.exactly_one_start`.
* **Stage-1 split**: without family quotas, train = the first ``n_train`` eligible docs in key order and select = the
  next ``n_select``. With quotas (``{family: n}``, summing to ``n_train``), only the listed families are eligible;
  train = in key order, a doc is taken while its family's quota is open; select = the first ``n_select`` eligible docs
  AFTER the last train doc in key order.
* **Corpus split** (stage 2): held-out FIRST (the first ``n_heldout`` eligible docs, so the held-out set does not move
  as ``n_train`` varies), then train (the next ``n_train``; with quotas, per family as above), skipping ``exclude``.
* **Task docs**: the split's documents sorted by ``doc_id``; text = the chat head of the decoding model + the stripped
  context + a blank line (exactly the span the source prefills for a task item, the first piece of
  :func:`kvt.models.chat.prompt_ids`), never truncated (a doc over ``context_len`` raises); train docs are taken while
  the running token total stays <= ``token_cap`` (stop at the first that would exceed it); val docs are uncapped;
  ``n_train`` / ``n_select`` must equal those counts (a changed task file is refused, not absorbed).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from kvt import paths
from kvt.data.base import Doc, DocSet, DocSource
from kvt.data.tokcache import TokCache
from kvt.models.base import exactly_one_start
from kvt.models.chat import ChatFormat, encode, start_ids
from kvt.store.atomic import read_bytes, read_json, sha256_file

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

    from kvt.config.schema import CorpusData, DocSetConfig

__all__ = ["DOC_SOURCES", "HF_NAMESPACE", "HfSource", "HfSpec", "PoolSource", "Record", "TaskSource", "doc_source",
           "pool_records", "rank", "raw_doc", "selection_key"]

HF_NAMESPACE = "qwen3-kv-transfer-v1"   # the canonical selection namespace of every kept recipe (old calibration.py)
TASK_VERSION = "v1"                     # taskdata/<bench>-v1.json (the frozen task-split files)


# ------------------------------------------------------------------------------------------------- shared rules
def selection_key(*, namespace: str, dataset_name: str, split: str, row: int, example_id: str, text: str) -> str:
    """The canonical selection key of one record (old ``kvt.data.build_selection_key`` over the stripped text)."""
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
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


def raw_doc(content: Sequence[int], prefix: Sequence[int], context_len: int) -> tuple[int, ...]:
    """``prefix + content[:context_len - len(prefix)]``, checked to open with ``prefix`` exactly once."""
    if len(prefix) >= context_len:
        raise ValueError(f"seq_prefix of {len(prefix)} tokens leaves no content in {context_len}")
    ids = (*prefix, *content[: context_len - len(prefix)])
    exactly_one_start(ids, prefix)
    return tuple(int(i) for i in ids)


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


def _split_stage1(elig: Iterable[tuple[Record, list[int]]], *, n_train: int, n_select: int,
                  quotas: Mapping[str, int]) -> tuple[list[tuple[Record, list[int]]], list[tuple[Record, list[int]]]]:
    """(train, select) per the stage-1 split rule (module docstring)."""
    train: list[tuple[Record, list[int]]] = []
    select: list[tuple[Record, list[int]]] = []
    left = dict(quotas)
    for rec, ids in elig:
        if quotas and rec.family not in quotas:
            continue
        if len(train) < n_train:
            if quotas:
                if left[rec.family] == 0:     # type: ignore[index]
                    continue
                left[rec.family] -= 1         # type: ignore[index]
            train.append((rec, ids))
        else:
            select.append((rec, ids))
        if len(train) == n_train and len(select) == n_select:
            break                             # never pull (encode) a doc that is not used
    return train, select


def _split_corpus(elig: Iterable[tuple[Record, list[int]]], *, n_train: int, n_heldout: int,
                  quotas: Mapping[str, int], exclude: frozenset[str]
                  ) -> tuple[list[tuple[Record, list[int]]], list[tuple[Record, list[int]]]]:
    """(train, held-out) per the corpus split rule: held-out first, then train."""
    held: list[tuple[Record, list[int]]] = []
    train: list[tuple[Record, list[int]]] = []
    left = dict(quotas)
    for rec, ids in elig:
        if rec.id in exclude or (quotas and rec.family not in quotas):
            continue
        if len(held) < n_heldout:
            held.append((rec, ids))
        else:
            if quotas:
                if left[rec.family] == 0:     # type: ignore[index]
                    continue
                left[rec.family] -= 1         # type: ignore[index]
            train.append((rec, ids))
        if len(held) == n_heldout and len(train) == n_train:
            break
    return train, held


def _check_quotas(quotas: Mapping[str, int], n_train: int, what: str) -> None:
    if quotas and sum(quotas.values()) != n_train:
        raise ValueError(f"{what}: family quotas {dict(quotas)} must sum to n_train {n_train}")
    if any(v < 0 for v in quotas.values()):
        raise ValueError(f"{what}: negative family quota in {dict(quotas)}")


def _docs(picked: Sequence[tuple[Record, list[int]]], prefix: Sequence[int], context_len: int) -> tuple[Doc, ...]:
    return tuple(Doc(id=r.id, ids=raw_doc(ids, prefix, context_len), family=r.family) for r, ids in picked)


def _require(got: int, want: int, what: str) -> None:
    if got < want:
        raise ValueError(f"{what}: only {got} eligible docs, {want} needed")


# ------------------------------------------------------------------------------------------------- pool
@dataclass(frozen=True)
class _Pool:
    name: str
    file_sha: str
    namespace: str
    dataset_name: str
    split: str
    records: tuple[Record, ...]


def pool_records(name: str) -> _Pool:
    """The pinned pool ``data/<name>/`` on hot disk: ``MANIFEST.json`` lists exactly one ``.jsonl`` (size + sha256
    checked) and the selection provenance ``{"namespace", "dataset_name", "split"}``; rows ``{"id", "text",
    "family", ...}`` in file order (row = line position)."""
    root = paths.hot(paths.data_rel(name))
    man = read_json(paths.hot(paths.data_manifest_rel(name)))
    if not isinstance(man, dict) or man.get("pin") != name:
        raise ValueError(f"{root}/MANIFEST.json: not the manifest of pin {name!r}")
    files = [f for f in man.get("files", []) if str(f.get("path", "")).endswith(".jsonl")]
    if len(files) != 1:
        raise ValueError(f"pool pin {name!r}: the manifest must list exactly one .jsonl file, got {files}")
    sel = man.get("selection")
    if not isinstance(sel, dict) or set(sel) != {"namespace", "dataset_name", "split"}:
        raise ValueError(f"pool pin {name!r}: MANIFEST needs selection = {{namespace, dataset_name, split}}, got {sel}")
    path = root / files[0]["path"]
    sha = sha256_file(path)
    if sha != files[0]["sha256"] or path.stat().st_size != int(files[0]["size"]):
        raise ValueError(f"{path}: sha256 / size do not match the pin manifest")
    recs = []
    # split on b"\n" only: str.splitlines() also breaks on U+2028 / U+0085, which JSON leaves unescaped
    lines = [x for x in bytes(read_bytes(path)).split(b"\n") if x.strip()]
    for row, line in enumerate(lines):
        r = json.loads(line)
        text = r.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        text = text.strip()
        rid = str(r["id"])
        recs.append(Record(row=row, id=rid, text=text, family=r.get("family"),
                           key=selection_key(namespace=sel["namespace"], dataset_name=sel["dataset_name"],
                                             split=sel["split"], row=row, example_id=rid, text=text)))
    ids = [r.id for r in recs]
    if len(set(ids)) != len(ids):
        raise ValueError(f"pool pin {name!r}: duplicate row ids")
    return _Pool(name=name, file_sha=sha, namespace=sel["namespace"], dataset_name=sel["dataset_name"],
                 split=sel["split"], records=tuple(recs))


class PoolSource:
    """``pool`` docs (module docstring)."""

    kind: ClassVar[Literal["pool", "hf", "task"]] = "pool"

    def _ranked(self, name: str, scan_limit: int | None, families: Mapping[str, int]) -> tuple[_Pool, list[Record]]:
        pool = pool_records(name)
        recs = [r for r in pool.records if scan_limit is None or r.row < scan_limit]
        unknown = set(families) - {r.family for r in pool.records}
        if unknown:
            raise ValueError(f"pool {name!r} has no family {sorted(unknown)}")
        return pool, rank(recs)

    def select(self, cfg: DocSetConfig, tok: PreTrainedTokenizerBase, seq_prefix_ids: tuple[int, ...]) -> DocSet:
        if cfg.source != "pool":
            raise ValueError(f"PoolSource got a {cfg.source!r} doc set")
        if cfg.scan_limit < 1:
            raise ValueError(f"{cfg.spec_str()}: a pool doc set needs scan_limit >= 1 (the rows scanned)")
        _check_quotas(cfg.families, cfg.n_train, cfg.spec_str())
        pool, ranked = self._ranked(cfg.name, cfg.scan_limit, cfg.families)
        cache = TokCache(f"pool:{pool.name}@{pool.file_sha}", tok)
        train, select = _split_stage1(_Eligible(ranked, tok, cache, cfg.context_len), n_train=cfg.n_train,
                                      n_select=cfg.n_select, quotas=cfg.families)
        cache.flush()
        _require(len(train) + len(select), cfg.n_train + cfg.n_select, f"{cfg.spec_str()} at {cfg.context_len} tokens")
        return DocSet.of(cfg.spec_str(), _docs(train, seq_prefix_ids, cfg.context_len),
                         _docs(select, seq_prefix_ids, cfg.context_len))

    def corpus(self, cfg: CorpusData, tok: PreTrainedTokenizerBase, seq_prefix_ids: tuple[int, ...],
               exclude: frozenset[str]) -> tuple[tuple[Doc, ...], tuple[Doc, ...]]:
        if cfg.source != "pool":
            raise ValueError(f"PoolSource got a {cfg.source!r} corpus")
        _check_quotas(cfg.families, cfg.n_train, f"corpus pool:{cfg.name}")
        pool, ranked = self._ranked(cfg.name, None, cfg.families)
        cache = TokCache(f"pool:{pool.name}@{pool.file_sha}", tok)
        train, held = _split_corpus(_Eligible(ranked, tok, cache, cfg.context_len), n_train=cfg.n_train,
                                    n_heldout=cfg.n_heldout, quotas=cfg.families, exclude=exclude)
        cache.flush()
        _require(len(train) + len(held), cfg.n_train + cfg.n_heldout,
                 f"corpus pool:{cfg.name} at {cfg.context_len} tokens ({len(exclude)} excluded)")
        return _docs(train, seq_prefix_ids, cfg.context_len), _docs(held, seq_prefix_ids, cfg.context_len)


# ------------------------------------------------------------------------------------------------- hf
@dataclass(frozen=True)
class HfSpec:
    """A parsed ``<dataset>[/<config>]@<revision>:<split>:<text field>[:<id field>]`` (no id field: the row index is
    the id)."""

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
        """The dataset name in the selection key (old ``path/name``)."""
        return self.dataset if self.config is None else f"{self.dataset}/{self.config}"


Loader = Callable[[HfSpec], Iterable[Mapping[str, Any]]]


def _stream(spec: HfSpec) -> Iterable[Mapping[str, Any]]:
    from datasets import load_dataset

    return load_dataset(spec.dataset, name=spec.config, split=spec.split, streaming=True, revision=spec.revision)


class HfSource:
    """``hf`` docs: the first ``scan_limit`` streamed records of a pinned HF dataset (module docstring). ``loader``
    replaces the streaming reader (tests)."""

    kind: ClassVar[Literal["pool", "hf", "task"]] = "hf"

    def __init__(self, loader: Loader | None = None) -> None:
        self.loader = loader or _stream

    def _records(self, spec: HfSpec, scan_limit: int) -> list[Record]:
        out = []
        for row, rec in enumerate(self.loader(spec)):
            if row >= scan_limit:
                break
            text = rec.get(spec.text_field)
            if not isinstance(text, str) or not text.strip():
                continue
            text = text.strip()
            raw_id = rec.get(spec.id_field) if spec.id_field else None
            rid = str(raw_id if raw_id is not None else row)
            out.append(Record(row=row, id=rid, text=text, family=None,
                              key=selection_key(namespace=HF_NAMESPACE, dataset_name=spec.dataset_name,
                                                split=spec.split, row=row, example_id=rid, text=text)))
        return out

    def select(self, cfg: DocSetConfig, tok: PreTrainedTokenizerBase, seq_prefix_ids: tuple[int, ...]) -> DocSet:
        if cfg.source != "hf":
            raise ValueError(f"HfSource got a {cfg.source!r} doc set")
        if cfg.scan_limit < 1:
            raise ValueError(f"{cfg.spec_str()}: an hf doc set needs scan_limit >= 1 (the rows scanned)")
        spec = HfSpec.parse(cfg.name)
        ranked = rank(self._records(spec, cfg.scan_limit))
        cache = TokCache(f"hf:{cfg.name}", tok)
        train, select = _split_stage1(_Eligible(ranked, tok, cache, cfg.context_len), n_train=cfg.n_train,
                                      n_select=cfg.n_select, quotas={})
        cache.flush()
        _require(len(train) + len(select), cfg.n_train + cfg.n_select,
                 f"{cfg.spec_str()} at {cfg.context_len} tokens in the first {cfg.scan_limit} rows")
        return DocSet.of(cfg.spec_str(), _docs(train, seq_prefix_ids, cfg.context_len),
                         _docs(select, seq_prefix_ids, cfg.context_len))

    def corpus(self, cfg: CorpusData, tok: PreTrainedTokenizerBase, seq_prefix_ids: tuple[int, ...],
               exclude: frozenset[str]) -> tuple[tuple[Doc, ...], tuple[Doc, ...]]:
        raise ValueError(f"corpus hf:{cfg.name}: CorpusData has no scan window for a streamed dataset (requested in "
                         "scratchpads/cleanup/ifc_G-data.md); use a pool")


# ------------------------------------------------------------------------------------------------- task
def task_documents(bench: str, split: Literal["train", "val"]) -> list[tuple[str, str]]:
    """(doc_id, context) of every document of the split of ``taskdata/<bench>-v1.json``, sorted by doc_id (the
    file's ``stage1_docs`` when present: DevEval's per-file longest item context; else ``docs``)."""
    from kvt.evals.benches.sources import raw_json

    rec = raw_json(f"taskdata/{bench}-{TASK_VERSION}.json")
    docs = rec.get("stage1_docs", rec["docs"])
    return sorted((str(d["doc_id"]), str(d["context"])) for d in docs if d["split"] == split)


class TaskSource:
    """``task`` docs (module docstring). ``chat`` = the DECODING model's chat format (its head opens every doc, as in
    the eval prompts); task docs are chat sequences, so ``seq_prefix`` does not apply (the head's start ids are
    checked instead)."""

    kind: ClassVar[Literal["pool", "hf", "task"]] = "task"

    def __init__(self, chat: ChatFormat) -> None:
        self.chat = chat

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
        if cfg.source != "task":
            raise ValueError(f"TaskSource got a {cfg.source!r} doc set")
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


# ------------------------------------------------------------------------------------------------- registry
DOC_SOURCES: dict[str, type] = {"pool": PoolSource, "hf": HfSource, "task": TaskSource}


def doc_source(kind: Literal["pool", "hf", "task"], *, chat: ChatFormat | None = None,
               loader: Loader | None = None) -> DocSource:
    """The DocSource plug-in of ``kind``. ``task`` needs the decoding model's ``chat`` format; ``loader`` replaces
    the hf streaming reader (tests)."""
    if kind == "pool":
        return PoolSource()
    if kind == "hf":
        return HfSource(loader)
    if kind == "task":
        if chat is None:
            raise ValueError("a task doc source needs the decoding model's chat format")
        return TaskSource(chat)
    raise ValueError(f"unknown doc source {kind!r} (known: {sorted(DOC_SOURCES)})")
