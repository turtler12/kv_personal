"""Build immutable natural-text manifests for the KV transfer domain ablation.

The builder deliberately splits whole source documents before token slicing.  It
then performs global exact, SimHash, and word-shingle exclusion while admitting
rows, so a continuation can occur in only one domain/split manifest.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Iterable, Iterator, Mapping, Sequence


REVISION = "domain-ablation-natural-v1"
SCHEMA_FIELDS = (
    "id",
    "domain",
    "split",
    "group_id",
    "prefix_token_ids",
    "continuation_token_ids",
    "source_sha256",
)
SPLITS = ("train", "dev", "test")
PREFIX_LENGTHS = (1024, 2048)
CONTINUATION_TOKENS = 128
WORD_RE = re.compile(r"[a-z0-9]+")
WIKITEXT_ARTICLE_TITLE_RE = re.compile(r"^=\s+[^=].*?\s+=$")


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_text(value: str) -> str:
    return sha256_bytes(value.encode("utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class Document:
    domain: str
    source: str
    group_id: str
    text: str
    source_sha256: str
    source_path: str


@dataclass(frozen=True)
class Candidate:
    document: Document
    split: str
    prefix_token_ids: tuple[int, ...]
    continuation_token_ids: tuple[int, ...]
    offset: int


def clean_markup(text: str, *, kind: str) -> str:
    """Remove markup/control syntax while retaining natural documentation prose."""
    text = text.replace("\r\n", "\n")
    if kind == "markdown":
        text = re.sub(r"\A---\n.*?\n---\n", "", text, flags=re.DOTALL)
        text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
        text = re.sub(r"`([^`]+)`", r"\1", text)
        text = re.sub(r"\{\{[%<].*?[%>]\}\}", " ", text, flags=re.DOTALL)
        text = re.sub(r"!\[[^]]*\]\([^)]*\)", " ", text)
        text = re.sub(r"\[([^]]+)\]\([^)]*\)", r"\1", text)
        text = re.sub(r"^\s{0,3}#{1,6}\s*", "", text, flags=re.MULTILINE)
    elif kind == "rst":
        text = re.sub(r"^\.\. (?:code-block|code|literalinclude)::.*?(?=\n\S|\Z)", " ", text, flags=re.MULTILINE | re.DOTALL)
        text = re.sub(r"^\.\. [a-zA-Z0-9_-]+::.*$", " ", text, flags=re.MULTILINE)
        text = re.sub(r":\w+(?:-\w+)*:`([^`]+)`", r"\1", text)
        text = re.sub(r"``([^`]+)``", r"\1", text)
        text = re.sub(r"^\s*[:][a-zA-Z0-9_-]+:.*$", " ", text, flags=re.MULTILINE)
        text = re.sub(r"^\s{3,}\S.*$", " ", text, flags=re.MULTILINE)
        text = re.sub(r"^[-=~^`:#*+]{3,}\s*$", " ", text, flags=re.MULTILINE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def docs_from_tree(root: Path, *, domain: str, source: str, suffix: str, kind: str) -> Iterator[Document]:
    for path in sorted(root.rglob(f"*{suffix}")):
        raw = path.read_text(encoding="utf-8", errors="ignore")
        text = clean_markup(raw, kind=kind)
        if len(WORD_RE.findall(text)) < 400:
            continue
        relative = path.relative_to(root).as_posix()
        yield Document(domain, source, f"{source}:{relative}", text, sha256_text(text), relative)


def jsonl_documents(path: Path, *, domain: str, source: str, text_field: str = "text") -> Iterator[Document]:
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            row = json.loads(line)
            text = str(row.get(text_field, "")).strip()
            if len(WORD_RE.findall(text)) < 400:
                continue
            identity = str(row.get("id") or row.get("url") or line_number)
            yield Document(domain, source, f"{source}:{identity}", text, sha256_text(text), f"{path}:{line_number}")


def parquet_documents(paths: Sequence[Path], *, domain: str, source: str, text_field: str = "text") -> Iterator[Document]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - exercised by integration command
        raise RuntimeError("pyarrow is required to read Parquet corpora") from exc
    for path in paths:
        table = pq.read_table(path, columns=[text_field])
        for row_number, text in enumerate(table[text_field].to_pylist()):
            text = str(text or "").strip()
            if len(WORD_RE.findall(text)) < 400:
                continue
            group = f"{source}:{path.name}:{row_number}"
            yield Document(domain, source, group, text, sha256_text(text), f"{path}:{row_number}")


def wikitext_documents(paths: Sequence[Path]) -> Iterator[Document]:
    """Reassemble WikiText's line rows into whole articles for grouped splitting."""
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - exercised by integration command
        raise RuntimeError("pyarrow is required to read WikiText") from exc
    article_number = 0
    title = "preamble"
    lines: list[str] = []

    def emit() -> Document | None:
        text = "\n".join(lines).strip()
        if len(WORD_RE.findall(text)) < 400:
            return None
        group = f"wikitext-103:{article_number}:{title}"
        return Document("G", "wikitext-103", group, text, sha256_text(text), group)

    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1024, columns=["text"]):
            for raw_text in batch["text"].to_pylist():
                line = str(raw_text or "").strip()
                if WIKITEXT_ARTICLE_TITLE_RE.match(line):
                    document = emit()
                    if document is not None:
                        yield document
                    article_number += 1
                    title = line.strip(" =")
                    lines = [line]
                elif line:
                    lines.append(line)
    document = emit()
    if document is not None:
        yield document


def assign_split(group_id: str, *, seed: int, dev_percent: int = 10, test_percent: int = 10) -> str:
    if dev_percent < 1 or test_percent < 1 or dev_percent + test_percent >= 100:
        raise ValueError("invalid split percentages")
    bucket = int(sha256_text(f"{seed}:{group_id}")[:8], 16) % 100
    if bucket < test_percent:
        return "test"
    if bucket < test_percent + dev_percent:
        return "dev"
    return "train"


def token_sha256(ids: Sequence[int]) -> str:
    return sha256_text(",".join(str(value) for value in ids))


def _normalized_words(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def _shingles(text: str, width: int = 13) -> set[str]:
    words = _normalized_words(text)
    return {sha256_text(" ".join(words[index:index + width]))[:16] for index in range(max(0, len(words) - width + 1))}


def _simhash(text: str) -> int:
    counts = Counter(_normalized_words(text))
    vector = [0] * 64
    for word, count in counts.items():
        hashed = int(sha256_text(word)[:16], 16)
        for bit in range(64):
            vector[bit] += count if hashed & (1 << bit) else -count
    return sum((1 << bit) for bit, value in enumerate(vector) if value >= 0)


class GlobalExclusion:
    """Global row-level exact/fuzzy exclusion across all domains and splits."""

    def __init__(self, *, max_hamming: int = 1, max_shingle_overlap: float = 0.50) -> None:
        self.max_hamming = max_hamming
        self.max_shingle_overlap = max_shingle_overlap
        self.exact: set[str] = set()
        self.entries: list[tuple[int, set[str]]] = []

    def admit(self, text: str) -> bool:
        normalized = " ".join(_normalized_words(text))
        exact = sha256_text(normalized)
        if exact in self.exact:
            return False
        simhash = _simhash(normalized)
        shingles = _shingles(normalized)
        for other_hash, other_shingles in self.entries:
            if (simhash ^ other_hash).bit_count() <= self.max_hamming:
                return False
            denominator = min(len(shingles), len(other_shingles))
            if denominator and len(shingles & other_shingles) / denominator >= self.max_shingle_overlap:
                return False
        self.exact.add(exact)
        self.entries.append((simhash, shingles))
        return True


def document_candidates(document: Document, tokenizer: Any, *, split: str) -> Iterator[Candidate]:
    token_ids = tokenizer.encode(document.text, add_special_tokens=False)
    ordinal = int(sha256_text(document.group_id)[:8], 16) % len(PREFIX_LENGTHS)
    offset = 0
    while offset + min(PREFIX_LENGTHS) + CONTINUATION_TOKENS <= len(token_ids):
        prefix_length = PREFIX_LENGTHS[ordinal % len(PREFIX_LENGTHS)]
        end = offset + prefix_length + CONTINUATION_TOKENS
        if end > len(token_ids):
            prefix_length = min(PREFIX_LENGTHS)
            end = offset + prefix_length + CONTINUATION_TOKENS
            if end > len(token_ids):
                break
        yield Candidate(
            document=document,
            split=split,
            prefix_token_ids=tuple(int(value) for value in token_ids[offset:offset + prefix_length]),
            continuation_token_ids=tuple(int(value) for value in token_ids[offset + prefix_length:end]),
            offset=offset,
        )
        offset = end
        ordinal += 1


def candidate_text(candidate: Candidate, tokenizer: Any) -> str:
    return tokenizer.decode([*candidate.prefix_token_ids, *candidate.continuation_token_ids], skip_special_tokens=False)


def candidate_row(candidate: Candidate) -> dict[str, Any]:
    identity = sha256_text(
        f"{REVISION}:{candidate.document.domain}:{candidate.split}:{candidate.document.group_id}:"
        f"{candidate.offset}:{token_sha256(candidate.prefix_token_ids)}"
    )[:24]
    row = {
        "id": identity,
        "domain": candidate.document.domain,
        "split": candidate.split,
        "group_id": candidate.document.group_id,
        "prefix_token_ids": list(candidate.prefix_token_ids),
        "continuation_token_ids": list(candidate.continuation_token_ids),
        "source_sha256": candidate.document.source_sha256,
    }
    if tuple(row) != SCHEMA_FIELDS:
        raise AssertionError("manifest schema drift")
    return row


def select_rows(
    documents: Iterable[Document],
    tokenizer: Any,
    *,
    counts: Mapping[str, int],
    seed: int,
    exclusion: GlobalExclusion,
    availability_floor: int = 1_000_000,
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]], dict[str, int]]:
    pools: dict[str, list[Candidate]] = defaultdict(list)
    document_lookup: dict[str, Document] = {}
    availability: Counter[str] = Counter()
    groups_by_split_length: dict[tuple[str, int], set[str]] = defaultdict(set)
    for document in documents:
        split = assign_split(document.group_id, seed=seed)
        document_lookup[document.group_id] = document
        for candidate in document_candidates(document, tokenizer, split=split):
            pools[split].append(candidate)
            availability[split] += len(candidate.prefix_token_ids)
            groups_by_split_length[(split, len(candidate.prefix_token_ids))].add(document.group_id)
        enough_groups = all(
            len(groups_by_split_length[(name, length)]) >= counts[name] // 2 + 2
            for name in SPLITS
            for length in PREFIX_LENGTHS
        )
        if enough_groups and all(availability[name] >= availability_floor for name in SPLITS):
            break

    selected: dict[str, list[dict[str, Any]]] = {split: [] for split in SPLITS}
    selected_documents: dict[str, tuple[Document, str]] = {}
    # Admit sealed evaluation first so generic train text can never displace it.
    for split in ("test", "dev", "train"):
        desired = counts[split]
        # Exact 50/50 prefix-length distribution when the count is even.
        targets = {1024: desired // 2, 2048: desired - desired // 2}
        accepted = Counter()
        used_groups: set[str] = set()
        # Allocate scarce long-prefix documents first, then fill short prefixes.
        for desired_length in sorted(PREFIX_LENGTHS, reverse=True):
            candidates = sorted(
                (item for item in pools[split] if len(item.prefix_token_ids) == desired_length),
                key=lambda item: sha256_text(f"{seed}:{split}:{item.document.group_id}:{item.offset}"),
            )
            for candidate in candidates:
                if split != "train" and candidate.document.group_id in used_groups:
                    continue
                rendered = candidate_text(candidate, tokenizer)
                if not exclusion.admit(rendered):
                    continue
                row = candidate_row(candidate)
                selected[split].append(row)
                selected_documents[candidate.document.group_id] = (candidate.document, split)
                used_groups.add(candidate.document.group_id)
                accepted[desired_length] += 1
                if accepted[desired_length] == targets[desired_length]:
                    break
        if len(selected[split]) != desired:
            raise ValueError(
                f"insufficient unique {next(iter(document_lookup.values())).domain} {split} rows: "
                f"wanted {desired}, selected {len(selected[split])}"
            )
    index = [
        {
            "domain": document.domain,
            "split": split,
            "group_id": document.group_id,
            "source": document.source,
            "source_path": document.source_path,
            "source_sha256": document.source_sha256,
        }
        for document, split in selected_documents.values()
    ]
    return selected, sorted(index, key=lambda row: row["group_id"]), dict(availability)


def validate_manifests(manifests: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]]) -> None:
    ids: set[str] = set()
    group_splits: dict[str, str] = {}
    for domain, splits in manifests.items():
        for split, rows in splits.items():
            for row in rows:
                if tuple(row) != SCHEMA_FIELDS or row["domain"] != domain or row["split"] != split:
                    raise ValueError("manifest schema/domain/split mismatch")
                if len(row["prefix_token_ids"]) not in PREFIX_LENGTHS:
                    raise ValueError("invalid prefix token count")
                if len(row["continuation_token_ids"]) != CONTINUATION_TOKENS:
                    raise ValueError("invalid continuation token count")
                if row["id"] in ids:
                    raise ValueError("duplicate row id")
                ids.add(row["id"])
                previous = group_splits.setdefault(row["group_id"], split)
                if previous != split:
                    raise ValueError("group leakage across splits")


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(canonical_json(row) + "\n" for row in rows), encoding="utf-8")


def select_smoke_rows(
    documents: Iterable[Document],
    tokenizer: Any,
    *,
    prefix_lengths: Sequence[int],
    seed: int,
    exclusion: GlobalExclusion,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    used_groups: set[str] = set()
    for desired_length in prefix_lengths:
        candidates: list[Candidate] = []
        for document in documents:
            if document.group_id in used_groups or assign_split(document.group_id, seed=seed) != "train":
                continue
            candidates.extend(
                candidate for candidate in document_candidates(document, tokenizer, split="train")
                if len(candidate.prefix_token_ids) == desired_length
            )
            if candidates:
                break
        if not candidates:
            raise ValueError(f"no smoke candidate for {desired_length} tokens")
        candidate = sorted(candidates, key=lambda item: sha256_text(f"smoke:{seed}:{item.document.group_id}:{item.offset}"))[0]
        if not exclusion.admit(candidate_text(candidate, tokenizer)):
            raise ValueError("smoke candidate failed global exclusion; expand candidate search")
        rows.append(candidate_row(candidate))
        used_groups.add(candidate.document.group_id)
    return rows


def build_mixed_train(
    base: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]],
    *,
    target_prefix_tokens: int,
    target_rows: int,
    seed: int,
) -> list[dict[str, Any]]:
    if target_prefix_tokens % 3 or target_rows < 3:
        raise ValueError("mixed targets must support three nonempty domain shares")
    per_domain = target_prefix_tokens // 3
    output: list[dict[str, Any]] = []
    row_quotas = {
        domain: target_rows // 3 + (index < target_rows % 3)
        for index, domain in enumerate(("D", "C", "G"))
    }
    for domain in ("G", "D", "C"):
        rows = sorted(base[domain]["train"], key=lambda row: sha256_text(f"M:{seed}:{row['id']}"))
        # Deterministic two-dimensional subset sum matches updates and prefix tokens.
        reachable: dict[tuple[int, int], list[Mapping[str, Any]]] = {(0, 0): []}
        for original in rows:
            length = len(original["prefix_token_ids"])
            for (count, consumed), chosen in sorted(reachable.items(), reverse=True):
                state = (count + 1, consumed + length)
                if state[0] <= row_quotas[domain] and state[1] <= per_domain and state not in reachable:
                    reachable[state] = [*chosen, original]
        target = (row_quotas[domain], per_domain)
        if target not in reachable:
            raise ValueError(
                f"cannot fill mixed arm for {domain}: wanted {row_quotas[domain]} rows/{per_domain} tokens"
            )
        for original in reachable[target]:
            row = dict(original)
            row["id"] = sha256_text(f"M:{original['id']}")[:24]
            row["domain"] = "M"
            row["group_id"] = f"{domain}:{original['group_id']}"
            output.append(row)
    return sorted(output, key=lambda row: sha256_text(f"M-order:{seed}:{row['id']}"))


def _source_receipt(name: str, location: str, revision: str, license_name: str, paths: Sequence[Path]) -> dict[str, Any]:
    return {
        "name": name,
        "location": location,
        "revision": revision,
        "license": license_name,
        "files": [{"path": str(path), "sha256": sha256_file(path)} for path in sorted(paths)],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--fineweb-jsonl", type=Path, required=True)
    parser.add_argument("--wikitext-parquet", type=Path, nargs="+", required=True)
    parser.add_argument("--kubernetes-docs", type=Path, required=True)
    parser.add_argument("--cpython-library-docs", type=Path, required=True)
    parser.add_argument("--httpx-docs", type=Path)
    parser.add_argument("--fastapi-docs", type=Path)
    parser.add_argument("--train-records", type=int, default=96)
    parser.add_argument("--dev-records", type=int, default=16)
    parser.add_argument("--test-records", type=int, default=32)
    parser.add_argument("--availability-floor", type=int, default=1_000_000)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--seed", type=int, default=20261006)
    return parser.parse_args()


def main() -> None:  # pragma: no cover - integration exercised for emitted artifact
    args = parse_args()
    if any(value <= 0 or value % 2 for value in (args.train_records, args.dev_records, args.test_records)):
        raise ValueError("record counts must be positive and even")
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("transformers is required to build manifests") from exc
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    counts = {"train": args.train_records, "dev": args.dev_records, "test": args.test_records}
    if args.smoke_only:
        exclusion = GlobalExclusion()
        smoke = {
            "G": [
                *select_smoke_rows(jsonl_documents(args.fineweb_jsonl, domain="G", source="fineweb-edu"), tokenizer, prefix_lengths=(1024,), seed=args.seed, exclusion=exclusion),
                *select_smoke_rows(wikitext_documents(args.wikitext_parquet), tokenizer, prefix_lengths=(2048,), seed=args.seed, exclusion=exclusion),
            ],
            "D": select_smoke_rows(docs_from_tree(args.kubernetes_docs, domain="D", source="kubernetes-website", suffix=".md", kind="markdown"), tokenizer, prefix_lengths=PREFIX_LENGTHS, seed=args.seed, exclusion=exclusion),
            "C": select_smoke_rows(docs_from_tree(args.cpython_library_docs, domain="C", source="cpython-doc-library", suffix=".rst", kind="rst"), tokenizer, prefix_lengths=PREFIX_LENGTHS, seed=args.seed, exclusion=exclusion),
        }
        args.output.mkdir(parents=True, exist_ok=False)
        for domain, rows in smoke.items():
            _write_jsonl(args.output / "manifests" / f"{domain}.train.jsonl", rows)
        metadata = {
            "revision": f"{REVISION}-smoke",
            "schema_fields": list(SCHEMA_FIELDS),
            "seed": args.seed,
            "purpose": "train-only plumbing smoke; not an ablation result or evaluation cohort",
            "test_access": "no dev/test rows emitted or tokenized for selection",
            "counts": {domain: len(rows) for domain, rows in smoke.items()},
            "tokenizer": {
                "path": args.tokenizer,
                "vocab_sha256": sha256_text(canonical_json(sorted(tokenizer.get_vocab().items()))),
            },
            "sources": {
                "G": ["FineWeb-Edu@87f09149ef4734204d70ed1d046ddc9ca3f2b8f9", "WikiText@b08601e04326c79dfdd32d625aee71d232d685c3"],
                "D": ["kubernetes/website@6b27baef1e44275fd4368e14375296e1dfe5af11"],
                "C": ["python/cpython@fb313a3948fb27e18f68c1df9deaa79c2fd394f2"],
            },
        }
        (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        file_hashes = {
            path.relative_to(args.output).as_posix(): sha256_file(path)
            for path in sorted(args.output.rglob("*")) if path.is_file()
        }
        (args.output / "FILE_SHA256.json").write_text(json.dumps(file_hashes, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return
    c_docs = list(docs_from_tree(args.cpython_library_docs, domain="C", source="cpython-docs", suffix=".rst", kind="rst"))
    if args.httpx_docs is not None:
        c_docs.extend(docs_from_tree(args.httpx_docs, domain="C", source="httpx-docs", suffix=".md", kind="markdown"))
    if args.fastapi_docs is not None:
        c_docs.extend(docs_from_tree(args.fastapi_docs, domain="C", source="fastapi-docs", suffix=".md", kind="markdown"))
    docs = {
        "G_fineweb": list(jsonl_documents(args.fineweb_jsonl, domain="G", source="fineweb-edu")),
        "G_wikitext": list(wikitext_documents(args.wikitext_parquet)),
        "D": list(docs_from_tree(args.kubernetes_docs, domain="D", source="kubernetes-website", suffix=".md", kind="markdown")),
        "C": c_docs,
    }
    # Build generic source halves independently, with half of each split count.
    half_counts = {split: value // 2 for split, value in counts.items()}
    exclusion = GlobalExclusion()
    generic_source_floor = max(1, args.availability_floor // 2)
    fw, fw_index, fw_availability = select_rows(
        docs["G_fineweb"], tokenizer, counts=half_counts, seed=args.seed,
        exclusion=exclusion, availability_floor=generic_source_floor,
    )
    wt, wt_index, wt_availability = select_rows(
        docs["G_wikitext"], tokenizer, counts=half_counts, seed=args.seed,
        exclusion=exclusion, availability_floor=generic_source_floor,
    )
    manifests: dict[str, dict[str, list[dict[str, Any]]]] = {
        "G": {split: [*fw[split], *wt[split]] for split in SPLITS}
    }
    document_index = [*fw_index, *wt_index]
    availability: dict[str, Any] = {"G_fineweb": fw_availability, "G_wikitext": wt_availability}
    for domain in ("D", "C"):
        selected, index, available = select_rows(
            docs[domain], tokenizer, counts=counts, seed=args.seed,
            exclusion=exclusion, availability_floor=args.availability_floor,
        )
        manifests[domain] = selected
        document_index.extend(index)
        availability[domain] = available

    common_train_tokens = min(sum(len(row["prefix_token_ids"]) for row in manifests[d]["train"]) for d in ("G", "D", "C"))
    common_train_tokens -= common_train_tokens % (3 * min(PREFIX_LENGTHS))
    manifests["M"] = {
        "train": build_mixed_train(
            manifests,
            target_prefix_tokens=common_train_tokens,
            target_rows=args.train_records,
            seed=args.seed,
        ),
        "dev": [],
        "test": [],
    }
    validate_manifests(manifests)

    args.output.mkdir(parents=True, exist_ok=False)
    for domain, splits in manifests.items():
        for split, rows in splits.items():
            _write_jsonl(args.output / "manifests" / f"{domain}.{split}.jsonl", rows)
    _write_jsonl(args.output / "document_index.jsonl", document_index)
    selected_groups = {row["group_id"] for row in document_index if row["split"] in ("dev", "test")}
    all_documents = [document for values in docs.values() for document in values]
    for document in all_documents:
        if document.group_id not in selected_groups:
            continue
        path = args.output / "sealed_documents" / document.domain / f"{document.source_sha256}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(document.text + "\n", encoding="utf-8")

    tokenizer_vocab_sha = sha256_text(canonical_json(sorted(tokenizer.get_vocab().items())))
    group_sources = {row["group_id"]: row["source"] for row in document_index}
    source_composition: dict[str, dict[str, dict[str, dict[str, int]]]] = {}
    for domain, splits in manifests.items():
        source_composition[domain] = {}
        for split, rows in splits.items():
            composition: dict[str, dict[str, int]] = {}
            for row in rows:
                original_group = row["group_id"].split(":", 1)[1] if domain == "M" else row["group_id"]
                source = group_sources[original_group]
                values = composition.setdefault(source, {"rows": 0, "prefix_tokens": 0})
                values["rows"] += 1
                values["prefix_tokens"] += len(row["prefix_token_ids"])
            source_composition[domain][split] = composition
    metadata = {
        "revision": REVISION,
        "schema_fields": list(SCHEMA_FIELDS),
        "seed": args.seed,
        "tokenizer": {"path": args.tokenizer, "vocab_sha256": tokenizer_vocab_sha},
        "policy": {
            "split_unit": "whole source document before token slicing",
            "evaluation_grouping": "at most one row per source document in dev/test; train may contain multiple nonoverlapping slices from a document and is not treated as independent rows",
            "prefix_token_lengths": list(PREFIX_LENGTHS),
            "continuation_tokens": CONTINUATION_TOKENS,
            "generic_train_mix": "50/50 FineWeb-Edu/WikiText by records and matched length buckets",
            "mixed_train_mix": "one-third G/D/C by prefix tokens",
            "global_exclusion": "exact normalized text, 64-bit SimHash <=1 bit, or >=50% shared 13-word shingles",
            "admission_order": "deterministic source order; within each source test then dev then train; global exclusion prevents cross-source/domain reuse",
            "independence_limit": "D is one Kubernetes documentation project. C contains CPython, FastAPI, and HTTPX, but projects are represented across splits rather than held out wholesale. Document grouping prevents row leakage but does not establish held-out-organization/project generalization.",
        },
        "requested_counts": counts,
        "availability_scan_floor_per_split": args.availability_floor,
        "availability_prefix_tokens_before_global_exclusion": availability,
        "emitted_source_composition": source_composition,
        "source_document_groups": {
            name: {
                split: sum(assign_split(document.group_id, seed=args.seed) == split for document in values)
                for split in SPLITS
            }
            for name, values in docs.items()
        },
        "emitted": {
            domain: {
                split: {"rows": len(rows), "prefix_tokens": sum(len(row["prefix_token_ids"]) for row in rows)}
                for split, rows in splits.items()
            }
            for domain, splits in manifests.items()
        },
        "sources": [
            _source_receipt("FineWeb-Edu", "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu", "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9", "ODC-By-1.0", [args.fineweb_jsonl]),
            _source_receipt("WikiText-103 raw", "https://huggingface.co/datasets/Salesforce/wikitext", "b08601e04326c79dfdd32d625aee71d232d685c3", "CC-BY-SA-4.0", args.wikitext_parquet),
            _source_receipt("Kubernetes website documentation", "https://github.com/kubernetes/website", "6b27baef1e44275fd4368e14375296e1dfe5af11", "CC-BY-4.0 documentation", [path for path in args.kubernetes_docs.rglob("*.md")]),
            _source_receipt("CPython API/reference/library documentation", "https://github.com/python/cpython", "fb313a3948fb27e18f68c1df9deaa79c2fd394f2", "PSF-2.0", [path for path in args.cpython_library_docs.rglob("*.rst")]),
        ] + (
            [_source_receipt("HTTPX documentation", "https://github.com/encode/httpx", "b5addb64f0161ff6bfe94c124ef76f6a1fba5254", "BSD-3-Clause", [path for path in args.httpx_docs.rglob("*.md")])]
            if args.httpx_docs is not None else []
        ) + (
            [_source_receipt("FastAPI documentation", "https://github.com/fastapi/fastapi", "94918c1d40afb27065c64d523219ed2ad9822f76", "MIT", [path for path in args.fastapi_docs.rglob("*.md")])]
            if args.fastapi_docs is not None else []
        ),
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    file_hashes = {
        path.relative_to(args.output).as_posix(): sha256_file(path)
        for path in sorted(args.output.rglob("*"))
        if path.is_file()
    }
    (args.output / "FILE_SHA256.json").write_text(json.dumps(file_hashes, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
