"""Deterministic semantic and natural-text data for the four-model mesh.

This module intentionally contains no tokenizer or chat-template logic.  Cases are
semantic records consumed by the model-specific renderers in ``mesh_protocol``.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any


COLORS = ("amber", "azure", "coral", "ivory", "lilac", "olive", "peach", "umber")
CATEGORIES = ("lookup", "prose", "relation", "comparison")
WIKITEXT_REPO = "Salesforce/wikitext"
WIKITEXT_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
WIKITEXT_CONFIG = "wikitext-103-raw-v1"
CORPUS_PIN = Path(".omx/context/four-model-corpus-20260926.json")
WIKITEXT_LICENSE = "Creative Commons Attribution-ShareAlike 4.0 International"


def _sha256(value: str | bytes) -> str:
    payload = value.encode("utf-8") if isinstance(value, str) else value
    return hashlib.sha256(payload).hexdigest()


def _case_key(seed: int, category: str, record_count: int, index: int, slot: int) -> str:
    digest = _sha256(f"{seed}:{category}:{record_count}:{index}:{slot}")[:8].upper()
    return f"K{digest}{slot:02d}"


def _rotated(values: Sequence[str], shift: int) -> list[str]:
    offset = shift % len(values)
    return list(values[offset:]) + list(values[:offset])


def _changed_rotation(values: Sequence[str], slot: int) -> list[str]:
    for shift in range(1, len(values)):
        rotated = _rotated(values, shift)
        if rotated[slot] != values[slot]:
            return rotated
    raise ValueError("values cannot produce a changed counterfactual")


def _balanced_counts(total: int, buckets: int) -> list[int]:
    quotient, remainder = divmod(total, buckets)
    return [quotient + (index < remainder) for index in range(buckets)]


def _make_case(
    *, seed: int, category: str, record_count: int, local_index: int
) -> dict[str, Any]:
    answer_index = local_index % len(COLORS)
    desired = COLORS[answer_index]
    rng = random.Random(f"mesh:{seed}:{category}:{record_count}:{local_index}")
    colors: list[str] = []
    for _ in range(record_count // len(COLORS)):
        block = list(COLORS)
        rng.shuffle(block)
        colors.extend(block)
    query_slot = next(index for index, color in enumerate(colors) if color == desired)
    keys = [_case_key(seed, category, record_count, local_index, slot) for slot in range(record_count)]
    records: list[dict[str, Any]] = []

    if category == "lookup":
        records = [{"key": key, "value": color} for key, color in zip(keys, colors, strict=True)]
        document = "\n".join(f"{row['key']} = {row['value']}." for row in records)
        question = f"What value is assigned to {keys[query_slot]}?"
        instruction = "Read the assignments. Answer with exactly one lowercase value."
        cf_values = _changed_rotation(colors, query_slot)
        counterfactual = "\n".join(
            f"{key} = {value}." for key, value in zip(keys, cf_values, strict=True)
        )
        cf_answer = cf_values[query_slot]
    elif category == "prose":
        records = [{"key": key, "value": color} for key, color in zip(keys, colors, strict=True)]
        document = " ".join(
            f"The archive entry named {row['key']} carries the {row['value']} seal."
            for row in records
        )
        question = f"What is the color of the seal carried by archive entry {keys[query_slot]}?"
        instruction = "Use only the archive description. Answer with exactly one lowercase color name."
        cf_values = _changed_rotation(colors, query_slot)
        counterfactual = " ".join(
            f"The archive entry named {key} carries the {value} seal."
            for key, value in zip(keys, cf_values, strict=True)
        )
        cf_answer = cf_values[query_slot]
    elif category == "relation":
        links = [f"L{key[1:]}" for key in keys]
        records = [
            {"key": key, "link": link, "value": color}
            for key, link, color in zip(keys, links, colors, strict=True)
        ]
        document = "\n".join(
            f"{row['key']} points to {row['link']}. {row['link']} has value {row['value']}."
            for row in records
        )
        question = f"Following the link from {keys[query_slot]}, what value is found?"
        instruction = "Follow the stated links. Answer with exactly one lowercase value."
        cf_values = _changed_rotation(colors, query_slot)
        counterfactual = "\n".join(
            f"{key} points to {link}. {link} has value {value}."
            for key, link, value in zip(keys, links, cf_values, strict=True)
        )
        cf_answer = cf_values[query_slot]
    elif category == "comparison":
        # Unique fixed-width scores keep document length stable under permutation.
        scores = [100 + 7 * index for index in range(record_count)]
        rng.shuffle(scores)
        candidate_slots = list(range(len(COLORS)))
        winner_slot = colors.index(desired, 0, len(COLORS))
        max_slot = max(candidate_slots, key=scores.__getitem__)
        scores[winner_slot], scores[max_slot] = scores[max_slot], scores[winner_slot]
        records = [
            {"key": key, "value": color, "score": score, "candidate": index < len(COLORS)}
            for index, (key, color, score) in enumerate(zip(keys, colors, scores, strict=True))
        ]
        document = "\n".join(
            f"{row['key']} is a {'candidate' if row['candidate'] else 'reference'} record "
            f"with label {row['value']} and score {row['score']:03d}."
            for row in records
        )
        question = "Among the eight candidate records, what color label has the highest numerical score?"
        instruction = "Compare only candidate scores. Answer with exactly one lowercase color name."
        candidate_scores = _rotated([f"{score:03d}" for score in scores[: len(COLORS)]], 1)
        cf_scores = candidate_scores + [f"{score:03d}" for score in scores[len(COLORS) :]]
        counterfactual = "\n".join(
            f"{key} is a {'candidate' if index < len(COLORS) else 'reference'} record "
            f"with label {color} and score {score}."
            for index, (key, color, score) in enumerate(zip(keys, colors, cf_scores, strict=True))
        )
        cf_winner = max(candidate_slots, key=lambda index: int(cf_scores[index]))
        cf_answer = colors[cf_winner]
        if cf_answer == desired:
            candidate_scores = _rotated(candidate_scores, 1)
            cf_scores = candidate_scores + cf_scores[len(COLORS) :]
            counterfactual = "\n".join(
                f"{key} is a {'candidate' if index < len(COLORS) else 'reference'} record "
                f"with label {color} and score {score}."
                for index, (key, color, score) in enumerate(zip(keys, colors, cf_scores, strict=True))
            )
            cf_winner = max(candidate_slots, key=lambda index: int(cf_scores[index]))
            cf_answer = colors[cf_winner]
    else:  # pragma: no cover - caller validates categories
        raise ValueError(f"unknown category: {category}")

    # Keep the task-format request in the final user turn as well as the system
    # turn. Some small chat models otherwise answer the fact in a full sentence.
    question += " Reply with only the single lowercase value, without explanation."
    answer = desired if category == "comparison" else colors[query_slot]
    if cf_answer == answer:
        raise AssertionError("counterfactual permutation did not change the answer")
    identity = _sha256(
        json.dumps(
            [seed, category, record_count, local_index, document, question],
            separators=(",", ":"),
        )
    )[:24]
    return {
        "id": f"mesh-{category}-{record_count}-{identity}",
        "category": category,
        "instruction": instruction,
        "document": document,
        "question": question,
        "answer": answer,
        "counterfactual_document": counterfactual,
        "counterfactual_answer": cf_answer,
        "records": records,
        "record_count": record_count,
    }


def make_cases(
    per_category: int,
    seed: int,
    record_counts: Sequence[int] = (8, 16, 32),
) -> list[dict[str, Any]]:
    """Create deterministic, balanced semantic cases for four exact-answer strata.

    ``per_category`` is distributed as evenly as possible across record counts.
    Every category×record-count cell must contain all eight possible answers.
    """

    counts = tuple(int(value) for value in record_counts)
    if not counts or any(value < 8 for value in counts) or len(set(counts)) != len(counts):
        raise ValueError("record_counts must be distinct integers of at least 8")
    if per_category < len(counts) * len(COLORS):
        raise ValueError("per_category is too small to balance eight answers per record count")

    cases: list[dict[str, Any]] = []
    for category in CATEGORIES:
        for record_count, cell_count in zip(
            counts, _balanced_counts(per_category, len(counts)), strict=True
        ):
            if cell_count < len(COLORS):
                raise ValueError("every category×record-count cell requires at least eight cases")
            cases.extend(
                _make_case(
                    seed=seed,
                    category=category,
                    record_count=record_count,
                    local_index=index,
                )
                for index in range(cell_count)
            )
    random.Random(seed).shuffle(cases)
    return cases


def score_answer(response: str, gold: str, terminated: bool) -> bool:
    """Conservatively score an exact answer; punctuation or extra text fails."""

    return bool(terminated) and isinstance(response, str) and response.strip() == gold.strip()


def _article_blocks(texts: Iterable[str]) -> list[str]:
    articles: list[str] = []
    current: list[str] = []
    # WikiText uses ``= Article =`` for article boundaries and spaced repeated
    # equals (for example ``= = Section = =``) for nested headings.
    title = re.compile(r"^= [^=\n]+ =$", re.ASCII)
    for raw in texts:
        text = str(raw).strip()
        if not text:
            continue
        if title.match(text) and current:
            articles.append("\n".join(current).strip())
            current = []
        current.append(text)
    if current:
        articles.append("\n".join(current).strip())
    return [article for article in articles if len(article) >= 256]


def _read_parquet_text(paths: Sequence[Path]) -> list[str]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - campaign environment has pyarrow
        raise RuntimeError("pyarrow is required to read pinned WikiText parquet files") from exc
    texts: list[str] = []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        table = pq.read_table(path, columns=["text"])
        texts.extend(str(value) for value in table.column("text").to_pylist() if value is not None)
    return texts


def build_wikitext_pin(parquet_paths: Sequence[str | Path]) -> dict[str, Any]:
    """Build the immutable local-file portion of the frozen WikiText corpus pin."""

    paths = [Path(path) for path in parquet_paths]
    files = []
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        files.append(
            {
                "path": str(path),
                "sha256": _sha256(path.read_bytes()),
                "bytes": path.stat().st_size,
            }
        )
    return {
        "repo": WIKITEXT_REPO,
        "revision": WIKITEXT_REVISION,
        "config": WIKITEXT_CONFIG,
        "license": WIKITEXT_LICENSE,
        "article_split": {
            "algorithm": "sha256(article_utf8) first-32-bits modulo 100",
            "train": [0, 70],
            "dev": [70, 85],
            "test": [85, 100],
        },
        "files": files,
    }


def _verified_file_hashes(paths: Sequence[Path], pin: dict[str, Any]) -> dict[str, str]:
    entries = pin.get("files")
    if not isinstance(entries, list) or not entries:
        raise ValueError("WikiText corpus pin must contain hashed file entries")
    parsed: list[tuple[str, str, int | None]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("WikiText corpus pin files must include path and sha256")
        pinned_path, pinned_hash = entry.get("path"), entry.get("sha256")
        pinned_bytes = entry.get("bytes")
        if (
            not isinstance(pinned_path, str)
            or not pinned_path
            or not isinstance(pinned_hash, str)
            or len(pinned_hash) != 64
            or any(character not in "0123456789abcdef" for character in pinned_hash.lower())
            or (
                pinned_bytes is not None
                and (isinstance(pinned_bytes, bool) or not isinstance(pinned_bytes, int) or pinned_bytes < 0)
            )
        ):
            raise ValueError("WikiText corpus pin contains an invalid file entry")
        parsed.append((pinned_path, pinned_hash, pinned_bytes))

    if not paths or len(set(paths)) != len(paths):
        raise ValueError("parquet_paths must contain distinct pinned files")
    used_entries: set[int] = set()
    verified: dict[str, str] = {}
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        path_string = str(path)
        candidates = [
            index
            for index, (pinned_path, _, _) in enumerate(parsed)
            if path_string == pinned_path
            or path_string.endswith(f"/{pinned_path}")
            or path.name == Path(pinned_path).name
        ]
        if len(candidates) != 1 or candidates[0] in used_entries:
            raise ValueError(f"parquet file {path} does not uniquely match the frozen pin")
        entry_index = candidates[0]
        used_entries.add(entry_index)
        _, expected_hash, expected_bytes = parsed[entry_index]
        if expected_bytes is not None and path.stat().st_size != expected_bytes:
            raise ValueError(f"parquet file {path} size differs from the frozen pin")
        observed_hash = _sha256(path.read_bytes())
        if observed_hash != expected_hash:
            raise ValueError(f"parquet file {path} hash differs from the frozen pin")
        verified[path_string] = observed_hash
    missing = [parsed[index][0] for index in range(len(parsed)) if index not in used_entries]
    if missing:
        raise ValueError(f"missing parquet files required by the frozen pin: {missing}")
    return verified


def load_wikitext_cases(
    parquet_paths: Sequence[str | Path],
    *,
    split: str,
    count: int,
    seed: int,
    prefix_chars: int = 2048,
    continuation_chars: int = 1024,
    pin_path: str | Path = CORPUS_PIN,
) -> list[dict[str, Any]]:
    """Load article-disjoint WikiText cases from already-local pinned parquet files.

    Articles are assigned by a content-hash percentile: train 0–69, dev 70–84,
    test 85–99.  The returned continuation is deliberately longer than 64 tokens;
    receiver tokenizers make the final exact 64-token cut.
    """

    if split not in {"train", "dev", "test"}:
        raise ValueError("split must be train, dev, or test")
    if count <= 0 or prefix_chars <= 0 or continuation_chars <= 0:
        raise ValueError("count and character lengths must be positive")
    pin = json.loads(Path(pin_path).read_text())
    if (
        pin.get("repo") != WIKITEXT_REPO
        or pin.get("revision") != WIKITEXT_REVISION
    ):
        raise ValueError("WikiText corpus pin does not match the frozen revision")
    paths = [Path(path) for path in parquet_paths]
    file_hashes = _verified_file_hashes(paths, pin)
    articles = _article_blocks(_read_parquet_text(paths))
    bounds = {"train": range(0, 70), "dev": range(70, 85), "test": range(85, 100)}
    eligible_by_hash: dict[str, str] = {}
    for article in articles:
        article_hash = _sha256(article)
        if int(article_hash[:8], 16) % 100 not in bounds[split]:
            continue
        normalized = " ".join(article.split())
        if len(normalized) < prefix_chars + continuation_chars + 1:
            continue
        eligible_by_hash.setdefault(article_hash, normalized)
    eligible = list(eligible_by_hash.items())
    eligible.sort(key=lambda item: _sha256(f"{seed}:{item[0]}"))
    if len(eligible) < count:
        raise ValueError(
            f"requested {count} unique {split} articles, found {len(eligible)}"
        )
    cases: list[dict[str, Any]] = []
    for article_hash, article in eligible[:count]:
        prefix_end = article.rfind(" ", 1, prefix_chars + 1)
        if prefix_end < 1:
            raise ValueError("WikiText article has no prefix word boundary")
        continuation_end = article.find(" ", prefix_end + continuation_chars)
        if continuation_end < 0:
            raise ValueError("WikiText article has no continuation word boundary")
        prefix = article[:prefix_end]
        continuation = article[prefix_end:continuation_end]
        if not continuation.startswith(" ") or prefix + continuation != article[:continuation_end]:
            raise AssertionError("WikiText prefix/continuation slicing is not contiguous")
        cases.append(
            {
                "id": f"wikitext-{split}-{article_hash[:24]}",
                "split": split,
                "document": prefix,
                "continuation": continuation,
                "article_sha256": article_hash,
                "document_sha256": _sha256(prefix),
                "continuation_sha256": _sha256(continuation),
                "corpus_revision": WIKITEXT_REVISION,
                "source_file_sha256": file_hashes,
            }
        )
    return cases


def validate_case_balance(cases: Sequence[dict[str, Any]]) -> None:
    """Raise if a semantic corpus lacks IDs, counterfactuals, or answer balance."""

    ids: set[str] = set()
    cells: dict[tuple[str, int], list[str]] = defaultdict(list)
    for case in cases:
        case_id = case.get("id")
        if not isinstance(case_id, str) or not case_id or case_id in ids:
            raise ValueError("case IDs must be unique non-empty strings")
        ids.add(case_id)
        if case.get("answer") == case.get("counterfactual_answer"):
            raise ValueError(f"case {case_id} counterfactual answer did not change")
        cells[(str(case.get("category")), int(case.get("record_count", 0)))].append(
            str(case.get("answer"))
        )
    for cell, answers in cells.items():
        counts = [answers.count(color) for color in COLORS]
        if min(counts) == 0 or max(counts) - min(counts) > 1:
            raise ValueError(f"unbalanced answers in {cell}: {counts}")
