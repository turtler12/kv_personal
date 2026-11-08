"""Opt-in SECOND FineWeb-Edu scan window for long-document calibration (``CalibrationSpec.extra_pool``).

Only ~324 FineWeb-Edu docs reach 16,384 Qwen3 tokens in the primary scan window rows [0, 160k), and
rows [200k, 250k) are reserved for needle2's haystacks (``registry.NEEDLE_PROTECTED_ROWS``). This module
caches the long docs of a later row window once (CPU, streaming the pinned revision) so 16k/32k presets
can draw more docs without ever touching the needle rows:

    python -m kvt.fineweb_long build [rows250k-2250k]   # resumable / idempotent
    python -m kvt.fineweb_long stats [rows250k-2250k]   # Qwen3 token counts -> sidecar

Files: ``$HF_HOME/kvt-raw/fineweb-long/<name>.jsonl`` (one ``{row, id, text}`` per kept doc; ``row`` is
the absolute FineWeb row index, ``text`` the raw FineWeb text) plus the sidecar ``<name>.json`` (row
range, char threshold, FineWeb pin, doc count, sha256). A doc is kept iff ``len(text.strip()) >=
min_chars``; at >= 2 chars/token (verified on FineWeb, see ``complete_for_tokens``) the pool holds EVERY
doc of the window that can reach ``min_chars // 2`` tokens, so it is complete for any eligibility length
at or above that. Selection (kvt/calibration.py) ranks pool docs by the same deterministic selection
key as the primary window (namespace, dataset name, split, absolute row, id, content hash).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import re
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .data import DatasetExample, build_selection_key, content_sha256
from .registry import FINEWEB, NEEDLE_PROTECTED_ROWS, DatasetPin

MIN_CHARS = 32_768  # 16,384 tokens need >= 32,768 chars at >= 2 chars/token
POOL_ROWS = (NEEDLE_PROTECTED_ROWS[1], NEEDLE_PROTECTED_ROWS[1] + 2_000_000)
DEFAULT_POOL = f"rows{POOL_ROWS[0] // 1000}k-{POOL_ROWS[1] // 1000}k"  # "rows250k-2250k"
CHECKPOINT_ROWS = 25_000


def pool_rows(name: str) -> tuple[int, int]:
    m = re.fullmatch(r"rows(\d+)k-(\d+)k", name)
    if not m:
        raise ValueError(f"extra pool name must look like 'rows250k-2250k', got {name!r}")
    start, end = int(m.group(1)) * 1000, int(m.group(2)) * 1000
    lo, hi = NEEDLE_PROTECTED_ROWS
    if not start < end or start < hi and end > lo:
        raise ValueError(f"pool rows [{start}, {end}) are empty or overlap the needle rows [{lo}, {hi})")
    return start, end


def pool_dir() -> Path:
    root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    return root / "kvt-raw" / "fineweb-long"


def pool_path(name: str) -> Path:
    return pool_dir() / f"{name}.jsonl"


def meta_path(name: str) -> Path:
    return pool_dir() / f"{name}.json"


def _params(name: str, min_chars: int, dataset: DatasetPin = FINEWEB) -> dict[str, Any]:
    start, end = pool_rows(name)
    return {"dataset_id": dataset.dataset_id, "name": dataset.name, "split": dataset.split,
            "revision": dataset.revision, "rows": [start, end], "min_chars": min_chars,
            "complete_for_tokens": min_chars // 2}


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


def build(name: str = DEFAULT_POOL, *, min_chars: int = MIN_CHARS, stream: Any = None,
          log: Any = print) -> dict[str, Any]:
    """Stream the pinned FineWeb rows of ``name`` and keep docs with >= ``min_chars`` chars.

    Idempotent (a complete pool with the same parameters is returned as is) and resumable: the
    partial file is fsynced and its byte length + next row checkpointed every CHECKPOINT_ROWS rows;
    a restart truncates to the checkpoint and resumes streaming at that row.
    """
    params = _params(name, min_chars)
    start, end = params["rows"]
    out, meta = pool_path(name), meta_path(name)
    partial, progress = out.with_name(out.name + ".partial"), out.with_name(f"{name}.progress.json")
    if meta.exists():
        done = json.loads(meta.read_text())
        if done.get("complete") and all(done.get(k) == v for k, v in params.items()) and out.exists():
            log(f"{out} already complete ({done['docs']} docs)")
            return done
    out.parent.mkdir(parents=True, exist_ok=True)
    next_row, offset, docs = start, 0, 0
    if progress.exists() and partial.exists():
        state = json.loads(progress.read_text())
        if all(state.get(k) == v for k, v in params.items()):
            next_row, offset, docs = state["next_row"], state["bytes"], state["docs"]
    if stream is None:
        from datasets import load_dataset  # lazy

        stream = load_dataset(FINEWEB.dataset_id, name=FINEWEB.name, split=FINEWEB.split,
                              revision=FINEWEB.revision, streaming=True)
    log(f"building {out}: rows [{next_row}, {end}) (resumed with {docs} docs)" if next_row > start
        else f"building {out}: rows [{start}, {end}), min_chars={min_chars}")
    t0, row = time.time(), next_row - 1
    with partial.open("ab" if offset else "wb") as f:
        f.truncate(offset)
        f.seek(offset)
        for row, record in enumerate(itertools.islice(stream, next_row, end), start=next_row):
            text = record.get(FINEWEB.text_key)
            if isinstance(text, str) and len(text.strip()) >= min_chars:
                line = {"row": row, "id": record.get(FINEWEB.id_key), "text": text}
                f.write((json.dumps(line, ensure_ascii=False) + "\n").encode("utf-8"))
                docs += 1
            if (row + 1 - start) % CHECKPOINT_ROWS == 0:
                f.flush()
                os.fsync(f.fileno())
                _write_json(progress, params | {"next_row": row + 1, "bytes": f.tell(), "docs": docs})
                rate = (row + 1 - next_row) / max(time.time() - t0, 1e-9)
                log(f"row {row + 1:>9,d}/{end:,d}  docs {docs:,d}  {rate:,.0f} rows/s")
        f.flush()
        os.fsync(f.fileno())
    if row + 1 != end:
        raise RuntimeError(f"FineWeb stream ended at row {row + 1}, expected {end}")
    digest = hashlib.sha256()
    with partial.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            digest.update(chunk)
    os.replace(partial, out)
    done = params | {"complete": True, "docs": docs, "sha256": digest.hexdigest(),
                     "needle_protected_rows": list(NEEDLE_PROTECTED_ROWS)}
    _write_json(meta, done)
    progress.unlink(missing_ok=True)
    log(f"done: {docs} docs -> {out}")
    return done


def load(name: str, dataset: DatasetPin = FINEWEB) -> dict[str, Any]:
    """Sidecar of a COMPLETE pool built from ``dataset``'s pinned revision over ``name``'s rows."""
    path, meta = pool_path(name), meta_path(name)
    if not (path.exists() and meta.exists()):
        raise FileNotFoundError(f"{path} missing: build it first with `python -m kvt.fineweb_long build {name}`")
    info = json.loads(meta.read_text())
    want = {"dataset_id": dataset.dataset_id, "name": dataset.name, "split": dataset.split,
            "revision": dataset.revision, "rows": list(pool_rows(name))}
    bad = {k: (info.get(k), v) for k, v in want.items() if info.get(k) != v}
    if bad or not info.get("complete"):
        raise ValueError(f"extra pool {path} does not match the calibration dataset or is incomplete: {bad}")
    return info


def examples(name: str, *, dataset: DatasetPin = FINEWEB, namespace: str,
             min_tokens: int) -> Iterator[DatasetExample]:
    """Pool docs as DatasetExamples, yielded in the primary window's selection-key order (absolute rows).

    ``min_tokens`` = the spec's eligibility length; it must be >= the pool's ``complete_for_tokens``
    (else the pool would silently miss eligible docs shorter than its char threshold). Two passes keep
    host RAM small: rank every doc by key (keeping only file offsets), then read texts lazily in order.
    """
    info = load(name, dataset)
    if min_tokens < info["complete_for_tokens"]:
        raise ValueError(f"extra pool {name} only holds docs >= {info['min_chars']} chars, complete for "
                         f">= {info['complete_for_tokens']} tokens; eligibility length {min_tokens} is shorter")
    dataset_name = dataset.dataset_id if dataset.name is None else f"{dataset.dataset_id}/{dataset.name}"
    ranked = []
    with pool_path(name).open("rb") as f:
        for offset in iter(f.tell, -1):
            line = f.readline()
            if not line:
                break
            rec = json.loads(line)
            digest = content_sha256(rec["text"].strip())
            example_id = str(rec["id"] if rec.get("id") is not None else rec["row"])
            key = build_selection_key(namespace=namespace, dataset_name=dataset_name, split=dataset.split,
                                      row_index=rec["row"], example_id=example_id, content_hash=digest)
            ranked.append((key, offset, rec["row"], example_id, digest))
        if len(ranked) != info["docs"]:
            raise ValueError(f"extra pool {name}: {len(ranked)} docs on disk, sidecar says {info['docs']}")
        ranked.sort()
        for key, offset, row, example_id, digest in ranked:
            f.seek(offset)
            text = json.loads(f.readline())["text"].strip()
            yield DatasetExample(dataset_name=dataset_name, split=dataset.split, row_index=row,
                                 example_id=example_id, content_hash=digest, selection_key=key, text=text)


def stats(name: str = DEFAULT_POOL, *, lengths: tuple[int, ...] = (16_384, 32_768)) -> dict[str, int]:
    """Count pool docs reaching each Qwen3 token length (all Qwen3 sizes share the tokenizer) -> sidecar."""
    from transformers import AutoTokenizer

    from .registry import resolve

    pin = resolve("1.7B")
    tok = AutoTokenizer.from_pretrained(pin.model_id, revision=pin.revision)
    load(name)
    with pool_path(name).open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    counts = {str(n): 0 for n in lengths}
    for i in range(0, len(rows), 64):
        for ids in tok([r["text"].strip() for r in rows[i:i + 64]], add_special_tokens=False)["input_ids"]:
            for n in lengths:
                counts[str(n)] += len(ids) >= n
    meta = meta_path(name)
    _write_json(meta, json.loads(meta.read_text()) | {"qwen3_docs_reaching_tokens": counts})
    return counts


if __name__ == "__main__":
    cmd, pool = (sys.argv[1:] + ["build"])[0], (sys.argv[2:] + [DEFAULT_POOL])[0]
    print(json.dumps(build(pool, log=lambda m: print(m, flush=True)) if cmd == "build" else stats(pool)),
          flush=True)
    os._exit(0)  # HF streaming leaves non-daemon threads that hang interpreter exit
