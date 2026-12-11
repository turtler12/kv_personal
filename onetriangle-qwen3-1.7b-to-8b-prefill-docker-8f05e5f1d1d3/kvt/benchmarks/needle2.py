"""Needle-in-a-haystack v2: same construction as `needle` (v1) with more statistical power.

Why v2 (1006 sweep): v1 has 10 rows/length, all at ~50% depth, so 1k/8k sit at ceiling and a 32k
difference must exceed ~0.6 to be detectable -- too noisy to pick docs/rank. v2 changes only:
- 60 variations per length: variations 0-39 are the SCREENING split (`needle2s_<L>k`, used to pick
  configurations) and 40-59 a frozen CONFIRMATION split (`needle2c_<L>k`, only scored once a
  configuration is chosen -- guards against selection-on-test);
- needle depth cycles 10% / 50% / 90% across variations (variation v -> DEPTHS[v % 3]);
- haystack text streamed from FineWeb-Edu row 200,000 on, past every calibration / distillation scan
  window (fineweb_at(L) scans up to (L/1024)*10,000 rows; v1's 10,000-row offset overlapped the
  fineweb-4k/8k calibration scans).
Needle sentence, question, tokenization, sentence-end snapping, scoring (per-option NLL over the 10
bare digits, chance 0.1) and the context/tail split are identical to v1. Build once (CPU) with
`python -m kvt.benchmarks.needle2` into $HF_HOME/kvt-raw/needle/v2/needle.json.
"""

from __future__ import annotations

import json
import os
import random
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .needle import LENGTHS, NEEDLE, NOUNS, QUESTION, SEPARATOR, _insert_needle
from .spec import mc_benchmark, register

VERSION = "v2"
VARIATIONS = 60
N_SCREEN = 40
DEPTHS = (0.1, 0.5, 0.9)
SKIP_ROWS = 200_000


def _variation(index: int, used: set[str]) -> tuple[str, int]:
    rng = random.Random(f"needle-{VERSION}-{index}")
    noun = rng.choice([n for n in NOUNS if n not in used])
    return noun, rng.randrange(10)


def build_rows(texts: Iterator[str], tokenizer: Any) -> list[dict[str, Any]]:
    def ntok(s: str) -> int:
        return len(tokenizer.encode(s, add_special_tokens=False))

    rows, used = [], set()
    for v in range(VARIATIONS):
        noun, digit = _variation(v, used)
        used.add(noun)
        depth = DEPTHS[v % len(DEPTHS)]
        needle = NEEDLE.format(noun=noun, digit=digit)
        target = int(max(LENGTHS) * 1.05) + 256
        pieces, total = [], 0
        while total < target:
            doc = next(texts).strip()
            if doc:
                pieces.append(doc)
                total += ntok(doc + SEPARATOR)
        hay_ids = tokenizer.encode(SEPARATOR.join(pieces), add_special_tokens=False)
        for length in LENGTHS:
            body = hay_ids[: length - ntok(needle) - ntok(SEPARATOR)]
            text = tokenizer.decode(body)
            at = _insert_needle(text, len(tokenizer.decode(body[: int(len(body) * depth)])), needle)
            context = text[:at] + needle + text[at:] + SEPARATOR
            tokens = ntok(context)
            rows.append({
                "id": f"needle-{VERSION}-{length}-{v}", "variation": v, "length": length,
                "split": "screen" if v < N_SCREEN else "confirm", "target_depth": depth,
                "noun": noun, "digit": digit, "context": context,
                "question": QUESTION.format(noun=noun), "tokens": tokens,
                "depth": round(ntok(text[:at]) / tokens, 4),
            })
    return rows


def _path() -> Path:
    root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    return root / "kvt-raw" / "needle" / VERSION / "needle.json"


def build(path: Path | None = None) -> list[dict[str, Any]]:
    import itertools

    from datasets import load_dataset  # lazy
    from transformers import AutoTokenizer

    from ..artifacts import write_json_atomic
    from ..registry import FINEWEB, resolve

    pin = resolve("4B")
    tokenizer = AutoTokenizer.from_pretrained(pin.model_id, revision=pin.revision)
    stream = load_dataset(FINEWEB.dataset_id, name=FINEWEB.name, split=FINEWEB.split,
                          revision=FINEWEB.revision, streaming=True)
    texts = (r[FINEWEB.text_key] for r in itertools.islice(stream, SKIP_ROWS, None))
    rows = build_rows(texts, tokenizer)
    write_json_atomic(path or _path(), {"version": VERSION, "fineweb_revision": FINEWEB.revision,
                                        "skip_rows": SKIP_ROWS, "rows": rows})
    return rows


def _records(length: int, split: str) -> list[dict[str, Any]]:
    path = _path()
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: build it first with `python -m kvt.benchmarks.needle2`")
    rows = json.loads(path.read_text())["rows"]
    return [r for r in rows if r["length"] == length and r["split"] == split]


for _length in LENGTHS:
    for _split, _tag, _n in (("screen", "s", N_SCREEN), ("confirm", "c", VARIATIONS - N_SCREEN)):
        register(mc_benchmark(
            f"needle2{_tag}_{_length // 1024}k",
            dataset_id=f"kvt/needle-{VERSION}{_tag}",
            revision=VERSION,
            split="test",
            question_key="question",
            id_key="id",
            choices=lambda m: [str(d) for d in range(10)],
            label="digit",
            context=lambda m: m["context"],
            tail=lambda m: m["question"],
            load_records=lambda length=_length, split=_split: _records(length, split),
            metadata_keys=("context", "question", "noun", "digit", "length", "tokens", "depth",
                           "target_depth", "variation", "split"),
            num_choices=10,
            examples=_n,
        ))


if __name__ == "__main__":
    for row in build():
        print(f"{row['id']:24s} {row['split']:7s} noun={row['noun']:12s} digit={row['digit']} "
              f"tokens={row['tokens']:6d} depth={row['depth']:.3f} (target {row['target_depth']})", flush=True)
    os._exit(0)  # HF streaming leaves non-daemon threads that hang interpreter exit (seen with v1)
