"""Needle-in-a-haystack retrieval at controlled context lengths (synthetic, built like an external set).

Question: does A->B KV transfer degrade as the mapped context grows? Everything except the context
length is held fixed. Each of `VARIATIONS` variations draws a random noun (e.g. ALBATROSS) and a
random digit 0-9 and gets its own FineWeb-Edu haystack; for every length L in `LENGTHS` the first
~L tokens of that haystack are taken and the needle

    The special number associated with ALBATROSS is 3.

is inserted at ~50% depth (token midpoint snapped to the nearest sentence end). The row is split
like QuALITY: the CONTEXT is the haystack (model A prefills it in A->B(ctx)), the TAIL is the
question that model B answers on the mapped cache:

    Question: What is the special number associated with ALBATROSS?
    Answer: <digit>

Scoring is the usual per-option continuation NLL / argmin over the 10 digits (chance 0.1). The tail
ends with the space and the options are the bare digits: Qwen3 tokenizes ": 3" as [':', ' ', '3'],
so each option is ONE token in its natural tokenization (a " 3" option would be [' ', '3'] -- two
tokens whose first is shared by every option).

Haystack text: pinned FineWeb-Edu sample-10BT, streamed from row 10,000 on -- disjoint from the
mapper's calibration + held-out selection docs, which only ever scan the first 10,000 rows
(`CalibrationSpec.scan_limit`). Each variation consumes its own consecutive block of documents.

One benchmark per length: `needle_1k` ... `needle_32k` (10 rows each). The dataset is built once
(CPU: tokenizer + FineWeb stream) into $HF_HOME/kvt-raw/needle/v1/needle.json and loaded from there;
build it explicitly with `python -m kvt.benchmarks.needle` (prints every row) before a multi-GPU
run so shard workers never build concurrently.
"""

from __future__ import annotations

import json
import os
import random
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from .spec import mc_benchmark, register

VERSION = "v1"
VARIATIONS = 10
LENGTHS = (1024, 2048, 4096, 8192, 16384, 32768)
SKIP_ROWS = 10_000  # FineWeb rows reserved for calibration/selection (CalibrationSpec.scan_limit)
NEEDLE = " The special number associated with {noun} is {digit}."
QUESTION = "Question: What is the special number associated with {noun}?\nAnswer: "
SEPARATOR = "\n\n"
NOUNS = (
    "ALBATROSS", "ANCHOR", "ANVIL", "APRICOT", "AVALANCHE", "BADGER", "BAGPIPE", "BALLOON", "BAMBOO",
    "BANJO", "BARREL", "BEACON", "BISCUIT", "BLIZZARD", "BOOMERANG", "BUFFALO", "CACTUS", "CANOE",
    "CARAVAN", "CATHEDRAL", "CHAMELEON", "CHANDELIER", "CHESTNUT", "CINNAMON", "COMET", "COMPASS",
    "CORAL", "CROCODILE", "CRYSTAL", "CYMBAL", "DAFFODIL", "DOLPHIN", "DRAGONFLY", "DRUMSTICK",
    "EMERALD", "FALCON", "FERRET", "FIDDLE", "FLAMINGO", "FOSSIL", "GALLEON", "GARGOYLE", "GAZELLE",
    "GLACIER", "GONDOLA", "GRANITE", "HAMMOCK", "HARPOON", "HEDGEHOG", "HURRICANE", "IGLOO",
    "JAGUAR", "JELLYFISH", "KANGAROO", "KETTLE", "LANTERN", "LIGHTHOUSE", "LOBSTER", "MAGNOLIA",
    "MARMALADE", "MEADOW", "MONSOON", "MOSAIC", "NECTARINE", "NUTMEG", "OCTOPUS", "ORCHID", "OSTRICH",
    "PADDLE", "PANTHER", "PARACHUTE", "PELICAN", "PENGUIN", "PEPPERMINT", "PINECONE", "PORCUPINE",
    "PRETZEL", "PYRAMID", "QUARTZ", "RACCOON", "REINDEER", "SADDLE", "SAPPHIRE", "SCARECROW",
    "SEAHORSE", "SKYSCRAPER", "SNOWFLAKE", "SPARROW", "SQUIRREL", "SUNFLOWER", "TAMBOURINE",
    "TELESCOPE", "THUNDERBOLT", "TORTOISE", "TRUMPET", "TULIP", "UMBRELLA", "VOLCANO", "WALRUS",
    "WINDMILL", "ZEPPELIN",
)


def _variation(index: int, used: set[str]) -> tuple[str, int]:
    rng = random.Random(f"needle-{VERSION}-{index}")
    noun = rng.choice([n for n in NOUNS if n not in used])
    return noun, rng.randrange(10)


def _insert_needle(text: str, mid: int, needle: str) -> int:
    """Char offset to insert `needle` at: just after the sentence end ('. ') nearest `mid` within
    +-10% of the text, else the nearest space, else `mid`."""

    window = max(1, len(text) // 10)
    best = None
    for marker, shift in ((". ", 1), (" ", 0)):
        lo, hi = max(0, mid - window), min(len(text), mid + window)
        hits = []
        start = lo
        while (pos := text.find(marker, start, hi)) != -1:
            hits.append(pos + shift)
            start = pos + 1
        if hits:
            best = min(hits, key=lambda p: abs(p - mid))
            break
    return mid if best is None else best


def build_rows(texts: Iterator[str], tokenizer: Any, *, variations: int = VARIATIONS,
               lengths: Sequence[int] = LENGTHS) -> list[dict[str, Any]]:
    """Deterministic rows from a document stream (`texts`) and the shared Qwen3 tokenizer."""

    def ntok(s: str) -> int:
        return len(tokenizer.encode(s, add_special_tokens=False))

    rows, used = [], set()
    for v in range(variations):
        noun, digit = _variation(v, used)
        used.add(noun)
        needle = NEEDLE.format(noun=noun, digit=digit)
        target = int(max(lengths) * 1.05) + 256
        pieces, total = [], 0
        while total < target:
            doc = next(texts).strip()
            if doc:
                pieces.append(doc)
                total += ntok(doc + SEPARATOR)
        hay_ids = tokenizer.encode(SEPARATOR.join(pieces), add_special_tokens=False)
        for length in lengths:
            body = hay_ids[: length - ntok(needle) - ntok(SEPARATOR)]
            text = tokenizer.decode(body)
            at = _insert_needle(text, len(tokenizer.decode(body[: len(body) // 2])), needle)
            context = text[:at] + needle + text[at:] + SEPARATOR
            tokens = ntok(context)
            rows.append({
                "id": f"needle-{VERSION}-{length}-{v}", "variation": v, "length": length,
                "noun": noun, "digit": digit, "context": context,
                "question": QUESTION.format(noun=noun), "tokens": tokens,
                "depth": round(ntok(text[:at]) / tokens, 4),
            })
    return rows


def _path() -> Path:
    root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    return root / "kvt-raw" / "needle" / VERSION / "needle.json"


def build(path: Path | None = None) -> list[dict[str, Any]]:
    """Build the real dataset (FineWeb-Edu stream from row SKIP_ROWS + Qwen3 tokenizer) and save it."""

    import itertools

    from datasets import load_dataset  # lazy
    from transformers import AutoTokenizer

    from ..artifacts import write_json_atomic
    from ..registry import FINEWEB, resolve

    pin = resolve("4B")  # one tokenizer for the whole Qwen3 family
    tokenizer = AutoTokenizer.from_pretrained(pin.model_id, revision=pin.revision)
    stream = load_dataset(FINEWEB.dataset_id, name=FINEWEB.name, split=FINEWEB.split,
                          revision=FINEWEB.revision, streaming=True)
    texts = (r[FINEWEB.text_key] for r in itertools.islice(stream, SKIP_ROWS, None))
    rows = build_rows(texts, tokenizer)
    write_json_atomic(path or _path(), {"version": VERSION, "fineweb_revision": FINEWEB.revision,
                                        "skip_rows": SKIP_ROWS, "rows": rows})
    return rows


def _records(length: int) -> list[dict[str, Any]]:
    path = _path()
    rows = json.loads(path.read_text())["rows"] if path.exists() else build(path)
    return [r for r in rows if r["length"] == length]


for _length in LENGTHS:
    register(mc_benchmark(
        f"needle_{_length // 1024}k",
        dataset_id=f"kvt/needle-{VERSION}",
        revision=VERSION,
        split="test",
        question_key="question",
        id_key="id",
        choices=lambda m: [str(d) for d in range(10)],  # bare digits: single natural tokens (see doc)
        label="digit",
        context=lambda m: m["context"],
        tail=lambda m: m["question"],
        load_records=lambda length=_length: _records(length),
        metadata_keys=("context", "question", "noun", "digit", "length", "tokens", "depth", "variation"),
        num_choices=10,
        examples=VARIATIONS,
    ))


if __name__ == "__main__":
    for row in build():
        print(f"{row['id']:22s} noun={row['noun']:12s} digit={row['digit']} tokens={row['tokens']:6d} "
              f"depth={row['depth']:.3f}")
