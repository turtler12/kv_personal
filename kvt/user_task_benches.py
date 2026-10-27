"""Dynamic ReasonBench registrations for task-adapter SDK datasets.

The SDK materialises ``$HF_HOME/kvt-raw/taskdata/user_<slug>-v1.json`` in the
same format as :mod:`kvt.taskdata`, with an additional ``test`` split.  Merely
importing this module registers train, validation and held-out evaluation
benches, allowing the existing trace generator and mapped inference code to be
used without a second model implementation.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from .artifacts import read_text_robust
from .reason import ReasonBench, ReasonItem, final_part, register


def _root() -> Path:
    hf = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    return hf / "kvt-raw" / "taskdata"


def _normalise(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text)).strip().casefold()


def _extract(text: str) -> str:
    return final_part(text).strip()


def _check(pred: Any, item: ReasonItem) -> bool:
    return _normalise(pred) == _normalise(item.answer)


def _load_record(path: Path) -> dict[str, Any]:
    rec = json.loads(read_text_robust(path))
    if not str(rec.get("bench", "")).startswith("user_"):
        raise ValueError(f"{path}: user task bench must start with 'user_'")
    return rec


def _items(rec: dict[str, Any], split: str) -> list[ReasonItem]:
    docs = {d["doc_id"]: d["context"] for d in rec["docs"]}
    out = []
    for row in rec.get(split, []):
        out.append(ReasonItem(
            id=str(row["id"]),
            context=str(docs[row["doc_id"]]),
            question=str(row["question"]),
            answer=row.get("answer", ""),
            meta={"doc_id": str(row["doc_id"]), "bench": rec["bench"], "split": split},
        ))
    return out


def register_file(path: Path) -> None:
    rec = _load_record(path)
    bench = str(rec["bench"])
    thinking = bool(rec.get("thinking", False))
    max_new = int(rec.get("max_new", 1024))
    for split in ("train", "val"):
        name = f"{bench}_task_{split}"
        register(ReasonBench(name=name, load=lambda r=rec, s=split: _items(r, s), extract=_extract, check=_check,
                             max_new=max_new, thinking=thinking,
                             note=f"task-adapter SDK {split} split from {path}"))
    register(ReasonBench(name=f"{bench}_eval", load=lambda r=rec: _items(r, "test"), extract=_extract, check=_check,
                         max_new=max_new, thinking=thinking,
                         note=f"task-adapter SDK held-out split from {path}"))


def register_all() -> None:
    root = _root()
    if not root.exists():
        return
    for path in sorted(root.glob("user_*-v1.json")):
        register_file(path)


register_all()
