#!/usr/bin/env python3
"""Materialize exact item IDs and rendered prompt hashes from restored immutable data pins."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kvt.config.load import load_evals, load_globals
from kvt.evals.benches import bench

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "manifest.json"
OUT = HERE / "item-lock.json"


def digest(item) -> str:
    history = [{"role": m.role, "content": m.content} for m in item.history]
    body = {"context": item.context, "question": item.question, "options": list(item.options), "history": history}
    raw = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def main() -> None:
    manifest = json.loads(MANIFEST.read_text())
    registry, rules = load_evals(), load_globals()
    locked = {}
    for name, source in manifest["datasets"].items():
        eval_id = name + "@off"
        spec = registry.evals[eval_id]
        items = list(bench(spec.bench).items("eval", prompt=spec.prompt, rules=rules))[: int(source["n"])]
        if len(items) != int(source["n"]):
            raise RuntimeError(f"{eval_id}: got {len(items)} items, expected {source['n']}")
        rows = [{"id": x.id, "prompt_sha256": digest(x), "doc": x.doc} for x in items]
        locked[eval_id] = {
            "n": len(rows),
            "items_sha256": hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
            "items": rows,
        }
    payload = {"schema_version": 1, "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(), "evals": locked}
    OUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(OUT)


if __name__ == "__main__":
    main()
