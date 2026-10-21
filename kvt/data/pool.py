"""Stage-1 generic pools, one build per tokenizer: ``python -m kvt.data.pool build <pin>``.

The build rule lives in ONE place, ``configs/pools/generic-mix-v1.toml`` (:class:`PoolRule`; docs/DATA.md "Stage 1
docs" explains it): which units, how they are packed into docs, the file order and ids, and which tokenizer counts
each build (``builds``: pool pin -> model). This module only applies it:

* **Units** = the candidate-units pin (``rule.units``, ``units.jsonl``, made once by :func:`pin_units`): every
  candidate unit (a code file, a MeetingBank meeting, a FineWeb-long doc, a puzzle row, an AM-Qwen3 chat) of the POOL
  side of the generic-v1 split, after the original builder's filters and decontamination, in its fixed candidate
  order, per source key. Tokenizer-free: the same units feed every build. Its provenance names the pinned HF sources,
  the side split, the order, the filters and the decontamination.
* **Pack** (:func:`pack`, :func:`family_docs`) and **order + ids** (:func:`pool_rows`, :func:`grind_id`) as the rule
  file says. Only the token counts, and so the cut points (doc texts and ids), differ between tokenizers.

The self-study side of the split (``generic-selfstudy-v1``, stage 2) is a separate pin; nothing here builds it.
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kvt import paths
from kvt.data.sources import read_pin, selection_key
from kvt.store.atomic import read_bytes, read_json, sha256_bytes, write_bytes_atomic, write_json_atomic

__all__ = ["PoolRule", "Unit", "build", "encode_rows", "load_rule", "pack", "pin_units", "pool_rows"]

Count = Callable[[str], int]


@dataclass(frozen=True)
class PoolRule:
    """``configs/pools/<name>.toml`` (field meanings: that file) + the globals selection namespace."""

    units: str
    families: tuple[str, ...]
    sources: Mapping[str, tuple[str, ...]]
    docs_per_family: int
    doc_tokens: int
    joiner: str
    max_chars: int
    selection: Mapping[str, str]          # namespace, dataset_name, split
    builds: Mapping[str, str]             # pool pin -> model name

    def key(self, row: int, example_id: str, text: str) -> str:
        return selection_key(row=row, example_id=example_id, text=text.strip(), **self.selection)

    def provenance(self) -> dict[str, Any]:
        return {"selection": dict(self.selection), "doc_tokens": self.doc_tokens, "joiner": self.joiner,
                "max_chars": self.max_chars, "families": list(self.families), "docs_per_family": self.docs_per_family,
                "sources": {k: list(v) for k, v in self.sources.items()},
                "interleave": "row i = family families[i % n_families]; its id nonce puts its selection key in the "
                              "i-th of n equal key ranges"}


def load_rule(name: str = "generic-mix-v1", *, root: Path | None = None) -> PoolRule:
    """The pool rule ``<root or configs>/pools/<name>.toml`` (namespace: globals ``docs.namespace``)."""
    from kvt.config.load import load_globals, read_toml

    d = read_toml((root or paths.configs_dir()) / "pools" / f"{name}.toml")
    sel = dict(d["selection"])  # type: ignore[call-overload]
    if set(sel) != {"dataset_name", "split"}:
        raise ValueError(f"pools/{name}.toml: selection must be {{dataset_name, split}}")
    fams = tuple(d["families"])  # type: ignore[arg-type]
    srcs = {str(k): tuple(v) for k, v in d["sources"].items()}  # type: ignore[union-attr]
    if set(srcs) != set(fams):
        raise ValueError(f"pools/{name}.toml: sources must name every family exactly")
    return PoolRule(units=str(d["units"]), families=fams, sources=srcs, docs_per_family=int(d["docs_per_family"]),
                    doc_tokens=int(d["doc_tokens"]), joiner=str(d["joiner"]), max_chars=int(d["max_chars"]),
                    selection={"namespace": load_globals(root=root).docs.namespace, **sel},
                    builds=dict(d["builds"]))  # type: ignore[arg-type]


@dataclass(frozen=True)
class Unit:
    """One candidate unit of the units pin."""

    key: str          # source key (web, code, dialogue, openthoughts, kk, fld, chat)
    uid: str          # "<source>:<native id>"
    source: str       # the doc's source label (github-code-clean, meetingbank, fineweb, ...)
    text: str
    license: str | None = None


# ------------------------------------------------------------------------------------------------- packing
def truncate(text: str, max_chars: int) -> str:
    """``text`` cut at the last space before ``max_chars`` (or at ``max_chars`` when that space is in the first half)."""
    if len(text) <= max_chars:
        return text
    cut = text.rfind(" ", 0, max_chars)
    return text[: cut if cut > max_chars // 2 else max_chars]


def pack(units: Sequence[Unit], count: Count, n_docs: int, rule: PoolRule) -> list[dict[str, Any]]:
    """Up to ``n_docs`` docs of consecutive ``units`` (the rule file); ``count`` = the tokenizer's count of a text."""
    target = rule.doc_tokens
    docs: list[dict[str, Any]] = []
    i = 0
    memo: dict[str, int] = {}
    while len(docs) < n_docs and i < len(units):
        parts: list[Unit] = []
        est = 0
        while i < len(units):
            u = units[i]
            parts.append(u)
            if u.uid not in memo:
                memo[u.uid] = count(u.text.strip())
            est += memo[u.uid]
            i += 1
            if est >= target:
                text = rule.joiner.join(p.text for p in parts).strip()
                n = count(text)
                if n >= target:
                    break
        else:
            text = rule.joiner.join(p.text for p in parts).strip()
            n = count(text)
            if n < target:
                break
        if len(text) > rule.max_chars:
            cut = truncate(text, rule.max_chars).strip()
            m = count(cut)
            if m >= target:
                text, n = cut, m
        docs.append({"text": text, "n_tokens": n, "parts": [p.uid for p in parts], "source": parts[0].source})
    return docs


def family_docs(units: Mapping[str, Sequence[Unit]], count: Count, rule: PoolRule) -> dict[str, list[dict[str, Any]]]:
    """``rule.docs_per_family`` docs of every family (several sources: rotating); raises when a family falls short."""
    out = {}
    for fam in rule.families:
        per_src = {s: pack(units.get(s, ()), count, rule.docs_per_family, rule) for s in rule.sources[fam]}
        docs: list[dict[str, Any]] = []
        for s in itertools.cycle(rule.sources[fam]):
            if len(docs) == rule.docs_per_family or not any(per_src.values()):
                break
            if per_src[s]:
                docs.append(per_src[s].pop(0))
        if len(docs) < rule.docs_per_family:
            raise RuntimeError(f"pool: only {len(docs)} {fam} docs reach {rule.doc_tokens} tokens "
                               f"({rule.docs_per_family} needed)")
        out[fam] = [d | {"family": fam} for d in docs]
    return out


def grind_id(base: str, slot: int, n_slots: int, text: str, rule: PoolRule) -> str:
    """``base~<nonce>``, the first nonce whose selection key lies in the ``slot``-th of ``n_slots`` key ranges."""
    lo, hi = slot * (1 << 256) // n_slots, (slot + 1) * (1 << 256) // n_slots
    for nonce in itertools.count():
        rid = f"{base}~{nonce}"
        if lo <= int(rule.key(slot, rid, text), 16) < hi:
            return rid
    raise AssertionError


def pool_rows(units: Mapping[str, Sequence[Unit]], count: Count, rule: PoolRule) -> list[dict[str, Any]]:
    """The pool rows in file order (``row``, ``id``, ``family``, ``source``, ``n_tokens``, ``parts``, ``text``)."""
    fam = family_docs(units, count, rule)
    n = rule.docs_per_family * len(rule.families)
    pos: Counter[str] = Counter()
    rows = []
    for slot in range(n):
        f = rule.families[slot % len(rule.families)]
        d = fam[f][pos[f]]
        rows.append({"row": slot, "id": grind_id(f"{f}-{pos[f]:02d}", slot, n, d["text"], rule), "family": f,
                     "source": d["source"], "n_tokens": d["n_tokens"], "parts": d["parts"], "text": d["text"]})
        pos[f] += 1
    keys = [rule.key(r["row"], r["id"], r["text"]) for r in rows]
    if keys != sorted(keys):
        raise AssertionError("pool: selection keys are not in file order")
    return rows


def encode_rows(rows: Sequence[Mapping[str, Any]]) -> bytes:
    """JSONL bytes of the rows (the original generic-mix-v1 serialisation)."""
    return "".join(json.dumps(dict(r), ensure_ascii=False) + "\n" for r in rows).encode("utf-8")


# ------------------------------------------------------------------------------------------------- pins
def read_units(pin: str) -> tuple[str, dict[str, list[Unit]]]:
    """(units file sha256, units per source key in their fixed order)."""
    _man, sha, rows = read_pin(pin)
    out: dict[str, list[Unit]] = {}
    for r in rows:
        out.setdefault(r["key"], []).append(Unit(key=r["key"], uid=r["uid"], source=r["source"], text=r["text"],
                                                 license=r.get("license")))
    return sha, out


def _write_pin(pin: str, file: str, payload: bytes, provenance: Mapping[str, Any], source: str) -> Path:
    base = paths.hot(paths.data_rel(pin))
    write_bytes_atomic(base / file, payload)
    write_json_atomic(base / "MANIFEST.json", {
        "pin": pin, "files": [{"path": file, "size": len(payload), "sha256": sha256_bytes(payload)}],
        "source": source, "provenance": dict(provenance)})
    return base


def pin_units(export_dir: Path, rule: PoolRule) -> Path:
    """Pin the original builder's exported pool-side units (``units.jsonl`` + ``export.json`` written by
    ``scratchpads/cleanup/pool/old_units_export.py``) as ``data/<rule.units>/`` on hot disk."""
    payload = bytes(read_bytes(export_dir / "units.jsonl"))
    meta = read_json(export_dir / "export.json")
    assert isinstance(meta, dict)
    if sha256_bytes(payload) != meta["units_sha256"] or not meta["old_build_equals_v1"]:
        raise ValueError(f"{export_dir}: units sha differs from export.json, or the original rebuild != v1")
    p = meta["params"]
    prov = {"builder": p["builder"], **{k: p[k] for k in ("pins", "web", "chat", "candidates", "permissive", "strict",
                                                         "refined")},
            "side": "pool: sha256('generic-v1\\0side\\0' + group)[:8] % 10 == 0 (group = repo / meeting / unit id)",
            "order": "per source: sha256('generic-v1\\0order\\0' + uid) order (code: repos in that order of the repo "
                     "name, a repo's files contiguous in path order); web: the first 3000 candidates",
            **{k: meta[k] for k in ("web_excluded_rows", "decontam", "dropped", "per_key")},
            "rebuilt_original_sha256": meta["old_build_sha256"]}
    return _write_pin(rule.units, "units.jsonl", payload, prov,
                      f"{p['builder']} (fetch + scan + the pool side) of the legacy tree, exported by "
                      "scratchpads/cleanup/pool/old_units_export.py")


def build(pin: str, tok: Any, tokenizer: Mapping[str, str], rule: PoolRule) -> dict[str, Any]:
    """Build pool ``pin`` with ``tok`` from the units pin and write ``data/<pin>/`` on hot disk; returns its stats.
    ``tokenizer`` = ``{"model", "id", "fingerprint"}`` (recorded)."""
    from kvt.models.chat import encode

    units_sha, units = read_units(rule.units)
    rows = pool_rows(units, lambda t: len(encode(tok, t)), rule)
    payload = encode_rows(rows)
    lic = {u.uid: u.license for us in units.values() for u in us}

    def of(f: str) -> list[dict[str, Any]]:
        return [r for r in rows if r["family"] == f]

    stats = {f: {"docs": len(of(f)), "units": sum(len(r["parts"]) for r in of(f)),
                 "tokens_min_max": [min(r["n_tokens"] for r in of(f)), max(r["n_tokens"] for r in of(f))],
                 "sources": dict(Counter(r["source"] for r in of(f)))} for f in rule.families}
    prov = {**rule.provenance(), "units": {"pin": rule.units, "sha256": units_sha},
            "count_tokenizer": dict(tokenizer), "strata": stats,
            "licenses": dict(Counter(lic[p] for r in rows for p in r["parts"] if lic[p] is not None))}
    _write_pin(pin, f"{pin}.jsonl", payload, prov, f"kvt.data.pool build {pin} (tokenizer {tokenizer['model']})")
    return {"pin": pin, "sha256": sha256_bytes(payload), "strata": stats}


def main(argv: Sequence[str] | None = None) -> int:
    rule = load_rule()
    ap = argparse.ArgumentParser(prog="python -m kvt.data.pool", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("pin-units", help="pin the original builder's exported pool-side units")
    u.add_argument("export_dir", type=Path)
    b = sub.add_parser("build", help="build one pool pin of the rule's builds with its tokenizer")
    b.add_argument("pin", choices=sorted(rule.builds))
    b.add_argument("--cache-dir", type=Path, required=True, help="HF hub cache holding the tokenizer files")
    a = ap.parse_args(argv)
    if a.cmd == "pin-units":
        print(pin_units(a.export_dir, rule))
        return 0
    from kvt.config.load import load_model
    from kvt.models.registry import load_tokenizer, tokenizer_fingerprint

    spec = load_model(rule.builds[a.pin])
    tok = load_tokenizer(spec, cache_dir=a.cache_dir)
    out = build(a.pin, tok, {"model": spec.name, "id": f"{spec.tokenizer_id}@{spec.tokenizer_revision}",
                             "fingerprint": tokenizer_fingerprint(tok)}, rule)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
