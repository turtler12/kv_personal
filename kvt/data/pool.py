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
    retrieval: Mapping[str, Any] | None = None   # the synthetic 'retrieval' family (generic-mix-v1-retr.toml)

    def key(self, row: int, example_id: str, text: str) -> str:
        return selection_key(row=row, example_id=example_id, text=text.strip(), **self.selection)

    def provenance(self) -> dict[str, Any]:
        return {"selection": dict(self.selection), "doc_tokens": self.doc_tokens, "joiner": self.joiner,
                "max_chars": self.max_chars, "families": list(self.families), "docs_per_family": self.docs_per_family,
                "sources": {k: list(v) for k, v in self.sources.items()},
                "interleave": "row i = family families[i % n_families]; its id nonce puts its selection key in the "
                              "i-th of n equal key ranges",
                **({} if self.retrieval is None else {"retrieval": dict(self.retrieval)})}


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
                    builds=dict(d["builds"]),  # type: ignore[arg-type]
                    retrieval=dict(d["retrieval"]) if "retrieval" in d else None)  # type: ignore[call-overload]


def load_rules(*, root: Path | None = None) -> dict[str, PoolRule]:
    """Every pool rule ``configs/pools/*.toml`` by name."""
    d = (root or paths.configs_dir()) / "pools"
    return {p.stem: load_rule(p.stem, root=root) for p in sorted(d.glob("*.toml"))}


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
        if rule.retrieval is not None and fam == RETR_FAMILY:
            out[fam] = [d | {"family": fam} for d in retrieval_docs(units.get(RETR_FAMILY, ()), count, rule)]
            continue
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


RETR_FAMILY = "retrieval"
HAYSTACK_FAMILIES = ("web", RETR_FAMILY, "copy")   # prompt-set families whose row unit is a FineWeb-long doc


def retrieval_docs(haystacks: Sequence[Unit], count: Count, rule: PoolRule) -> list[dict[str, Any]]:
    """``rule.docs_per_family`` synthetic retrieval docs (``[retrieval]`` table of the rule; kvt/data/retrieval_gen.py):
    doc j = ONE haystack (the first unused of ``haystacks``, given in salted order, whose head reaches the need) with
    the records of fact groups of every subtype inserted densely -- one record per D tokens, D = U[density] drawn per
    doc -- the haystack head sized so the whole doc reaches ``doc_tokens`` (+ ``margin``) tokens of ``count``. Each doc
    dict carries ``facts`` (the records, offsets, groups; the sidecar)."""
    import hashlib
    import random

    from kvt.data import retrieval_gen as RG

    r = rule.retrieval
    assert r is not None
    lo, hi = (int(x) for x in r["density_tokens_per_record"])
    target, margin = rule.doc_tokens, int(r["margin"])

    docs: list[dict[str, Any]] = []
    used: set[str] = set()
    it = iter(haystacks)
    for j in range(rule.docs_per_family):
        rng = random.Random(int(hashlib.sha256("\0".join((r["salt"], "pool", str(j))).encode()).hexdigest(), 16))
        dens = rng.randrange(lo, hi + 1)
        recs, fracs, groups = RG.dense_records(rng, max(1, target // dens))
        rec_tok = count("\n".join(recs)) + 2 * len(recs)
        need = target + margin - rec_tok
        text = ""
        for u in it:   # the first unused haystack whose head covers the need (+ 1,024 tokens of headroom)
            if u.uid in used:
                continue
            head = u.text[: 8 * (need + 2048)]
            if count(head) < need + 1024:
                continue
            n_hay = need
            for _ in range(20):
                hay = _head_tokens(head, n_hay, count)
                text, offs = RG.insert_records(hay, recs, fracs)
                text = text.strip()
                n = count(text)
                if n >= target:
                    break
                n_hay += target - n + 16
            if n >= target:
                used.add(u.uid)
                break
        else:
            raise RuntimeError(f"pool retrieval doc {j}: no haystack reaches {target} tokens with its records")
        if any(text.count(x) != 1 for x in recs):
            raise AssertionError(f"pool retrieval doc {j}: a record is missing or repeated")
        docs.append({"text": text, "n_tokens": n, "parts": [u.uid], "source": "fineweb+synthetic",
                     "facts": {"haystack": u.uid, "density_tokens_per_record": dens, "records": len(recs),
                               "groups": groups, "offsets": [text.index(x) for x in recs]}})
    return docs


def _head_tokens(text: str, n: int, count: Count) -> str:
    """The longest prefix of ``text`` ending at a line end (else a sentence end) whose count is <= ``n`` -- found by
    bisection on characters (``count`` is the only tokenizer access here)."""
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if count(text[:mid]) <= n:
            lo = mid
        else:
            hi = mid - 1
    cut = text[:lo]
    for sep in ("\n", ". "):
        k = cut.rfind(sep)
        if k >= len(cut) // 2:
            return cut[: k + len(sep)].rstrip()
    return cut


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
                     "source": d["source"], "n_tokens": d["n_tokens"], "parts": d["parts"], "text": d["text"],
                     **({"facts": d["facts"]} if "facts" in d else {})})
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


def _write_pin(pin: str, file: str, payload: bytes, provenance: Mapping[str, Any], source: str,
               extra: Mapping[str, bytes] | None = None) -> Path:
    base = paths.hot(paths.data_rel(pin))
    write_bytes_atomic(base / file, payload)
    for name, data in (extra or {}).items():
        write_bytes_atomic(base / name, data)
    write_json_atomic(base / "MANIFEST.json", {
        "pin": pin, "files": [{"path": file, "size": len(payload), "sha256": sha256_bytes(payload)}]
        + [{"path": k, "size": len(v), "sha256": sha256_bytes(v)} for k, v in (extra or {}).items()],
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
    retr_prov: dict[str, Any] = {}
    if rule.retrieval is not None:
        units[RETR_FAMILY], retr_prov = haystack_units(rule)
    rows = pool_rows(units, lambda t: len(encode(tok, t)), rule)
    facts = [{"id": r["id"], "row": r["row"], **r.pop("facts")} for r in rows if "facts" in r]
    payload = encode_rows(rows)
    lic = {u.uid: u.license for us in units.values() for u in us}

    def of(f: str) -> list[dict[str, Any]]:
        return [r for r in rows if r["family"] == f]

    stats = {f: {"docs": len(of(f)), "units": sum(len(r["parts"]) for r in of(f)),
                 "tokens_min_max": [min(r["n_tokens"] for r in of(f)), max(r["n_tokens"] for r in of(f))],
                 "sources": dict(Counter(r["source"] for r in of(f)))} for f in rule.families}
    if rule.retrieval is not None:   # (generic-mix-v1's manifest stays as it was built)
        for f in rule.families:
            stats[f]["tokens_total"] = sum(r["n_tokens"] for r in of(f))
    prov = {**rule.provenance(), "units": {"pin": rule.units, "sha256": units_sha},
            "count_tokenizer": dict(tokenizer), "strata": stats,
            "licenses": dict(Counter(lic[p] for r in rows for p in r["parts"] if lic.get(p) is not None))}
    extra = None
    if rule.retrieval is not None:
        prov["retrieval_build"] = {**retr_prov, "records_per_doc_min_max": [min(x["records"] for x in facts),
                                                                             max(x["records"] for x in facts)],
                                   "density_min_max": [min(x["density_tokens_per_record"] for x in facts),
                                                       max(x["density_tokens_per_record"] for x in facts)],
                                   "sidecar": "retrieval_docs.json: per retrieval doc id, row, haystack, density, "
                                              "records, fact groups (subtype, would-be question / answer), offsets"}
        extra = {"retrieval_docs.json": (json.dumps(facts, ensure_ascii=False, indent=0) + "\n").encode("utf-8")}
    _write_pin(pin, f"{pin}.jsonl", payload, prov, f"kvt.data.pool build {pin} (tokenizer {tokenizer['model']})",
               extra)
    return {"pin": pin, "sha256": sha256_bytes(payload), "strata": stats}


def haystack_candidates(haystack_pin: str, *, salt: str, sides: Sequence[str], exclude_prompt_pins: Sequence[str],
                        exclude_pool_pins: Sequence[str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The candidate FineWeb-long haystacks of a generated family (the pool's retrieval docs, the self-study ``copy``
    family): the web rows of ``haystack_pin`` on ``sides``, minus every doc used by a web / retrieval / copy row of
    ``exclude_prompt_pins`` and every part of ``exclude_pool_pins`` (pins missing on hot disk are refused), in
    ``sha256(salt \\0 haystack \\0 uid)`` order. Returns (units-pin rows, info)."""
    import hashlib

    _man, sha, rows = read_pin(str(haystack_pin))
    excl: set[str] = set()
    for pp in exclude_prompt_pins:
        _m, _s, prow = read_pin(str(pp), "contexts.jsonl")
        excl |= {x["id"].split(":", 1)[1].rsplit("#", 1)[0] for x in prow if x["family"] in HAYSTACK_FAMILIES}
    n_prompt = len(excl)
    for pp in exclude_pool_pins:
        _m, _s, prow = read_pin(str(pp))
        excl |= {p for x in prow for p in x["parts"]}
    side_set = set(sides)
    us = [x for x in rows if x["key"] == "web" and x["side"] in side_set and x["uid"] not in excl]
    us.sort(key=lambda x: hashlib.sha256("\0".join((str(salt), "haystack", x["uid"])).encode()).hexdigest())
    return us, {"haystack_pin": haystack_pin, "haystack_sha256": sha, "candidates": len(us),
                "excluded_prompt_docs": n_prompt, "excluded_total": len(excl)}


def haystack_units(rule: PoolRule) -> tuple[list[Unit], dict[str, Any]]:
    """The retrieval family's candidate haystacks (``[retrieval]`` of the rule): :func:`haystack_candidates` of its
    ``haystack_pin`` / ``sides`` / ``exclude_prompt_pins`` / ``exclude_pool_pins`` / ``salt``, as units."""
    r = rule.retrieval
    assert r is not None
    rows, info = haystack_candidates(str(r["haystack_pin"]), salt=str(r["salt"]), sides=list(r["sides"]),
                                     exclude_prompt_pins=list(r["exclude_prompt_pins"]),
                                     exclude_pool_pins=list(r["exclude_pool_pins"]))
    return [Unit(key=RETR_FAMILY, uid=x["uid"], source="fineweb", text=x["text"]) for x in rows], info


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m kvt.data.pool", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("pin-units", help="pin the original builder's exported pool-side units")
    u.add_argument("export_dir", type=Path)
    b = sub.add_parser("build", help="build one pool pin of the rule's builds with its tokenizer")
    b.add_argument("pin")
    b.add_argument("--rule", default="generic-mix-v1", help="configs/pools/<rule>.toml (default generic-mix-v1)")
    b.add_argument("--cache-dir", type=Path, required=True, help="HF hub cache holding the tokenizer files")
    a = ap.parse_args(argv)
    rule = load_rule(getattr(a, "rule", "generic-mix-v1"))
    if a.cmd == "build" and a.pin not in rule.builds:
        ap.error(f"pin {a.pin!r} is not a build of pools/{a.rule}.toml ({sorted(rule.builds)})")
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
