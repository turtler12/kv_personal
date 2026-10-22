"""One-time converter: re-key the result RowLogs on a kvt durable (or hot) tree from the old fused eval ids to the
dataset x think ids of the new eval config (2026-10-21). Standalone: nothing in kvt imports it; it imports kvt only
to read the new eval registry and to hash keys the way kvt does.

What changes (and nothing else does):
* the eval id: ``quality_off`` -> ``quality@off``, ``quality_think`` -> ``quality@on``, ``zebralogic`` ->
  ``zebralogic@on``, ``zebralogic_cot`` -> ``zebralogic@off``, ``deveval`` -> ``deveval@off``, ``deveval_think`` ->
  ``deveval@on``, ``<dataset>_traces`` -> ``<dataset>@traces`` (:data:`OLD2NEW`);
* hence the result directory ``results/<eval id>/`` and the result key (``kvt.config.keys.result_key`` hashes the eval
  id; every other key field, the protocol included, is unchanged: the new registry reproduces every old spec).

For each result stem ``results/<old>/<arm kind>/<arm name>/<old key>`` (the base ``.jsonl``, its ``.shard<i>.jsonl``
files and its ``.scores/<scorer>@<version>.jsonl`` files, each with its ``.sha256`` sidecar) it
1. recomputes the old key from the stored header and refuses the stem unless it equals the header's ``result_key``
   (so the key rule used here is the one that wrote the file);
2. checks the header's bench, bench version, protocol and globals sections against what the NEW code computes for the
   new id (its registry spec, ``kvt.evals.benches`` version, ``configs/globals.toml``); any difference is refused (the
   new code would plan another key, so the rows are not its artifact);
3. writes every file under ``results/<new>/<arm kind>/<arm name>/<new key>...`` with line 1 rewritten (``eval_id``
   and ``result_key``; a score file's ``result_key``), the rows byte-identical, and a fresh ``.sha256`` sidecar;
4. with ``--apply`` only: verifies each written file against its sidecar, then MOVES the old file and its sidecar to
   ``<root>/_archive/rekey-eval-ids/<same relative path>`` (results are never deleted: CLAUDE.md rule 8) and removes
   the emptied old directories.

Leftover ``.tmp`` files of an interrupted writer are reported and left alone. A target that already exists with other
content is a conflict (reported, the stem is skipped). Without ``--apply`` nothing is written (dry run).

Serial, one file at a time (geesefs: limit /workspace traffic). Usage (after the writing pod has finished; on a pod
with the repo at /root/kvc):
    cd /root/kvc && python scratchpads/cleanup/migrate_data/rekey_results.py --root /workspace/kvt            # dry run
    cd /root/kvc && python scratchpads/cleanup/migrate_data/rekey_results.py --root /workspace/kvt --apply
Then ``kvt run <pipeline> --replan`` (the frozen plan names the old step digests).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

OLD2NEW: dict[str, str] = {"hellaswag": "hellaswag@off", "piqa": "piqa@off", "arc": "arc@off",
                           "zebralogic": "zebralogic@on", "zebralogic_cot": "zebralogic@off"}
for _d in ("quality", "contractnli", "bamboo", "longhealth", "longbench2"):
    OLD2NEW |= {f"{_d}_off": f"{_d}@off", f"{_d}_think": f"{_d}@on"}
for _d in ("deveval", "qmsum", "math500", "bcb"):
    OLD2NEW |= {_d: f"{_d}@off", f"{_d}_think": f"{_d}@on"}
for _d in ("zebralogic", "quality", "contractnli", "bamboo", "longhealth", "longbench2", "deveval", "qmsum", "math500",
           "bcb"):
    OLD2NEW[f"{_d}_traces"] = f"{_d}@traces"

ARCHIVE = Path("_archive") / "rekey-eval-ids"
RESULT_FORMAT = "kvt-result-v2"          # the key payload format of kvt.config.keys.result_key
STEM = re.compile(r"^(?P<key>[0-9a-f]{16})(?P<rest>(\.shard\d+)?\.jsonl)$")


def h16(obj: object) -> str:
    """kvt.config.keys.h16 (canonical JSON, sha256, 16 hex)."""
    from kvt.config.keys import h16 as kvt_h16

    return kvt_h16(obj)


def result_key(header: Mapping[str, object], eval_id: str) -> str:
    """The result key of a stored header under ``eval_id`` (kvt.config.keys.result_key's payload)."""
    return h16({"format": RESULT_FORMAT, "eval": eval_id, "bench": header["bench"],
                "bench_version": header["bench_version"], "items": header["items"], "protocol": header["protocol"],
                "arm": header["arm"], "globals": header["globals"]})


def line(obj: Mapping[str, object]) -> bytes:
    """kvt.store.rowlog's line encoding."""
    return (json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def split_header(data: bytes) -> tuple[dict[str, object], bytes]:
    nl = data.index(b"\n")
    obj = json.loads(data[:nl])
    if set(obj) != {"header"}:
        raise ValueError("line 1 is not a header")
    return obj["header"], data[nl + 1:]


@dataclass
class Report:
    moves: list[tuple[str, str]] = field(default_factory=list)
    refused: list[tuple[str, str]] = field(default_factory=list)
    left: list[str] = field(default_factory=list)
    stems: int = 0

    def print(self, root: Path) -> None:
        for a, b in self.moves:
            print(f"rename {a} -> {b}")
        for a, why in self.refused:
            print(f"REFUSED {a}: {why}")
        for a in self.left:
            print(f"left alone {a}")
        print(f"summary: root {root}: {self.stems} result stems, {len(self.moves)} file renames, "
              f"{len(self.refused)} refused, {len(self.left)} left alone")


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.rekey.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    sha = hashlib.sha256(data).hexdigest()
    side = path.with_name(f"{path.name}.sha256")
    stmp = side.with_name(f".{side.name}.rekey.tmp")
    stmp.write_text(f"{sha}  {path.name}\n")
    os.replace(stmp, side)


def _same_target(path: Path, data: bytes) -> bool | None:
    """None = no target; True = identical bytes already there; False = a different file (conflict)."""
    if not path.exists():
        return None
    return path.read_bytes() == data


def convert_stem(base_dir: Path, old_id: str, key: str, files: list[Path], new_root: Path, registry: object,
                 rules: object, rep: Report, apply: bool) -> None:
    """One result stem (``<key>.jsonl`` + shards + scores) of ``results/<old_id>/<kind>/<name>``."""
    new_id = OLD2NEW[old_id]
    rel = base_dir.relative_to(new_root / "results" / old_id)
    out_dir = new_root / "results" / new_id / rel
    results = [f for f in files if STEM.match(f.name)]                   # base + shards (never a score file)
    head_src = next((f for f in results if f.name == f"{key}.jsonl"), results[0])
    header, _ = split_header(head_src.read_bytes())
    if header.get("eval_id") != old_id or header.get("result_key") != key:
        rep.refused.append((str(head_src), f"header eval_id / result_key {header.get('eval_id')} / "
                                           f"{header.get('result_key')} != {old_id} / {key}"))
        return
    if result_key(header, old_id) != key:
        rep.refused.append((str(head_src), "the old key does not recompute from the header (another key rule)"))
        return
    spec = registry.evals.get(new_id)                        # type: ignore[attr-defined]
    if spec is None or spec.bench != header["bench"] or spec.protocol() != header["protocol"]:
        rep.refused.append((str(head_src), f"the new registry's {new_id} has another bench / protocol"))
        return
    from kvt.config.keys import plain, result_globals
    from kvt.evals.benches import bench

    if plain(rules.part(*result_globals(spec))) != header["globals"]:         # type: ignore[attr-defined]
        rep.refused.append((str(head_src), "the header's globals sections differ from configs/globals.toml"))
        return
    if bench(spec.bench).version != header["bench_version"]:
        rep.refused.append((str(head_src), f"bench version {header['bench_version']} != the code's"))
        return
    new_key = result_key(header, new_id)
    plan: list[tuple[Path, Path, bytes]] = []
    for f in files:
        hdr, rows = split_header(f.read_bytes())
        if "eval_id" in hdr:                                     # a result file (base or shard)
            if hdr.get("result_key") != key or hdr.get("eval_id") != old_id:
                rep.refused.append((str(f), "header of another stem"))
                return
            hdr = {k: (new_id if k == "eval_id" else new_key if k == "result_key" else v) for k, v in hdr.items()}
            name = new_key + f.name[len(key):]
            dst = out_dir / name
        else:                                                    # a score file: <key>.scores/<scorer>.jsonl
            if hdr.get("result_key") != key:
                rep.refused.append((str(f), "score header of another result"))
                return
            hdr = {k: (new_key if k == "result_key" else v) for k, v in hdr.items()}
            dst = out_dir / f"{new_key}.scores" / f.name
        plan.append((f, dst, line({"header": hdr}) + rows))
    for src, dst, data in plan:
        if _same_target(dst, data) is False:
            rep.refused.append((str(src), f"target {dst} exists with other content"))
            return
    rep.stems += 1
    for src, dst, data in plan:
        rep.moves.append((str(src), str(dst)))
        if not apply:
            continue
        if _same_target(dst, data) is None:
            _write(dst, data)
        side = dst.with_name(f"{dst.name}.sha256")
        if side.read_text().split()[0] != hashlib.sha256(dst.read_bytes()).hexdigest():
            raise RuntimeError(f"{dst}: written file does not match its sidecar")
        for f in (src, src.with_name(f"{src.name}.sha256")):
            if f.exists():
                arch = new_root / ARCHIVE / f.relative_to(new_root)
                arch.parent.mkdir(parents=True, exist_ok=True)
                os.replace(f, arch)


def convert(root: Path, *, apply: bool, registry: object | None = None, rules: object | None = None) -> Report:
    """Re-key every old-id result stem under ``root/results`` (module doc); returns the report."""
    from kvt.config.load import load_evals, load_globals

    registry = load_evals() if registry is None else registry
    rules = load_globals() if rules is None else rules
    rep = Report()
    results = root / "results"
    for old_id in sorted(OLD2NEW):
        top = results / old_id
        if not top.is_dir():
            continue
        for d in sorted(p for p in top.rglob("*") if p.is_dir() and not p.name.endswith(".scores")):
            stems: dict[str, list[Path]] = {}
            for f in sorted(d.iterdir()):
                if f.is_file() and (m := STEM.match(f.name)):
                    stems.setdefault(m["key"], []).append(f)
                elif f.is_dir() and f.name.endswith(".scores") and STEM.match(f.name[:-7] + ".jsonl"):
                    stems.setdefault(f.name[:-7], []).extend(sorted(x for x in f.iterdir() if x.is_file()
                                                                    and x.name.endswith(".jsonl")))
                elif f.is_file() and not f.name.endswith(".sha256") and str(f) not in rep.left:
                    rep.left.append(str(f))
            for f in d.rglob("*"):
                if f.is_file() and f.name.endswith(".tmp") and str(f) not in rep.left:
                    rep.left.append(str(f))
            for key, files in stems.items():
                if not any(STEM.match(f.name) for f in files):
                    rep.refused.append((str(d / f"{key}.scores"), "scores without their result file"))
                    continue
                convert_stem(d, old_id, key, files, root, registry, rules, rep, apply)
        if apply:
            for p in sorted((p for p in top.rglob("*") if p.is_dir()), key=lambda p: -len(p.parts)):
                if not any(p.iterdir()):
                    p.rmdir()
            if not any(top.iterdir()):
                top.rmdir()
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, action="append", required=True,
                    help="a kvt tree holding results/ (durable /workspace/kvt; repeat for a hot tree)")
    ap.add_argument("--apply", action="store_true", help="write and delete (default: dry run, nothing written)")
    a = ap.parse_args(argv)
    bad = 0
    for root in a.root:
        rep = convert(root, apply=a.apply)
        rep.print(root)
        bad += len(rep.refused)
    print("APPLIED" if a.apply else "DRY RUN: nothing written (add --apply)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
