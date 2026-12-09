"""Canonical full candidate pools for the additional Inkling chart benchmarks.

Selection and token-length eligibility belong to the chart100 panel freezer.
This reads pinned data and renders prompts; it never executes benchmark answers.
"""

import argparse
import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path

from kvt.config.load import load_evals, load_globals, to_dict
from kvt.evals.benches.core import BenchBase, Record
from kvt.evals.benches.generation import BcbBench
from kvt.evals.benches.locomo import LOCOMO_FILE, LOCOMO_SHA256, LocomoBench
from kvt.evals.benches.longctx import MRCR_DIR, MRCR_FILES, RULER_DIR, RULER_LENGTHS, MrcrBench, RulerBench
from scripts.inkling_extra_items import FILES


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def load_extra(source, requested):
    """Return canonical BenchItem dictionaries and original source provenance."""
    source = Path(source).resolve()
    names = set(requested)
    supported = {"locomo@off", "ruler@off", "mrcr@off", "math500@off", "bcb@off"}
    if not names <= supported:
        raise ValueError(f"unknown extra suites: {names - supported}")
    hot = source / "chart100-extra-hot"
    evals, rules = load_evals().evals, load_globals()
    old = json.loads((source / "quality-pilot64.json").read_text())["provenance"]
    files = {}
    for name in names:
        if name == "locomo@off":
            origin = source / "sources/locomo10.json"
            if sha(origin) != LOCOMO_SHA256:
                raise ValueError("LoCoMo source changed")
            dest = hot / "data/eval-locomo-v1" / LOCOMO_FILE
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                dest.symlink_to(origin)
            files[name] = [origin]
        elif name == "bcb@off":
            files[name] = []
            for f in ["bcb-eval-v1.json", "bcb_scorable.json"]:
                rel, expected = FILES[f]
                origin = source / "sources" / f
                if sha(origin) != expected:
                    raise ValueError(f"{f} source changed")
                dest = hot / "data/eval-raw" / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.exists():
                    dest.symlink_to(origin)
                files[name].append(origin)
        elif name == "math500@off":
            files[name] = [source / "sources/math500.jsonl"]
        else:
            root = hot / "data/eval-longctx"
            rels = (
                [f"{RULER_DIR}/{n}/test-00000-of-00001.parquet" for n in RULER_LENGTHS]
                if name == "ruler@off"
                else [f"{MRCR_DIR}/{f}" for f in MRCR_FILES]
            )
            pin = json.loads((root / "MANIFEST.json").read_text())
            pins = {f["path"]: f["sha256"] for f in pin["files"]}
            files[name] = [root / f for f in rels]
            for rel, path in zip(rels, files[name], strict=True):
                if sha(path) != pins[rel]:
                    raise ValueError(f"long-context pin changed: {rel}")
    previous = os.environ.get("KVT_HOT")
    pools, provenance = {}, {"evals": {}, "globals": to_dict(rules)}
    try:
        os.environ["KVT_HOT"] = str(hot)
        loaders = {
            "locomo@off": LocomoBench(name="locomo"),
            "ruler@off": RulerBench(name="ruler"),
            "mrcr@off": MrcrBench(name="mrcr"),
            "bcb@off": BcbBench(name="bcb", task="bcb"),
        }
        for name in sorted(names):
            if name == "math500@off":
                renderer = BenchBase(name="frozen-public-source")
                records = [
                    Record(
                        id=r["unique_id"],
                        doc="math:" + r["unique_id"],
                        fields={"problem": r["problem"]},
                        gold=r["answer"],
                        meta={"subject": r["subject"], "level": str(r["level"])},
                    )
                    for r in map(json.loads, files[name][0].read_text().splitlines())
                ]
                rows = [asdict(renderer._render(evals[name].prompt, r)) for r in records]
            else:
                rows = [asdict(r) for r in loaders[name].items("eval", prompt=evals[name].prompt, rules=rules)]
            if name == "bcb@off":
                allowed = set(json.loads((source / "sources/bcb_scorable.json").read_text())["scorable"])
                rows = [r for r in rows if r["id"] in allowed]
            pools[name] = rows
            prior = old["evals"].get(name, {})
            spec = to_dict(evals[name])
            spec["budget_first"] = 2048
            provenance["evals"][name] = dict(
                spec=spec,
                bench_version=getattr(loaders.get(name), "version", "v1"),
                sources=[
                    dict(local_path=str(p), path=str(p), sha256=sha(p), bytes=p.stat().st_size) for p in files[name]
                ],
                selection="Canonical full candidate pool; outer freezer selects using seeded IDs and token eligibility",
                original_provenance=prior,
            )
    finally:
        if previous is None:
            os.environ.pop("KVT_HOT", None)
        else:
            os.environ["KVT_HOT"] = previous
    return dict(pools=pools, provenance=provenance)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--requested", nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    result = load_extra(a.source, a.requested)
    a.output.write_text(json.dumps(result, ensure_ascii=False))
    print({k: len(v) for k, v in result["pools"].items()})


if __name__ == "__main__":
    main()
