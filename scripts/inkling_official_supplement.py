"""Freeze MATH-500 and canonical DevEval v2, preserving native prompt/budget contracts."""

from __future__ import annotations

import argparse
import copy
import json
import os
from dataclasses import asdict
from pathlib import Path

from kvt.config.load import load_evals, load_globals, to_dict
from kvt.evals.benches.generation import DevEvalBench
from scripts.inkling_chart100_extra import load_extra
from scripts.inkling_official_inventory import sha
from scripts.inkling_quality import digest, freeze_manifest


def fingerprint(row):
    return digest([row.get("context", "").strip(), row.get("history", []), row["question"], row.get("options", [])])


def build(source, hot, output, seed=20261210):
    from kvt_vllm.inkling_pilot import prepare_quality
    from scripts.inkling_quality_tokens import build as ledger_build
    from scripts.inkling_quality_tokens import validate_ledger

    source, hot, output = map(Path, (source, hot, output))
    output.mkdir(parents=True, exist_ok=True)
    if (output / "complete.json").exists():
        raise ValueError("supplement already frozen; use existing immutable files")
    bundle = load_extra(source, ["math500@off"])
    evals = load_evals().evals
    # load_extra's older pilot override was 2048; this new suite uses canonical4096.
    bundle["provenance"]["evals"]["math500@off"]["spec"] = to_dict(evals["math500@off"])
    os.environ["KVT_HOT"] = str(hot.resolve())
    bundle["pools"]["deveval@off"] = [
        asdict(row)
        for row in DevEvalBench(name="deveval").items("eval", prompt=evals["deveval@off"].prompt, rules=load_globals())
    ]
    pin = hot / "data/eval-deveval-v2/MANIFEST.json"
    bundle["provenance"]["evals"]["deveval@off"] = dict(
        spec=to_dict(evals["deveval@off"]),
        bench_version="v2",
        sources=[dict(path=str(pin), sha256=sha(pin), manifest=json.loads(pin.read_text()))],
        selection="Canonical v2 500 pool; fixed seeded questions; no source-length filtering",
    )
    prior_paths = [
        source / "quality-pilot64.json",
        source / "fresh-panels-20261208/development.json",
        source / "fresh-panels-20261208/confirmation.json",
        *source.glob("prospective-*/native-plan.json"),
    ]
    prior = set()
    for path in prior_paths:
        if path.exists():
            value = json.loads(path.read_text())
            manifest = value.get("quality", {}).get("manifest", value)
            prior.update(fingerprint(row) for row in manifest.get("items", []) if "question" in row)
    config = json.loads((source / "fresh-panels-20261208/quality-config.json").read_text())
    files = {}
    for task, pool in bundle["pools"].items():
        selected = [
            row
            for row in sorted(pool, key=lambda row: digest([seed, task, row["id"]]))
            if fingerprint(row) not in prior
        ][:100]
        if len(selected) != 100:
            raise ValueError("insufficient unused canonical questions")
        provenance = copy.deepcopy(bundle["provenance"])
        provenance["evals"] = {task: provenance["evals"][task]}
        manifest = freeze_manifest({task: selected}, 100, seed, provenance)
        ledger = ledger_build(manifest, source / "tokenizers")
        validate_ledger(ledger, manifest)
        plan = prepare_quality(manifest, ledger, config)
        lengths = [len(job["boundary"]["input_ids"]) for job in plan["items"]]
        if max(lengths) > 65536:
            raise ValueError("unfiltered supplemental sample exceeds declared capacity; preserve and report")
        data = {
            "manifest.json": manifest,
            "tokens.json": ledger,
            "plan.json": plan,
            "selection.json": dict(
                seed=seed,
                n=100,
                pool_n=len(pool),
                excluded_historically_exposed=sum(fingerprint(row) in prior for row in pool),
                selection="first100 seeded IDs after full-context/question exclusions; no resampling by score",
                max_prompt_tokens=max(lengths),
                generation_budget=evals[task].budget_first,
                partition="new_official_confirmation",
                prior_files={str(p): sha(p) for p in prior_paths if p.exists()},
            ),
        }
        folder = output / task
        folder.mkdir(exist_ok=True)
        for name, value in data.items():
            path = folder / name
            path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
            files[str(path.relative_to(output))] = sha(path)
    (output / "complete.json").write_text(
        json.dumps(dict(files=files, script_sha256=sha(Path(__file__))), indent=2) + "\n"
    )
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "hot", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.source, args.hot, args.output), indent=2))


if __name__ == "__main__":
    main()
