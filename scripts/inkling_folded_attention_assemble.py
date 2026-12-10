"""Freeze predeclared K-only, V-only and joint attention-map ablations."""

import argparse
import copy
import json
import os
import shutil
from pathlib import Path

from scripts.inkling_ridge_fit import atomic_save, file_digest


def assemble(args):
    index = json.loads((args.base / "index.json").read_text())
    assert index["complete"] and len(index["maps"]) == 288
    reports = [json.loads((args.fit / args.mode / f"visit{i}.json").read_text()) for i in range(48)]
    assert all(r["visit"] == i and r["mode"] == args.mode for i, r in enumerate(reports))
    selected = [r for r in reports if args.subset == "all" or (r["visit"] % 6 == 5) == (args.subset == "global")]
    refs = {key: ref for r in selected for key, ref in r["maps"].items()}
    assert len(refs) == len(selected) * len(args.mode)
    output = copy.deepcopy(index)
    output["complete"] = False
    output["attention_fit"] = dict(
        mode=args.mode,
        subset=args.subset,
        source_index_sha256=file_digest(args.base / "index.json"),
        changed_maps=sorted(refs),
        changed_states=["cached_" + s for s in args.mode],
        convolution_states_unchanged=True,
        folded_into_base_matrices=True,
        heldout_mean_before=[sum(r["before"][i] for r in selected) / len(selected) for i in range(4)],
        heldout_mean_after=[sum(r["after"][i] for r in selected) / len(selected) for i in range(4)],
        diagnostic_scope="sampled native queries; not downstream QA",
        benchmark_answers_used=False,
    )
    args.output.mkdir(parents=True, exist_ok=False)
    atomic_save(args.output / "index.json", output)
    for key, old in index["maps"].items():
        ref = refs.get(key, old)
        source = (args.fit / args.mode if key in refs else args.base) / ref["path"]
        assert file_digest(source) == ref["sha256"]
        target = args.output / (key + ".pt")
        try:
            os.link(source, target)
        except OSError:
            shutil.copyfile(source, target)
        output["maps"][key] = dict(ref, path=target.name)
    output["complete"] = True
    atomic_save(args.output / "index.json", output)
    atomic_save(args.output / "fit-reports.json", reports)
    print(
        json.dumps(
            dict(path=str(args.output), index_sha256=file_digest(args.output / "index.json"), **output["attention_fit"])
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "fit", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--mode", choices=["k", "v", "kv"], required=True)
    parser.add_argument("--subset", choices=["all", "global", "local"], required=True)
    assemble(parser.parse_args())
