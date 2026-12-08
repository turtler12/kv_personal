"""CPU-only audit of a completed full-KL search; never launches or selects new trials."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from kvt_vllm.inkling_transfer import digest, file_digest
from scripts.inkling_full_kl_policy import SETTINGS_SHA

METRICS = ("mean_kl", "top1_disagreement", "continuation_nll")


def aggregate(records):
    return {key: fmean(row["metrics"][key] for row in records) for key in METRICS}


def feasible(candidate, baseline):
    return all(candidate[key] <= baseline[key] for key in METRICS)


def audit(root):
    root = Path(root)
    registration = json.loads((root / "registration.json").read_text())
    if registration["settings_sha256"] != SETTINGS_SHA:
        raise ValueError("not the completed frozen full-KL experiment")
    split = registration["split"]
    groups = defaultdict(list)
    files = {}
    for path in sorted((root / "requests").glob("*.json")):
        record = json.loads(path.read_text())
        if record["status"] != "ok" or record["settings_sha256"] != SETTINGS_SHA:
            raise ValueError("incomplete or foreign objective request")
        ranks = record["projection_ranks"]
        positions = list(range(record["spec"]["start"], record["spec"]["stop"]))
        if len(positions) != 64 or sorted(r["rank"] for r in ranks) != list(range(8)):
            raise ValueError("projection ranks/positions differ")
        if any(r["positions"] != positions or r["nonce"] != record["nonce"] for r in ranks):
            raise ValueError("projection identity mismatch")
        if record["spec"]["input_ids_sha256"] != digest(record["actual_input_ids"]):
            raise ValueError("actual input hash differs")
        if record["metrics"] != sorted(ranks, key=lambda r: r["rank"])[0]["metrics"]:
            raise ValueError("host metrics differ from actual worker receipt")
        groups[record["label"]].append(record)
        files[str(path.relative_to(root))] = file_digest(path)
    if len(files) != 285:
        raise ValueError("completed285 request audit required")
    tune = {}
    for step in (0, 6, 12, 18):
        rows = groups[f"tune{step}"]
        if sorted(r["uid"] for r in rows) != sorted(split["tune"]):
            raise ValueError("tune population changed")
        tune[str(step)] = aggregate(rows)
    baseline = tune["0"]
    for row in tune.values():
        row["top1_errors"] = round(row["top1_disagreement"] * 384)
        row["feasible_vs_zero"] = feasible(row, baseline)
    conflicts = {key: 0 for key in METRICS[1:]}
    for step in range(1, 19):
        plus, minus = (aggregate(groups[f"fit{step}-{side}"]) for side in ("plus", "minus"))
        for key in conflicts:
            conflicts[key] += (plus["mean_kl"] - minus["mean_kl"]) * (plus[key] - minus[key]) < 0
    excluded = {}
    for arm in ("baseline", "candidate"):
        rows = groups[f"excluded-{arm}"]
        if sorted(r["uid"] for r in rows) != sorted(split["excluded"]):
            raise ValueError("exposed excluded population changed")
        excluded[arm] = aggregate(rows)
    return dict(
        format="inkling-full-kl-followup-cpu-audit-v1",
        request_count=len(files),
        tune=tune,
        feasible_nonzero_steps=[int(s) for s, v in tune.items() if s != "0" and v["feasible_vs_zero"]],
        finite_difference_direction_conflicts=conflicts,
        finite_difference_pairs=18,
        exposed_excluded=excluded,
        excluded_is_not_fresh_validation=True,
        student_margin_or_row_nll_saved=False,
        hypothetical_feasible_selection=0,
        new_model_requests=0,
        proof_scope="JSON projection/load provenance only; physical teacher tensors remain on host",
        registration_sha256=file_digest(root / "registration.json"),
        files=files,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root)
    with args.output.open("x") as stream:
        json.dump(result, stream, sort_keys=True, indent=2)
        stream.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k != "files"}, sort_keys=True))


if __name__ == "__main__":
    main()
