"""Join a frozen quality manifest with three arms' raw output. All scores use the task's native 0–1 scale."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from scripts.inkling_quality import ARMS, validate_manifest


def read_attempts(path, manifest):
    known = {item["uid"]: item for item in manifest["items"]}
    run_key = None
    attempts = defaultdict(list)
    with path.open() as stream:
        for line_no, line in enumerate(stream, 1):
            row = json.loads(line)
            item = known.get(row["uid"])
            if (item is None or row["arm"] not in ARMS or row["manifest_sha256"] != manifest["manifest_sha256"]
                    or row["context_sha256"] != item["context_sha256"] or row["gold"] != item["gold"]
                    or row["question"] != item["question"]):
                raise ValueError(f"record {line_no} does not match this manifest")
            if run_key is not None and row["run_key"] != run_key:
                raise ValueError("multiple runs in one input")
            run_key = row["run_key"]
            attempts[row["uid"], row["arm"]].append((line_no, row))
    return attempts, run_key


def answer(attempts):
    if not attempts:
        return {"status": "missing", "score": None, "answer": None, "attempt_lines": []}
    # Successful generations survive transport retry failures. Retain references to every attempt.
    line_no, row = next((entry for entry in reversed(attempts) if entry[1]["status"] == "ok"), attempts[-1])
    response = row.get("raw_response")
    response = response if isinstance(response, dict) else {}
    detail = (row.get("score_detail") or {}).get("detail", {})
    score = row.get("score") if row["status"] == "ok" and row["score_status"] == "scored" else None
    if score is not None and (type(score) not in (float, int) or not math.isfinite(score) or not 0 <= score <= 1):
        raise ValueError(f"score outside [0, 1] on line {line_no}")
    return {
        "status": row["status"], "score_status": row["score_status"], "score": score,
        "correct": row.get("correct"), "scorer": row.get("scorer"), "scorer_version": row.get("scorer_version"),
        "answer": row.get("answer_raw"), "finish": response.get("finish"), "looped": response.get("looped"),
        "prompt_tokens": response.get("prompt_tokens") or None, "gen_tokens": response.get("gen_tokens"),
        "score_detail": detail, "error": row.get("error") or row.get("score_error"),
        "verified": {field: row.get(field) is True for field in ("revision_verified", "thinking_verified",
                                                                  "prompt_verified", "token_ids_verified")},
        "raw_line": line_no, "attempt_lines": [entry[0] for entry in attempts],
    }


def interesting(answers):
    flags = []
    for arm, a in answers.items():
        if a["status"] != "ok":
            flags.append(f"{arm}_{a['status']}")
            continue
        if a["score"] is None:
            flags.append(f"{arm}_unscored")
        if a["finish"] in ("length", "out_of_budget") or a["looped"]:
            flags.append(f"{arm}_truncated_or_looping")
        reason = a["score_detail"].get("outcome") or a["score_detail"].get("kind")
        if reason in ("unparseable", "prefix_missing"):
            flags.append(f"{arm}_{reason}")
    mini, big, mapped = (answers[a]["score"] for a in ARMS)
    if big is not None and mapped is not None:
        if mapped < big:
            flags.append("transfer_lost_score")
            if mini == big == 1 and mapped == 0:
                flags.append("both_natives_correct_transfer_wrong")
        if mapped > big:
            flags.append("transfer_outscored_target")
        if mini is not None and big > mini and mapped == big:
            flags.append("transfer_recovered_target_advantage")
    return flags


def paired_summary(items, seed):
    paired = [r for r in items if all(r["answers"][a]["score"] is not None for a in ARMS)]
    scores = {a: [r["answers"][a]["score"] for r in paired] for a in ARMS}
    means = {a: mean(values) if values else None for a, values in scores.items()}
    clusters = defaultdict(list)
    for r in paired:
        clusters[r["doc"] or r["uid"]].append(r["answers"]["mapped"]["score"] - r["answers"]["big"]["score"])
    interval = None
    if len(clusters) >= 2:
        rng = random.Random(seed)
        groups = list(clusters.values())
        bootstrap = []
        for _ in range(2000):
            sampled = rng.choices(groups, k=len(groups))
            bootstrap.append(100 * mean(x for cluster in sampled for x in cluster))
        bootstrap.sort()
        interval = [bootstrap[49], bootstrap[1949]]
    target, mapped = means["big"], means["mapped"]
    target_wins = [r for r in paired if r["answers"]["big"]["score"] == 1]
    losses = sum(r["answers"]["mapped"]["score"] < 1 for r in target_wins)
    independent = len({r["doc"] or r["uid"] for r in target_wins}) == len(target_wins)
    # Even when every observed difference is zero, a tiny pilot cannot exclude future losses.
    upper = 1 - 0.05 ** (1 / len(target_wins)) if target_wins and not losses and independent else None
    return {"planned": len(items), "scored_all_three": len(paired), "document_clusters": len(clusters),
            "scored_per_arm": {a: sum(r["answers"][a]["score"] is not None for r in items) for a in ARMS},
            "served_revision_thinking_prompt_and_ids_verified_all_three": sum(
                all(all(r["answers"][a]["verified"].values()) for a in ARMS) for r in paired),
            "paired_mean_score": means, "mapped_minus_big_pp": 100 * (mapped - target) if paired else None,
            "gap_bootstrap_95_pp": interval, "mapped_div_big": mapped / target if target else None,
            "target_full_credit": len(target_wins), "lost_target_full_credit": losses,
            "zero_loss_one_sided_95_upper_rate": upper}


def length_bin(n):
    if not n:
        return "unknown"
    upper = next((k for k in (1, 4, 8, 16, 32, 64, 128) if n <= k * 1024), None)
    return f"up_to_{upper}Ki" if upper else "over_128Ki"


def report(manifest, raw):
    validate_manifest(manifest)
    attempts, run_key = read_attempts(raw, manifest)
    rows, by_task, by_length = [], defaultdict(list), defaultdict(list)
    for item in manifest["items"]:
        answers = {a: answer(attempts[item["uid"], a]) for a in ARMS}
        methods = {(a["scorer"], a["scorer_version"]) for a in answers.values() if a["score"] is not None}
        if len(methods) > 1:
            raise ValueError(f"{item['uid']}: inconsistent scorers across arms")
        flags = interesting(answers)
        n = answers["big"].get("prompt_tokens")
        row = {k: item[k] for k in ("uid", "eval_id", "id", "doc", "context_sha256", "question", "options", "gold")}
        row.update(answers=answers, flags=flags, input_sha256=item["input_sha256"], target_input_tokens=n,
                   length_bin=length_bin(n))
        rows.append(row)
        by_task[row["eval_id"]].append(row)
        by_length[row["length_bin"]].append(row)
    summary = {"manifest_sha256": manifest["manifest_sha256"], "run_key": run_key,
               "planned": len(rows), "raw_attempts": sum(map(len, attempts.values())),
               "flags": dict(Counter(f for r in rows for f in r["flags"])),
               "by_task": {k: paired_summary(v, manifest["seed"]) for k, v in by_task.items()},
               "by_prompt_length": {k: paired_summary(v, manifest["seed"]) for k, v in by_length.items()}}
    task_gaps = [s["mapped_minus_big_pp"] for s in summary["by_task"].values()]
    summary["equal_task_weight_gap_pp"] = mean(task_gaps) if all(g is not None for g in task_gaps) else None
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True, help="arm-by-item attempts JSONL")
    parser.add_argument("--manifest", type=Path, help="defaults to snapshot next to --raw")
    parser.add_argument("--output-dir", type=Path, required=True, help="fresh directory for derived views")
    args = parser.parse_args()
    source = args.manifest or args.raw.with_suffix(args.raw.suffix + ".manifest.json")
    rows, summary = report(json.loads(source.read_text()), args.raw)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    summary.update(raw_attempt_file=str(args.raw.resolve()), full_inputs_file=str(source.resolve()))
    for name, selected in (("paired", rows), ("interesting", (r for r in rows if r["flags"]))):
        with (args.output_dir / f"{name}.jsonl").open("x") as stream:
            for row in selected:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
