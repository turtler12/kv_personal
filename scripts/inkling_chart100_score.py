"""Audit and score complete chart100 tasks, aggregate summaries, and archive reports."""

import argparse
import csv
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from statistics import mean

from kvt_vllm.inkling_transfer import digest, verify_ranks
from scripts.inkling_confirmation_run import read, save, sha
from scripts.inkling_paired_quality import summarize
from scripts.inkling_score_candidate import export_records


def check_loads(loads, refs, n, native_tokens):
    if sorted(r["rank"] for r in loads) != list(range(8)):
        raise ValueError("missing or repeated receiver ranks")
    for row in loads:
        if (
            row["rank_sha256"] != refs[row["rank"]]["sha256"]
            or not row["prefill_complete"]
            or row["prefix_length"] != n
            or row["native_tokens_observed"] != native_tokens
        ):
            raise ValueError("receiver loaded a different cache or incomplete suffix")


def choice_suffix_lengths(spec, choices):
    paths = {row.get("score_path", "prompt_nll") for row in choices}
    if len(choices) != len(spec["option_ids"]) or len(paths) != 1:
        raise ValueError("inconsistent option score path")
    path = next(iter(paths))
    if path == "prompt_nll":
        return [len(opt) for opt in spec["option_ids"]]
    if path == "teacher_forced":
        for option, row in zip(spec["option_ids"], choices, strict=True):
            tokens = row["tokens"]
            if [t["token_id"] for t in tokens] != option or any(not t.get("request_id") for t in tokens):
                raise ValueError("teacher-forced token sequence differs")
            values = [t["logprob"] for t in tokens]
            if not all(math.isfinite(v) and v <= 1e-5 for v in values):
                raise ValueError("invalid teacher-forced token probability")
            if abs(row["mean_token_nll"] + mean(values)) > 1e-7:
                raise ValueError("teacher-forced NLL differs from token probabilities")
        return [len(opt) for opt in spec["option_ids"]]
    if path != "next_token" or spec["format"] != "letters":
        raise ValueError("unsupported option score path")
    first = choices[0]
    for opt, row in zip(spec["option_ids"], choices, strict=True):
        if (
            len(opt) != 1
            or row["logprob_token_id"] != opt[0]
            or not row.get("request_id")
            or row["request_id"] != first["request_id"]
            or row.get("load_receipts") != first.get("load_receipts")
        ):
            raise ValueError("next-token options did not share the authenticated request")
    return [0] * len(choices)


def audit_group(root, choice):
    plan, mapping = read(root / "plan.json"), read(root / "mapping.json")
    if mapping["plan_sha256"] != plan["plan_sha256"]:
        raise ValueError("foreign mapping")
    for j in plan["items"]:
        entry = mapping["items"][j["uid"]]
        n, ids = j["prefix_length"], j["boundary"]["input_ids"]
        refs = verify_ranks(
            root / "small", entry["artifact"], entry["translation"]["target_identity"], n, digest(ids[:n]), 8
        )
        if refs != entry["rank_receipts"]:
            raise ValueError("physical mapper cache differs from receipt")
        folder = root / ("choice" if choice else "replay-responses/mapped_replay")
        row = read(folder / (digest(j["uid"]) + ".json"))
        if choice:
            spec = read(root.parent / "options.json")[j["uid"]]
            options = spec["option_ids"]
            if row["mapper_sha256"] != mapping["mapper_digest"] or len(row["choices"]) != len(options):
                raise ValueError("choice mapper or option count differs")
            extra = choice_suffix_lengths(spec, row["choices"])
            for length, result in zip(extra, row["choices"], strict=True):
                if result.get("score_path") == "teacher_forced":
                    for index, token in enumerate(result["tokens"]):
                        check_loads(token["load_receipts"], refs, n, len(ids) + index - n)
                else:
                    check_loads(result["load_receipts"], refs, n, len(ids) + length - n)
        else:
            if row["mapping_receipt"] != entry:
                raise ValueError("answer used different mapping")
            check_loads(row["load_receipts"], refs, n, len(ids) - n)


def audit(root):
    prepared = read(root / "prepared.json")
    choice = (root / "options.json").exists()
    for group in prepared["groups"]:
        audit_group(root / group, choice)
        if (root / (group + "-scaled")).exists():
            audit_group(root / (group + "-scaled"), choice)
    paths = [
        p
        for p in root.rglob("*.json")
        if not p.is_symlink() and "scored" not in p.parts and "receiver-cache" not in p.parts and p.name != "audit.json"
    ]
    save(
        root / "audit.json",
        dict(complete=True, n=prepared["n"], files={str(p.relative_to(root)): sha(p) for p in paths}),
    )


def choice_rows(plan, actual, options, label):
    items = {r["uid"]: r for r in plan["quality"]["manifest"]["items"]}
    backend = plan["quality"]["config"]["arms"]["small" if label == "small" else "big"]
    rows = []
    for j in plan["items"]:
        uid, item, record, spec = j["uid"], items[j["uid"]], actual[j["uid"]], options[j["uid"]]
        choice_suffix_lengths(spec, record["choices"])
        nll = [x["mean_token_nll"] for x in record["choices"]]
        if (
            record["plan_sha256"] != plan["plan_sha256"]
            or record["input_ids_sha256"] != digest(j["boundary"]["input_ids"])
            or record["options_sha256"] != digest(spec["option_ids"])
            or record["model_revision"] != backend["revision"]
            or len(nll) != len(spec["option_ids"])
            or not all(math.isfinite(x) and x >= -1e-5 for x in nll)
            or record["gold_index"] != spec["gold_index"]
        ):
            raise ValueError("choice evaluation differs from frozen prompt/options")
        predicted = min(range(len(nll)), key=nll.__getitem__)
        score = int(predicted == spec["gold_index"])
        if predicted != record["prediction_index"] or score != record["score"]:
            raise ValueError("choice score does not match log probabilities")
        rows.append(
            dict(
                uid=uid,
                id=item["id"],
                doc=item["doc"],
                benchmark=item["eval_id"],
                arm=label,
                question=item["question"],
                gold=item["gold"],
                options=item["options"],
                prediction_index=predicted,
                answer_raw=item["options"][predicted],
                score=score,
                status="ok",
                score_status="scored",
                format=record["format"],
                mean_token_nll=nll,
                runtime_attempt=record,
            )
        )
    return rows


def output_flags(answers):
    flags = []
    for arm, answer in answers.items():
        response = answer.get("runtime_attempt", {}).get("response", {})
        if response.get("finish") == "length":
            flags.append(arm + "_output_truncated")
        for field in ("empty_final", "looped"):
            if response.get(field):
                flags.append(arm + "_" + field)
    return flags


def output_diagnostics(paired):
    return {
        arm: {
            field: sum(arm + "_" + field in output_flags(row["answers"]) for row in paired)
            for field in ("output_truncated", "empty_final", "looped")
        }
        for arm in paired[0]["answers"]
    }


def score(root):
    receipt = read(root / "audit.json")
    if not receipt["complete"] or any(sha(root / n) != h for n, h in receipt["files"].items()):
        raise ValueError("audit files changed")
    native = read(root / "native-plan.json")
    prepared = read(root / "prepared.json")
    choice = (root / "options.json").exists()
    options = read(root / "options.json") if choice else None
    parts = [("small", native, root / "native-mini", "small"), ("big", native, root / "native-small", "big")]
    for group in prepared["groups"]:
        plan = read(root / group / "plan.json")
        parts.extend(
            [
                ("mapped", plan, root / group, "mapped_replay"),
                (
                    "evidence_only",
                    read(root / group / "control-plan.json") if choice else plan,
                    root / group,
                    "evidence_only",
                ),
            ]
        )
        if (root / (group + "-scaled")).exists():
            parts.append(
                ("scaled", read(root / (group + "-scaled") / "plan.json"), root / (group + "-scaled"), "mapped_replay")
            )
    exported = {}
    for label, plan, folder, variant in parts:
        location = (
            ("choice-control" if variant == "evidence_only" else "choice")
            if choice
            else (("responses/" if variant in ("small", "big") else "replay-responses/") + variant)
        )
        actual = {j["uid"]: read(folder / location / (digest(j["uid"]) + ".json")) for j in plan["items"]}
        rows = choice_rows(plan, actual, options, label) if choice else export_records(plan, actual, variant)
        target = exported.setdefault(label, {})
        if any(r["uid"] in target or r["score_status"] != "scored" for r in rows):
            raise ValueError("duplicate or unscored answer")
        target.update({r["uid"]: r for r in rows})
    ids = [j["uid"] for j in native["items"]]
    if len(ids) != prepared["n"] or any(set(rows) != set(ids) for rows in exported.values()):
        raise ValueError("incomplete benchmark; cannot report a partial denominator")
    paired = []
    for uid in ids:
        answers = {label: rows[uid] for label, rows in exported.items()}
        flags = output_flags(answers)
        for label in ["mapped"] + (["scaled"] if "scaled" in exported else []):
            for control in ["big", "small", "evidence_only"]:
                a, b = answers[label]["score"], answers[control]["score"]
                if a != b:
                    flags.append(f"{label}_" + ("improves_" if a > b else "hurts_") + control)
                if b == 1 and a < 1:
                    flags.append(f"{label}_lost_{control}_full_credit")
        paired.append(
            dict(
                uid=uid,
                benchmark=answers["big"]["benchmark"],
                doc=answers["big"]["doc"],
                question=answers["big"]["question"],
                gold=answers["big"]["gold"],
                answers=answers,
                flags=flags,
            )
        )
    metrics = {}
    for label in ["mapped", "evidence_only"] + (["scaled"] if "scaled" in exported else []):
        rows = [
            dict(p["answers"][src], arm=dst)
            for p in paired
            for src, dst in [("small", "small"), ("big", "big"), (label, "mapped")]
        ]
        metrics[label] = summarize(native["quality"]["manifest"], rows)
    dest = root / "scored"
    dest.mkdir(exist_ok=True)
    save(
        dest / "summary.json",
        dict(
            n=len(ids),
            complete=True,
            benchmark=paired[0]["benchmark"],
            protocol="choice" if choice else "generated",
            audit_sha256=sha(root / "audit.json"),
            mean_score={k: mean(r["score"] for r in rows.values()) for k, rows in exported.items()},
            metrics=metrics,
            output_diagnostics=output_diagnostics(paired),
        ),
    )
    for filename, rows in [
        ("questions-and-answers.jsonl", paired),
        ("interesting.jsonl", [p for p in paired if p["flags"]]),
    ]:
        (dest / filename).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def aggregate(root):
    rows = []
    for path in sorted(root.glob("*/scored/summary.json")):
        result = read(path)
        if not result["complete"]:
            raise ValueError("incomplete score summary")
        for arm, value in result["mean_score"].items():
            metric = result["metrics"].get(arm, {})
            rows.append(
                dict(
                    benchmark=result["benchmark"],
                    n=result["n"],
                    arm=arm,
                    mean_score=value,
                    native_full_credit=metric.get("native_small_full_credit"),
                    native_full_credit_lost=metric.get("lost_native_small_full_credit"),
                    native_full_credit_retained=metric.get("native_small_full_credit_retained"),
                )
            )
    if not rows:
        raise ValueError("no complete tasks found")
    with (root / "summary.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def finalize(root):
    """Join all twelve verified runs into eleven complete n=100 benchmark reports."""
    summaries = sorted(root.glob("*/scored/summary.json"))
    if len(summaries) != 12:
        raise ValueError("require all twelve scored runs before final aggregation")
    groups, paired, seen = {}, [], set()
    for path in summaries:
        summary = read(path)
        if not summary["complete"]:
            raise ValueError("incomplete task")
        rows = [json.loads(line) for line in (path.parent / "questions-and-answers.jsonl").read_text().splitlines()]
        if len(rows) != summary["n"]:
            raise ValueError("task row count differs")
        task = "bamboo@off" if summary["benchmark"] == "bamboo4k@off" else summary["benchmark"]
        for row in rows:
            if row["uid"] in seen or set(row["answers"]) != {"small", "big", "mapped", "evidence_only"}:
                raise ValueError("repeated question or missing arm")
            seen.add(row["uid"])
            row["flags"] = sorted(set(row["flags"] + output_flags(row["answers"])))
            row["source_benchmark"] = row["benchmark"]
            row["benchmark"] = task
            groups.setdefault(task, []).append(row)
            paired.append(row)
    if len(groups) != 11 or len(paired) != 1100 or any(len(rows) != 100 for rows in groups.values()):
        raise ValueError("require exactly100 questions in each of11 benchmarks")
    final, csv_rows = {}, []
    for task, rows in sorted(groups.items()):
        manifest = dict(items=[dict(uid=r["uid"], doc=r["doc"], eval_id=task) for r in rows])
        metrics = {}
        for arm in ["mapped", "evidence_only"]:
            metrics[arm] = summarize(
                manifest,
                [
                    dict(r["answers"][src], arm=dst)
                    for r in rows
                    for src, dst in [("small", "small"), ("big", "big"), (arm, "mapped")]
                ],
            )
        means = {
            arm: mean(r["answers"][arm]["score"] for r in rows) for arm in ["small", "big", "mapped", "evidence_only"]
        }
        final[task] = dict(n=100, mean_score=means, metrics=metrics, output_diagnostics=output_diagnostics(rows))
        for arm, value in means.items():
            metric = metrics.get(arm, {})
            csv_rows.append(
                dict(
                    benchmark=task,
                    n=100,
                    arm=arm,
                    mean_score=value,
                    native_full_credit=metric.get("native_small_full_credit"),
                    native_full_credit_lost=metric.get("lost_native_small_full_credit"),
                    native_full_credit_retained=metric.get("native_small_full_credit_retained"),
                )
            )
    save(root / "final-summary.json", dict(complete=True, questions=1100, answers=4400, benchmarks=final))
    with (root / "all-questions-and-answers.jsonl").open("w") as stream:
        for row in paired:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (root / "all-interesting.jsonl").open("w") as stream:
        for row in paired:
            if row["flags"]:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (root / "summary-per-benchmark.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(csv_rows)


def archive(root, remote):
    source = root / "scored"
    if not read(source / "summary.json")["complete"]:
        raise ValueError("missing complete scores")
    subprocess.run(["rclone", "copy", str(source), remote], check=True)
    subprocess.run(["rclone", "check", str(source), remote, "--download", "--one-way"], check=True)
    save(
        source / "backup.json",
        dict(
            remote=remote,
            verified=True,
            files={p.name: sha(p) for p in source.iterdir() if p.is_file() and p.name != "backup.json"},
        ),
    )
    subprocess.run(["rclone", "copyto", str(source / "backup.json"), remote.rstrip("/") + "/backup.json"], check=True)


def watch(root, expected):
    """Grade completed tasks durably on the host without touching running outputs."""
    if expected < 1:
        raise ValueError("positive expected task count required")
    while True:
        complete = 0
        for task in sorted(root.iterdir()):
            if not task.is_dir() or not (task / "status.json").exists():
                continue
            if read(task / "status.json").get("stage") != "generation_complete":
                continue
            if (task / "scored/summary.json").exists():
                complete += 1
                continue
            try:
                for mode in ("audit", "score"):
                    subprocess.run(
                        [sys.executable, "-m", "scripts.inkling_chart100_score", mode, "--root", str(task)], check=True
                    )
                complete += 1
                print(task.name, read(task / "scored/summary.json")["mean_score"], flush=True)
            except Exception as exc:
                save(task / "score-error.json", dict(error=repr(exc), time=time.time()))
                print(task.name, repr(exc), flush=True)
        if complete:
            aggregate(root)
        save(root / "scoring-status.json", dict(complete=complete, expected=expected, time=time.time()))
        if complete >= expected:
            return
        time.sleep(60)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["audit", "score", "aggregate", "archive", "watch", "finalize"])
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--remote")
    p.add_argument("--expected", type=int, default=0)
    a = p.parse_args()
    if a.mode == "watch":
        watch(a.root, a.expected)
    elif a.mode == "archive":
        if not a.remote:
            p.error("--remote required")
        archive(a.root, a.remote)
    else:
        {"audit": audit, "score": score, "aggregate": aggregate, "finalize": finalize}[a.mode](a.root)


if __name__ == "__main__":
    main()
