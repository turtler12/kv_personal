"""Audit per-item real-development oracle answers against archived native controls."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(candidate, reference):
    common = 0
    for left, right in zip(candidate, reference, strict=False):
        if left != right:
            break
        common += 1
    return dict(
        shared_prefix_tokens=common,
        complete_sequence_equal=candidate == reference,
        candidate_tokens=len(candidate),
        native_tokens=len(reference),
    )


def report(queue_root, controls_path):
    queue = read(queue_root / "queue.json")
    controls = {r["uid"]: r for r in map(json.loads, controls_path.read_text().splitlines())}
    variants, rows, pending = {}, [], []
    for case in queue["cases"]:
        if not case["oracle_only"]:
            continue
        root = queue_root / case["root"]
        summary = root / "summary.json"
        if not summary.exists():
            pending.append(case["name"])
            continue
        data, plan = read(summary), read(root / "plan.json")
        assert data["complete"] and data["oracle_only"] and not data["deployable"]
        assert plan["plan_sha256"] == case["plan_sha256"]
        jobs = {j["uid"]: j for j in plan["items"]}
        assert {r["uid"] for r in data["rows"]} == set(jobs)
        selected = []
        for row in data["rows"]:
            job, control, response = jobs[row["uid"]], controls[row["uid"]], row["response"]
            native = control["answers"]["big"]
            expected = job["boundary"]["input_ids_sha256"]
            assert (
                control["input_ids_sha256"]
                == response["original_input_ids_sha256"]
                == response["actual_input_ids_sha256"]
                == expected
            )
            assert response["status"] == "ok" and sorted(r["rank"] for r in response["load_receipts"]) == list(range(8))
            assert (
                response["generation"] == job["generation"] == native["generation"]
                and job["generation"]["max_tokens"] == 2048
            )
            assert row["full_budget"] and row["scoring"]["score_status"] == "scored"
            parsed = response["response"]
            ids = response["raw_generation"]["token_ids"]
            reference = native["raw_response"]["raw_output_ids"]
            item = dict(
                uid=row["uid"],
                variant=case["name"],
                oracle_only=True,
                deployable=False,
                prompt_sha256=expected,
                score=row["scoring"]["score"],
                native_score=native["score"],
                finish=parsed["finish"],
                capped=parsed["finish"] == "length",
                generation=job["generation"],
                question=native["question"],
                gold=native["gold"],
                answer=parsed["text"],
                native_answer=native["answer_raw"],
                answer_ids=ids,
                native_answer_ids=reference,
                token_comparison=compare(ids, reference),
                load_ranks=list(range(8)),
                source_summary_sha256=sha(summary),
            )
            selected.append(item)
            rows.append(item)
        variants[case["name"]] = dict(
            n=len(selected),
            mean_score=mean(r["score"] for r in selected),
            native_mean_score=mean(r["native_score"] for r in selected),
            capped=sum(r["capped"] for r in selected),
            native_equal_sequences=sum(r["token_comparison"]["complete_sequence_equal"] for r in selected),
        )
    return dict(
        complete=not pending,
        oracle_only=True,
        deployable=False,
        pending=pending,
        variants=variants,
        rows=rows,
        queue_sha256=sha(queue_root / "queue.json"),
        native_controls_sha256=sha(controls_path),
        interpretation="Archived native controls may use different chunk/batch execution; native_all is the reload boundary control. No oracle is a serving candidate.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("queue-root", "native-controls", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    result = report(a.queue_root, a.native_controls)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(dict(variants=result["variants"], pending=result["pending"])))
