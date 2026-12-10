"""Join real benchmark-development answers without hiding partial or capped rows."""

import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def report(root, output):
    records = []
    totals = {}
    for panel, label in [
        ("benchmark-development8", "aux17-actual-dev8"),
        ("benchmark-development-mrcr2", "aux17-actual-mrcr2"),
    ]:
        plan = read(root / "official-benchmark-dev" / panel / "tail64-plan.json")
        items = {v["uid"]: v for v in plan["quality"]["manifest"]["items"]}
        path = root / "dev" / label / "summary.json"
        rows = {v["uid"]: v for v in read(path)["records"]} if path.exists() else {}
        controls = {}
        if panel == "benchmark-development8":
            for row in map(
                json.loads, (root / "official-benchmark-dev" / panel / "native-controls.jsonl").read_text().splitlines()
            ):
                controls[row["uid"]] = {
                    arm: dict(score=v["score"], response=v["raw_response"], generation=v["generation"], source_record=v)
                    for arm, v in zip(("mini", "small"), (row["answers"]["small"], row["answers"]["big"]), strict=True)
                }
                controls[row["uid"]]["input_ids_sha256"] = row["input_ids_sha256"]
        else:
            native_path = root / "dev/native-actual-mrcr2/summary.json"
            if native_path.exists():
                for row in read(native_path)["records"]:
                    if row["status"] != "ok":
                        continue
                    controls.setdefault(row["uid"], {"input_ids_sha256": row["input_ids_sha256"]})[
                        row["arm"].removeprefix("native-")
                    ] = dict(
                        score=row["scoring"]["score"],
                        response=row["result"]["response"],
                        generation=row["result"]["generation"],
                        source_record=row,
                    )
        for job in plan["items"]:
            uid = job["uid"]
            pin = digest(job["boundary"]["input_ids"])
            answers = dict(controls.get(uid, {}))
            if answers:
                assert answers.pop("input_ids_sha256") == pin
            mapped = rows.get(uid)
            if mapped and mapped["status"] == "ok":
                assert mapped["input_ids_sha256"] == pin
                answers["mapped"] = dict(
                    score=mapped["scoring"]["score"],
                    response=mapped["result"]["response"],
                    generation=mapped["result"]["generation"],
                    source_record=mapped,
                )
            flags = []
            if "mapped" in answers:
                if "small" in answers and answers["mapped"]["score"] < answers["small"]["score"]:
                    flags.append("lost_native_small_quality")
                if answers["mapped"]["response"].get("truncated"):
                    flags.append("mapped_generation_capped")
                if answers["mapped"]["response"].get("looped"):
                    flags.append("mapped_output_loop")
            for arm, answer in answers.items():
                totals.setdefault(items[uid]["eval_id"], {}).setdefault(arm, []).append(answer["score"])
            records.append(
                dict(
                    uid=uid,
                    item=items[uid],
                    messages=job["messages"],
                    input_ids=job["boundary"]["input_ids"],
                    input_ids_sha256=pin,
                    answers=answers,
                    flags=flags,
                )
            )
    value = dict(
        scope="small benchmark development panel, not official test",
        complete=all(set(r["answers"]) == {"mini", "small", "mapped"} for r in records),
        records=records,
        scores={
            task: {arm: dict(n=len(values), mean=sum(values) / len(values)) for arm, values in arms.items()}
            for task, arms in totals.items()
        },
    )
    output.write_text(json.dumps(value, indent=2) + "\n")
    print(json.dumps({"complete": value["complete"], "scores": value["scores"]}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    report(a.root, a.output)
