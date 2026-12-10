"""Join actual native and translated development answers with immutable prompts."""

import argparse
import json
from pathlib import Path

from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest


def ledger(a):
    plan = json.loads(a.plan.read_text())
    native = json.loads((a.root / "native/summary.json").read_text())
    assert native["complete"]
    controls = {(r["uid"], r["arm"]): r for r in native["records"]}
    tables = {}
    for label in a.candidates:
        summary = json.loads((a.root / label / "summary.json").read_text())
        assert summary["complete"] and len(summary["records"]) == len(plan["items"])
        tables[label] = {r["uid"]: r for r in summary["records"]}
    records = []
    for item in plan["items"]:
        uid = item["uid"]
        pin = digest(item["boundary"]["input_ids"])
        answers = {arm: controls[uid, arm] for arm in ("native-mini", "native-small")}
        answers.update({label: table[uid] for label, table in tables.items()})
        assert all(row["input_ids_sha256"] == pin and row["status"] == "ok" for row in answers.values())
        flags = []
        for label in a.candidates:
            row = answers[label]
            if answers["native-small"]["correct"] and not row["correct"]:
                flags.append(f"{label}:lost_native_answer")
            if row["correct"] and "ridge48" in answers and not answers["ridge48"]["correct"]:
                flags.append(f"{label}:recovered_ridge_failure")
            if row["result"]["response"].get("truncated"):
                flags.append(f"{label}:generation_capped")
        records.append(
            dict(
                uid=uid,
                messages=item["messages"],
                input_ids=item["boundary"]["input_ids"],
                input_ids_sha256=pin,
                generation=item["generation"],
                gold=answers["native-small"]["gold"],
                answers={
                    label: dict(
                        correct=r["correct"],
                        response=r["result"]["response"],
                        source=str(a.root / ("native" if label.startswith("native-") else label) / "summary.json"),
                    )
                    for label, r in answers.items()
                },
                flags=flags,
            )
        )
    totals = {label: sum(r["answers"][label]["correct"] for r in records) for label in records[0]["answers"]}
    atomic_write(
        a.output,
        dict(
            scope="synthetic development, not official test",
            n=len(records),
            plan_sha256=file_digest(a.plan),
            correct=totals,
            records=records,
        ),
    )
    print(json.dumps(totals), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "root", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--candidates", nargs="+", required=True)
    ledger(p.parse_args())
