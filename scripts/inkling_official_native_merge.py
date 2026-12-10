"""Merge the audited historical controls with newly scored Math/Dev controls."""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

from scripts.inkling_official_inventory import normalize_answer, read, save, sha


def merge(membership_path, baseline, supplemental, output):
    membership, output = read(membership_path), Path(output)
    records = {}
    pins = {str(baseline): sha(baseline), str(membership_path): sha(membership_path)}
    for line in Path(baseline).read_text().splitlines():
        row = json.loads(line)
        uid = row["uid"]
        if uid in records or uid not in membership:
            raise ValueError("unexpected historical native question")
        row = {k: v for k, v in row.items() if k not in {"mapper_digest", "fixed_policy", "flags"}}
        row["answers"] = {arm: row["answers"][arm] for arm in ("small", "big")}
        row["source"] = dict(path=str(baseline), sha256=pins[str(baseline)], population="historical controls")
        records[uid] = row
    for path in supplemental:
        source, pin = read(path), sha(path)
        pins[str(path)] = pin
        if set(source) != {"small", "big"} or set(source["small"]) != set(source["big"]):
            raise ValueError("supplemental native arms have different membership")
        for uid in source["small"]:
            if uid in records or uid not in membership:
                raise ValueError("unexpected or duplicate supplemental question")
            expected, first = membership[uid], source["small"][uid]
            records[uid] = dict(uid=uid, dataset=expected["dataset"], source_dataset=expected["source_dataset"],
                                doc=first["doc"], question=first["question"], gold=first["gold"],
                                original_input_ids_sha256=expected["original_input_ids_sha256"],
                                partition=expected["partition"], prompt_tokens=expected["prompt_tokens"], expected_n=100,
                                answers={arm: normalize_answer(source[arm][uid], expected, arm) for arm in source},
                                source=dict(path=str(path), sha256=pin, population="new native controls"))
    if set(records) != set(membership):
        raise ValueError("native controls do not cover the frozen official suite")
    grouped = defaultdict(list)
    for uid, row in records.items():
        expected = membership[uid]
        if row["dataset"] != expected["dataset"]:
            raise ValueError("native question was assigned to another benchmark")
        for arm, answer in row["answers"].items():
            generation = answer["generation"]
            choice = answer.get("options") is not None and answer.get("mean_token_nll") is not None
            if (answer["status"] != "ok" or answer["score_status"] != "scored"
                    or answer["input_ids_sha256"] != expected["original_input_ids_sha256"]
                    or answer["model_revision"] != expected["model_revisions"][arm]
                    or (generation != expected["generation"] if generation is not None else not choice)
                    or not math.isfinite(answer["score"]) or not 0 <= answer["score"] <= 1):
                raise ValueError("native answer differs from frozen input/model/generation protocol")
        grouped[row["dataset"]].append(row)
    if len(grouped) != 13 or any(len(rows) != 100 for rows in grouped.values()):
        raise ValueError("expected13 tasks with100 questions each")
    output.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(records[uid], ensure_ascii=False) + "\n" for uid in sorted(records))
    path = output / "paired.jsonl"
    if path.exists() and path.read_text() != data:
        raise ValueError("frozen native panel changed")
    path.write_text(data)
    summary = dict(complete=True, questions=1300, actual_native_answers=2600, arms={"small":"native_mini","big":"native_small"},
                   paired_sha256=sha(path), sources=pins, scope="native controls only; no new transfer quality or latency claim",
                   benchmarks={task:dict(n=len(rows), mean_score={arm:mean(x["answers"][arm]["score"] for x in rows)
                                                                          for arm in ("small","big")})
                               for task, rows in sorted(grouped.items())})
    save(output / "summary.json", summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("membership", "baseline", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--supplemental", required=True, action="append", type=Path)
    a = p.parse_args()
    print(json.dumps(merge(a.membership, a.baseline, a.supplemental, a.output)))


if __name__ == "__main__":
    main()
