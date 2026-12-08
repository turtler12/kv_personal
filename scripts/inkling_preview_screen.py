"""Screen an eight-token dual-preview policy using observed development outputs."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean


def accepts(mapped, passage):
    left, right = [a.get("raw_response", a) for a in (mapped, passage)]
    x, y = left["raw_output_ids"], right["raw_output_ids"]
    if len(x) >= 8 and len(y) >= 8:
        return x[:8] == y[:8]
    return left["finish"] == right["finish"] == "stop" and x == y


def screen(data):
    results = []
    tasks = defaultdict(list)
    for row, mini, native, mapped, passage, preview in data:
        accepted = preview and accepts(mapped, passage)
        selected = mapped if accepted else native
        answers = {}
        for key, a in (
            ("mini", mini),
            ("native_small", native),
            ("mapped", mapped),
            ("passage", passage),
            ("service", selected),
        ):
            raw = a.get("raw_response", a)
            answers[key] = dict(answer=raw.get("text", a.get("answer")), score=a["score"], finish=raw["finish"])
        result = dict(
            uid=row["uid"],
            question=row["question"],
            gold=row["gold"],
            preview=preview,
            accepted=accepted,
            answers=answers,
            lost_native_full=native["score"] == 1 and selected["score"] < 1,
        )
        results.append(result)
        tasks[native.get("benchmark", "LongBench2")].append(result)
    if len({r["uid"] for r in results}) != len(results):
        raise ValueError("duplicate prompt")
    native_full = sum(r["answers"]["native_small"]["score"] == 1 for r in results)
    lost = sum(r["lost_native_full"] for r in results)
    n_preview = sum(r["preview"] for r in results)
    n_accept = sum(r["accepted"] for r in results)
    macro = {
        a: mean(mean(r["answers"][a]["score"] for r in task) for task in tasks.values())
        for a in ("native_small", "service")
    }
    qualifies = bool(
        n_preview
        and native_full
        and n_accept / n_preview >= 0.5
        and (native_full - lost) / native_full >= 0.95
        and macro["service"] >= macro["native_small"] - 0.03
    )
    return dict(
        n=len(results),
        preview=n_preview,
        accepted=n_accept,
        native_full=native_full,
        accepted_native_full=sum(r["accepted"] and r["answers"]["native_small"]["score"] == 1 for r in results),
        accepted_retained=sum(
            r["accepted"] and r["answers"]["native_small"]["score"] == 1 and not r["lost_native_full"] for r in results
        ),
        retained=native_full - lost,
        macro=macro,
        development_quality_and_coverage_gate=qualifies,
        no_timing_claim=True,
    ), results


def load(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    base = args.results / "anchor-development-long32"

    def arm(r, k):
        return r["answers"][k]

    genuine = load(base / "mapped/paired.jsonl")
    controls = {r["uid"]: arm(r, "mapped") for r in load(base / "control/paired.jsonl")}
    mixed = load(base / "service/paired.jsonl")
    natural = load(args.results / "natural-budget-diagnostics/query-likelihood/quality/paired.jsonl")
    panels = {
        "genuine32": [(r, arm(r, "small"), arm(r, "big"), arm(r, "mapped"), controls[r["uid"]], True) for r in genuine],
        "routed64": [
            (
                r,
                arm(r, "small"),
                arm(r, "big"),
                arm(r, "mapped"),
                arm(r, "evidence_only"),
                r["route"]["route"] == "transfer",
            )
            for r in mixed
        ],
        "natural6": [
            (r, arm(r, "mini"), arm(r, "small"), arm(r, "mapped"), arm(r, "evidence_only"), True) for r in natural
        ],
    }
    out = args.results / "preview-eight"
    out.mkdir(exist_ok=True)
    summary = {}
    for name, data in panels.items():
        summary[name], rows = screen(data)
        (out / (name + "-paired.jsonl")).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
