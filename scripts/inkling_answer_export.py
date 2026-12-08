"""Write compact Q/A rows alongside the original three-arm scored records."""

import argparse
import hashlib
import json
from pathlib import Path


def compact(row, source_line):
    answers = {}
    for source, label in (("small", "mini"), ("big", "native_small"), ("mapped", "service")):
        result = row["answers"][source]
        raw = result["raw_response"]
        answers[label] = dict(
            answer=raw["text"], score=result["score"], finish=raw["finish"], generated_tokens=result["gen_tokens"]
        )
    chosen = row["answers"]["mapped"]
    route = row.get("route", {}).get("route") or chosen["execution_mode"]
    flags = list(row["flags"])
    native, service = answers["native_small"]["score"], answers["service"]["score"]
    if service != native:
        flags.append("lower_score_than_native" if service < native else "higher_score_than_native")
    if any(a["finish"] == "length" for a in answers.values()):
        flags.append("generation_cap_reached")
    return dict(
        uid=row["uid"],
        question=row["question"],
        gold=row["gold"],
        route=route,
        answers=answers,
        flags=list(dict.fromkeys(flags)),
        source_line_sha256=hashlib.sha256(source_line).hexdigest(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paired", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.paired.open("rb") as source:
        rows = [compact(json.loads(line), line) for line in source]
    if len({r["uid"] for r in rows}) != len(rows):
        raise ValueError("duplicate question")
    args.output.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


if __name__ == "__main__":
    main()
