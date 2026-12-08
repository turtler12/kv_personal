"""Locate reference literals in the exact original, replay and donor inputs after scoring."""

import argparse
import json
from pathlib import Path


def audit(plan, scores, decode):
    cases = []
    for item in plan["items"]:
        uid = item["uid"]
        if "niah_multivalue" not in uid:
            continue
        row = scores[uid]
        gold = json.loads(row["gold"]) if isinstance(row["gold"], str) else row["gold"]
        sources = {
            "original": item["replay"]["original_boundary"]["input_ids"],
            "small_replay": item["replay"]["compressed_input_ids"],
            "mini": item["selective"]["donor_input_ids"],
        }
        texts = {arm: decode(ids) for arm, ids in sources.items()}
        cases.append(dict(
            uid=uid, reference_values=gold,
            whole_literal_present={arm: [v for v in gold if v in text] for arm, text in texts.items()},
            mapped_score=row["answers"]["mapped"]["score"], native_score=row["answers"]["big"]["score"],
        ))
    return cases


if __name__ == "__main__":
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "scores", "tokenizer"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    rows = [json.loads(line) for line in args.scores.read_text().splitlines()]
    result = audit(json.loads(args.plan.read_text()), {row["uid"]: row for row in rows},
                   lambda ids: tokenizer.decode(ids, skip_special_tokens=False))
    print(json.dumps(result, indent=2))
