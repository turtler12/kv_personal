"""Locate RULER needle answers in the actual transferred or native-tail tokens."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

from tokenizers import Tokenizer

from scripts.inkling_official_inventory import read, save, sha

ARMS = ("mini", "small", "transfer", "prior_transfer")


def members(path):
    rows = {}
    with path.open() as f:
        for line in f:
            if "ruler@off" in line:
                row = json.loads(line)
                if row["uid"].startswith("ruler@off:"):
                    assert row["uid"] not in rows
                    rows[row["uid"]] = row
    assert len(rows) == 100
    return rows


def contains(text, word):
    return bool(re.search(r"(?<![\w-])" + re.escape(word) + r"(?![\w-])", text.casefold()))


def summarize(rows, by):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row[by]].append(row)
    return {
        key: dict(
            n=len(items),
            prompts=len({x["uid"] for x in items}),
            **{arm: mean(x[arm] for x in items) for arm in ARMS},
        )
        for key, items in grouped.items()
    }


def audit(plans, paired, prior, tok):
    jobs = {j["uid"]: j for j in plans["items"]}
    assert paired.keys() == prior.keys() == jobs.keys()
    responses, units = [], []
    for uid, rr in paired.items():
        job, old = jobs[uid], prior[uid]
        ab = job["boundary"]
        ids = ab["input_ids"]
        h, stop = ab["mapped_token_slice"]
        n = job["prefix_length"]
        current = rr["answers"]
        previous = old["answers"]["mapped"]
        assert (
            ab["input_ids_sha256"]
            == rr["original_input_ids_sha256"]
            == previous["original_input_ids_sha256"]
            == current["mapped"]["input_ids_sha256"]
        )
        assert previous["generation"] == current["mapped"]["generation"] == job["generation"]
        assert previous["injected_prefix_tokens"] == rr["actual_translated_prefix_tokens"] == n
        assert stop - n == job["repair"]["native_recomputed_original_tokens"]
        assert old["gold"] == rr["gold"] and old["question"] == rr["question"]
        benchmark = uid.split(":")[1].rsplit("-", 1)[0].split("-", 1)[1]
        answers = dict(zip(ARMS, [current["small"], current["big"], current["mapped"], previous], strict=True))
        scores = {arm: out["score"] for arm, out in answers.items()}
        assert all(isinstance(v, (float, int)) and 0 <= v <= 1 for v in scores.values())
        responses.append(dict(uid=uid, subtask=benchmark, **scores))
        if not benchmark.startswith("niah_"):
            continue
        body, tail = (tok.decode(ids[a:b], skip_special_tokens=False).casefold() for a, b in ((h, n), (n, stop)))
        for term in dict.fromkeys(json.loads(rr["gold"])):
            term = term.strip().casefold()
            assert term and not contains(rr["question"], term)
            found = (contains(body, term), contains(tail, term))
            location = {(True, False): "mapped only", (False, True): "tail only", (True, True): "both regions"}.get(
                found, "neither region"
            )
            present = {arm: contains(out["answer_raw"] or "", term) for arm, out in answers.items()}
            raw = {
                arm: contains(
                    (out.get("raw_output_text") or (out.get("raw_response") or {}).get("raw_output_text", "")), term
                )
                for arm, out in answers.items()
            }
            units.append(dict(uid=uid, subtask=benchmark, term=term, location=location, **present, any_generated=raw))
    return dict(
        official_by_subtask=summarize(responses, "subtask"),
        official_mean={arm: mean(r[arm] for r in responses) for arm in ARMS},
        needles=dict(
            scope="Literal answer occurrence in original document only. Other RULER tasks excluded. A prompt with multiple needles contributes one item per unique required string. Raw text includes the entire generation.",
            answer_text=summarize(units, "location"),
            any_generated=summarize([{**r, **r["any_generated"]} for r in units], "location"),
            prompts=len({r["uid"] for r in units}),
        ),
        questions=responses,
        units=units,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("plan", "paired", "prior", "tokenizer", "output"):
        p.add_argument("--" + arg, type=Path, required=True)
    a = p.parse_args()
    plan = read(a.plan)
    result = audit(plan, members(a.paired), members(a.prior), Tokenizer.from_file(str(a.tokenizer)))
    save(
        a.output,
        dict(
            **result,
            inputs=dict(plan=sha(a.plan), prior=sha(a.prior), tokenizer=sha(a.tokenizer)),
            candidate=members(a.paired)[plan["items"][0]["uid"]]["recipe_digest"],
        ),
    )
    print(json.dumps({k: result[k] for k in ("official_mean", "needles")}, indent=2))
