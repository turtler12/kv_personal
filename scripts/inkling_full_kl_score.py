"""Private saved-answer join: full-KL candidate vs immutable native/map/evidence."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import fmean

from scripts.inkling_dense_hidden_run import save
from scripts.inkling_question_residual_run import read, sha
from scripts.inkling_score_candidate import export_records, plan_digest

REFERENCE_RECEIPT = "5617c57fe95eb373c86e426022baea9a9c96e20ab1215040d48a2a7361b8c8ba"


def score(directory, references, scoring):
    directory, references = Path(directory), Path(references)
    receipt = read(references / "verified.json")
    if (
        read(references / "status.json")["stage"] != "complete"
        or not receipt["readback_verified"]
        or sha(references / "verified.json") != REFERENCE_RECEIPT
        or receipt["files"]["all-long-paired.jsonl"] != sha(references / "all-long-paired.jsonl")
    ):
        raise ValueError("immutable complete32 baseline/control receipt differs")
    originals = {r["uid"]: r for r in map(json.loads, (references / "all-long-paired.jsonl").read_text().splitlines())}
    plan, completion = read(directory / "plan.json"), read(directory / "completion.json")
    if not completion["complete"] or completion["n"] != 4 or completion["plan_sha256"] != plan["plan_sha256"]:
        raise ValueError("four complete locked candidate answers required")
    records = {}
    for job in plan["items"]:
        uid = job["uid"]
        path = directory / "replay-responses/mapped_replay" / (plan_digest(uid) + ".json")
        if sha(path) != completion["records"][uid]:
            raise ValueError("candidate answer changed after completion")
        records[uid] = read(path)
        original = originals[uid]["answers"]
        if (
            records[uid]["actual_input_ids"] != original["mapped"]["actual_input_ids"]
            or records[uid]["generation"] != original["mapped"]["generation"]
        ):
            raise ValueError("candidate changed matched baseline input/budget")
        ids = records[uid]["actual_input_ids"]
        if ids[:12] + ids[44:] != original["evidence_only"]["actual_input_ids"]:
            raise ValueError("passage-only control differs from candidate evidence/question")
        if records[uid]["mapping_receipt"]["translation"]["mapper_sha256"] != completion["mapper_sha256"]:
            raise ValueError("different actual loaded mapper")
    rows = export_records(plan, records, "mapped_replay", scoring=scoring)
    paired = []
    for row in rows:
        original = originals[row["uid"]]
        if (
            row["score_status"] != "scored"
            or row["question"] != original["question"]
            or row["gold"] != original["gold"]
        ):
            raise ValueError("unscored or changed canonical question/gold")
        for arm in ("big", "mapped", "evidence_only"):
            if original["answers"][arm]["score_status"] != "scored":
                raise ValueError("incomplete immutable controls")
        paired.append(
            dict(
                uid=row["uid"],
                question=row["question"],
                gold=row["gold"],
                answers={**original["answers"], "full_kl": row},
                mapping_receipt=records[row["uid"]]["mapping_receipt"],
            )
        )
    out = directory / "quality"
    out.mkdir(exist_ok=False)
    (out / "paired.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in paired))
    summary = dict(
        n=4,
        fully_scored=True,
        scope="fixed four development diagnostics; no seal",
        means={
            a: fmean(r["answers"][a]["score"] for r in paired)
            for a in ("small", "big", "mapped", "evidence_only", "full_kl")
        },
        candidate_native_full_credit_retained=sum(
            r["answers"]["big"]["score"] == 1 and r["answers"]["full_kl"]["score"] == 1 for r in paired
        ),
        native_full_credit=sum(r["answers"]["big"]["score"] == 1 for r in paired),
        plan_sha256=plan["plan_sha256"],
        mapper_sha256=completion["mapper_sha256"],
        locked_sha256=completion["locked_sha256"],
        reference_receipt_sha256=REFERENCE_RECEIPT,
        promotion_authorized=False,
        external_publication=False,
    )
    save(out / "summary.json", summary)
    save(
        out / "physical-files.json",
        {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.is_file()},
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--scoring-config", type=Path)
    args = parser.parse_args()
    print(json.dumps(score(args.directory, args.references, read(args.scoring_config) if args.scoring_config else {})))
