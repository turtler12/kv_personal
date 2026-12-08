"""Complete four-arm prospective16 grading and paired immutable Q/A publication."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from scripts.inkling_anchor_holdout_prepare import MAPPER
from scripts.inkling_confirmation_run import publish_file, read, save, sha
from scripts.inkling_paired_quality import summarize
from scripts.inkling_quality import digest
from scripts.inkling_score_candidate import export_records


def score(root):
    cfg = read(root / "config.json")
    registration = read(root / "inputs/registration.json")
    receipt = read(root / "model-verified.json")
    if not receipt["readback_verified"] or receipt["n"] != 16 or receipt["answers"] != 64:
        raise ValueError("not all four arms complete")
    for name, pin in receipt["files"].items():
        p = Path(name)
        if p.is_absolute() or ".." in p.parts or sha(root / p) != pin:
            raise ValueError("raw actual evidence changed")
    native, candidate = read(root / "native-plan.json"), read(root / "candidate/plan.json")
    if native != read(root / "inputs/native-plan.json") or candidate != read(root / "inputs/candidate-plan.json"):
        raise ValueError("frozen plans changed")
    complete = read(root / "candidate/completion.json")
    if not complete["complete"] or complete["n"] != 16 or complete["answers"] != 32 or complete["posthoc_development"]:
        raise ValueError("candidate prospective proof incomplete")
    jobs = {j["uid"]: j for j in native["items"]}
    manifest = native["quality"]["manifest"]
    scoring = read(cfg["scoring_config"])["scoring"]
    exported = {}
    for label, folder, variant, plan in [
        ("small", "native-mini/responses/small", "small", native),
        ("big", "native-small/responses/big", "big", native),
        ("mapped", "candidate/replay-responses/mapped_replay", "mapped_replay", candidate),
        ("evidence_only", "candidate/replay-responses/evidence_only", "evidence_only", candidate),
    ]:
        actual = {u: read(root / folder / (digest(u) + ".json")) for u in jobs}
        if label == "mapped" and any(
            r["mapping_receipt"]["translation"]["mapper_sha256"] != MAPPER for r in actual.values()
        ):
            raise ValueError("actual mapper changed")
        rows = export_records(plan, actual, variant, scoring=scoring)
        if len(rows) != 16 or not all(r["score_status"] == "scored" for r in rows):
            raise ValueError("all official16 scores required")
        exported[label] = {r["uid"]: r for r in rows}
    paired = []
    for uid in jobs:
        answers = {arm: rows[uid] for arm, rows in exported.items()}
        flags = []
        if answers["big"]["score"] == 1 and answers["mapped"]["score"] < 1:
            flags.append("lost_native_full_credit")
        effect = answers["mapped"]["score"] - answers["evidence_only"]["score"]
        if effect:
            flags.append("adapter_improves_passage" if effect > 0 else "adapter_hurts_passage")
        if any(a["raw_response"]["finish"] == "length" for a in answers.values()):
            flags.append("generation_budget_reached")
        paired.append(
            dict(
                uid=uid, question=answers["big"]["question"], gold=answers["big"]["gold"], answers=answers, flags=flags
            )
        )
    metric = summarize(
        manifest,
        [r["answers"][a] for r in paired for a in ("small", "big", "mapped")],
        seed=registration["statistics"]["seed"],
    )
    effects = summarize(
        manifest,
        [
            dict(r["answers"][src], arm=dst)
            for r in paired
            for src, dst in [("small", "small"), ("evidence_only", "big"), ("mapped", "mapped")]
        ],
        seed=registration["statistics"]["seed"],
    )
    for old, new in [
        ("candidate_minus_small_pp", "candidate_minus_passage_pp"),
        ("native_small_full_credit", "passage_full_credit"),
        ("lost_native_small_full_credit", "lost_passage_full_credit"),
        ("native_small_full_credit_retained", "passage_full_credit_retained"),
    ]:
        effects[new] = effects.pop(old)
    effects.pop("operational_near_target_point_estimate", None)
    control = summarize(
        manifest,
        [
            dict(r["answers"][src], arm=dst)
            for r in paired
            for src, dst in [("small", "small"), ("big", "big"), ("evidence_only", "mapped")]
        ],
        seed=registration["statistics"]["seed"],
    )
    acceptance = registration["heldout_acceptance"]
    passed = (
        metric["candidate_minus_small_pp"] >= acceptance["macro_gap_min_pp"]
        and metric["native_small_full_credit"] >= acceptance["native_full_credit_min"]
        and metric["native_small_full_credit_retained"] >= acceptance["native_full_credit_retention_min"]
    )
    delta = [r["answers"]["mapped"]["score"] - r["answers"]["evidence_only"]["score"] for r in paired]
    result = dict(
        complete=True,
        n_per_arm=16,
        arms=4,
        quality=metric,
        passage_control=control,
        adapter_effect=effects,
        adapter_wins=sum(x > 0 for x in delta),
        adapter_losses=sum(x < 0 for x in delta),
        adapter_ties=sum(x == 0 for x in delta),
        prospective_point_threshold_passed=passed,
        registration_sha256=registration["registration_sha256"],
        original_global_confirmation_consumed=False,
        no_latency_claim=True,
        question_level_locomo_holdout=True,
        selection_frozen_before_viewing_anchor_development_outcomes=True,
        population_equivalence_claim=False,
        model_evidence_receipt_sha256=sha(root / "model-verified.json"),
    )
    return paired, result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    a = p.parse_args()
    root = a.root
    while not (root / "model-verified.json").exists():
        if (root / "status.json").exists() and read(root / "status.json").get(
            "stage"
        ) == "rejected_complete_development":
            return
        time.sleep(30)
    paired, result = score(root)
    out = root / "quality"
    out.mkdir(exist_ok=True)
    save(out / "summary.json", result)
    for name, rows in [("paired.jsonl", paired), ("interesting.jsonl", [r for r in paired if r["flags"]])]:
        (out / name).write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    prefix = read(root / "config.json")["archive"] + "/quality"
    files = {p.name: sha(p) for p in out.iterdir() if p.name in {"summary.json", "paired.jsonl", "interesting.jsonl"}}
    for name in files:
        publish_file(out / name, prefix + "/" + name)
    save(out / "verified.json", dict(readback_verified=True, files=files, original_global_confirmation_consumed=False))
    publish_file(out / "verified.json", prefix + "/verified.json")
    save(out / "status.json", dict(stage="complete", receipt_sha256=sha(out / "verified.json")))


if __name__ == "__main__":
    main()
