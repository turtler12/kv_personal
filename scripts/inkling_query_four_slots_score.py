"""Private physical/official four-vs32 slot comparison; reuse all native/control answers."""

import argparse
import json
import subprocess as sp
import tarfile
import time
from pathlib import Path

from scripts.inkling_confirmation_release import SMALL_REVISION, verify_deployment
from scripts.inkling_confirmation_run import publish_file, read, save, sha
from scripts.inkling_linked_screen import CHECKPOINT, digest, receiver_proof_view
from scripts.inkling_long_quality_score import verify_mapped_answer
from scripts.inkling_natural_budget import prefix_check
from scripts.inkling_natural_quality_score import score_answer
from scripts.inkling_query_likelihood_budget_score import publish_rows, verified

PARENT_QUALITY = "e3c2f695f773f35106d1c8152788f262ebb0b1b77e5847de9966f0f30d37e519"


def score(root, parent, native):
    verified(parent / "candidate2048")
    assert sha(parent / "candidate2048/verified.json") == PARENT_QUALITY
    old = {r["uid"]: r for r in map(json.loads, (parent / "candidate2048/paired.jsonl").read_text().splitlines())}
    bundle = read(root / "runtime-only.json")
    decl = read(root / "predeclaration.json")
    done = read(root / "complete.json")
    assert (
        done["complete"]
        and done["n"] == 6
        and done["new_mapped_answers"] == 6
        and done["new_controls"] == done["new_native"] == done["new_selection"] == 0
    )
    assert (
        done["declaration_sha256"] == digest(decl)
        and done["runtime_sha256"] == digest(bundle) == decl["runtime_sha256"]
    )
    assert bundle["policy"]["slots"] == 4 and decl["generation"] == dict(max_tokens=2048, temperature=0, seed=42)
    assert set(old) == set(bundle["selected_jobs"])
    refs = {r["uid"]: r for r in read(native / "offline-scoring/references.json")}
    rows = []
    mapper = digest([bundle["policy"], CHECKPOINT])
    for job in bundle["natural"]["plan"]["items"]:
        uid = job["uid"]
        window = job["declared_window"]
        selected = bundle["selected_jobs"][uid]
        folder = root / "profiles" / str(window) / "measurements"
        dep = read(folder / "deployment.json")
        assert read(folder.parent / "outcome.json")["status"] == "complete"
        identity = verify_deployment(dict(dep, batch_size=1), dict(donor_policy=bundle["policy"]), mini_world=4)
        assert dep["adapter_id"] == mapper
        path = folder / (digest([uid, "mapped"]) + ".json")
        raw = read(path)
        f = bundle["freeze"][uid]
        assert (
            raw["deployment_sha256"] == identity
            and raw["generation"] == decl["generation"]
            and raw["new_selection_model_queries"] == 0
        )
        assert raw["four_slot_frozen_manifest_sha256"] == sha(root / "runtime-only.json")
        target = verify_mapped_answer(
            receiver_proof_view(raw, dep, timing=False),
            dict(
                bounded_donor_ids_sha256=f["donor"],
                bounded_donor_tokens=1024,
                forced_receiver_ids_sha256=f["receiver"],
                forced_native_evidence_spans=f["spans"],
            ),
            mapper,
            prefix_length=16,
        )
        before = old[uid]["candidate2048"]["mapped"]
        control = old[uid]["candidate2048"]["evidence_only"]
        priorids = before["raw_request"]["terminal"]["actual_input_ids"]
        assert target[:12] == priorids[:12] and target[16:] == priorids[44:]
        assert target[:12] + target[16:] == control["raw_request"]["terminal"]["actual_input_ids"]
        assert raw["selective"]["donor_input_ids"] == before["raw_request"]["selective"]["donor_input_ids"]
        audit = raw["translation"]["four_slot_physical_audit"]
        checks = audit["checks"]
        assert audit["complete"] and audit["prefix_length"] == 16 and audit["prefix_sha256"] == digest(target[:16])
        assert len(checks) == 2304 and {(c["rank"], c["visit"], c["state"]) for c in checks} == {
            (r, v, s)
            for r in range(8)
            for v in range(48)
            for s in ["cached_k", "cached_v", "conv_k", "conv_v", "conv_attn", "conv_mlp"]
        }
        assert all(
            c["rows"] == 16 - c["start"] and c["native_head_rows"] == max(0, 12 - c["start"]) and len(c["sha256"]) == 64
            for c in checks
        )
        assert audit["bins"] == selected["memory"]["bins"] and raw["capture"]["pooled_rows"] == 4
        answer = score_answer(
            raw,
            dict(job, generation=decl["generation"]),
            refs[uid],
            "mapped4",
            target,
            SMALL_REVISION,
            generation_cap=2048,
        )
        flags = []
        for a, other in [("mapped32", before), ("evidence_only", control)]:
            if answer["score"] != other["score"]:
                flags.append("mapped4_" + ("improves_" if answer["score"] > other["score"] else "hurts_") + a)
        if answer["finish"] == "length":
            flags.append("mapped4_still_capped")
        rows.append(
            dict(
                uid=uid,
                question=old[uid]["question"],
                gold=old[uid]["gold"],
                declared_window=window,
                original_input_ids_sha256=job["boundary"]["input_ids_sha256"],
                answers=dict(mapped4=answer, mapped32=before, evidence_only=control),
                native128_reference={a: old[uid]["cap128"][a] for a in ["mini", "small"]},
                historical_mapped32_cap128=old[uid]["cap128"]["mapped"],
                mapped4_vs32_output_prefix=prefix_check(before["raw_output_ids"], answer["raw_output_ids"]),
                provenance=dict(
                    new_mapped=dict(path=str(path.relative_to(root)), sha256=sha(path)),
                    reused_candidate_receipt_sha256=PARENT_QUALITY,
                ),
                flags=flags,
            )
        )
    return rows


def summarize(rows, with_native=False):
    arms = ["mapped4", "mapped32", "evidence_only"] + (["mini", "small"] if with_native else [])
    effects = {}
    for other in ["mapped32", "evidence_only"]:
        wins = sum(r["answers"]["mapped4"]["score"] > r["answers"][other]["score"] for r in rows)
        losses = sum(r["answers"]["mapped4"]["score"] < r["answers"][other]["score"] for r in rows)
        effects[other] = dict(wins=wins, losses=losses, ties=6 - wins - losses, difference_pp=100 * (wins - losses) / 6)
    result = dict(
        complete_candidate_comparison=True,
        n=6,
        mean_score={a: sum(r["answers"][a]["score"] for r in rows) / 6 for a in arms},
        paired_effects=effects,
        native2048_pending=not with_native,
        new_mapped_answers=6,
        new_selection_queries=0,
        new_control_or_native_queries=0,
        confirmation_release_authority=False,
        no_independent_benchmark=True,
        control_prompt_ids_exactly_equal=True,
        no_serving_latency_claim=True,
    )
    if with_native:
        full = sum(r["answers"]["small"]["score"] == 1 for r in rows)
        result["native_full_credit"] = full
        result["retention"] = {
            a: dict(
                retained=sum(r["answers"]["small"]["score"] == 1 and r["answers"][a]["score"] == 1 for r in rows),
                denominator=full,
            )
            for a in ["mapped4", "mapped32", "evidence_only"]
        }
    return result


def run(config):
    root = Path(config["output"])
    root.mkdir(parents=True, exist_ok=True)
    while not (root / "complete.json").exists():
        ssh = (
            "ssh -i "
            + config["reader_key"]
            + " -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile="
            + config["primary_hostkey"]
        )
        sp.run(["rsync", "-rt", "-e", ssh, config["remote_source"], str(root) + "/"], check=True)
        if (root / "status.json").exists() and read(root / "status.json")["stage"] == "failed":
            raise RuntimeError("owned model phase failed; no automatic repeat")
        if not (root / "complete.json").exists():
            time.sleep(30)
    rows = score(root, Path(config["parent_root"]), Path(config["original_native_root"]))
    publish_rows(root / "candidate-comparison", rows, summarize(rows), config["archive"] + "/candidate-comparison")
    package = root / "evidence.tar.gz"
    with tarfile.open(package, "w:gz") as tar:
        for p in sorted(root.rglob("*")):
            if p.is_file() and p != package:
                tar.add(p, arcname=p.relative_to(root), recursive=False)
    publish_file(package, config["archive"] + "/evidence.tar.gz")
    save(
        root / "archive-verified.json",
        dict(
            readback_verified=True,
            archive_sha256=sha(package),
            quality_receipt_sha256=sha(root / "candidate-comparison/verified.json"),
        ),
    )
    publish_file(root / "archive-verified.json", config["archive"] + "/archive-verified.json")
    native = Path(config["native_budget_root"])
    save(root / "join-status.json", dict(stage="waiting_native2048", candidate_complete_readback=True))
    while not ((native / "quality-six/verified.json").exists() and read(native / "status.json")["stage"] == "complete"):
        time.sleep(30)
    verified(native / "quality-six")
    native_rows = {r["uid"]: r for r in map(json.loads, (native / "quality-six/paired.jsonl").read_text().splitlines())}
    assert set(native_rows) == {r["uid"] for r in rows}
    for row in rows:
        n = native_rows[row["uid"]]
        assert n["original_input_ids_sha256"] == row["original_input_ids_sha256"]
        for arm in ["mini", "small"]:
            assert n["cap128"][arm] == row["native128_reference"][arm]
            row["answers"][arm] = n["cap2048"][arm]
        row["native2048_receipt_sha256"] = sha(native / "quality-six/verified.json")
        if row["answers"]["small"]["score"] == 1 and row["answers"]["mapped4"]["score"] < 1:
            row["flags"].append("lost_native2048_full_credit")
    publish_rows(root / "five-arm-quality", rows, summarize(rows, True), config["archive"] + "/five-arm-quality")
    save(root / "join-status.json", dict(stage="complete", readback_verified=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    a = p.parse_args()
    run(read(a.config))
