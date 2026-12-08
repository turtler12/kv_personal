"""Capped reranker answers plus separately completed native2048 references; no new queries."""

from __future__ import annotations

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
from scripts.inkling_query_likelihood_budget_run import SCOPE, SOURCE_QUALITY, SOURCE_RUNTIME


def verified(directory):
    receipt = read(directory / "verified.json")
    assert receipt["readback_verified"]
    for n, pin in receipt["files"].items():
        assert sha(directory / n) == pin
    return receipt


def candidate_rows(root, baseline, original_native):
    verified(baseline / "quality")
    assert sha(baseline / "quality/verified.json") == SOURCE_QUALITY
    old = {r["uid"]: r for r in map(json.loads, (baseline / "quality/paired.jsonl").read_text().splitlines())}
    original = read(baseline / "runtime-only.json")
    assert digest(original) == SOURCE_RUNTIME
    bundle = read(root / "runtime-only.json")
    reg = read(root / "registration.json")
    done = read(root / "complete.json")
    assert (
        done["complete"]
        and done["new_answers"] == 5
        and done["reused_answers"] == 7
        and done["new_rerank_queries"] == 0
    )
    assert (
        done["registration_sha256"] == digest(reg) and done["runtime_sha256"] == digest(bundle) == reg["runtime_sha256"]
    )
    assert {k: v for k, v in bundle.items() if k not in ["budget", "requests"]} == original and bundle["budget"] == 2048
    requested = {(r["uid"], r["arm"]): r for r in reg["requests"]}
    reused = {(r["uid"], r["arm"]): r for r in reg["reused"]}
    assert len(requested) == 5 and len(reused) == 7 and not set(requested) & set(reused)
    refs = {
        v["uid"]: v
        for v in read(original_native / "offline-scoring/references.json")
    }
    rows = []
    mapper = digest([bundle["policy"], CHECKPOINT])
    for job in bundle["natural"]["plan"]["items"]:
        uid = job["uid"]
        w = job["declared_window"]
        after = {}
        proof = {}
        flags = []
        for arm in ["mapped", "evidence_only"]:
            key = (uid, arm)
            before = old[uid]["answers"][arm]
            source_pin = old[uid]["provenance"][arm]["sha256"]
            if key in reused:
                assert reused[key]["prior_attempt_sha256"] == source_pin and before["finish"] == "stop"
                after[arm] = before
                proof[arm] = dict(
                    reused=True, actual_generation_cap=128, evaluation_cap=2048, prior_attempt_sha256=source_pin
                )
                continue
            assert (
                key in requested
                and requested[key]["prior_attempt_sha256"] == source_pin
                and before["finish"] == "length"
                and len(before["raw_output_ids"]) == 128
            )
            folder = root / "profiles" / str(w) / "measurements"
            dep = read(folder / "deployment.json")
            identity = verify_deployment(dict(dep, batch_size=1), dict(donor_policy=bundle["policy"]), mini_world=4)
            assert dep["adapter_id"] == mapper
            path = folder / (digest([uid, arm]) + ".json")
            raw = read(path)
            f = bundle["freeze"][uid]
            assert (
                raw["uid"] == uid
                and raw["arm"] == arm
                and raw["deployment_sha256"] == identity
                and raw["generation"] == dict(max_tokens=2048, temperature=0, seed=42)
            )
            assert (
                raw["budget_request_manifest_sha256"] == sha(root / "runtime-only.json")
                and raw["query_likelihood"]["new_rerank_model_queries"] == 0
            )
            assert raw["query_likelihood"]["rerank_receipt_sha256"] == digest(bundle["rerank_receipts"][uid])
            if arm == "mapped":
                target = verify_mapped_answer(
                    receiver_proof_view(raw, dep, timing=False),
                    dict(
                        bounded_donor_ids_sha256=f["donor"],
                        bounded_donor_tokens=1024,
                        forced_receiver_ids_sha256=f["receiver"],
                        forced_native_evidence_spans=f["spans"],
                    ),
                    mapper,
                )
            else:
                target = raw["actual_target_input_ids"]
                assert digest(target) == f["control"] and not raw["terminal"]["load_receipts"]
            assert target == before["raw_request"]["terminal"]["actual_input_ids"]
            after[arm] = score_answer(
                raw,
                dict(job, generation=dict(max_tokens=2048, temperature=0, seed=42)),
                refs[uid],
                arm,
                target,
                SMALL_REVISION,
                generation_cap=2048,
            )
            prefix = prefix_check(before["raw_output_ids"], after[arm]["raw_output_ids"])
            proof[arm] = dict(
                reused=False,
                path=str(path.relative_to(root)),
                sha256=sha(path),
                prior_attempt_sha256=source_pin,
                prefix=prefix,
                actual_generation_cap=2048,
            )
            if not prefix["matches_original_prefix"]:
                flags.append(arm + ":prefix_diverged")
            if after[arm]["score"] != before["score"]:
                flags.append(arm + ":score_changed")
            if after[arm]["finish"] == "length":
                flags.append(arm + ":still_capped")
        rows.append(
            dict(
                uid=uid,
                question=old[uid]["question"],
                gold=old[uid]["gold"],
                declared_window=w,
                original_input_ids_sha256=job["boundary"]["input_ids_sha256"],
                cap128=old[uid]["answers"],
                candidate2048=after,
                provenance=proof,
                flags=flags,
            )
        )
    assert len(rows) == 6
    return rows


def publish_rows(root, rows, summary, prefix):
    root.mkdir(parents=True, exist_ok=True)
    save(root / "summary.json", summary)
    for n, data in [("paired.jsonl", rows), ("interesting.jsonl", [r for r in rows if r["flags"]])]:
        (root / n).write_text("".join(json.dumps(x, sort_keys=True) + "\n" for x in data))
    names = ["summary.json", "paired.jsonl", "interesting.jsonl"]
    for n in names:
        publish_file(root / n, prefix + "/" + n)
    save(
        root / "verified.json",
        dict(readback_verified=True, files={n: sha(root / n) for n in names}, confirmation_release_authority=False),
    )
    publish_file(root / "verified.json", prefix + "/verified.json")


def join_native(rows, native_root):
    verified(native_root / "quality-six")
    assert read(native_root / "status.json")["stage"] == "complete"
    native = {r["uid"]: r for r in map(json.loads, (native_root / "quality-six/paired.jsonl").read_text().splitlines())}
    assert set(native) == {r["uid"] for r in rows}
    result = []
    for row in rows:
        n = native[row["uid"]]
        assert n["original_input_ids_sha256"] == row["original_input_ids_sha256"]
        after = dict(row["candidate2048"])
        provenance = dict(row["provenance"])
        flags = list(row["flags"])
        for arm in ["mini", "small"]:
            assert n["cap128"][arm] == row["cap128"][arm]
            after[arm] = n["cap2048"][arm]
            provenance[arm] = n["provenance"][arm]
            if not provenance[arm]["reused"] and not provenance[arm]["prefix"]["matches_original_prefix"]:
                flags.append(arm + ":prefix_diverged")
        if after["small"]["score"] == 1 and after["mapped"]["score"] < 1:
            flags.append("lost_native_full_credit_at2048")
        if after["mapped"]["score"] != after["evidence_only"]["score"]:
            flags.append(
                "mapped_improves_passages"
                if after["mapped"]["score"] > after["evidence_only"]["score"]
                else "mapped_hurts_passages"
            )
        result.append(
            dict(
                row,
                cap2048=after,
                provenance=provenance,
                flags=flags,
                native_budget_receipt_sha256=sha(native_root / "quality-six/verified.json"),
            )
        )
    views = {}
    for cap in ["cap128", "cap2048"]:
        full = sum(r[cap]["small"]["score"] == 1 for r in result)
        lost = sum(r[cap]["small"]["score"] == 1 and r[cap]["mapped"]["score"] < 1 for r in result)
        views[cap] = dict(
            mean_score={
                a: sum(r[cap][a]["score"] for r in result) / 6 for a in ["mini", "small", "mapped", "evidence_only"]
            },
            native_full_credit=full,
            lost_native_full_credit=lost,
            retained=(full - lost) / full if full else None,
            mapped_minus_passage_pp=100
            * sum(r[cap]["mapped"]["score"] - r[cap]["evidence_only"]["score"] for r in result)
            / 6,
        )
    return result, dict(
        complete=True,
        n=6,
        scope=SCOPE,
        views=views,
        new_rerank_queries=0,
        new_candidate_answers=5,
        reused_candidate_stops=7,
        new_native_answers_in_this_pipeline=0,
        confirmation_release_authority=False,
        no_new_independent_benchmark=True,
        selection_unchanged=True,
    )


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
            raise RuntimeError("candidate phase failed; preserve no-repeat boundary")
        if not (root / "complete.json").exists():
            time.sleep(30)
    rows = candidate_rows(root, Path(config["baseline_root"]), Path(config["original_native_root"]))
    summary = dict(
        complete_candidate_pair=True,
        n=6,
        native2048_pending=True,
        mean_score={a: sum(r["candidate2048"][a]["score"] for r in rows) / 6 for a in ["mapped", "evidence_only"]},
        new_answers=5,
        reused_stops=7,
        new_rerank_queries=0,
        confirmation_release_authority=False,
    )
    publish_rows(root / "candidate2048", rows, summary, config["archive"] + "/candidate2048")
    package = root / "candidate-evidence.tar.gz"
    with tarfile.open(package, "w:gz") as tar:
        for p in sorted(root.rglob("*")):
            if p.is_file() and p != package:
                tar.add(p, arcname=p.relative_to(root), recursive=False)
    publish_file(package, config["archive"] + "/candidate-evidence.tar.gz")
    save(
        root / "candidate-archive-verified.json",
        dict(
            readback_verified=True,
            archive_sha256=sha(package),
            candidate_receipt_sha256=sha(root / "candidate2048/verified.json"),
        ),
    )
    publish_file(root / "candidate-archive-verified.json", config["archive"] + "/candidate-archive-verified.json")
    native_root = Path(config["native_budget_root"])
    save(
        root / "join-status.json",
        dict(stage="waiting_native2048_reference_completion", candidate_quality_readback_verified=True),
    )
    while not (
        (native_root / "quality-six/verified.json").exists()
        and read(native_root / "status.json")["stage"] == "complete"
    ):
        time.sleep(30)
    paired, summary = join_native(rows, native_root)
    publish_rows(root / "quality-four-arm", paired, summary, config["archive"] + "/quality-four-arm")
    save(
        root / "join-status.json", dict(stage="complete", readback_verified=True, confirmation_release_authority=False)
    )
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    a = p.parse_args()
    run(read(a.config))
