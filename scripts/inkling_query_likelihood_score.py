"""Strict private six-case scoring and archive for actual-Mini likelihood reranking."""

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
from scripts.inkling_natural_budget import verify_source
from scripts.inkling_natural_quality_score import score_answer


def score(root, native_root, expected_declaration=None):
    old = {r["uid"]: r for r in verify_source(native_root)}
    done = read(root / "complete.json")
    bundle = read(root / "runtime-only.json")
    decl = read(root / "predeclaration.json")
    selected = read(root / "selection-complete.json")
    if expected_declaration is not None:
        assert digest(decl) == expected_declaration, "pre-query declaration changed"
    assert done["complete"] and done["n"] == 6 and done["answers"] == 12 and done["rerank_requests"] == 192
    assert done["runtime_sha256"] == digest(bundle) == selected["runtime_sha256"]
    assert selected["declaration_sha256"] == digest(decl) and decl["uids"] == sorted(old)
    assert done["original_plan_sha256"] == bundle["natural"]["plan"]["plan_sha256"]
    assert not decl["confirmation_release_authority"] and not decl["prospective_release_authority"]
    refs = {v["uid"]: v for v in read(native_root / "offline-scoring/references.json")}
    mapper = digest([bundle["policy"], CHECKPOINT])
    paired = []
    for job in bundle["natural"]["plan"]["items"]:
        uid = job["uid"]
        window = job["declared_window"]
        folder = root / "profiles" / str(window) / "measurements"
        assert read(root / "profiles" / str(window) / "outcome.json")["status"] == "complete"
        dep = read(folder / "deployment.json")
        identity = verify_deployment(dict(dep, batch_size=1), dict(donor_policy=bundle["policy"]), mini_world=4)
        assert dep["adapter_id"] == mapper and dep["plan_sha256"] == bundle["natural"]["plan"]["plan_sha256"]
        rerank = bundle["rerank_receipts"][uid]
        assert read(root / "rerank" / (digest(uid) + ".json")) == rerank
        assert digest(bundle["shortlists"]) == decl["shortlists_sha256"]
        assert rerank["prepared_sha256"] == digest(bundle["shortlists"][uid]) and len(rerank["rows"]) == 32
        answers = dict(mini=old[uid]["answers"]["mini"], small=old[uid]["answers"]["small"])
        proof = {}
        for arm in ["mapped", "evidence_only"]:
            path = folder / (digest([uid, arm]) + ".json")
            raw = read(path)
            f = bundle["freeze"][uid]
            assert raw["uid"] == uid and raw["deployment_sha256"] == identity and raw["policy"] == bundle["policy"]
            assert raw["query_likelihood"]["rerank_receipt_sha256"] == digest(rerank)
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
                assert not raw["native_head_amortized"]
            else:
                target = raw["actual_target_input_ids"]
                assert digest(target) == f["control"] and not raw["terminal"]["load_receipts"]
            answers[arm] = score_answer(raw, job, refs[uid], arm, target, SMALL_REVISION)
            proof[arm] = dict(path=str(path.relative_to(root)), sha256=sha(path))
        a = answers
        flags = []
        if a["small"]["score"] == 1 and a["mapped"]["score"] < 1:
            flags.append("lost_native_full_credit")
        if a["mapped"]["score"] != a["evidence_only"]["score"]:
            flags.append(
                "mapped_improves_passages"
                if a["mapped"]["score"] > a["evidence_only"]["score"]
                else "mapped_hurts_passages"
            )
        if any(x["finish"] == "length" for x in a.values()):
            flags.append("length_cap")
        paired.append(
            dict(
                uid=uid,
                question=old[uid]["question"],
                gold=old[uid]["gold"],
                declared_window=window,
                original_input_ids_sha256=job["boundary"]["input_ids_sha256"],
                answers=answers,
                flags=flags,
                provenance=proof,
                original3072=dict(
                    mapped=old[uid]["answers"]["linked_mapped"],
                    evidence_only=old[uid]["answers"]["linked_evidence_only"],
                ),
                source_cost=read(root / "geometry.json")[uid],
                original_route="native",
                forced_intervention=True,
            )
        )
    assert len(paired) == 6 and len({r["uid"] for r in paired}) == 6
    full = sum(r["answers"]["small"]["score"] == 1 for r in paired)
    lost = sum("lost_native_full_credit" in r["flags"] for r in paired)
    summary = dict(
        complete=True,
        n=6,
        scope=decl["scope"],
        mean_score={
            a: sum(r["answers"][a]["score"] for r in paired) / 6 for a in ["mini", "small", "mapped", "evidence_only"]
        },
        native_full_credit=full,
        lost_native_full_credit=lost,
        native_full_retained=(full - lost) / full if full else None,
        mapped_minus_passage_pp=100
        * sum(r["answers"]["mapped"]["score"] - r["answers"]["evidence_only"]["score"] for r in paired)
        / 6,
        rerank_requests=192,
        new_native_answers=0,
        new_mapped_answers=6,
        new_passage_answers=6,
        original_route_transfer_n=0,
        mean_rerank_ms=sum(r["source_cost"]["rerank_wall_ms"] for r in paired) / 6,
        mean_shortlist_cpu_ms=sum(r["source_cost"]["shortlist_cpu_ms"] for r in paired) / 6,
        rerank_forward_tokens=sum(r["source_cost"]["source_rerank_forward_tokens"] for r in paired),
        bounded_forward_tokens=sum(r["source_cost"]["source_bounded_forward_tokens"] for r in paired),
        generation_cap=128,
        promotion_authority=False,
        confirmation_release_authority=False,
        no_serving_speed_claim=True,
        uncertainty="Six fixed original documents; same evidence paired controls; all deployed routes native, interventions forced.",
    )
    return paired, summary


def run(config):
    root = Path(config["output"])
    root.mkdir(parents=True, exist_ok=True)
    while not (root / "complete.json").exists():
        sp.run(
            [
                "rsync",
                "-rt",
                "-e",
                "ssh -i "
                + config["reader_key"]
                + " -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile="
                + config["primary_hostkey"],
                config["remote_source"],
                str(root) + "/",
            ],
            check=True,
        )
        if (root / "status.json").exists() and read(root / "status.json").get("stage") == "failed":
            raise RuntimeError("primary reranker failed; preserve actual attempts, no automatic model retries")
        if not (root / "complete.json").exists():
            time.sleep(30)
    paired, summary = score(root, Path(config["native_root"]), config["declaration_sha256"])
    out = root / "quality"
    out.mkdir(exist_ok=True)
    save(out / "summary.json", summary)
    for name, rows in [("paired.jsonl", paired), ("interesting.jsonl", [r for r in paired if r["flags"]])]:
        (out / name).write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    save(
        out / "source-hashes.json",
        {
            str(p.relative_to(root)): sha(p)
            for p in root.rglob("*.json")
            if not p.is_relative_to(out) and p.name not in ["status.json", "mirror-status.json"]
        },
    )
    names = ["summary.json", "paired.jsonl", "interesting.jsonl", "source-hashes.json"]
    for n in names:
        publish_file(out / n, config["archive"] + "/quality/" + n)
    save(
        out / "verified.json",
        dict(readback_verified=True, files={n: sha(out / n) for n in names}, confirmation_release_authority=False),
    )
    publish_file(out / "verified.json", config["archive"] + "/quality/verified.json")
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
            quality_receipt_sha256=sha(out / "verified.json"),
            confirmation_release_authority=False,
        ),
    )
    publish_file(root / "archive-verified.json", config["archive"] + "/verified.json")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    a = p.parse_args()
    run(read(a.config))
