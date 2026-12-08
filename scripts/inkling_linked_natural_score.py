"""Official natural linked intervention QA; original native-only dispatch stays explicit."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from scripts.inkling_confirmation_release import MINI_REVISION, SMALL_REVISION, verify_deployment
from scripts.inkling_confirmation_run import R2, publish_file, read, save, sha
from scripts.inkling_linked_screen import receiver_proof_view
from scripts.inkling_long_quality_score import verify_mapped_answer
from scripts.inkling_natural_quality_score import PLAN, ROUTES, score_answer
from scripts.inkling_quality import digest
from scripts.inkling_score_candidate import plan_digest

DECLARATION = "6dd7d8021cd7dd7d775e51c61f2e94e6e3623eea024be058e0c2d700a104deaa"
RUNTIME = "ce7c6cd7777c80b70bdee445f5f65e806f07d20c3f68e25c5e071912d582fd12"
MAPPER = "93df63701b0e8b7be207e318271e84ac57cdddb5022e9fd0753cce8009677cf7"
PREFIX = R2 + "/long-context-quality-latency/natural-linked6-b9a062fe8"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def score_window(root, window):
    bundle, declaration = read(root / "runtime-only.json"), read(root / "predeclaration.json")
    require(
        plan_digest(bundle) == RUNTIME and plan_digest(declaration) == DECLARATION,
        "pre-query natural linked freeze changed",
    )
    natural = bundle["natural"]
    plan = natural["plan"]
    routes = natural["routes"]
    require(
        plan["plan_sha256"] == PLAN == plan_digest({k: v for k, v in plan.items() if k != "plan_sha256"})
        and routes["route_freeze_sha256"] == ROUTES
        and window in (131072, 262144),
        "original natural population differs",
    )
    manifest = read(root / "offline-scoring/input-manifest.json")
    require(
        sha(root / "offline-scoring/input-manifest.json") == declaration["input_manifest_sha256"],
        "reference manifest changed",
    )
    for name, pin in manifest["files"].items():
        require(
            Path(name).name == name and sha(root / "offline-scoring" / name) == pin, "frozen reference bytes changed"
        )
    refs = {r["uid"]: r for r in read(root / "offline-scoring/references.json")}
    require(
        read(root / "offline-scoring/runtime-plan.json") == plan
        and read(root / "offline-scoring/routes.json") == routes,
        "runtime/scorer originals differ",
    )
    jobs = {j["uid"]: j for j in plan["items"] if j["declared_window"] == window}
    require(
        len(plan["items"]) == 6 and len(jobs) == 2 and all(r["route"] == "native" for r in routes["routes"].values()),
        "natural native dispatch changed",
    )
    folder = root / str(window)
    qualification = read(folder / "qualification.json")
    if not qualification["qualified"]:
        require(
            not (folder / "model-complete.json").exists()
            and not (root / "profiles" / str(window) / "measurements").exists(),
            "unqualified window has model attempts",
        )
        return [], dict(
            complete=True,
            n=0,
            frozen_n=2,
            declared_window=window,
            not_evaluated=True,
            reason="preregistered linked RULER window did not qualify",
            service_transfer_n=0,
            confirmation_release_authority=False,
            new_model_queries=0,
        )
    complete = read(folder / "model-complete.json")
    require(
        complete["complete"]
        and complete["n"] == 2
        and complete["forced_intervention"]
        and complete["service_transfer_n"] == 0,
        "natural two-case model work incomplete",
    )
    for role, record in read(folder / "reference-reuse.json").items():
        for name, pin in record["files"].items():
            require(
                not Path(name).is_absolute()
                and ".." not in Path(name).parts
                and sha(folder / "references" / role / name) == pin,
                "native snapshot changed",
            )
    directory = root / "profiles" / str(window) / "measurements"
    deployment, summary = read(directory / "deployment.json"), read(directory / "summary.json")
    require(
        summary["complete"]
        and summary["service_transfer_n"] == 0
        and summary["forced_intervention_n"] == 2
        and summary["scope"] == "natural-linked-forced-long4-v1"
        and summary["plan_sha256"] == PLAN
        and deployment["adapter_id"] == MAPPER
        and deployment["freeze_sha256"] == digest(bundle["freeze"])
        and deployment["policy"] == declaration["policy"],
        "candidate policy/plan differs",
    )
    identity = verify_deployment(dict(deployment, batch_size=1), dict(donor_policy=declaration["policy"]), mini_world=4)
    expected = {(u, a, digest([u, a]) + ".json") for u in jobs for a in ("timing", "mapped", "evidence_only")}
    require(
        len(summary["records"]) == 6 and {(r["uid"], r["arm"], r["file"]) for r in summary["records"]} == expected,
        "missing/duplicate natural intervention requests",
    )
    paired = []
    for uid, job in jobs.items():
        ids = job["boundary"]["input_ids"]
        ref = refs[uid]
        frozen = bundle["freeze"][uid]
        require(
            digest(ids) == job["boundary"]["input_ids_sha256"] == ref["original_input_ids_sha256"]
            and job["generation"] == dict(max_tokens=128, temperature=0, seed=42),
            "original IDs/generation changed",
        )
        answers = {}
        for role, arm, revision in [
            ("mini", "mini", MINI_REVISION),
            ("small", "eager_small_auxiliary", SMALL_REVISION),
        ]:
            record = read(
                folder
                / "references"
                / role
                / "measurements"
                / (digest([uid, "answer", "standalone-" + role]) + ".json")
            )
            answers[arm] = score_answer(record, job, ref, arm, ids, revision)
        stock = folder / "references/stock-small"
        answers["small"] = score_answer(
            read(stock / "answers" / (digest(uid) + ".json")),
            job,
            ref,
            "small",
            ids,
            SMALL_REVISION,
            stock_deployment=read(stock / "deployment.json"),
        )
        answers["routed_native_fallback"] = dict(
            answers["small"],
            arm="routed_native_fallback",
            reused_identical_native_reference=True,
            new_model_requests=0,
            service_transfer=False,
        )
        for arm in ("timing", "mapped", "evidence_only"):
            record = read(directory / (digest([uid, arm]) + ".json"))
            require(
                record["uid"] == uid
                and record["arm"] == arm
                and record["original_route"] == "native"
                and record["forced_intervention"]
                and not record["qualifies_router_policy"]
                and record["policy"] == declaration["policy"]
                and record["original_input_ids_sha256"] == digest(ids),
                "forced diagnostic was relabeled or changed originals",
            )
            proof = receiver_proof_view(record, deployment, timing=arm == "timing")
            if arm != "evidence_only":
                route = dict(
                    bounded_donor_ids_sha256=frozen["donor"],
                    bounded_donor_tokens=1024,
                    forced_receiver_ids_sha256=frozen["receiver"],
                    forced_native_evidence_spans=frozen["spans"],
                )
                target = verify_mapped_answer(proof, route, MAPPER)
                require(
                    record["deployment_sha256"] == identity and not record["native_head_amortized"],
                    "cold candidate omitted native head or changed deployment",
                )
            else:
                target = record["actual_target_input_ids"]
                require(
                    digest(target) == frozen["control"] and not record["terminal"]["load_receipts"],
                    "changed evidence control",
                )
            if arm == "timing":
                require(
                    math.isfinite(record["client_ttft_ms"])
                    and record["client_ttft_ms"] > 0
                    and len(record["token_ids"]) == 1
                    and record["terminal"]["token_ids"] == record["token_ids"],
                    "not actual first-token timing",
                )
                timing = record
            else:
                answers["linked_" + arm] = score_answer(record, job, ref, arm, target, SMALL_REVISION)
        flags = []
        if answers["small"]["score"] == 1 and answers["linked_mapped"]["score"] < 1:
            flags.append("forced_linked_loses_native_full_credit")
        delta = answers["linked_mapped"]["score"] - answers["linked_evidence_only"]["score"]
        if delta:
            flags.append("mapped_improves_control" if delta > 0 else "mapped_hurts_control")
        if any(a["cap_reached"] for a in answers.values()):
            flags.append("generation_cap_reached")
        paired.append(
            dict(
                uid=uid,
                declared_window=window,
                question=ref.get("question", job["messages"]),
                gold=ref["gold"],
                actual_original_tokens=len(ids),
                original_input_ids_sha256=digest(ids),
                answers=answers,
                flags=flags,
                timing=timing,
                original_route="native",
                forced_intervention=True,
            )
        )
    result = dict(
        complete=True,
        n=2,
        frozen_n=2,
        declared_window=window,
        service_transfer_n=0,
        original_six_service_transfer_n=0,
        forced_intervention_n=2,
        mean_score={a: sum(r["answers"][a]["score"] for r in paired) / 2 for a in paired[0]["answers"]},
        mapped_minus_control_pp=50
        * sum(r["answers"]["linked_mapped"]["score"] - r["answers"]["linked_evidence_only"]["score"] for r in paired),
        native_full_credit=sum(r["answers"]["small"]["score"] == 1 for r in paired),
        forced_lost_native_full_credit=sum("forced_linked_loses_native_full_credit" in r["flags"] for r in paired),
        cold_forced_client_ttft_ms=[r["timing"]["client_ttft_ms"] for r in paired],
        original_lexical_dispatch_cost_excluded=True,
        forced_transfer_is_service=False,
        uniform_generation_cap=128,
        official_website_full_budget_claim=False,
        confirmation_release_authority=False,
        new_model_queries=0,
        uncertainty="Two predeclared original documents per eligible window; no population-equivalence claim.",
    )
    return paired, result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    a = p.parse_args()
    for window in (131072, 262144):
        folder = a.root / str(window)
        out = folder / "quality"
        out.mkdir(parents=True, exist_ok=True)
        while True:
            if (folder / "qualification.json").exists():
                q = read(folder / "qualification.json")
                if not q["qualified"] or (folder / "model-complete.json").exists():
                    break
            save(out / "status.json", dict(stage="waiting_complete_declared_window", new_model_queries=0))
            time.sleep(30)
        paired, summary = score_window(a.root, window)
        hashes = {
            str(path.relative_to(a.root)): sha(path)
            for path in a.root.rglob("*")
            if path.is_file()
            and (
                path.is_relative_to(folder / "references")
                or path.is_relative_to(a.root / "profiles" / str(window))
                or path.is_relative_to(a.root / "offline-scoring")
                or path
                in [
                    a.root / "runtime-only.json",
                    a.root / "predeclaration.json",
                    folder / "qualification.json",
                    folder / "reference-reuse.json",
                    folder / "model-complete.json",
                ]
            )
            and path.suffix in (".json", ".jsonl", ".gz", ".log")
        }
        save(out / "source-hashes.json", hashes)
        save(out / "summary.json", summary)
        for name, rr in [("paired.jsonl", paired), ("interesting.jsonl", [r for r in paired if r["flags"]])]:
            (out / name).write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rr))
        names = ["source-hashes.json", "summary.json", "paired.jsonl", "interesting.jsonl"]
        target = PREFIX + "/" + str(window) + "/quality"
        for name in names:
            publish_file(out / name, target + "/" + name)
        save(
            out / "verified.json",
            dict(
                readback_verified=True,
                files={n: sha(out / n) for n in names},
                source_files=hashes,
                new_model_queries=0,
                confirmation_release_authority=False,
            ),
        )
        publish_file(out / "verified.json", target + "/verified.json")
        save(out / "status.json", dict(stage="complete", receipt_sha256=sha(out / "verified.json")))


if __name__ == "__main__":
    main()
