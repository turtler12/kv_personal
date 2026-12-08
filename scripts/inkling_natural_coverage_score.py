"""Official six-question natural coverage join, independent of promotion gates."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from scripts.inkling_confirmation_release import MINI_REVISION, SMALL_REVISION, verify_deployment
from scripts.inkling_confirmation_run import publish_file, read, save, sha
from scripts.inkling_linked_natural_score import MAPPER, require
from scripts.inkling_linked_screen import receiver_proof_view
from scripts.inkling_long_quality_score import verify_mapped_answer
from scripts.inkling_natural_coverage import SCOPE, WINDOWS
from scripts.inkling_natural_quality_score import PLAN, ROUTES, score_answer
from scripts.inkling_quality import digest
from scripts.inkling_score_candidate import plan_digest


def score_window(root, window, *, scope=SCOPE, mapper=MAPPER, plan_sha256=PLAN, routes_sha256=ROUTES):
    config = read(root / "config.json")
    bundle, declaration = read(root / "runtime-only.json"), read(root / "predeclaration.json")
    require(
        plan_digest(declaration) == config["declaration_sha256"]
        and plan_digest(bundle) == declaration["runtime_sha256"]
        and declaration["format"] == scope
        and not declaration["confirmation_release_authority"]
        and declaration["qualification"] is None,
        "diagnostic declaration changed",
    )
    natural = bundle["natural"]
    plan, routes = natural["plan"], natural["routes"]
    require(
        plan["plan_sha256"] == plan_sha256 == plan_digest({k: v for k, v in plan.items() if k != "plan_sha256"})
        and routes["route_freeze_sha256"] == routes_sha256
        and window in WINDOWS,
        "natural originals changed",
    )
    manifest = read(root / "offline-scoring/input-manifest.json")
    require(
        sha(root / "offline-scoring/input-manifest.json") == declaration["input_manifest_sha256"], "manifest changed"
    )
    for name, pin in manifest["files"].items():
        require(Path(name).name == name and sha(root / "offline-scoring" / name) == pin, "reference bytes changed")
    require(
        read(root / "offline-scoring/runtime-plan.json") == plan
        and read(root / "offline-scoring/routes.json") == routes,
        "offline/runtime originals differ",
    )
    refs = {r["uid"]: r for r in read(root / "offline-scoring/references.json")}
    jobs = {j["uid"]: j for j in plan["items"] if j["declared_window"] == window}
    require(
        len(plan["items"]) == 6 and len(jobs) == 2 and all(r["route"] == "native" for r in routes["routes"].values()),
        "zero-coverage frozen population changed",
    )
    folder = root / str(window)
    complete, ledger = read(folder / "model-complete.json"), read(folder / "answer-ledger.json")
    require(
        complete["complete"]
        and complete["n"] == 2
        and complete["answers"] == 4
        and set(ledger) == {digest([u, a]) for u in jobs for a in ("mapped", "evidence_only")},
        "incomplete answers",
    )
    for role, record in read(folder / "reference-reuse.json").items():
        for name, pin in record["files"].items():
            require(
                not Path(name).is_absolute()
                and ".." not in Path(name).parts
                and sha(folder / "references" / role / name) == pin,
                "native snapshot changed",
            )
    paired = []
    for uid, job in jobs.items():
        ids, ref, frozen = job["boundary"]["input_ids"], refs[uid], bundle["freeze"][uid]
        require(
            digest(ids) == ref["original_input_ids_sha256"] == job["boundary"]["input_ids_sha256"]
            and job["generation"] == dict(max_tokens=128, temperature=0, seed=42),
            "original IDs/budget changed",
        )
        mini = read(folder / "references/mini/measurements" / (digest([uid, "answer", "standalone-mini"]) + ".json"))
        stock = folder / "references/stock-small"
        answers = dict(
            mini=score_answer(mini, job, ref, "mini", ids, MINI_REVISION),
            small=score_answer(
                read(stock / "answers" / (digest(uid) + ".json")),
                job,
                ref,
                "small",
                ids,
                SMALL_REVISION,
                stock_deployment=read(stock / "deployment.json"),
            ),
        )
        answers["routed_native_fallback"] = dict(
            answers["small"],
            arm="routed_native_fallback",
            reused_identical_native_reference=True,
            new_model_requests=0,
            service_transfer=False,
        )
        provenance = {}
        for arm in ("mapped", "evidence_only"):
            entry = ledger[digest([uid, arm])]
            path, deployment_path = Path(entry["path"]), Path(entry["deployment"])
            require(
                path.is_relative_to(folder / "answers")
                and deployment_path.is_relative_to(folder / "answers")
                and sha(path) == entry["sha256"]
                and sha(deployment_path) == entry["deployment_sha256"],
                "answer snapshot changed",
            )
            record, deployment = read(path), read(deployment_path)
            require(
                deployment["adapter_id"] == mapper
                and deployment["policy"] == declaration["policy"]
                and deployment["plan_sha256"] == plan_sha256
                and record["uid"] == uid
                and record["arm"] == arm
                and record["original_route"] == "native"
                and record["forced_intervention"]
                and not record["qualifies_router_policy"]
                and record["policy"] == declaration["policy"]
                and record["original_input_ids_sha256"] == digest(ids),
                "wrong original/policy/forced label",
            )
            identity = verify_deployment(
                dict(deployment, batch_size=1), dict(donor_policy=declaration["policy"]), mini_world=4
            )
            require(record["deployment_sha256"] == identity, "record deployment differs")
            if arm == "mapped":
                proof = receiver_proof_view(record, deployment, timing=False)
                target = verify_mapped_answer(
                    proof,
                    dict(
                        bounded_donor_ids_sha256=frozen["donor"],
                        bounded_donor_tokens=1024,
                        forced_receiver_ids_sha256=frozen["receiver"],
                        forced_native_evidence_spans=frozen["spans"],
                    ),
                    mapper,
                )
                require(not record["native_head_amortized"], "missing genuine native head")
            else:
                target = record["actual_target_input_ids"]
                require(
                    digest(target) == frozen["control"] and not record["terminal"]["load_receipts"], "control changed"
                )
            answers["linked_" + arm] = score_answer(record, job, ref, arm, target, SMALL_REVISION)
            provenance[arm] = entry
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
                original_input_ids_sha256=digest(ids),
                actual_original_tokens=len(ids),
                answers=answers,
                flags=flags,
                provenance=provenance,
                original_route="native",
                forced_intervention=True,
            )
        )
    return paired, summary(paired)


def summary(rows):
    return dict(
        complete=True,
        n=len(rows),
        unique_uids=len({r["uid"] for r in rows}),
        mean_score={a: sum(r["answers"][a]["score"] for r in rows) / len(rows) for a in rows[0]["answers"]},
        native_full_credit=sum(r["answers"]["small"]["score"] == 1 for r in rows),
        forced_lost_native_full_credit=sum("forced_linked_loses_native_full_credit" in r["flags"] for r in rows),
        mapped_minus_control_pp=100
        * sum(r["answers"]["linked_mapped"]["score"] - r["answers"]["linked_evidence_only"]["score"] for r in rows)
        / len(rows),
        original_six_service_transfer_n=0,
        forced_intervention_n=len(rows),
        new_candidate_answers=sum(not p["reused"] for r in rows for p in r["provenance"].values()),
        reused_candidate_answers=sum(p["reused"] for r in rows for p in r["provenance"].values()),
        uniform_generation_cap=128,
        official_website_full_budget_claim=False,
        new_timing_requests=0,
        confirmation_release_authority=False,
        quality_gate_waived_for_diagnostic=True,
        uncertainty="Six fixed original documents, two per window. Forced intervention; deployed router transfers zero.",
    )


def publish(root, out, rows, result, prefix):
    out.mkdir(parents=True, exist_ok=True)
    save(out / "summary.json", result)
    for name, items in [("paired.jsonl", rows), ("interesting.jsonl", [r for r in rows if r["flags"]])]:
        (out / name).write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in items))
    hashes = {
        str(p.relative_to(root)): sha(p)
        for p in root.rglob("*.json")
        if not p.is_relative_to(root / "code")
        and not any(v in p.parts for v in ("quality", "quality-six"))
        and p.name not in {"status.json", "verified.json"}
    }
    save(out / "source-hashes.json", hashes)
    names = ["summary.json", "paired.jsonl", "interesting.jsonl", "source-hashes.json"]
    for name in names:
        publish_file(out / name, prefix + "/" + name)
    save(
        out / "verified.json",
        dict(
            readback_verified=True,
            files={n: sha(out / n) for n in names},
            confirmation_release_authority=False,
            new_model_queries=0,
        ),
    )
    publish_file(out / "verified.json", prefix + "/verified.json")
    save(out / "status.json", dict(stage="complete", receipt_sha256=sha(out / "verified.json")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    root = parser.parse_args().root
    config = read(root / "config.json")
    rows = []
    for window in WINDOWS:
        folder = root / str(window)
        while not (folder / "model-complete.json").exists():
            time.sleep(30)
        paired, result = score_window(root, window)
        publish(root, folder / "quality", paired, result, config["archive"] + "/" + str(window) + "/quality")
        rows.extend(paired)
    require(len(rows) == 6 and len({r["uid"] for r in rows}) == 6, "final six population incomplete")
    publish(root, root / "quality-six", rows, summary(rows), config["archive"] + "/quality-six")


if __name__ == "__main__":
    main()
