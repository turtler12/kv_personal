"""Freeze a small previously exposed development panel outside the official sample.

Selection reads questions and identities only. Archived native answers are opened
only after deterministic membership is fixed, and never influence selection.
"""

from __future__ import annotations

import argparse
import copy
import json
from collections import Counter
from pathlib import Path

from kvt_vllm.inkling_pilot import freeze_plan
from scripts.inkling_official_inventory import read, save, sha
from scripts.inkling_quality import digest, validate_manifest
from scripts.inkling_score_candidate import export_records
from scripts.inkling_window_repair import window_plan


def build(inputs, results, suite, output):
    inputs, results, suite, output = map(Path, (inputs, results, suite, output))
    if output.exists():
        raise ValueError("development panel already frozen")
    membership = read(suite / "membership.json")
    forbidden_ids = set(membership)
    forbidden_tokens = {v["input_ids_sha256"] for v in membership.values()}
    forbidden_contexts = {v["context_sha256"] for v in membership.values()} - {digest(["", []])}
    sources = [
        inputs / "fresh-panels-20261208/development-plan.json",
        results / "2026-12-08/plato-keys/prospective16/native-plan.json",
    ]
    plans = [read(p) for p in sources]
    requested = {"arc_chat@off": 0, "quality_chat@off": 1, "ruler@off": 1, "longbench2_chat@off": 1}
    jobs, items, owners = [], [], {}
    provenance = copy.deepcopy(plans[0]["quality"]["manifest"]["provenance"])
    provenance["evals"] = {}
    seed = 20261210
    for task, source_number in requested.items():
        plan = plans[source_number]
        manifest = plan["quality"]["manifest"]
        rows = {r["uid"]: r for r in manifest["items"]}
        pool = [
            j
            for j in plan["items"]
            if j["boundary"]["eval_id"] == task
            and j["uid"] not in forbidden_ids
            and j["boundary"]["input_ids_sha256"] not in forbidden_tokens
            and rows[j["uid"]]["context_sha256"] not in forbidden_contexts
        ]
        chosen = sorted(pool, key=lambda j: digest([seed, task, j["uid"]]))[:2]
        if len(chosen) != 2:
            raise ValueError("not enough disjoint development inputs for " + task)
        for job in chosen:
            jobs.append(job)
            items.append(rows[job["uid"]])
            owners[job["uid"]] = source_number
        provenance["evals"][task] = manifest["provenance"]["evals"][task]
    body = dict(
        format="inkling-items-v1",
        seed=seed,
        requested_n=len(items),
        n=len(items),
        selection="two seeded existing development inputs per task excluding official UID, token and context hashes",
        provenance=provenance,
        items=items,
    )
    manifest = {**body, "manifest_sha256": digest(body)}
    validate_manifest(manifest)
    quality = dict(
        manifest=manifest, config=plans[0]["quality"]["config"], ledger=dict(items=[j["boundary"] for j in jobs])
    )
    native = freeze_plan(dict(kind="quality", quality=quality, items=jobs))
    fixed = window_plan(native, window=64, fraction=0.5, per_eval=100)
    save(output / "native-plan.json", native)
    save(output / "tail64-plan.json", fixed)
    save(
        output / "membership.json",
        {
            j["uid"]: dict(
                dataset=j["boundary"]["eval_id"],
                input_ids_sha256=j["boundary"]["input_ids_sha256"],
                generation=j["generation"],
                source_plan=str(sources[owners[j["uid"]]]),
            )
            for j in jobs
        },
    )
    # Only after membership is written do we load old answers.
    historical = {}
    paired_source = results / "2026-12-08/fixed-lexical22-skim12-shootout-dev64/paired.jsonl"
    for line in paired_source.open():
        row = json.loads(line)
        if row["uid"] in owners and owners[row["uid"]] == 0:
            historical[row["uid"]] = {
                arm: row["answers"][key] for arm, key in [("small", "native_mini"), ("big", "native_small")]
            }
    pdir = sources[1].parent
    for arm, folder in [("small", "native-mini"), ("big", "native-small")]:
        records = {
            j["uid"]: read(pdir / folder / "responses" / arm / (digest(j["uid"]) + ".json"))
            for j in plans[1]["items"]
            if j["uid"] in owners and owners[j["uid"]] == 1
        }
        for answer in export_records(plans[1], records, arm, selection=list(records)):
            uid = answer["uid"]
            if uid in owners and owners[uid] == 1:
                historical.setdefault(uid, {})[arm] = answer
    controls = []
    for j in jobs:
        pair = historical[j["uid"]]
        for arm, a in pair.items():
            response = a.get("raw_response", a.get("runtime_attempt", {}).get("response", {}))
            if a["status"] != "ok" or a["score_status"] != "scored":
                raise ValueError("archived native answer failed")
            if response.get("input_ids_sha256", a.get("input_ids_sha256")) != j["boundary"]["input_ids_sha256"]:
                raise ValueError("archived native prompt differs")
            if a["generation"] != j["generation"]:
                raise ValueError("archived native output budget differs")
            revision = response.get("served", {}).get(
                "revision", a.get("runtime_attempt", {}).get("identity", {}).get("model_revision")
            )
            if revision != quality["config"]["arms"][arm]["revision"]:
                raise ValueError("archived native model differs")
        controls.append(
            dict(
                uid=j["uid"],
                dataset=j["boundary"]["eval_id"],
                input_ids_sha256=j["boundary"]["input_ids_sha256"],
                answers=pair,
                partition="historically_exposed_development_outside_official1300",
            )
        )
    (output / "native-controls.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in controls))
    save(
        output / "audit.json",
        dict(
            complete=True,
            n=len(jobs),
            counts=dict(Counter(j["boundary"]["eval_id"] for j in jobs)),
            official_overlap=dict(uid=0, input_ids=0, nonempty_context=0),
            official_membership_sha256=sha(suite / "membership.json"),
            sources={str(p): sha(p) for p in sources},
            controls_source_sha256=sha(paired_source),
            source_plan_sha256=native["plan_sha256"],
            tail_plan_sha256=fixed["plan_sha256"],
            no_quality_selection=True,
            original_budgets_preserved=True,
            partition="historically_exposed_development",
            missing_requested_tasks=["mrcr@off"],
            choice_task_included=False,
        ),
    )
    return read(output / "audit.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["inputs", "results", "suite", "output"]:
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(build(a.inputs, a.results, a.suite, a.output), indent=2))


if __name__ == "__main__":
    main()
