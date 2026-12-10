"""Freeze additional paired development inputs using only length and identity metadata."""

import argparse
import copy
import json
from collections import defaultdict
from pathlib import Path

from kvt_vllm.inkling_pilot import check_plan, freeze_plan
from scripts.inkling_official_inventory import read, save, sha
from scripts.inkling_quality import digest, validate_manifest
from scripts.inkling_window_repair import window_plan


def choose(records, seed):
    groups = defaultdict(list)
    for d in records:
        groups[d["dataset"]].append(d)
    assert set(groups) == {"quality_chat@off", "ruler@off", "longbench2_chat@off"}
    chosen = []
    for name in sorted(groups):
        rows = sorted(groups[name], key=lambda d: (d["prompt_tokens"], d["uid"]))
        assert len(rows) >= 4
        for i in range(4):
            bucket = rows[i * len(rows) // 4 : (i + 1) * len(rows) // 4]
            chosen.append(min(bucket, key=lambda r: digest([seed, name, r["uid"]])))
    return chosen


def build(a):
    inventory = read(a.inventory)
    assert inventory["complete"] and inventory["scores_opened_for_selection"] is False and not a.output.exists()
    rows = choose(inventory["available"], a.seed)
    plans = {}
    jobs = []
    items = []
    provenance = None
    for row in rows:
        path = Path(row["source_plan"])
        if path not in plans:
            assert sha(path) == row["source_plan_sha256"]
            plans[path] = read(path)
            check_plan(plans[path])
        p = plans[path]
        m = p["quality"]["manifest"]
        if provenance is None:
            provenance = copy.deepcopy(m["provenance"])
            provenance["evals"] = {}
        item = next(i for i in m["items"] if i["uid"] == row["uid"])
        j = next(j for j in p["items"] if j["uid"] == row["uid"])
        assert (
            row["context_sha256"] == item["context_sha256"]
            and j["boundary"]["input_ids_sha256"] == row["input_ids_sha256"]
        )
        assert j["generation"] == row["generation"] and len(j["boundary"]["input_ids"]) == row["prompt_tokens"]
        provenance["evals"][row["dataset"]] = m["provenance"]["evals"][row["dataset"]]
        jobs.append(j)
        items.append(item)
    body = dict(
        format="inkling-items-v1",
        seed=a.seed,
        requested_n=12,
        n=12,
        selection="one hashed choice per within-task prompt-length quartile; historical development only",
        provenance=provenance,
        items=items,
    )
    m = dict(body, manifest_sha256=digest(body))
    validate_manifest(m)
    quality = dict(
        config=list(plans.values())[0]["quality"]["config"],
        ledger=dict(items=[j["boundary"] for j in jobs]),
        manifest=m,
    )
    p = freeze_plan(dict(kind="quality", items=jobs, quality=quality))
    save(
        a.output / "membership.json",
        dict(
            seed=a.seed,
            inventory_sha256=sha(a.inventory),
            historically_exposed=True,
            selected_using_answer_fields=False,
            official_overlap=0,
            rows=rows,
        ),
    )
    save(a.output / "native-plan.json", p)
    fixed = window_plan(p, window=1024, fraction=0.5, per_eval=4)
    save(a.output / "tail1024-plan.json", fixed)
    return dict(plan_sha256=fixed["plan_sha256"], rows=len(rows), context_tokens=[r["prompt_tokens"] for r in rows])


if __name__ == "__main__":
    v = argparse.ArgumentParser(description=__doc__)
    v.add_argument("--inventory", type=Path, required=True)
    v.add_argument("--output", type=Path, required=True)
    v.add_argument("--seed", type=int, default=940611)
    print(json.dumps(build(v.parse_args())))
