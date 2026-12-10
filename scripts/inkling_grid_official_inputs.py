"""Freeze original, genuine capture and compact receiver inputs from registered native groups."""

import argparse
import copy
from pathlib import Path

from tokenizers import Tokenizer

from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_compact_protocol import policy, validate
from kvt_vllm.inkling_transfer import digest
from scripts.inkling_dev_grid_memory import compact_plan
from scripts.inkling_official_inventory import read, save, sha


def grouped_plan(original, chosen, routes):
    pilot.check_plan(original)
    items = []
    for j in original["items"]:
        uid = j["uid"]
        if uid not in chosen:
            continue
        reg = routes[uid]
        b = j["boundary"]
        s = b["mapped_context_tokens"]
        assert reg["original_input_ids_sha256"] == digest(b["input_ids"]) and reg["generation"] == j["generation"]
        older = max(s - 1024, 0)
        assert reg["original_older_document_tokens"] == older
        assert (reg["route"] == "native_small") == (older <= 56)
        if reg["route"] == "native_small":
            items.append(copy.deepcopy(j))
        else:
            h = b["native_head_tokens"]
            partition = dict(
                b,
                mapped_context_tokens=older,
                native_suffix_tokens=b["native_suffix_tokens"] + s - older,
                mapped_token_slice=[h, h + older],
            )
            items.append(pilot._job(uid, partition, j["generation"], item_id=j["item_id"], messages=j["messages"]))
    assert {j["uid"] for j in items} == chosen
    return pilot.freeze_plan(
        dict(
            kind=original["kind"],
            quality=original["quality"],
            items=items,
            source_plan_sha256=original["plan_sha256"],
            repair_policy=dict(window=1024, maximum_fraction=None),
        )
    )


def prepare(suite, route_path, output, tokenizer, per_job):
    assert per_job >= 8 and per_job % 8 == 0
    registered = read(route_path)
    assert registered["route_policy"] == policy(True)
    routes = registered["items"]
    membership = read(suite / "membership.json")
    assert set(routes) == set(membership) and registered["membership_sha256"] == sha(suite / "membership.json")
    output.mkdir(parents=True, exist_ok=False)
    definitions = read(suite / "definitions.json")["tasks"]
    submitted = set()
    reused = []
    jobs = []
    for path in sorted((suite / "plans").glob("*/plan.json")):
        source = read(path)
        pilot.check_plan(source)
        name = path.parent.name
        raw = [j for j in source["items"] if j["uid"] in routes]
        assert all(membership[j["uid"]]["source_dataset"] == name for j in raw)
        kind = definitions[name]["mode"]
        assert kind in ("generate", "choice")
        groups = []
        for j in raw:
            uid = j["uid"]
            peers = [uid] if kind == "choice" else membership[uid]["historical_native_batch_uids"]
            if uid in submitted:
                continue
            assert set(peers) <= set(r["uid"] for r in raw)
            if kind == "generate":
                assert all(membership[p]["historical_native_batch_uids"] == peers for p in peers)
            full = all(routes[p]["route"] == "native_small" for p in peers)
            submitted.update(peers)
            if full and name != "deveval@off":
                reused.extend(peers)
            else:
                groups.append(peers)
        order = [u for g in groups for u in g]
        selected = [j["uid"] for j in raw if j["uid"] in set(order)]
        assert selected == order, "native group order differs from the frozen source task"
        cuts = []
        batch = []
        for group in groups:
            if batch and len(batch) + len(group) > per_job:
                cuts.append(batch)
                batch = []
            batch.extend(group)
        if batch:
            cuts.append(batch)
        for i, ids in enumerate(cuts):
            root = output / name / f"{i:03d}"
            grouped = grouped_plan(source, set(ids), routes)
            genuine = [j for j in grouped["items"] if routes[j["uid"]]["route"] == "compact_transfer"]
            physical = compact_plan(grouped, tokenizer, routes)
            provisional = dict(plan_sha256=physical["plan_sha256"], items={})
            for job in physical["items"]:
                uid = job["uid"]
                reg = routes[uid]
                if reg["route"] == "native_small":
                    entry = dict(route="native_small", original_input_ids_sha256=reg["original_input_ids_sha256"])
                else:
                    n = job["original_prefix_length"]
                    m = job["prefix_length"]
                    full = next(j for j in grouped["items"] if j["uid"] == uid)["boundary"]["input_ids"]
                    entry = dict(
                        artifact="unmaterialized-input-validation-only",
                        translation=dict(
                            original_source_input_ids_sha256=digest(full),
                            original_prefix_sha256=digest(full[:n]),
                            compact_prefix_sha256=digest(job["boundary"]["input_ids"][:m]),
                            native_grid_tokens=m,
                            original_prefix_tokens=n,
                            mini_projected_tokens=n,
                        ),
                    )
                provisional["items"][uid] = entry
            audit = validate(grouped, physical, provisional, policy(True))
            assert all(row["route"] == routes[u]["route"] for u, row in audit.items())
            save(root / "source-plan.json", grouped)
            save(root / "physical-plan.json", physical)
            if genuine:
                capture = pilot.freeze_plan(
                    dict(
                        kind=grouped["kind"],
                        quality=grouped["quality"],
                        items=genuine,
                        parent_plan_sha256=grouped["plan_sha256"],
                        repair_policy=grouped["repair_policy"],
                    )
                )
                save(root / "capture-plan.json", capture)
            jobs.append(
                dict(
                    task=name,
                    kind=kind,
                    root=str(root.relative_to(output)),
                    uids=ids,
                    n=len(ids),
                    transfers=len(genuine),
                    source_plan_sha256=grouped["plan_sha256"],
                    physical_plan_sha256=physical["plan_sha256"],
                    native_groups=[g for g in groups if g[0] in set(ids)],
                    capture_plan_sha256=capture["plan_sha256"] if genuine else None,
                )
            )
    assert (
        submitted == set(routes)
        and len(reused) == 513
        and sum(j["n"] for j in jobs) == 787
        and sum(j["transfers"] for j in jobs) == 733
    )
    save(
        output / "index.json",
        dict(
            complete=True,
            route_manifest_sha256=sha(route_path),
            membership_sha256=sha(suite / "membership.json"),
            source="frozen original inputs and routes only; no model outputs read",
            jobs=jobs,
            reuse_native_uids=reused,
            native_fresh=54,
            genuine=733,
            total=1300,
        ),
    )
    print(len(jobs), sum(j["n"] for j in jobs), "fresh", len(reused), "reuse", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("suite", "routes", "output", "tokenizer"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--per-job", type=int, default=24)
    a = p.parse_args()
    prepare(a.suite, a.routes, a.output, Tokenizer.from_file(str(a.tokenizer)), a.per_job)
