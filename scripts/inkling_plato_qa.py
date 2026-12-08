"""Patch only eight global key memories, then export matched candidate Q/A.

The source is an immutable completed selective-donor run. New artifacts use a
separate directory and keep the frozen prompt, V, local caches and opening.
Selection JSON maps zero-based visits to {candidate, scale}; scale defaults to 1.
Run the output using kvt_vllm.inkling_quality_round, mapped_replay arm.
"""

import argparse
import json
from pathlib import Path

import torch

from kvt_vllm import inkling_map as mapping
from kvt_vllm.inkling_compact_memory import pool
from kvt_vllm.inkling_pilot import bind_root
from kvt_vllm.inkling_transfer import atomic_write, digest, load_rank, save_rank, verify_ranks
from scripts.inkling_lexical_adapter import gather_features
from scripts.inkling_plato_keys import predict
from scripts.inkling_ridge_fit import file_digest, require


def read(path):
    return json.loads(path.read_text())


def protected_hashes(snaps, opening):
    result = []
    for snap in snaps:
        for visit, state in enumerate(snap["states"]):
            for group, tensor in state["groups"].items():
                if visit % 6 == 5 and group == "cached_k":
                    tensor = tensor[:opening]
                result.append(mapping._tensor_digest(tensor))
    return result


@torch.inference_mode()
def transform(a):
    torch.set_num_threads(4)
    require(a.output.resolve() != a.source.resolve(), "output must be independent")
    require(not a.output.exists(), "output already exists")
    plan = read(a.source / "plan.json")
    source_map = read(a.source / "mapping.json")
    selection = read(a.selection)
    require(set(selection) == {str(v) for v in range(5, 48, 6)}, "select all eight global visits")
    require(source_map["plan_sha256"] == plan["plan_sha256"], "source plan mismatch")
    root = bind_root(a.output, plan)
    stage = root / "small"
    stage.mkdir(exist_ok=True)
    mini, small = [read(a.source / role / "engine.json") for role in ["mini", "small"]]
    atomic_write(stage / "engine.json", small)
    artifact_index = read(a.adapter / "index.json")
    weights = {}
    for visit in range(5, 48, 6):
        file = a.adapter / f"visit{visit}.pt"
        pin = next(r for r in artifact_index["visits"] if r["visit"] == visit)["checkpoint_sha256"]
        require(file_digest(file) == pin, "candidate weights changed")
        weights[visit] = torch.load(file, weights_only=True, map_location="cpu")
        require(selection[str(visit)]["candidate"] in weights[visit]["candidates"], "unknown candidate")
    need_joint = any(
        weights[v]["candidates"][selection[str(v)]["candidate"]]["kind"].startswith("joint") for v in weights
    )
    joint = read(a.joint / "index.json") if need_joint else None
    table = torch.load(a.joint / "token-table.pt", weights_only=True, mmap=True) if need_joint else None
    if need_joint:
        require(file_digest(a.joint / "token-table.pt") == joint["design"]["table_sha256"], "token table changed")
        require(file_digest(a.joint / "index.json") == artifact_index["adapter_index_sha256"], "wrong joint adapter")
    new_id = digest([source_map["mapper_digest"], file_digest(a.adapter / "index.json"), selection])
    result = dict(plan_sha256=plan["plan_sha256"], mapper_digest=new_id, items={})
    for job in plan["items"]:
        uid = job["uid"]
        entry = source_map["items"][uid]
        n, h = job["prefix_length"], job["boundary"]["native_head_tokens"]
        ids = job["boundary"]["input_ids"][:n]
        donor_ids = job["selective"]["donor_input_ids"]
        env = mapping.read_envelopes(a.source / "mini", job["memory"]["source_artifact"], mini["identity"], donor_ids)
        _, sig, env = mapping._checked(env, donor_ids)
        ident = small["identity"]
        refs = verify_ranks(a.source / "small", entry["artifact"], ident, n, digest(ids), ident["world"])
        snaps = [load_rank(a.source / "small", entry["artifact"], r) for r in refs]
        preserved = protected_hashes(snaps, h)
        bins = job["memory"]["bins"]
        require(n - h == len(bins), "slot geometry mismatch")
        if need_joint:
            embeddings = torch.load(
                a.source / "mini" / (job["memory"]["source_artifact"] + ".embeddings.pt"), weights_only=True
            )
            require(
                mapping._tensor_digest(embeddings["embeddings"]) == embeddings["info"]["sha256"], "embedding checksum"
            )
            e = pool(embeddings["embeddings"].flatten(1), bins)
            lex = pool(
                gather_features(table, torch.tensor(donor_ids), torch.arange(len(donor_ids)), joint["design"]["width"]),
                bins,
            )
        changed = {}
        for visit, bundle in weights.items():
            rows = []
            for donor_visit in bundle["source_visits"]:
                require(sig[donor_visit]["window"] is None, "donor global history required")
                require(all(s["snapshot"]["states"][donor_visit]["kv_start"] == 0 for s in env), "evicted donor keys")
                keys = torch.cat(
                    [s["snapshot"]["states"][donor_visit]["groups"]["cached_k"].flatten(1) for s in env], 1
                )
                rows.append(pool(keys, bins))
            source = torch.stack(rows, 1)
            old_parts = []
            for snap in snaps:
                st = snap["states"][visit]
                require(snap["signature"][visit]["window"] is None and st["kv_start"] == 0, "global target layout")
                old_parts.append(st["groups"]["cached_k"][h:n])
            baseline = torch.cat([p.flatten(1) for p in old_parts], 1).float()
            selected = selection[str(visit)]
            candidate = bundle["candidates"][selected["candidate"]]
            jp = None
            if candidate["kind"].startswith("joint"):
                key = f"{visit}.cached_k"
                wp = a.joint / (key + ".weights.pt")
                require(file_digest(wp) == joint["maps"][key]["sha256"], "joint map changed")
                jp = torch.cat([source.flatten(1), e, lex], 1) @ torch.load(wp, weights_only=True, mmap=True)
            projected = predict(candidate, source, jp, baseline) * selected.get("scale", 1.0)
            projected = projected.bfloat16()
            require(projected.shape == baseline.shape and bool(projected.isfinite().all()), "invalid key prediction")
            changed[str(visit)] = float((projected.float() - baseline).square().sum())
            for part, updated in zip(old_parts, projected.chunk(ident["world"], 1), strict=True):
                part.copy_(updated.reshape_as(part))
        require(protected_hashes(snaps, h) == preserved, "changed value, local, convolution or native opening state")
        name = "mapped-" + digest([new_id, uid, ids, ident])
        receipt = dict(
            entry["translation"],
            mapper_sha256=new_id,
            plato_keys=dict(
                adapter_sha256=file_digest(a.adapter / "index.json"),
                selection=selection,
                changed_key_sse=changed,
                native_opening_preserved=True,
                values_preserved=True,
                pooled_affine_predictions=True,
                inference_uses_teacher_state=False,
            ),
        )
        ranks = []
        for snap in snaps:
            snap.update(request_id=name, translation=receipt)
            ranks.append(save_rank(stage, name, snap, ident, digest(ids)))
        result["items"][uid] = dict(artifact=name, translation=receipt, rank_receipts=ranks)
        atomic_write(root / "mapping.json", result)
        print(uid, flush=True)
    atomic_write(
        root / "plato-transform.json",
        dict(
            complete=True,
            questions=len(plan["items"]),
            selection=selection,
            source_mapping_sha256=file_digest(a.source / "mapping.json"),
            source_plan_sha256=file_digest(a.source / "plan.json"),
        ),
    )


def score(a):
    from scripts.inkling_score_candidate import export_records

    plan = read(a.output / "plan.json")
    actual = {
        j["uid"]: read(a.output / "replay-responses/mapped_replay" / (digest(j["uid"]) + ".json"))
        for j in plan["items"]
    }
    maps = read(a.output / "mapping.json")["items"]
    jobs = {job["uid"]: job for job in plan["items"]}
    for uid, record in actual.items():
        require(record["mapping_receipt"] == maps[uid], "answer loaded wrong mapping")
        job, entry = jobs[uid], maps[uid]
        ident = entry["translation"]["target_identity"]
        n = job["prefix_length"]
        prefix = job["boundary"]["input_ids"][:n]
        refs = verify_ranks(a.output / "small", entry["artifact"], ident, n, digest(prefix), ident["world"])
        require(refs == entry["rank_receipts"], "physical candidate cache differs")
        loads = record["load_receipts"]
        require(sorted(r["rank"] for r in loads) == list(range(ident["world"])), "missing or duplicate rank load")
        for loaded in loads:
            require(
                loaded["rank_sha256"] == refs[loaded["rank"]]["sha256"]
                and loaded["prefill_complete"]
                and loaded["prefix_length"] == n
                and loaded["native_tokens_observed"] == len(job["boundary"]["input_ids"]) - n,
                "incomplete or mismatched receiver cache load",
            )
    scoring = read(a.scoring)["scoring"] if a.scoring else None
    rows = export_records(plan, actual, "mapped_replay", scoring=scoring)
    require(all(r["score_status"] == "scored" for r in rows), "incomplete official scoring")
    reference_rows = list(map(json.loads, a.reference.read_text().splitlines()))
    refs = {r["uid"]: r for r in reference_rows}
    require(len(refs) == len(reference_rows) and set(actual) <= set(refs), "reference question set mismatch")
    paired = []
    for row in rows:
        uid = row["uid"]
        old = refs[uid]
        require(
            old.get("question") == row["question"] and old.get("gold") == row["gold"],
            "reference question or gold differs",
        )
        answers = dict(old["answers"], plato_mapped=row)
        flags = []
        for name, answer in old["answers"].items():
            if answer["score"] == 1 and row["score"] < 1:
                flags.append("lost_" + name + "_full_credit")
            elif answer["score"] < 1 and row["score"] == 1:
                flags.append("recovered_" + name + "_full_credit")
        paired.append(dict(uid=uid, question=old.get("question"), gold=old.get("gold"), answers=answers, flags=flags))
    atomic_write(
        a.output / "plato-scored.json",
        dict(n=len(paired), mean_score=sum(r["score"] for r in rows) / len(rows), paired=paired),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["transform", "score"])
    for name in ["source", "adapter", "joint", "selection", "output", "reference", "scoring"]:
        p.add_argument("--" + name, type=Path, required=name == "output")
    a = p.parse_args()
    (transform if a.mode == "transform" else score)(a)


if __name__ == "__main__":
    main()
