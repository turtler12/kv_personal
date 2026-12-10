"""Apply deterministic compressed-Small global banks to independent development exports."""

import argparse
from pathlib import Path

import torch

from kvt_vllm.inkling_map import read_envelopes, save_translated
from kvt_vllm.inkling_official_auxiliary import DiskArena
from kvt_vllm.inkling_periodic_aux import positions
from kvt_vllm.inkling_periodic_map import PeriodicWeights, replace
from kvt_vllm.inkling_transfer import digest
from scripts.inkling_dev_donor_maps import DonorArena
from scripts.inkling_official_dev_screen import checked_load
from scripts.inkling_official_inventory import read, save, sha


def run(a):
    torch.set_num_threads(a.threads)
    plan = read(a.base / "plan.json")
    exp = read(a.exports)
    assert exp["complete"] and exp["plan_sha256"] == plan["plan_sha256"]
    parent = read(a.base / "base6/mapping.json")
    base_receipt = read(a.base / "mapping-complete.json")
    assert base_receipt["n"] == len(plan["items"]) and parent["plan_sha256"] == plan["plan_sha256"]
    byuid = {r["uid"]: r for r in exp["records"]}
    assert set(byuid) == {j["uid"] for j in plan["items"]}
    w = PeriodicWeights(a.weights, "cpu")
    a.output.mkdir(parents=True, exist_ok=False)
    save(a.output / "plan.json", plan)
    for mode in a.modes:
        name = "periodic-" + mode
        recipe = dict(
            kind=mode,
            periodic_weight_index_sha256=w.sha256,
            mini_base_digest=parent["mapper_digest"],
            block=64,
            kept=8,
            include_local_mini=w.local_mini,
            selector=False,
            local_cache="unchanged original Mini6 affine",
            native_full_prefix=False,
            timing_claim=False,
            arithmetic="CPU BF16 development",
            plan_sha256=plan["plan_sha256"],
            map_code_sha256=sha(Path(replace.__code__.co_filename)),
        )
        recipe["recipe_digest"] = digest(recipe)
        save(a.output / name / "plan.json", plan)
        save(a.output / name / "variant.json", dict(recipe=recipe))
        out = dict(plan_sha256=plan["plan_sha256"], mapper_digest=parent["mapper_digest"], items={})
        for j in plan["items"]:
            uid = j["uid"]
            ids = j["boundary"]["input_ids"]
            n = j["prefix_length"]
            h = j["boundary"]["native_head_tokens"]
            row = byuid[uid]
            assert row["input_ids_sha256"] == digest(ids)
            source = parent["items"][uid]
            envelopes = read_envelopes(a.base / "small", source["artifact"], exp["small"]["identity"], ids[:n])
            ref = row["state_snapshots"]["embeddings"]
            emb = checked_load(ref, Path("/"), Path("/"))
            assert emb["prefix_sha256"] == digest(ids[:n])
            aux = row["periodic_auxiliary"]
            path = Path(ref["path"]).parent / aux["file"]
            assert sha(path) == aux["sha256"]
            coarse = torch.load(path, weights_only=True, mmap=True)
            assert coarse["uid"] == uid and coarse["positions"].tolist() == positions(n, h)
            assert coarse["compressed_input_ids"] == [ids[i] for i in positions(n, h)]
            arena = DiskArena(envelopes, emb["embeddings"], exp["mini"]["identity"], exp["mini"]["signature"])
            if w.local_mini:
                source_ranks = [checked_load(t, Path("/"), Path("/")) for t in row["state_snapshots"]["source"]]
                assert [x["snapshot"]["rank"] for x in source_ranks] == list(range(8))
                assert all(x["prefix_sha256"] == digest(ids[:n]) for x in source_ranks)
                arena = DonorArena(envelopes, emb["embeddings"], source_ranks)
            effect = replace(arena, w, coarse, h, mode)
            art = "periodic-" + digest([uid, recipe["recipe_digest"]])
            out["items"][uid] = dict(
                artifact=art,
                recipe=recipe,
                translation=dict(source["translation"], **effect, recipe_digest=recipe["recipe_digest"]),
                **save_translated(a.output / "small", art, envelopes),
            )
            save(a.output / name / "mapping.json", out)
    save(a.output / "mapping-complete.json", dict(n=len(byuid), variants=["periodic-" + m for m in a.modes]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "exports", "weights", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--modes", nargs="+", choices=("word", "scatter", "conditioned"), default=["conditioned"])
    p.add_argument("--threads", type=int, default=24)
    run(p.parse_args())
