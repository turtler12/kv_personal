"""Apply the frozen within-slot residuals to the corresponding full-budget development caches."""

import argparse
from pathlib import Path

import torch

from kvt_vllm.inkling_grid_memory import group_indices
from kvt_vllm.inkling_grid_projection_student import entries, from_entries, load_student
from kvt_vllm.inkling_map import read_envelopes, save_translated
from kvt_vllm.inkling_ordered_memory import apply_residual, slot_features
from kvt_vllm.inkling_pilot import check_plan
from kvt_vllm.inkling_transfer import digest
from scripts.inkling_dev_decoder_queue import matched_evaluation
from scripts.inkling_official_dev_screen import checked_load
from scripts.inkling_official_inventory import read, save, sha


@torch.inference_mode()
def run(a):
    torch.set_num_threads(8)
    o = read(a.plan)
    p = read(a.base / "plan.json")
    check_plan(o)
    check_plan(p)
    matched_evaluation(o, p)
    m = read(a.fit / "index.json")
    base = a.base / "grid-distilled-memory"
    recipe = read(base / "variant.json")["recipe"]
    assert (
        m["complete"]
        and m["parent"] == recipe["train_weights_sha256"]
        and m["student"] == recipe["source_student_index_sha256"] == sha(a.student / "index.json")
    )
    st = load_student(a.student)
    orig = read(base / "mapping.json")
    export = read(a.exports)
    assert orig["plan_sha256"] == p["plan_sha256"] and export["plan_sha256"] == o["plan_sha256"] and export["complete"]
    records = {r["uid"]: r for r in export["records"]}
    a.output.mkdir(exist_ok=False, parents=True)
    save(a.output / "plan.json", p)
    manifests = {}
    weights = {}
    for arm in ("ordered", "unordered"):
        label = arm + "-slot-memory"
        assert m["weights"][arm] == sha(a.fit / (arm + ".pt"))
        w = torch.load(a.fit / (arm + ".pt"), mmap=True, weights_only=True)
        weights[arm] = w
        spec = dict(
            name=label,
            fit_index_sha256=sha(a.fit / "index.json"),
            weights_sha256=m["weights"][arm],
            parent_mapping_sha256=sha(base / "mapping.json"),
            student_sha256=m["student"],
            step=w["step"],
            code_sha256=sha(Path(apply_residual.__code__.co_filename)),
            selector=False,
            physical_plan=p["plan_sha256"],
        )
        save(a.output / label / "variant.json", dict(recipe=spec))
        save(a.output / label / "plan.json", p)
        manifests[arm] = dict(plan_sha256=p["plan_sha256"], mapper_digest=digest(spec), items={})
    for job in p["items"]:
        uid = job["uid"]
        ids = job["boundary"]["input_ids"]
        h = job["boundary"]["native_head_tokens"]
        n = job["original_prefix_length"]
        pos = torch.tensor(job["original_positions"])
        row = records[uid]
        r = orig["items"][uid]
        emb = checked_load(row["state_snapshots"]["embeddings"], Path("/"), Path("/"))
        assert emb["prefix_sha256"] == r["translation"]["original_prefix_sha256"] and emb["embeddings"].shape == (
            n,
            2,
            2304,
        )
        z = from_entries(entries(emb["embeddings"][:, 0], st), st)
        designs = dict(zip(("ordered", "unordered"), slot_features(z, group_indices(n, h, pos), len(pos)), strict=True))
        # Each intervention starts from the same immutable parent and preserves every other state group.
        for arm, design in designs.items():
            envs = read_envelopes(a.base / "small", r["artifact"], export["small"]["identity"], ids[: len(pos)])
            for rank, env in enumerate(envs):
                for bank in range(8):
                    cell = 8 * bank + rank
                    g = env["snapshot"]["states"][6 * bank + 5]["groups"]
                    kv = torch.stack([g[s].flatten(1) for s in ("cached_k", "cached_v")], 1)
                    fixed = apply_residual(kv, design, h, weights[arm]["key"][cell], weights[arm]["value"][cell])
                    assert torch.equal(kv[:h], fixed[:h])
                    for i, s in enumerate(("cached_k", "cached_v")):
                        g[s].flatten(1).copy_(fixed[:, i])
            art = "ord-" + digest([uid, manifests[arm]["mapper_digest"]])
            manifests[arm]["items"][uid] = dict(
                artifact=art,
                translation={
                    **r["translation"],
                    "ordered_features": arm == "ordered",
                    "residual_index": sha(a.fit / "index.json"),
                },
                **save_translated(a.output / "small", art, envs),
            )
        print("mapped", uid, flush=True)
    for arm, manifest in manifests.items():
        label = arm + "-slot-memory"
        save(a.output / label / "mapping.json", manifest)
        save(a.output / label / "complete.json", dict(complete=True, n=12, weights_sha256=m["weights"][arm]))
    save(a.output / "mapping-complete.json", dict(n=12, variants=[a + "-slot-memory" for a in manifests]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("plan", "exports", "student", "fit", "base", "output"):
        p.add_argument("--" + arg, type=Path, required=True)
    run(p.parse_args())
