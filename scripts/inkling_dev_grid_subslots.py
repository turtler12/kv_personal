"""Install distinct Mini-derived memories at deterministic subdivisions on the original positions."""

import argparse
from pathlib import Path

import torch

from kvt_vllm.inkling_grid_expand import expand_envelope, subslots
from kvt_vllm.inkling_grid_memory import apply_weights, group_indices, token_features
from kvt_vllm.inkling_map import read_envelopes, save_translated
from kvt_vllm.inkling_pilot import check_plan
from kvt_vllm.inkling_transfer import digest
from scripts.inkling_dev_decoder_queue import matched_evaluation
from scripts.inkling_dev_grid_memory import full_mini_projection
from scripts.inkling_official_dev_screen import checked_load
from scripts.inkling_official_inventory import read, save, sha


def run(a):
    torch.set_num_threads(a.threads)
    orig = read(a.plan)
    phys = read(a.control / "plan.json")
    check_plan(orig)
    check_plan(phys)
    matched_evaluation(orig, phys)
    base = read(a.control / "grid-native-control/mapping.json")
    exp = read(a.exports)
    rows = {r["uid"]: r for r in exp["records"]}
    assert exp["complete"] and exp["plan_sha256"] == orig["plan_sha256"] and set(rows) == set(base["items"])
    meta = read(a.weights / "index.json")
    assert meta["complete"] and meta["original_position_training"] and not meta["source_student_index_sha256"]
    factor = meta["virtual_slots_per_native"]
    assert factor in (2, 4) and sha(a.weights / "weights.pt") == meta["weights_sha256"]
    w = torch.load(a.weights / "weights.pt", weights_only=True, mmap=True)
    label = "grid-subslot-" + str(factor)
    recipe = dict(
        kind=label,
        original_plan_sha256=orig["plan_sha256"],
        weights_index_sha256=sha(a.weights / "index.json"),
        compact_control_mapping_sha256=sha(a.control / "grid-native-control/mapping.json"),
        code_sha256=sha(Path(__file__)),
        original_position_memory=True,
        slots_per_native=factor,
        selector=False,
    )
    key = digest(recipe)
    a.output.mkdir(parents=True, exist_ok=False)
    save(a.output / "plan.json", orig)
    save(a.output / label / "plan.json", orig)
    save(a.output / label / "variant.json", dict(recipe=recipe))
    out = dict(plan_sha256=orig["plan_sha256"], mapper_digest=key, items={})
    for o, c in zip(orig["items"], phys["items"], strict=True):
        uid = o["uid"]
        record = rows[uid]
        old = base["items"][uid]
        h = o["boundary"]["native_head_tokens"]
        n = o["prefix_length"]
        ids = o["boundary"]["input_ids"][:n]
        short = c["boundary"]["input_ids"][: c["prefix_length"]]
        pos = torch.tensor(c["original_positions"])
        assert [ids[k] for k in pos] == short
        group = group_indices(n, h, pos)
        virtual, owners, ends = subslots(group, h, factor)
        emb = checked_load(record["state_snapshots"]["embeddings"], Path("/"), Path("/"))
        assert emb["prefix_sha256"] == digest(ids)
        z = full_mini_projection(record, emb, w["projection"], n)
        tokens = token_features(z, ends, virtual)
        info = old["translation"]
        envs = read_envelopes(a.control / "small", old["artifact"], info["target_identity"], short)
        art = "cell-" + digest([uid, key])
        expanded = []
        for rank, env in enumerate(envs):
            target = expand_envelope(env, ids, short, group, art)
            for bank in range(8):
                visit = 6 * bank + 5
                cell = bank * 8 + rank
                s = env["snapshot"]["states"][visit]["groups"]
                init = torch.stack([s[name].flatten(1)[owners] for name in ("cached_k", "cached_v")], 1)
                mapped = apply_weights(tokens, init, h, w["key"][cell], w["value"][cell])
                for j, name in enumerate(("cached_k", "cached_v")):
                    dest = target["snapshot"]["states"][visit]["groups"][name]
                    dest.copy_(mapped[virtual, j].reshape_as(dest))
            expanded.append(target)
        out["items"][uid] = dict(
            artifact=art,
            recipe=recipe,
            translation=dict(
                info,
                source_identity=exp["mini"]["identity"],
                mini_projected_tokens=n,
                distinct_global_slots=len(owners),
                native_small_prefix_tokens=len(short),
                physical_prefix_tokens=n,
                source_donor_capture_sha256=digest(record["donor_capture"]),
            ),
            **save_translated(a.output / "small", art, expanded),
        )
        save(a.output / label / "mapping.json", out)
        print(uid, n, len(owners), len(short), flush=True)
    save(a.output / "mapping-complete.json", dict(n=len(rows), variants=[label]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for s in ("plan", "exports", "control", "weights", "output"):
        p.add_argument("--" + s, type=Path, required=True)
    p.add_argument("--threads", type=int, default=4)
    run(p.parse_args())
