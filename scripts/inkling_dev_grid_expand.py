"""Lift an audited compact development cache into its original input’s positions."""

import argparse
from pathlib import Path

import torch

from kvt_vllm.inkling_grid_expand import expand_envelope
from kvt_vllm.inkling_grid_memory import group_indices
from kvt_vllm.inkling_map import read_envelopes, save_translated
from kvt_vllm.inkling_pilot import check_plan
from kvt_vllm.inkling_transfer import digest
from scripts.inkling_dev_decoder_queue import matched_evaluation
from scripts.inkling_official_inventory import read, save, sha


def run(a):
    torch.set_num_threads(a.threads)
    orig = read(a.plan)
    phys = read(a.compact / "plan.json")
    check_plan(orig)
    check_plan(phys)
    matched_evaluation(orig, phys)
    m = read(a.compact / a.variant / "mapping.json")
    assert m["plan_sha256"] == phys["plan_sha256"] and read(a.compact / "mapping-complete.json")["n"] == len(
        orig["items"]
    )
    a.output.mkdir(parents=True, exist_ok=False)
    label = "grid-original-positions"
    save(a.output / "plan.json", orig)
    save(a.output / label / "plan.json", orig)
    recipe = dict(
        kind=label,
        compact_mapping_digest=m["mapper_digest"],
        compact_mapping_sha256=sha(a.compact / a.variant / "mapping.json"),
        code_sha256=sha(Path(__file__)),
        expand_code_sha256=sha(Path(__file__).resolve().parents[1] / "kvt_vllm/inkling_grid_expand.py"),
        grouping="fixed contiguous blocks distributed evenly among their eight retained slots",
        selector=False,
        native_small_computation="only compact input before original suffix",
        conv="exact final states of compact input",
    )
    key = digest(recipe)
    save(a.output / label / "variant.json", dict(recipe=recipe))
    out = dict(plan_sha256=orig["plan_sha256"], mapper_digest=key, items={})
    for o, c in zip(orig["items"], phys["items"], strict=True):
        uid = o["uid"]
        old = m["items"][uid]
        ids = o["boundary"]["input_ids"][: o["prefix_length"]]
        short = c["boundary"]["input_ids"][: c["prefix_length"]]
        pos = c["original_positions"]
        assert [ids[k] for k in pos] == short
        group = group_indices(len(ids), o["boundary"]["native_head_tokens"], torch.tensor(pos))
        info = old["translation"]
        env = read_envelopes(a.compact / "small", old["artifact"], info["target_identity"], short)
        art = "lift-" + digest([uid, key])
        expanded = [expand_envelope(x, ids, short, group, art) for x in env]
        out["items"][uid] = dict(
            artifact=art,
            recipe=recipe,
            translation=dict(
                info,
                physical_prefix_tokens=len(ids),
                compact_capture_prefix_tokens=len(short),
                original_prefix_sha256=digest(ids),
                compact_source_mapping_sha256=recipe["compact_mapping_sha256"],
            ),
            **save_translated(a.output / "small", art, expanded),
        )
        save(a.output / label / "mapping.json", out)
        print(uid, len(short), len(ids), flush=True)
    save(a.output / "mapping-complete.json", dict(n=len(out["items"]), variants=[label]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("plan", "compact", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--variant", required=True)
    p.add_argument("--threads", type=int, default=4)
    run(p.parse_args())
