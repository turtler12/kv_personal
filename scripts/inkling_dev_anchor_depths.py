"""Compare native-anchor depths from the same exact, deeper reference capture on real questions.

These are quality diagnostics. They use measured Small17 states as references
for earlier boundaries; serving cost requires a separate actually-truncated run.
"""

import argparse
from pathlib import Path

import torch

from kvt_vllm.inkling_anchor_associative_map import AuxWeights, apply_memory
from kvt_vllm.inkling_map import _start, read_envelopes, save_translated
from kvt_vllm.inkling_official_auxiliary import DiskArena, check_capture
from kvt_vllm.inkling_training import STATES
from kvt_vllm.inkling_transfer import digest
from scripts.inkling_official_dev_screen import checked_load
from scripts.inkling_official_inventory import read, save, sha


@torch.no_grad()
def reference_overlay(arena, ref, root, w, head):
    n = arena.config["length"]
    src = []
    assert ref["anchor_visit"] >= w.anchor and ref["prompt_sha256"] == arena.config["prefix_sha256"]
    for r, proof in enumerate(sorted(ref["ranks"], key=lambda row: row["rank"])):
        assert proof["rank"] == r
        obj = checked_load(proof, root, Path("/result"))
        assert obj["rank"] == r and obj["input_ids_sha256"] == ref["prompt_sha256"]
        early = obj["early_states"]
        target = arena.config["target"]["signature"]
        assert early["prefix_length"] == n and digest(early["signature"][: w.anchor]) == digest(target[: w.anchor])
        for v, saved in enumerate(early["states"][: w.anchor]):
            for key in STATES:
                offset = saved["kv_start" if key in ("cached_k", "cached_v") else "conv_start"]
                assert offset == _start(target[v], key, n)
                out = arena.tensor(f"target/{r}/{v}/{key}")
                out.copy_(saved["groups"][key].reshape_as(out))
        for v in w.exact:
            for s in ("k", "v"):
                true = obj["global_banks"][v][s]
                assert true.shape == (n, 1, 128)
                arena.tensor(f"target/{r}/{v}/cached_{s}").flatten(1).copy_(true.flatten(1))
        src.append(proof["sha256"])
    cols = [
        arena.tensor(f"target/{r}/{v}/{s}").flatten(1)
        for v in w.exact
        for s in ("cached_k", "cached_v")
        for r in range(8)
    ]
    cols.append(arena.tensor("embeddings").flatten(1))
    for lo in range(head, n, 512):
        hi = min(n, lo + 512)
        x = torch.cat([part[lo:hi].to(w.w.device) for part in cols], 1)
        pred = (x @ w.w + w.bias).view(hi - lo, len(w.order), 1024)
        assert torch.isfinite(pred).all()
        for i, key in enumerate(w.order):
            v, s = key.split(".")
            for r in range(8):
                arena.tensor(f"target/{r}/{v}/{s}").flatten(1)[lo:hi].copy_(pred[:, i, r * 128 : (r + 1) * 128])
    return dict(
        reference_computed_anchor=ref["anchor_visit"],
        features_used_through=w.anchor,
        source_sha256=src,
        intended_native_blocks=w.anchor,
        observed_reference_native_blocks=ref["anchor_visit"],
        timing_claim=False,
    )


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    plan = read(a.donor / "plan.json")
    proof = read(a.exports)
    assert proof["complete"] and read(a.donor / "mapping-complete.json")["n"] == len(plan["items"]) > 0
    base = read(a.donor / "base6/mapping.json")
    rows = {r["uid"]: r for r in proof["records"]}
    a.output.mkdir(parents=True, exist_ok=False)
    save(a.output / "plan.json", plan)
    variants = []
    for anchor in a.anchors:
        fit = a.training / f"anchor-memory-{anchor}"
        path = a.training / "mixed-anchors" / f"anchor{anchor}"
        w = AuxWeights(path, "cpu", temporal=fit)
        names = [f"small{anchor}-mixed", f"small{anchor}-memory"]
        maps = {}
        for name in names:
            spec = dict(
                base_mapper=base["mapper_digest"],
                source_exports_sha256=sha(a.exports),
                anchor=anchor,
                parent_reference_depth=17,
                auxiliary_index_sha256=w.sha256,
                corrected=name.endswith("memory"),
                weights_sha256=w.memory_sha256 if name.endswith("memory") else None,
                runtime_sha256=sha(Path(__file__)),
                plan_sha256=plan["plan_sha256"],
                selector=False,
                base_arithmetic="CPU BF16",
                timing_claim=False,
            )
            spec["recipe_digest"] = digest(spec)
            maps[name] = dict(
                plan_sha256=plan["plan_sha256"], mapper_digest=base["mapper_digest"], recipe=spec, items={}
            )
            save(a.output / name / "variant.json", dict(recipe=spec))
            save(a.output / name / "plan.json", plan)
        for job in plan["items"]:
            uid = job["uid"]
            ids = job["boundary"]["input_ids"]
            n = job["prefix_length"]
            h = job["boundary"]["native_head_tokens"]
            row = rows[uid]
            cap = row["auxiliary_capture"]
            check_capture(cap, job, 17, True)
            targets = read_envelopes(
                a.donor / "small", base["items"][uid]["artifact"], proof["small"]["identity"], ids[:n]
            )
            e = checked_load(row["state_snapshots"]["embeddings"], Path("/"), Path("/"))
            assert e["prefix_sha256"] == digest(ids[:n])
            arena = DiskArena(targets, e["embeddings"], proof["mini"]["identity"], proof["mini"]["signature"])
            ref = reference_overlay(arena, cap, a.quality, w, h)
            for name in names:
                spec = maps[name]["recipe"]
                extra = apply_memory(arena, w, h) if spec["corrected"] else {}
                art = "anchor-diagnostic-" + digest([spec["recipe_digest"], uid])
                maps[name]["items"][uid] = dict(
                    artifact=art,
                    translation={
                        **base["items"][uid]["translation"],
                        **ref,
                        **extra,
                        "recipe_digest": spec["recipe_digest"],
                    },
                    recipe=spec,
                    **save_translated(a.output / "small", art, targets),
                )
                save(a.output / name / "mapping.json", maps[name])
            print(anchor, uid, flush=True)
        variants.extend(names)
    save(a.output / "mapping-complete.json", dict(n=len(plan["items"]), variants=variants))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("donor", "exports", "quality", "training", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--anchors", type=int, nargs="+", choices=[5, 11], default=[5, 11])
    p.add_argument("--threads", type=int, default=32)
    run(p.parse_args())
