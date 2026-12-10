"""Publish a full-position coarse-backbone dev intervention over an exact frozen parent."""

import argparse
import json
from pathlib import Path

import torch

from kvt_vllm.inkling_coarse_backbone import ablated_features, features, lexical, predict, previous_slots
from kvt_vllm.inkling_map import _tensor_digest, read_envelopes, save_translated
from kvt_vllm.inkling_periodic_aux import positions as fixed_positions
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from scripts.inkling_official_dev_screen import checked_load


def read(path):
    return json.loads(path.read_text())


def protected(targets, anchor, head):
    result = {}
    for rank, t in enumerate(targets):
        for visit, state in enumerate(t["snapshot"]["states"]):
            for name, value in state["groups"].items():
                change = visit % 6 == 5 and visit > anchor and name in ("cached_k", "cached_v")
                kept = value[:head] if change else value
                result[f"{rank}/{visit}/{name}"] = _tensor_digest(kept)
    return result


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    meta = read(a.weights / "index.json")
    assert meta["complete"]
    if a.parent_improvement_screen:
        assert a.ablated, "the provisional screening path is only for the compact-free ablation"
        assert meta["scores"][meta["best_ablation"]]["readout"] < 0.99 * meta["scores"]["parent"]["readout"]
    else:
        assert meta["nominated"]
    assert file_digest(a.weights / "weights.pt") == meta["weights_sha256"]
    w = torch.load(a.weights / "weights.pt", weights_only=True, map_location="cpu", mmap=True)
    anchor = meta["contract"]["anchor"]
    plan = read(a.parent / "plan.json")
    prior = read(a.parent / a.parent_label / "mapping.json")
    assert prior["plan_sha256"] == plan["plan_sha256"]
    assert prior["recipe"]["auxiliary_index_sha256"] == meta["contract"]["parent_index_sha256"]
    assert prior["recipe"]["weights_sha256"] == meta["contract"]["parent_weights_sha256"]
    exports = read(a.exports)
    assert exports["complete"] and exports["plan_sha256"] == plan["plan_sha256"]
    records = {r["uid"]: r for r in exports["records"]}
    variant = meta["best_ablation"] if a.ablated else meta["nominated"]
    arm, scale = variant.split("-")
    alpha = float(scale)
    if a.ablated:
        assert torch.count_nonzero(w[arm][:, 256:768]) == 0, "compact inputs must have exactly zero weights"
    label = f"small{anchor}-coarse-backbone" + ("-ablated" if a.ablated else "")
    spec = dict(
        parent_recipe_digest=prior["recipe"]["recipe_digest"],
        parent_mapping_sha256=file_digest(a.parent / a.parent_label / "mapping.json"),
        residual_index_sha256=file_digest(a.weights / "index.json"),
        residual_weights_sha256=meta["weights_sha256"],
        arm=arm,
        compact_prefill_required=not a.ablated,
        original_coarse_nomination=meta["nominated"],
        provisional_parent_improvement_screen=a.parent_improvement_screen,
        alpha=alpha,
        anchor=anchor,
        original_positions=True,
        selector=False,
        plan_sha256=plan["plan_sha256"],
        only_late_global_KV_changed=True,
        source_sha256=file_digest(Path(__file__)),
        runtime_sha256=file_digest(Path(__file__).parents[1] / "kvt_vllm/inkling_coarse_backbone.py"),
    )
    spec["recipe_digest"] = digest(spec)
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output / label).mkdir()
    (a.output / "proofs").mkdir()
    atomic_write(a.output / "plan.json", plan)
    atomic_write(a.output / label / "plan.json", plan)
    atomic_write(a.output / label / "variant.json", dict(recipe=spec))
    out = dict(plan_sha256=plan["plan_sha256"], mapper_digest=spec["recipe_digest"], recipe=spec, items={})
    for job in plan["items"]:
        uid = job["uid"]
        row = records[uid]
        pre = prior["items"][uid]
        n, h = job["prefix_length"], job["boundary"]["native_head_tokens"]
        ids = job["boundary"]["input_ids"]
        assert row["input_ids_sha256"] == digest(ids)
        targets = read_envelopes(a.parent / "small", pre["artifact"], exports["small"]["identity"], ids[:n])
        before = protected(targets, anchor, h)
        emb = checked_load(row["state_snapshots"]["embeddings"], Path("/"), Path("/"))
        assert emb["prefix_sha256"] == digest(ids[:n])
        aux = None
        coarse = None
        if not a.ablated:
            aux = row["periodic_auxiliary"]
            root = Path(row["state_snapshots"]["embeddings"]["path"]).parent
            coarse = checked_load(dict(path=str(root / aux["file"]), sha256=aux["sha256"]), Path("/"), Path("/"))
            assert coarse["uid"] == uid and coarse["original_prefix_sha256"] == digest(ids[:n])
            pos = coarse["positions"]
            assert pos.tolist() == fixed_positions(n, h)
            slots = previous_slots(n, pos)
        lex = lexical(emb["embeddings"].flatten(1), w["projection"])
        rows = torch.arange(n)
        for rank, target in enumerate(targets):
            early_groups = target["snapshot"]["states"][anchor]["groups"]
            early = torch.stack([early_groups[name].flatten(1) for name in ("cached_k", "cached_v")], 1)
            col = slice(rank * 128, (rank + 1) * 128)
            for k, bank in enumerate(range(anchor // 6 + 1, 8)):
                if a.ablated:
                    x = ablated_features(early, lex)
                else:
                    x = features(
                        early,
                        coarse["y"][:, 2 * (anchor // 6) : 2 * (anchor // 6) + 2, col],
                        coarse["y"][:, 2 * bank : 2 * bank + 2, col],
                        pos,
                        slots,
                        lex,
                        rows,
                        h,
                    )
                groups = target["snapshot"]["states"][6 * bank + 5]["groups"]
                base = torch.stack([groups[name].flatten(1) for name in ("cached_k", "cached_v")], 1)
                prediction = predict(base, x, w[arm][k * 8 + rank], alpha, h, rows)
                for kv, name in enumerate(("cached_k", "cached_v")):
                    groups[name].flatten(1).copy_(prediction[:, kv])
        after = protected(targets, anchor, h)
        assert before == after, "protected native opening/local/convolution/exact early bank changed"
        artifact = "coarse-" + digest([uid, spec["recipe_digest"]])
        proof = dict(
            uid=uid,
            protected_tensor_hashes=before,
            unchanged=True,
            original_positions=True,
            compact_capture_sha256=digest(aux["capture"]) if aux else None,
            compact_tensor_sha256=aux["sha256"] if aux else None,
            all_original_tokens=n,
            coarse_positions_sha256=digest(pos.tolist()) if aux else None,
            compact_prefill_required=not a.ablated,
        )
        atomic_write(a.output / "proofs" / (digest(uid) + ".json"), proof)
        out["items"][uid] = dict(
            artifact=artifact,
            recipe=spec,
            translation=dict(pre["translation"], coarse_backbone_proof_sha256=digest(proof)),
            **save_translated(a.output / "small", artifact, targets),
        )
        atomic_write(a.output / label / "mapping.json", out)
        print(uid, flush=True)
    atomic_write(a.output / "mapping-complete.json", dict(n=len(out["items"]), variants=[label]))
    atomic_write(
        a.output / label / "complete.json",
        dict(complete=True, n=len(out["items"]), plan_sha256=plan["plan_sha256"], recipe_digest=spec["recipe_digest"]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("weights", "parent", "exports", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--parent-label", required=True)
    p.add_argument("--ablated", action="store_true")
    p.add_argument("--parent-improvement-screen", action="store_true")
    p.add_argument("--threads", type=int, default=16)
    run(p.parse_args())
