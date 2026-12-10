"""Change only late global K/V on a verified smaller-anchor development cache."""

import argparse
from pathlib import Path

import torch

from kvt_vllm.inkling_attention_anchor_map import AuxWeights as AttentionWeights
from kvt_vllm.inkling_attention_aux_map import apply_attention_correction
from kvt_vllm.inkling_aux_convolution import NativeConvolutionWeights, replace_convolutions
from kvt_vllm.inkling_interaction_map import AuxWeights as InteractionWeights
from kvt_vllm.inkling_interaction_map import apply_interaction
from kvt_vllm.inkling_map import read_envelopes, save_translated
from kvt_vllm.inkling_official_auxiliary import DiskArena
from kvt_vllm.inkling_small_aux_map import AuxWeights
from kvt_vllm.inkling_transfer import digest
from scripts.inkling_official_dev_screen import checked_load
from scripts.inkling_official_inventory import read, save, sha


def folded_overlay(arena, w, head):
    cols = [
        arena.tensor(f"target/{r}/{v}/{s}").flatten(1)
        for v in w.exact
        for s in ("cached_k", "cached_v")
        for r in range(8)
    ]
    cols.append(arena.tensor("embeddings").flatten(1))
    for i in range(head, arena.config["length"], 512):
        k = min(i + 512, arena.config["length"])
        x = torch.cat([t[i:k] for t in cols], 1)
        out = (x @ w.w + w.bias).reshape(k - i, len(w.order), 8, 128)
        assert torch.isfinite(out).all()
        for j, key in enumerate(w.order):
            v, s = key.split(".")
            for r in range(8):
                arena.tensor(f"target/{r}/{v}/{s}").flatten(1)[i:k].copy_(out[:, j, r])


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    plan = read(a.inputs / "plan.json")
    capture = read(a.exports)
    assert capture["complete"] and read(a.inputs / "mapping-complete.json")["n"] == len(plan["items"]) > 0
    by_id = {i["uid"]: i for i in capture["records"]}
    path = a.weights
    if a.kind == "interaction":
        w = InteractionWeights(path, "cpu", temporal=a.correction)
    else:
        w = (AttentionWeights if a.kind == "attention" else AuxWeights)(path, "cpu")
    parent = f"small{w.anchor}-mixed"
    prior = read(a.inputs / parent / "mapping.json")
    src = read(a.inputs / parent / "variant.json")["recipe"]
    expected = src["auxiliary_index_sha256"]
    if a.kind == "folded":
        ancestry = w.index["readout_calibration"]
        assert ancestry.get("root_index_sha256", ancestry["parent_index_sha256"]) == expected
    else:
        assert w.sha256 == expected
    conv = NativeConvolutionWeights(a.convolution, "cpu") if a.convolution is not None else None
    if conv:
        assert conv.source_visit < w.anchor
    spec = dict(
        parent_recipe_digest=src["recipe_digest"],
        anchor=w.anchor,
        kind=a.kind,
        convolution_index_sha256=conv.sha256 if conv else None,
        auxiliary_index_sha256=w.sha256,
        parent_auxiliary_index_sha256=expected,
        base_index=prior["mapper_digest"],
        weights_sha256=w.index["selected"]["sha256"],
        attention_sha256=getattr(w, "attention_sha256", None),
        plan_sha256=plan["plan_sha256"],
        selector=False,
        timing_claim=False,
        arithmetic="CPU BF16",
        trainer=getattr(w, "attention_recipe", None),
        interaction_sha256=getattr(w, "residual_sha256", None),
        runtime_sha256=sha(Path(__file__)),
    )
    spec["recipe_digest"] = digest(spec)
    label = f"small{w.anchor}-{a.label}"
    a.output.mkdir(parents=True, exist_ok=False)
    save(a.output / "plan.json", plan)
    save(a.output / label / "plan.json", plan)
    save(a.output / label / "variant.json", dict(recipe=spec))
    results = dict(plan_sha256=plan["plan_sha256"], mapper_digest=prior["mapper_digest"], recipe=spec, items={})
    for job in plan["items"]:
        uid = job["uid"]
        h, n = job["boundary"]["native_head_tokens"], job["prefix_length"]
        ids = job["boundary"]["input_ids"]
        row = by_id[uid]
        pre = prior["items"][uid]
        assert row["input_ids_sha256"] == digest(ids) and pre["recipe"] == src
        targets = read_envelopes(a.inputs / "small", pre["artifact"], capture["small"]["identity"], ids[:n])
        emb = checked_load(row["state_snapshots"]["embeddings"], Path("/"), Path("/"))
        assert emb["prefix_sha256"] == digest(ids[:n])
        arena = DiskArena(targets, emb["embeddings"], capture["mini"]["identity"], capture["mini"]["signature"])
        extra = {}
        if a.kind == "folded":
            folded_overlay(arena, w, h)
        elif a.kind == "attention":
            extra = apply_attention_correction(arena, w, h)
        elif a.kind == "interaction":
            extra = apply_interaction(arena, w, h)
        if conv:
            count = replace_convolutions(arena, conv, h, w.anchor)
            assert count == 2 * 8 * len(range(w.anchor, 48, 6))
            extra["native_convolution_index_sha256"] = conv.sha256
            extra["native_convolution_tensors"] = count
        art = "dev-global-" + digest([spec["recipe_digest"], uid])
        results["items"][uid] = dict(
            artifact=art,
            recipe=spec,
            translation=dict(pre["translation"], **extra, recipe_digest=spec["recipe_digest"]),
            **save_translated(a.output / "small", art, targets),
        )
        save(a.output / label / "mapping.json", results)
    save(a.output / "mapping-complete.json", dict(n=len(plan["items"]), variants=[label]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("inputs", "exports", "weights", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--correction", type=Path)
    p.add_argument("--convolution", type=Path)
    p.add_argument("--label", required=True)
    p.add_argument("--kind", choices=["folded", "attention", "affine", "interaction"], required=True)
    p.add_argument("--threads", type=int, default=24)
    run(p.parse_args())
