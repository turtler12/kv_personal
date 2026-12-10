"""Place calibrated keys over the frozen value-distilled Small cache."""

import argparse
from pathlib import Path

import torch

from kvt_vllm.inkling_key_geometry import apply, directions
from kvt_vllm.inkling_map import read_envelopes, save_translated
from kvt_vllm.inkling_pilot import check_plan
from kvt_vllm.inkling_prefix_distill import features
from kvt_vllm.inkling_transfer import digest
from scripts.inkling_official_inventory import read, save, sha


def run(a):
    torch.set_num_threads(a.threads)
    meta = read(a.weights / "index.json")
    parent = read(a.parent / "fit/index.json")
    assert (
        meta["complete"]
        and meta["weights"] == sha(a.weights / "weights.pt")
        and meta["held"] == sha(a.weights / "held.json")
    )
    assert read(a.weights / "contract.json")["parent"] == sha(a.parent / "fit/index.json") and parent["weight"] == sha(
        a.parent / "fit/weights.pt"
    )
    ref = meta["mean"]["parent_plus_v"]
    choice = meta["mean"]["calibrated_joint"]
    a.output.mkdir(exist_ok=False, parents=True)
    # Predeclared before reading any development answers. Train on 128 docs and assess
    # both the complete readout and retrieval inside the passage on the other 32.
    if choice[0] > 1.02 * ref[0] or choice[1] >= ref[1] or choice[3] >= ref[3] or choice[2] > 1.02 * ref[2]:
        save(
            a.output / "mapping-complete.json",
            dict(n=0, variants=[], reason="calibration readout/KL gate", parent=ref, calibrated=choice),
        )
        return
    w = torch.load(a.weights / "weights.pt", mmap=True, weights_only=True)
    keyw = torch.load(a.parent / "fit/weights.pt", mmap=True, weights_only=True)["keys"]
    base = a.parent / "dev12"
    label = "mini-key-geometry-joint"
    m0 = read(base / "mini-prefix-distill-values/mapping.json")
    plan = read(base / "plan.json")
    check_plan(plan)
    assert m0["recipe"]["weights"] == parent["weight"] and m0["recipe"]["name"] == "mini-prefix-distill-values"
    feat = read(a.features / "manifest.json")
    assert m0["plan_sha256"] == plan["plan_sha256"] == feat["plan_sha256"]
    recipe = dict(
        name=label,
        weights=meta["weights"],
        value_checkpoint=parent["weight"],
        source=sha(a.features / "manifest.json"),
        parent_mapping=sha(base / "mini-prefix-distill-values/mapping.json"),
        selector=False,
        uses_question=False,
        code=sha(Path(__file__)),
        calibration=meta["held"],
    )
    dest = dict(plan_sha256=plan["plan_sha256"], recipe=recipe, mapper_digest=digest(recipe), items={})
    save(a.output / "plan.json", plan)
    save(a.output / label / "plan.json", plan)
    save(a.output / label / "variant.json", dict(recipe=recipe))
    for j in plan["items"]:
        uid = j["uid"]
        n = j["prefix_length"]
        h = j["boundary"]["native_head_tokens"]
        ids = j["boundary"]["input_ids"][:n]
        r = m0["items"][uid]
        tr = r["translation"]
        assert tr["original_prefix_sha256"] == digest(ids)
        envs = read_envelopes(base / "small", r["artifact"], tr["target_identity"], ids)
        f = feat["entries"][uid]
        assert f["sha256"] == sha(a.features / f["file"]) and f["original_sha256"] == digest(ids)
        data = torch.load(a.features / f["file"], mmap=True, weights_only=True)
        z, _ = features(data[h:], w["scale"])
        assert data.shape == (n, 64)
        for rank, e in enumerate(envs):
            for b in range(8):
                target = e["snapshot"]["states"][6 * b + 5]["groups"]["cached_k"].flatten(1)[h:]
                # Match per-token GEMM arithmetic from the unrounded readout calibration.
                ds = directions(
                    target.float(),
                    z @ keyw[b, rank].float(),
                    w["mean"][b, rank],
                    w["shift"][b, rank],
                    w["rot"][b, rank],
                )
                target.copy_(apply(target, ds, w["theta"][b, rank]))
        art = "geometry-" + digest([uid, dest["mapper_digest"]])
        dest["items"][uid] = dict(
            artifact=art, **save_translated(a.output / "small", art, envs), translation={**tr, "parent": r["artifact"]}
        )
        print("mapped", uid, flush=True)
    save(a.output / label / "mapping.json", dest)
    save(a.output / "mapping-complete.json", dict(n=len(plan["items"]), variants=[label]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("parent", "weights", "output", "features"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--threads", type=int, default=12)
    run(p.parse_args())
