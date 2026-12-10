"""Install the 65-feature value refit beside the keys used to train it."""

import argparse
from pathlib import Path

import torch

from kvt_vllm.inkling_map import read_envelopes, save_translated
from kvt_vllm.inkling_pilot import check_plan
from kvt_vllm.inkling_prefix_distill import features
from kvt_vllm.inkling_transfer import digest
from scripts.inkling_official_inventory import read, save, sha


def run(a):
    torch.set_num_threads(a.threads)
    plan = read(a.geometry / "dev12/plan.json")
    check_plan(plan)
    keys = read(a.geometry / "dev12/mini-key-geometry-joint/mapping.json")
    raw = read(a.transition / "dev12/mini-transition-both/mapping.json")
    feature_map = read(a.features / "manifest.json")
    assert all(x["plan_sha256"] == plan["plan_sha256"] for x in (keys, raw, feature_map))
    fit = read(a.weights / "index.json")
    contract = read(a.weights / "contract.json")
    assert sha(a.weights / "contract.json") == fit["contract"] and sha(a.weights / "held.json") == fit["held"]
    assert contract["geometry"] == keys["recipe"]["weights"]
    assert contract["parent"] == sha(a.prefix / "fit/weights.pt") == keys["recipe"]["value_checkpoint"]
    assert read(a.prefix / "fit/contract.json")["parent"] == raw["recipe"]["weights"]
    assert fit["complete"] and sha(a.weights / "weights.pt") == fit["weights"]
    # The linear refit reuses the existing 65 serving features and weight dimensions.
    assert all(
        x < 0.98 * y for x, y in zip(fit["mean"]["matched-linear"][:2], fit["mean"]["previous"][:2], strict=True)
    )
    linear = torch.load(a.weights / "weights.pt", mmap=True, weights_only=True)["linear"]
    scale = torch.load(a.prefix / "fit/weights.pt", mmap=True, weights_only=True)["scale"]
    label = "mini-matched-readout-values"
    recipe = dict(
        name=label,
        weights=fit["weights"],
        serving_matrix="linear",
        selector=False,
        uses_question=False,
        calibrated_keys=sha(a.geometry / "dev12/mini-key-geometry-joint/mapping.json"),
        parent_values=sha(a.transition / "dev12/mini-transition-both/mapping.json"),
        features=sha(a.features / "manifest.json"),
        code=sha(Path(__file__)),
        calibration=fit["held"],
    )
    dest = dict(plan_sha256=plan["plan_sha256"], mapper_digest=digest(recipe), recipe=recipe, items={})
    a.output.mkdir(parents=True, exist_ok=False)
    save(a.output / "plan.json", plan)
    save(a.output / label / "plan.json", plan)
    save(a.output / label / "variant.json", dict(recipe=recipe))
    for j in plan["items"]:
        uid = j["uid"]
        n, h = j["prefix_length"], j["boundary"]["native_head_tokens"]
        ids = j["boundary"]["input_ids"][:n]
        km, vm = keys["items"][uid], raw["items"][uid]
        kt, vt = km["translation"], vm["translation"]
        ref = feature_map["entries"][uid]
        assert kt["target_identity"] == vt["target_identity"]
        assert digest(ids) == kt["original_prefix_sha256"] == vt["original_prefix_sha256"] == ref["original_sha256"]
        assert sha(a.features / ref["file"]) == ref["sha256"]
        data = torch.load(a.features / ref["file"], mmap=True, weights_only=True)
        assert data.shape == (n, 64)
        _, x = features(data[h:], scale)
        target = read_envelopes(a.geometry / "dev12/small", km["artifact"], kt["target_identity"], ids)
        parent = read_envelopes(a.transition / "dev12/small", vm["artifact"], vt["target_identity"], ids)
        for r, (ke, ve) in enumerate(zip(target, parent, strict=True)):
            for b in range(8):
                layer = 6 * b + 5
                v = ve["snapshot"]["states"][layer]["groups"]["cached_v"].flatten(1)[h:]
                output = ke["snapshot"]["states"][layer]["groups"]["cached_v"].flatten(1)[h:]
                output.copy_((v.float() + x @ linear[b, r].float()).bfloat16())
        art = "matched-v-" + digest([uid, dest["mapper_digest"]])
        dest["items"][uid] = dict(
            artifact=art,
            **save_translated(a.output / "small", art, target),
            translation={**kt, "parent": km["artifact"]},
        )
        print("mapped", uid, flush=True)
    save(a.output / label / "mapping.json", dest)
    save(a.output / "mapping-complete.json", dict(n=len(plan["items"]), variants=[label]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("weights", "geometry", "transition", "prefix", "features", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--threads", type=int, default=12)
    run(p.parse_args())
