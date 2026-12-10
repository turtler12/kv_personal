"""Apply prefix-conditional retrieval training to the frozen 12 development inputs."""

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
    meta = read(a.weights / "index.json")
    contract = read(a.weights / "contract.json")
    assert meta["complete"] and sha(a.weights / "weights.pt") == meta["weight"]
    assert meta["contract"] == sha(a.weights / "contract.json") and meta["held"] == sha(a.weights / "held.json")
    vals = meta["mean"]

    def objective(name):
        full, _, prefix, kl, _ = vals[name]
        return prefix + 0.1 * kl + 0.5 * full

    eligible = [name for name in ("joint", "half", "keys", "values") if vals[name][0] <= 1.02 * vals["parent"][0]]
    a.output.mkdir(exist_ok=False, parents=True)
    best = min(eligible, key=objective) if eligible else None
    if best is None or objective(best) >= min(objective("parent"), objective("shuffled")):
        save(
            a.output / "mapping-complete.json",
            dict(n=0, variants=[], reason="held prefix objective and full-readout guard"),
        )
        return
    w = torch.load(a.weights / "weights.pt", weights_only=True, mmap=True)
    base_variant = a.base / "mini-transition-both"
    mapping = read(base_variant / "mapping.json")
    assert mapping["recipe"]["weights"] == contract["parent"] and mapping["recipe"]["name"] == "mini-transition-both"
    manifest = read(a.features / "manifest.json")
    assert manifest["complete"]
    plan = read(a.base / "plan.json")
    check_plan(plan)
    assert plan["plan_sha256"] == mapping["plan_sha256"] == manifest["plan_sha256"] and len(plan["items"]) == 12
    label = "mini-prefix-distill-" + best
    recipe = dict(
        name=label,
        weights=meta["weight"],
        base=sha(base_variant / "mapping.json"),
        features=sha(a.features / "manifest.json"),
        using_question_at_inference=False,
        selector=False,
        code=sha(Path(__file__)),
        calibration=meta["held"],
    )
    m = dict(plan_sha256=plan["plan_sha256"], mapper_digest=digest(recipe), recipe=recipe, items={})
    save(a.output / "plan.json", plan)
    save(a.output / label / "variant.json", dict(recipe=recipe))
    save(a.output / label / "plan.json", plan)
    kk, vv = {"joint": (1, 1), "half": (0.5, 0.5), "keys": (1, 0), "values": (0, 1)}[best]
    for j in plan["items"]:
        uid = j["uid"]
        n = j["prefix_length"]
        h = j["boundary"]["native_head_tokens"]
        ids = j["boundary"]["input_ids"][:n]
        row = mapping["items"][uid]
        tr = row["translation"]
        assert tr["original_prefix_sha256"] == digest(ids)
        envs = read_envelopes(a.base / "small", row["artifact"], tr["target_identity"], ids)
        ref = manifest["entries"][uid]
        assert ref["sha256"] == sha(a.features / ref["file"]) and ref["original_sha256"] == digest(ids)
        data = torch.load(a.features / ref["file"], weights_only=True, mmap=True)
        assert data.shape == (n, 64)
        z, x = features(data[h:], w["scale"])
        for rank, e in enumerate(envs):
            for b in range(8):
                states = e["snapshot"]["states"][6 * b + 5]["groups"]
                for name, gain, phi, weight in (("cached_k", kk, z, w["keys"]), ("cached_v", vv, x, w["values"])):
                    if gain:
                        v = states[name].flatten(1)[h:]
                        v.copy_((v.float() + gain * (phi @ weight[b, rank].float())).bfloat16())
        art = "prefix-distill-" + digest([uid, m["mapper_digest"]])
        m["items"][uid] = dict(
            artifact=art,
            **save_translated(a.output / "small", art, envs),
            translation={**tr, "parent": row["artifact"]},
        )
        print("mapped", uid, flush=True)
    save(a.output / label / "mapping.json", m)
    save(a.output / "mapping-complete.json", dict(n=12, variants=[label]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for a in ("weights", "base", "features", "output"):
        p.add_argument("--" + a, type=Path, required=True)
    p.add_argument("--threads", type=int, default=12)
    run(p.parse_args())
