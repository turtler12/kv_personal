"""Build matched all-position Mini-to-Small caches with and without per-document propagation."""

import argparse
from pathlib import Path

import torch

from kvt_vllm.inkling_map import read_envelopes, save_translated
from kvt_vllm.inkling_periodic_aux import positions
from kvt_vllm.inkling_pilot import check_plan
from kvt_vllm.inkling_sparse_calibration import estimate, propagate, subset, update
from kvt_vllm.inkling_transfer import digest
from scripts.inkling_dev_prefix_adapt import states
from scripts.inkling_official_dev_screen import checked_load
from scripts.inkling_official_inventory import read, save, sha


def run(a):
    torch.set_num_threads(a.threads)
    meta = read(a.weights / "index.json")
    contract = read(a.weights / "contract.json")
    assert (
        meta["complete"]
        and sha(a.weights / "weights.pt") == meta["weights"]
        and sha(a.weights / "contract.json") == meta["contract"]
    )
    weight = torch.load(a.weights / "weights.pt", weights_only=True, mmap=True)
    w = weight["transport"].float()
    plan = read(a.base / "plan.json")
    check_plan(plan)
    base = read(a.base / "base6/mapping.json")
    exp = read(a.exports)
    feat = read(a.features / "manifest.json")
    assert (
        exp["complete"]
        and feat["complete"]
        and base["plan_sha256"] == exp["plan_sha256"] == feat["plan_sha256"] == plan["plan_sha256"]
    )
    assert feat["source"] == sha(a.exports) and feat["weight_index"] == read(a.prior / "index.json")["grid_index"]
    assert contract["projection"] == sha(a.prior / "weights.pt")
    by_uid = {r["uid"]: r for r in exp["records"]}
    assert (
        set(by_uid) == set(base["items"]) == set(feat["entries"]) == {j["uid"] for j in plan["items"]}
        and len(by_uid) == 12
    )
    # Fix the deployment candidate before seeing its answer scores.
    hold = meta["mean"]
    best = min(("joint", "key", "value"), key=lambda k: hold[k][0] + 0.025 * hold[k][1])
    arms = ["anchor"] + (
        [best] if hold[best][0] + 0.025 * hold[best][1] < hold["anchor"][0] + 0.025 * hold["anchor"][1] else []
    )
    a.output.mkdir(exist_ok=False, parents=True)
    save(a.output / "plan.json", plan)
    manifests = {}
    for mode in arms:
        name = "sparse-native-" + mode
        recipe = dict(
            name=name,
            weights=meta["weights"],
            base_mapping=sha(a.base / "base6/mapping.json"),
            positions="opening plus last eight of every 64; native Small compact, Mini reads full original prefix",
            local_and_convolution="unchanged true six-visit Mini ridge maps",
            selector=False,
            uses_question=False,
            calibration=meta["calibration"],
            applicator=sha(Path(__file__)),
        )
        manifests[mode] = dict(plan_sha256=plan["plan_sha256"], mapper_digest=digest(recipe), recipe=recipe, items={})
        save(a.output / name / "variant.json", dict(recipe=recipe))
        save(a.output / name / "plan.json", plan)
    for job in plan["items"]:
        uid = job["uid"]
        h = job["boundary"]["native_head_tokens"]
        n = job["prefix_length"]
        ids = job["boundary"]["input_ids"][:n]
        record = by_uid[uid]
        f = feat["entries"][uid]
        assert f["original_sha256"] == digest(ids) and f["sha256"] == sha(a.features / f["file"])
        z = torch.load(a.features / f["file"], weights_only=True, mmap=True)
        assert z.shape == (n, 64)
        row = record["periodic_auxiliary"]
        path = Path(record["state_snapshots"]["embeddings"]["path"]).parent / row["file"]
        c = checked_load(dict(path=str(path), sha256=row["sha256"]), Path("/"), Path("/"))
        pos = c["positions"].long()
        assert c["original_prefix_sha256"] == digest(ids) and c["compressed_input_ids"] == [ids[i] for i in pos]
        assert pos.tolist() == positions(n, h)
        r = base["items"][uid]
        tr = r["translation"]
        assert tr["source_visit_limit"] == 6 and tr["target_input_ids_sha256"] == digest(ids)
        env = read_envelopes(a.base / "small", r["artifact"], exp["small"]["identity"], ids)
        initial = states(env, n)
        jj = h + subset(len(pos) - h, contract["anchor_limit"])
        delta = torch.cat(
            [estimate(c["y"][indices], initial[pos[indices]], w) for indices in torch.arange(h, len(pos)).split(512)]
        )
        anchor = initial.clone()
        anchor[pos[h:]] = (initial[pos[h:]].float() + delta).bfloat16()
        mask = torch.ones(n, dtype=torch.bool)
        mask[pos] = False
        omit = torch.where(mask)[0]
        for mode in arms:
            out = anchor
            if mode != "anchor":
                out = anchor.clone()
                gains = weight["gains"].clone()
                if mode == "key":
                    gains[1] = 0
                if mode == "value":
                    gains[0] = 0
                for t in omit.split(1024):
                    residual = propagate(
                        torch.tensor(ids), z, pos[jj], delta[jj - h], t, weight["scale"], contract["per_doc_ridge"]
                    )
                    out[t] = update(initial[t], residual, gains)
            assert torch.equal(out[:h], initial[:h])
            x = out.view(n, 16, 8, 128)
            for rank, e in enumerate(env):
                for bank in range(8):
                    for k, s in enumerate(("cached_k", "cached_v")):
                        e["snapshot"]["states"][6 * bank + 5]["groups"][s].flatten(1).copy_(x[:, 2 * bank + k, rank])
            m = manifests[mode]
            art = "sparse-" + digest([uid, m["mapper_digest"]])
            m["items"][uid] = dict(
                artifact=art,
                **save_translated(a.output / "small", art, env),
                translation=dict(
                    source_identity=tr["source_identity"],
                    target_identity=tr["target_identity"],
                    mini_original_tokens=n,
                    small_compact_tokens=len(pos),
                    native_observations=len(jj),
                    original_prefix_sha256=digest(ids),
                    position_sha256=digest(pos.tolist()),
                ),
            )
        print("mapped", uid, flush=True)
    for mode, m in manifests.items():
        save(a.output / ("sparse-native-" + mode) / "mapping.json", m)
    save(a.output / "mapping-complete.json", dict(n=12, variants=["sparse-native-" + m for m in arms]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("weights", "base", "exports", "features", "prior", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--threads", type=int, default=12)
    run(p.parse_args())
