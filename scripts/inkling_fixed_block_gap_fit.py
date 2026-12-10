"""Adapt Mini gap K/V from the fixed Small blocks already processed for this request."""

import argparse
from pathlib import Path

import torch

from kvt_vllm.inkling_fixed_blocks import chunks, used
from kvt_vllm.inkling_map import read_envelopes, save_translated
from kvt_vllm.inkling_pilot import check_plan
from kvt_vllm.inkling_sparse_calibration import propagate, subset, update
from kvt_vllm.inkling_transfer import digest
from scripts.inkling_dev_prefix_adapt import states
from scripts.inkling_official_inventory import read, save, sha


def mask_positions(n, h, mode):
    mask = torch.zeros(n, dtype=torch.bool)
    for c in chunks(n, h):
        if used(c, mode):
            mask[c.start : c.stop] = True
    return torch.where(mask)[0], torch.where((torch.arange(n) >= h) & ~mask)[0]


def error(gold, candidate):
    g = gold.reshape(len(gold), 8, 2, 1024).float()
    c = candidate.reshape_as(g).float()
    return ((g - c).square().sum((0, 3)) / g.square().sum((0, 3)).clamp_min(1e-7)).tolist()


def run(a):
    torch.set_num_threads(a.threads)
    plan = read(a.base / "plan.json")
    check_plan(plan)
    base = read(a.base / "base6/mapping.json")
    oracle = read(a.blocks / "blocks-all-native/blocks-all-native/mapping.json")
    feature = read(a.features / "manifest.json")
    prior = read(a.calibration / "index.json")
    assert prior["complete"] and sha(a.calibration / "weights.pt") == prior["weights"]
    w = torch.load(a.calibration / "weights.pt", mmap=True, weights_only=True)
    assert feature["plan_sha256"] == base["plan_sha256"] == oracle["plan_sha256"] == plan["plan_sha256"] and set(
        base["items"]
    ) == set(oracle["items"]) == set(feature["entries"])
    assert read(a.prior / "index.json")["grid_index"] == feature["weight_index"]
    assert read(a.calibration / "contract.json")["projection"] == sha(a.prior / "weights.pt")
    assert len(plan["items"]) == 12
    outputs = {}
    sources = {}
    diagnostics = []
    a.output.mkdir(parents=True, exist_ok=False)
    save(a.output / "plan.json", plan)
    for mode in ("quarter", "half"):
        tag = f"blocks-{mode}-calibrated"
        key = f"blocks-{mode}"
        path = a.blocks / key / key / "mapping.json"
        src = read(path)
        assert src["plan_sha256"] == plan["plan_sha256"] and set(src["items"]) == set(base["items"])
        recipe = dict(
            name=tag,
            mode=mode,
            parent=sha(path),
            source_features=sha(a.features / "manifest.json"),
            fit_protocol=sha(a.calibration / "contract.json"),
            gains=w["gains"].tolist(),
            map="fit residual on at most 256 uniformly spaced real native Block positions and apply to every skipped position",
            opening_and_native_blocks="unchanged",
            per_document_ridge=0.3,
            selector=False,
            uses_question=False,
        )
        outputs[mode] = dict(plan_sha256=plan["plan_sha256"], mapper_digest=digest(recipe), recipe=recipe, items={})
        sources[mode] = src
        save(a.output / tag / "variant.json", dict(recipe=recipe))
        save(a.output / tag / "plan.json", plan)
    for job in plan["items"]:
        uid = job["uid"]
        n = job["prefix_length"]
        h = job["boundary"]["native_head_tokens"]
        ids = job["boundary"]["input_ids"][:n]
        b = base["items"][uid]
        ident = b["translation"]["target_identity"]
        f = feature["entries"][uid]
        zfile = a.features / f["file"]
        assert f["original_sha256"] == digest(ids) and sha(zfile) == f["sha256"]
        z = torch.load(zfile, mmap=True, weights_only=True)
        assert z.shape == (n, 64)
        initial = states(read_envelopes(a.base / "small", b["artifact"], ident, ids), n)
        # The oracle is read only for diagnostics, separately from the inputs to the fit.
        ref = states(read_envelopes(a.blocks / "small", oracle["items"][uid]["artifact"], ident, ids), n)
        token_ids = torch.as_tensor(ids)
        for mode, m in outputs.items():
            source = sources[mode]["items"][uid]
            env = read_envelopes(a.blocks / "small", source["artifact"], ident, ids)
            v = states(env, n)
            obs, gaps = mask_positions(n, h, mode)
            ix = obs[subset(len(obs), 256)]
            assert torch.equal(v[obs], ref[obs]) and torch.equal(v[gaps], initial[gaps])
            v0 = v.clone()
            if len(gaps):
                delta = v[ix].float() - initial[ix].float()
                for t in gaps.split(1024):
                    correction = propagate(token_ids, z, ix, delta, t, w["scale"], 0.3)
                    v[t] = update(initial[t], correction, w["gains"])
                before, after = error(ref[gaps], v0[gaps]), error(ref[gaps], v[gaps])
            else:
                before = after = None
            assert torch.equal(v[:h], v0[:h]) and torch.equal(v[obs], v0[obs])
            y = v.view(n, 16, 8, 128)
            for rank, e in enumerate(env):
                for bank in range(8):
                    for k, name in enumerate(("cached_k", "cached_v")):
                        e["snapshot"]["states"][6 * bank + 5]["groups"][name].flatten(1).copy_(y[:, 2 * bank + k, rank])
            art = "blockcal-" + digest([uid, m["mapper_digest"]])
            m["items"][uid] = dict(
                artifact=art,
                **save_translated(a.output / "small", art, env),
                translation=dict(**source["translation"], fit_observations=len(ix), corrected_gap_positions=len(gaps)),
            )
            diagnostics.append(
                dict(
                    uid=uid,
                    mode=mode,
                    n=n,
                    native_positions=len(obs),
                    gap_positions=len(gaps),
                    before=before,
                    after=after,
                    metric="normalized squared error in skipped global K/V against independent native Small blocks",
                )
            )
        print(uid, flush=True)
    for m in outputs.values():
        save(a.output / m["recipe"]["name"] / "mapping.json", m)
    save(
        a.output / "gap-errors.json",
        dict(complete=True, rows=diagnostics, oracle="full independently encoded Small blocks, diagnostics only"),
    )
    save(a.output / "mapping-complete.json", dict(n=12, variants=[m["recipe"]["name"] for m in outputs.values()]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "blocks", "features", "prior", "calibration", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--threads", type=int, default=12)
    run(p.parse_args())
