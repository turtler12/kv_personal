"""Use only the true contiguous native opening and Mini's original-position global memory."""

import argparse
from pathlib import Path

import torch

from kvt_vllm.inkling_map import read_envelopes, save_translated
from kvt_vllm.inkling_pilot import check_plan
from kvt_vllm.inkling_prefix_adapt import predict, prefix_budget
from kvt_vllm.inkling_transfer import atomic_write, digest
from scripts.inkling_dev_decoder_queue import matched_evaluation
from scripts.inkling_official_dev_screen import checked_load
from scripts.inkling_official_inventory import read, save, sha
from scripts.inkling_prefix_adapt_fit import Base


def states(envelopes, n):
    return torch.stack(
        [
            torch.cat(
                [env["snapshot"]["states"][5 + 6 * bank]["groups"][name][:n].reshape(n, -1) for env in envelopes], 1
            )
            for bank in range(8)
            for name in ("cached_k", "cached_v")
        ],
        1,
    ).flatten(1)


def export(a):
    orig = read(a.plan)
    source = a.control / "bookends8"
    physical = read(source / "plan.json")
    matched_evaluation(orig, physical)
    assert physical["fixed_layout"] == "bookends8"
    ref = read(source / "bookends8-native" / "mapping.json")
    assert ref["plan_sha256"] == physical["plan_sha256"]
    a.output.mkdir(parents=True, exist_ok=False)
    proofs = {}
    for j, c in zip(orig["items"], physical["items"], strict=True):
        uid = j["uid"]
        row = ref["items"][uid]
        ids = j["boundary"]["input_ids"]
        b = prefix_budget(j["prefix_length"], j["boundary"]["native_head_tokens"])
        assert c["original_positions"][:b] == list(range(b)) and c["boundary"]["input_ids"][:b] == ids[:b]
        ident = row["translation"]["target_identity"]
        env = read_envelopes(
            a.control / "small", row["artifact"], ident, c["boundary"]["input_ids"][: c["prefix_length"]]
        )
        f = a.output / (digest(uid) + ".pt")
        atomic_write(f, states(env, b), tensor=True)
        proofs[uid] = dict(
            file=f.name,
            sha256=sha(f),
            opening=b,
            opening_sha256=digest(ids[:b]),
            rank_hashes=[e["rank_receipt"]["sha256"] for e in env],
        )
    save(
        a.output / "index.json",
        dict(
            plan_sha256=orig["plan_sha256"],
            complete=True,
            rows=proofs,
            identity=ident,
            capture_plan_sha256=physical["plan_sha256"],
            source_mapping_sha256=sha(source / "bookends8-native/mapping.json"),
        ),
    )


def raw_opening(row, b, base):
    emb = checked_load(row["state_snapshots"]["embeddings"], Path("/"), Path("/"))
    envs = [checked_load(v, Path("/"), Path("/")) for v in row["state_snapshots"]["source"]]
    assert [r["snapshot"]["rank"] for r in envs] == list(range(8)) and all(
        e["prefix_sha256"] == emb["prefix_sha256"] for e in envs
    )
    k, v = (
        torch.cat([e["snapshot"]["states"][5]["groups"][name][:b].reshape(b, -1) for e in envs], 1)
        for name in ("cached_k", "cached_v")
    )
    return base(
        torch.cat([k, torch.zeros_like(k), v, torch.zeros_like(v), emb["embeddings"][:b].flatten(1)], 1)
    ).bfloat16()


def emit(a):
    orig = read(a.plan)
    check_plan(orig)
    anchor = read(a.capture / "index.json")
    m = read(a.weights / "index.json")
    assert (
        m["complete"]
        and sha(a.weights / "weights.pt") == m["weights_sha256"]
        and m["base_index"] == sha(a.ridge / "index.json")
    )
    w = torch.load(a.weights / "weights.pt", weights_only=True, mmap=True)
    opened = Base(a.ridge)
    proj = read(a.features / "manifest.json")
    assert proj["weight_index"] == m["grid_index"]
    allraw = read(a.exports)
    by_uid = {r["uid"]: r for r in allraw["records"]}
    base = read(a.base / "base6/mapping.json")
    assert all(obj["plan_sha256"] == orig["plan_sha256"] for obj in (anchor, proj, allraw, base))
    a.output.mkdir(parents=True, exist_ok=False)
    save(a.output / "plan.json", orig)
    result = {}
    for mode in ("opening-base", "opening-prior", "opening-adapt", "opening-key-only"):
        variant = a.output / mode
        recipe = dict(
            name=mode,
            weights=sha(a.weights / "index.json"),
            source=sha(a.features / "manifest.json"),
            opening=sha(a.capture / "index.json"),
            layout="native opening up to 256 plus original question/fixed suffix",
            base=sha(a.base / "base6/mapping.json"),
            code=sha(Path(__file__)),
            selector=False,
        )
        result[mode] = dict(plan_sha256=orig["plan_sha256"], mapper_digest=digest(recipe), items={})
        save(variant / "variant.json", dict(recipe=recipe))
        save(variant / "plan.json", orig)
    for j in orig["items"]:
        uid = j["uid"]
        n = j["prefix_length"]
        h = j["boundary"]["native_head_tokens"]
        ids = j["boundary"]["input_ids"][:n]
        b = prefix_budget(n, h)
        row = anchor["rows"][uid]
        assert row["opening_sha256"] == digest(ids[:b]) and row["opening"] == b
        f = a.capture / row["file"]
        assert sha(f) == row["sha256"]
        true = torch.load(f, weights_only=True, mmap=True)
        original = base["items"][uid]
        envs = read_envelopes(a.base / "small", original["artifact"], anchor["identity"], ids)
        initial = states(envs, n)
        s = proj["entries"][uid]
        z = a.features / s["file"]
        assert sha(z) == s["sha256"] and s["original_sha256"] == digest(ids)
        z = torch.load(z, weights_only=True, mmap=True)
        prefix = raw_opening(by_uid[uid], b, opened)
        relative = float(
            (prefix[h:].float() - initial[h:b].float()).square().sum()
            / initial[h:b].float().square().sum().clamp_min(1e-8)
        )
        assert relative < 0.0001
        prior, adapted = predict(ids, z, initial, true, prefix, w, m["selection"])
        initial[:b] = true
        keys_only = prior.clone()
        keys_only.view(n, 16, 1024)[:, ::2] = adapted.view(n, 16, 1024)[:, ::2]
        for mode, t in zip(result, (initial, prior, adapted, keys_only), strict=True):
            values = t.view(n, 16, 8, 128)
            for rank, env in enumerate(envs):
                for bank in range(8):
                    for sel, key in enumerate(("cached_k", "cached_v")):
                        env["snapshot"]["states"][5 + 6 * bank]["groups"][key].flatten(1).copy_(
                            values[:, 2 * bank + sel, rank]
                        )
            key = "open-" + digest([uid, result[mode]["mapper_digest"]])
            result[mode]["items"][uid] = dict(
                artifact=key,
                translation=dict(
                    source_identity=proj["mini_identity"],
                    target_identity=anchor["identity"],
                    original_prefix_sha256=digest(ids),
                    opening_sha256=row["opening_sha256"],
                    native_opening_tokens=b,
                    prefix_base_replay_nmse=relative,
                ),
                **save_translated(a.output / "small", key, envs),
            )
    for mode, data in result.items():
        save(a.output / mode / "mapping.json", data)
    save(a.output / "mapping-complete.json", dict(n=len(orig["items"]), variants=list(result)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("export", "map"))
    for arg in ("plan", "output", "control", "capture", "weights", "features", "base", "exports", "ridge"):
        p.add_argument("--" + arg, type=Path, required=arg in ("plan", "output"))
    a = p.parse_args()
    torch.set_num_threads(12)
    (export if a.action == "export" else emit)(a)
