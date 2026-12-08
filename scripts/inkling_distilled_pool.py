"""Distill native Small's attention to a compressed cache of 32 slots. Fit without answer labels."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from kvt_vllm.inkling_distilled_pool import correct, token_scores
from kvt_vllm.inkling_transfer import digest
from scripts.inkling_attention_distill import read_attention
from scripts.inkling_ridge_fit import aligned_rows, atomic_save, file_digest, load_shard, validate_manifest


def read(path):
    return json.loads(path.read_text())


def relative_bias(relative, bases, differences):
    offsets = differences.clamp(0, bases.shape[-1] - 1)
    return (
        (relative @ bases)
        .gather(-1, offsets.expand(relative.shape[0], -1, -1))
        .masked_fill(differences >= bases.shape[-1], 0)
    )


def example(root, doc, manifest, visit, weights, probes, shared, *, replay_aware=False):
    # Use genuine causal queries from the final quarter, and preceding keys from the first three quarters.
    end = 3 * probes[0]["length"] // 4
    idx = torch.where(shared["positions"] < end)[0]
    slots = 32
    multiple = 2 * slots if replay_aware else slots
    idx = idx[: len(idx) // multiple * multiple]
    assert len(idx) >= slots and len(idx) % slots == 0
    states = {}
    for state, w in weights.items():
        spec = next(m for m in manifest["maps"] if m["id"] == f"{visit}.{state}")
        ref = next(r for r in spec["shards"] if r["document_id"] == doc["id"])
        src, y, e = aligned_rows(shared, load_shard(root, ref, {}), doc, spec)
        if state == "cached_k":
            states["feature"] = src[idx, 0].float()
        x = torch.cat((src[idx].flatten(1), e[idx].flatten(1)), 1).float()
        states[state] = (x @ w).reshape(-1, 8, 128)
        states["true_" + state] = y[idx].float().reshape(-1, 8, 128)
    entries = [b["visits"][visit] for b in probes]
    qp = entries[0]["positions"]
    assert all(torch.equal(t["positions"], qp) for t in entries)
    keep = qp >= end
    qp = qp[keep]
    q = torch.stack([e["q"][keep] for e in entries], 1).float()[None]
    sinks = torch.stack([e["sinks"][keep] for e in entries], 1).float()[None]
    rel = torch.stack([e["relative"][keep] for e in entries]).float()
    bases = probes[0]["bases"][visit].float()
    pos = shared["positions"][idx]
    if replay_aware:
        from scripts.inkling_replay_pool_loss import with_replay

        return with_replay(states, q, rel, bases, sinks, pos, qp, end, doc["id"])
    native_bias = relative_bias(rel, bases, qp[:, None] - pos[None])
    # For the same suffix, replacing the first end tokens with 32 virtual slots shifts its position.
    compact_bias = relative_bias(rel, bases, (slots + qp - end)[:, None] - torch.arange(slots)[None])
    truth, target = read_attention(
        q, states.pop("true_cached_k")[None], states.pop("true_cached_v")[None], native_bias, sinks
    )
    probs = truth.exp()
    mass = torch.cat((probs[..., :-1].unflatten(-1, (slots, -1)).sum(-1), probs[..., -1:]), -1)
    return dict(**states, q=q, bias=compact_bias, sinks=sinks, target=target, mass=mass)


def loss(row, params):
    score = token_scores(row["feature"], params["selector"]).reshape(32, -1).softmax(1)

    def project(state):
        values = row[state].unflatten(0, (32, -1))
        return correct(torch.einsum("nm,nmhd->nhd", score, values), params, state)[None]

    key, value = project("cached_k"), project("cached_v")
    if "evidence_k" in row:
        key = torch.cat((key, row["evidence_k"]), 1)
        value = torch.cat((value, row["evidence_v"]), 1)
    lp, out = read_attention(row["q"], key, value, row["bias"], row["sinks"])
    mass = row["mass"]
    kl = (mass * (mass.clamp_min(1e-20).log() - lp)).sum(-1).mean()
    rel = (out - row["target"]).square().mean() / row["target"].square().mean().clamp_min(1e-5)
    return kl + rel, kl, rel


def fit(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(73)
    tr, te = read(a.train), read(a.test)
    validate_manifest(tr)
    validate_manifest(te, shard_split="selection")
    split = read(a.joint / "index.json")["design"]
    docs = {
        d["id"]: (m, p.parent, d) for m, p in ((tr, a.train), (te, a.test)) for d in m["documents"] if d.get("shared")
    }
    groups = [split["fit"], split["hold"], sorted(set(docs) - set(split["fit"]) - set(split["hold"]))]
    assert [len(g) for g in groups] == [18, 6, 6] and len(set(sum(groups, []))) == 30
    index = read(a.base / "index.json")
    a.output.mkdir(exist_ok=True, parents=True)

    def collect(uid, visit, weights):
        m, root, doc = docs[uid]
        s = load_shard(root, doc["shared"], {})
        stem = digest(uid)
        receipt = read(a.queries / (stem + ".json"))
        files = [a.queries / f"{stem}.rank{i}.pt" for i in range(8)]
        assert (
            len(receipt["ranks"]) == 8
            and receipt["uid"] == uid
            and receipt["revision"] == m["provenance"]["small"]["revision"]
        )
        probes = [torch.load(f, mmap=True, weights_only=True) for f in files]
        assert receipt["prompt_sha256"] == digest(s["small_input_ids"][: probes[0]["length"]].tolist())
        return example(root, doc, m, visit, weights, probes, s, replay_aware=bool(a.replay_aware_from))

    scores = {}
    files = {}
    for visit in range(5, 48, 6):
        weights = {
            state: load_shard(a.base, index["maps"][f"{visit}.{state}"], {})["W"] for state in ("cached_k", "cached_v")
        }
        train, tune, hold = [[collect(uid, visit, weights) for uid in group] for group in groups]
        params = nn.ParameterDict(
            {k: nn.Parameter(torch.zeros(8, 128)) for k in ("k_gain", "k_bias", "v_gain", "v_bias")}
        )
        params["selector"] = nn.Parameter(torch.zeros(train[0]["feature"].shape[1]))

        def metrics(rows, params):
            with torch.no_grad():
                return torch.stack([torch.stack(loss(r, params)) for r in rows]).mean(0).tolist()

        def freeze(params):
            return {k: v.detach().clone() for k, v in params.items()}

        zero = freeze(params)
        prior = None
        if a.replay_aware_from:
            from kvt_vllm.inkling_distilled_pool import DistilledPool

            parent = DistilledPool(a.replay_aware_from, a.base / "index.json", range(5, 48, 6))
            prior = parent.weights[visit]
            if metrics(tune, prior)[0] < metrics(tune, zero)[0]:
                params.load_state_dict(prior)
        best = metrics(tune, params)[0]
        chosen = freeze(params)
        opt = torch.optim.AdamW(params.parameters(), lr=0.015, weight_decay=0.002)
        for _ in range(a.epochs):
            for ix in torch.randperm(len(train)).split(3):
                opt.zero_grad(set_to_none=True)
                val = torch.stack([loss(train[i], params)[0] for i in ix]).mean()
                assert val.isfinite()
                val.backward()
                torch.nn.utils.clip_grad_norm_(params.parameters(), 2)
                opt.step()
            cur = metrics(tune, params)[0]
            if cur < best:
                best, chosen = cur, freeze(params)
        before = metrics(hold, zero)
        after = metrics(hold, chosen)
        scores[visit] = dict(holdout_mean_baseline=before, holdout_mean_distilled=after, selected_tune_loss=best)
        if prior is not None:
            scores[visit]["holdout_mean_isolated_prior"] = metrics(hold, prior)
        p = a.output / f"visit-{visit}.pt"
        atomic_save(p, chosen, tensor=True)
        files[visit] = dict(path=p.name, sha256=file_digest(p))
        print(visit, before, after, flush=True)
    atomic_save(
        a.output / "index.json",
        dict(
            format="inkling-replay-aware-pooling-v1" if a.replay_aware_from else "inkling-query-distilled-pooling-v1",
            **(
                dict(
                    parent_index_sha256=file_digest(a.replay_aware_from / "index.json"),
                    evidence_proxy="native original-context sampled KV; half the source replayed in ordered spans; other half pooled; stride-weighted softmax; real bounded donor evaluated separately",
                )
                if a.replay_aware_from
                else {}
            ),
            complete=True,
            base_index_sha256=file_digest(a.base / "index.json"),
            weights=files,
            holdout=scores,
            groups=groups,
            metrics=["sum", "block_mass_kl", "relative_readout_sse"],
            sampling="causal final-quarter Small queries over first three quarters of stride-16 paired keys; 32 slots",
            features="first neighboring native Mini key, normalized per token",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("train", "test", "joint", "base", "queries", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument(
        "--replay-aware-from",
        type=Path,
        help="train with replay competition and compare the earlier isolated-slot checkpoint",
    )
    p.add_argument("--epochs", type=int, default=12)
    fit(p.parse_args())
