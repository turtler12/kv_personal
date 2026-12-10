"""Fit post-map K/V updates to native Small's attention distribution and value readout on sampled keys."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn

from kvt_vllm.inkling_attention_adapter import apply_head_correction
from kvt_vllm.inkling_transfer import digest
from scripts.inkling_lexical_adapter import gather_features, read
from scripts.inkling_ridge_fit import aligned_rows, atomic_save, file_digest, load_shard, validate_manifest


def weights(rank, device):
    return nn.ParameterDict(
        dict(
            gain=nn.Parameter(torch.zeros(8, 128, device=device)),
            bias=nn.Parameter(torch.zeros(8, 128, device=device)),
            down=nn.Parameter(torch.randn(8, 128, rank, device=device) * 0.025),
            up=nn.Parameter(torch.zeros(8, rank, 128, device=device)),
        )
    )


def read_attention(q, k, v, bias, sinks):
    # Single sampled query head per KV head. The native sink carries zero value.
    scores = torch.einsum("bqhd,bkhd->bhqk", q, k) * (128**-0.5) + bias
    logp = torch.cat((scores, sinks.permute(0, 2, 1).unsqueeze(-1)), dim=-1).log_softmax(-1)
    return logp, torch.einsum("bhqk,bkhd->bqhd", logp[..., :-1].exp(), v)


def distill_loss(q, keys, values, bias, sinks, native_k, native_v):
    with torch.no_grad():
        truth, readout = read_attention(q, native_k, native_v, bias, sinks)
    approx, predicted = read_attention(q, keys, values, bias, sinks)
    valid = truth.isfinite()
    kl = (
        (truth.exp() * torch.where(valid, truth.masked_fill(~valid, 0) - approx.masked_fill(~valid, 0), 0))
        .sum(-1)
        .mean()
    )
    relative = (predicted - readout).square().mean() / readout.square().mean().clamp_min(1e-5)
    return kl + relative, kl, relative


def fit_visit(
    q,
    bias,
    sinks,
    pk,
    tk,
    pv,
    tv,
    wk,
    wv,
    train_idx,
    tune_idx,
    test_idx,
    epochs,
    *,
    keys_only=False,
    key_penalty=0.02,
):
    def score(ix):
        keys = apply_head_correction(pk[ix], wk)
        values = pv[ix] if keys_only else apply_head_correction(pv[ix], wv)
        loss, kl, readout = distill_loss(
            q[ix],
            keys,
            values,
            bias[ix],
            sinks[ix],
            tk[ix],
            tv[ix],
        )
        if keys_only:
            relative = (keys - tk[ix]).square().mean() / tk[ix].square().mean().clamp_min(1e-5)
            loss = kl + key_penalty * relative
        return loss, kl, readout

    def snapshot():
        return [{k: v.detach().cpu().clone() for k, v in model.items()} for model in (wk, wv)]

    with torch.no_grad():
        best = float(score(tune_idx)[0])
        initial = best
        sel = snapshot()
        before = [float(v) for v in score(test_idx)]
    parameters = list(wk.parameters()) if keys_only else [*wk.parameters(), *wv.parameters()]
    optim = torch.optim.AdamW(parameters, lr=0.001, weight_decay=0.005)
    for _ in range(epochs):
        for batch in train_idx[torch.randperm(len(train_idx), device=train_idx.device)].split(3):
            loss = score(batch)[0]
            assert loss.isfinite()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optim.step()
        with torch.no_grad():
            val = float(score(tune_idx)[0])
            if val < best:
                sel = snapshot()
                best = val
    for module, values in zip((wk, wv), sel, strict=True):
        module.load_state_dict(values)
    with torch.no_grad():
        after = [float(v) for v in score(test_idx)]
    return initial, best, before, after, sel


def run(args):
    torch.manual_seed(42)
    device = torch.device(args.device)
    train = read(args.manifest)
    hold = read(args.holdout)
    validate_manifest(train)
    validate_manifest(hold, shard_split="selection")
    base = read(args.adapter / "index.json")
    design = base["design"]
    assert (
        design["format"] == "inkling-joint-lexical-kv-v1"
        and file_digest(args.adapter / "token-table.pt") == design["table_sha256"]
    )
    docs = {
        d["id"]: (a, root, d)
        for a, root in [(train, args.manifest.parent), (hold, args.holdout.parent)]
        for d in a["documents"]
        if d.get("shared")
    }
    training = design["fit"]
    tuning = design["hold"]
    evaluation = sorted(set(docs) - set(training) - set(tuning))
    assert len(training) == 18 and len(tuning) == len(evaluation) == 6
    assert set(training).isdisjoint(tuning) and set(training + tuning).isdisjoint(evaluation)
    assert {docs[u][2]["text_sha256"] for u in training + tuning}.isdisjoint(
        docs[u][2]["text_sha256"] for u in evaluation
    )
    uids = training + tuning + evaluation
    table = torch.load(args.adapter / "token-table.pt", weights_only=True, mmap=True).to(device)
    seen = {}
    probes = {}
    shared = {}
    for u in uids:
        m, root, doc = docs[u]
        shared[u] = load_shard(root, doc["shared"], seen)
        stem = digest(u)
        receipt = read(args.queries / (stem + ".json"))
        assert receipt["uid"] == u and receipt["revision"] == m["provenance"]["small"]["revision"]
        probes[u] = [torch.load(args.queries / (stem + f".rank{i}.pt"), weights_only=True, mmap=True) for i in range(8)]
        length = probes[u][0]["length"]
        assert receipt["prompt_sha256"] == digest(shared[u]["small_input_ids"][:length].tolist())
    train_idx = torch.arange(len(training), device=device)
    tune_idx = torch.arange(len(training), len(training) + len(tuning), device=device)
    test_idx = torch.arange(len(training) + len(tuning), len(uids), device=device)
    args.output.mkdir(exist_ok=True, parents=True)
    spec_by = {(s["target_visit"], s["state"], m["manifest_sha256"]): s for m in (train, hold) for s in m["maps"]}
    for visit in args.visits[args.part :: args.parts]:
        if (args.output / f"visit{visit}.json").exists():
            previous = read(args.output / f"visit{visit}.json")
            assert previous.get("keys_only", False) == args.keys_only
            assert not args.keys_only or previous["key_penalty"] == args.key_penalty
            continue
        data = []
        for state in ("cached_k", "cached_v"):
            key = f"{visit}.{state}"
            wp = args.adapter / (key + ".weights.pt")
            assert file_digest(wp) == base["maps"][key]["sha256"]
            w = torch.load(wp, weights_only=True, mmap=True).to(device)
            predicted = []
            true = []
            for uid in uids:
                m, root, doc = docs[uid]
                s = spec_by[visit, state, m["manifest_sha256"]]
                ref = next(r for r in s["shards"] if r["document_id"] == uid)
                pair = load_shard(root, ref, seen)
                src, y, e = aligned_rows(shared[uid], pair, doc, s)
                positions = shared[uid]["positions"]
                live = positions < probes[uid][0]["length"]
                lex = gather_features(
                    table, shared[uid]["small_input_ids"].to(device), positions[live].to(device), design["width"]
                )
                x = torch.cat([src[live].flatten(1).to(device), e[live].flatten(1).to(device), lex], 1).float()
                predicted.append((x @ w).bfloat16().float().reshape(-1, 8, 128))
                true.append(y[live].to(device).float().reshape(-1, 8, 128))
            data.extend((torch.stack(predicted), torch.stack(true)))
        q = []
        bs = []
        ss = []
        for uid in uids:
            entries = [b["visits"][visit] for b in probes[uid]]
            qp = entries[0]["positions"].to(device)
            assert all(torch.equal(t["positions"], entries[0]["positions"]) for t in entries)
            p = shared[uid]["positions"]
            kp = p[p < probes[uid][0]["length"]].to(device)
            dist = qp[:, None] - kp[None, :]
            q.append(torch.stack([t["q"] for t in entries], 1))
            ss.append(torch.stack([t["sinks"] for t in entries], 1))
            rel = torch.stack([t["relative"] for t in entries], 0).to(device).float()
            bases = probes[uid][0]["bases"][visit].to(device).float()
            rb = (rel @ bases).gather(-1, dist.clamp(0, bases.shape[-1] - 1).expand(8, -1, -1))
            rb = rb.masked_fill(dist >= bases.shape[-1], 0).masked_fill(dist < 0, float("-inf"))
            if visit % 6 != 5:
                rb = rb.masked_fill(dist >= 1024, float("-inf"))
            bs.append(rb)
        q = torch.stack(q).to(device).float()
        bias = torch.stack(bs)
        sinks = torch.stack(ss).to(device).float()
        pk, tk, pv, tv = data
        wk, wv = weights(args.rank, device), weights(args.rank, device)

        initial, best, before, after, sel = fit_visit(
            q,
            bias,
            sinks,
            pk,
            tk,
            pv,
            tv,
            wk,
            wv,
            train_idx,
            tune_idx,
            test_idx,
            args.epochs,
            keys_only=args.keys_only,
            key_penalty=args.key_penalty,
        )
        records = {}
        for state, values in zip(("cached_k", "cached_v"), sel, strict=True):
            if args.keys_only and state == "cached_v":
                continue
            key = f"{visit}.{state}"
            path = args.output / (key + ".pt")
            atomic_save(path, values, tensor=True)
            records[key] = dict(path=path.name, sha256=file_digest(path))
        atomic_save(
            args.output / f"visit{visit}.json",
            dict(
                visit=visit,
                initial_tune=initial,
                tuned=best,
                unseen_before=before,
                unseen_after=after,
                weights=records,
                keys_only=args.keys_only,
                key_penalty=args.key_penalty,
            ),
        )
        print(visit, before, after, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["fit", "finish"])
    for name in ("manifest", "holdout", "adapter", "output", "queries"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--part", type=int, default=0)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--device", default="cuda")
    p.add_argument("--visits", type=int, nargs="+", default=list(range(48)))
    p.add_argument("--keys-only", action="store_true", help="Fit keys against attention KL and normalized key MSE")
    p.add_argument("--key-penalty", type=float, default=0.02)
    a = p.parse_args()
    assert len(set(a.visits)) == len(a.visits) and all(0 <= v < 48 for v in a.visits)
    assert a.key_penalty >= 0 and a.parts > 0 and 0 <= a.part < a.parts
    if a.mode == "fit":
        run(a)
        return
    rows = [read(a.output / f"visit{i}.json") for i in a.visits]
    assert all(row.get("keys_only", False) == a.keys_only for row in rows)
    assert not a.keys_only or all(row["key_penalty"] == a.key_penalty for row in rows)
    atomic_save(
        a.output / "index.json",
        dict(
            complete=True,
            format="inkling-attention-distilled-v1",
            base_adapter=file_digest(a.adapter / "index.json"),
            training_manifest=file_digest(a.manifest),
            heldout_manifest=file_digest(a.holdout),
            rank=a.rank,
            epochs=a.epochs,
            objective="attention_kl_plus_key_mse" if a.keys_only else "attention_kl_plus_value_readout",
            keys_only=a.keys_only,
            key_penalty=a.key_penalty if a.keys_only else None,
            fit_documents=read(a.adapter / "index.json")["design"]["fit"],
            calibration_documents=read(a.adapter / "index.json")["design"]["hold"],
            weights={k: r for row in rows for k, r in row["weights"].items()},
            visits=rows,
        ),
    )


if __name__ == "__main__":
    main()
