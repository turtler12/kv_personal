"""Fit the pointwise interaction values to native attention readouts under learned keys."""

import argparse
import json
from pathlib import Path

import torch

from kvt_vllm.inkling_interaction_map import corrected, interactions
from kvt_vllm.inkling_small_aux_map import AuxWeights
from kvt_vllm.inkling_transfer import atomic_write, file_digest
from scripts.inkling_fold_readout_calibration import error_at, fit_residual, layout, load_shard, moments, student_probs
from scripts.inkling_query_grounded_fit import attention, query_data, read
from scripts.inkling_small_aux_fit import features


def weighted_features(prob, phi):
    # Include the bias only with the probability mass on the translated interior.
    z = torch.einsum("qht,tc->qhc", prob, phi.float())
    return torch.cat([z, prob.sum(-1, keepdim=True)], -1)


def domain(a, path, queries, w, state):
    manifest = read(path / "manifest.json")
    assert manifest["complete"]
    docs = manifest["docs"]
    split = layout(docs)
    first = (w.anchor + 1) // 6
    width = state["out"].shape[0] + 1
    shape = (2, 8 - first, 8)
    gram = torch.zeros((*shape, width, width), dtype=torch.double)
    cross = torch.zeros((*shape, width, 128), dtype=torch.double)
    error = torch.zeros(shape, dtype=torch.double)
    divergence = torch.zeros_like(error)
    counts = [0, 0]
    max_native = 0
    for d in docs:
        i = split[d["id"]]
        receipt_path = path / (Path(d["file"]).stem + ".receipts.json")
        if "receipts" in d:
            assert file_digest(receipt_path) == d["receipts"]["sha256"]
        receipt = read(receipt_path)
        kv = load_shard(path, d["dense"] if "dense" in d else receipt["dense"])
        end, h = kv["prefix_length"], kv["head_length"]
        assert kv["uid"] == d["id"] == receipt["uid"] and 0 < h < end
        x = features(kv["x"], kv["y"][:end], w.anchor)
        phi = torch.cat([interactions(x[j : j + 512], state) for j in range(0, end, 512)])
        pred = torch.cat(
            [corrected(x[j : j + 512], x[j : j + 512] @ w.w + w.bias, state) for j in range(0, end, 512)]
        ).reshape(end, -1, 1024)
        meta = receipt["queries"]
        assert kv["prompt_sha256"] == meta["prompt_sha256"] and {r["rank"] for r in meta["ranks"]} == set(range(8))
        if "split" in d:
            assert (
                receipt["split"] == d["split"]
                and meta["original_uid"] == d["id"]
                and meta["uid"].startswith(d["id"] + "/capture/")
            )
            assert {row["sha256"] for row in d["query_shards"]} == {row["sha256"] for row in meta["ranks"]}
        else:
            assert meta["uid"] == d["id"]
        for ref in meta["ranks"]:
            rank = ref["rank"]
            qs = load_shard(queries / Path(meta["directory"]).name, ref)
            assert (
                qs["uid"] == meta["uid"]
                and qs["purpose"] == "train"
                and qs["input_ids_sha256"] in (None, kv["prompt_sha256"])
            )
            cols = slice(rank * 128, (rank + 1) * 128)
            for g in range(first, 8):
                sub = g - first
                truth = kv["y"][:, 2 * g : 2 * g + 2, cols].float()
                mapped = pred[:, 2 * sub : 2 * sub + 2, cols].float()
                saved = qs["visits"][6 * g + 5]
                npos = len(saved["positions"])
                pos = torch.linspace(0, npos - 1, min(a.queries_per_doc, npos)).round().long().unique()
                q, bias, sink, target = query_data(saved, torch.arange(len(truth)), pos)
                lp, kernel = attention(q, truth[:, 0], truth[:, 1], bias, sink)
                native_err = float((kernel - target).square().sum() / target.square().sum().clamp_min(1e-6))
                assert native_err < 0.005
                max_native = max(max_native, native_err)
                sp = student_probs(q, truth[:, 0], mapped[:, 0], h, end, bias, sink, 1.0)
                p = sp[..., :-1].exp()
                v = truth[:, 1].clone()
                v[h:end] = mapped[h:end, 1]
                residual = target - torch.einsum("qht,td->qhd", p, v)
                z = weighted_features(p[..., h:end], phi[h:end])
                gg, cc, ee = moments(z, residual, target)
                gram[i, sub, rank] += gg
                cross[i, sub, rank] += cc
                error[i, sub, rank] += ee
                divergence[i, sub, rank] += (lp.exp() * (lp - sp).masked_fill(~lp.isfinite(), 0)).sum(-1).mean()
        counts[i] += 1
        print("doc", d["id"], counts, flush=True)
    for i in (0, 1):
        for t in (gram, cross, error, divergence):
            t[i] /= counts[i]
    return dict(
        gram=gram, cross=cross, error=error, divergence=divergence, counts=counts, max_native_replay_error=max_native
    )


def select(domains, ridges):
    gram, cross, error = [torch.stack([d[k] for d in domains]).mean(0) for k in ("gram", "cross", "error")]
    results = []
    winner = None
    # Strength zero makes the original state-only candidate directly selectable.
    for ridge in ridges:
        delta = torch.stack(
            [fit_residual(g, c, ridge) for g, c in zip(gram[0].flatten(0, 1), cross[0].flatten(0, 1), strict=True)]
        ).reshape_as(cross[0])
        for strength in (0, 0.25, 0.5, 1.0):
            cc = strength * delta
            scores = []
            for d in domains:
                cells = [
                    error_at((g, c, e), change)
                    for g, c, e, change in zip(
                        d["gram"][1].flatten(0, 1),
                        d["cross"][1].flatten(0, 1),
                        d["error"][1].flatten(),
                        cc.flatten(0, 1),
                        strict=True,
                    )
                ]
                scores.append(sum(cells) / len(cells))
            ratio = max(score / d["error"][1].mean().item() for score, d in zip(scores, domains, strict=True))
            result = dict(ridge=ridge, strength=strength, scores=scores, worst_relative=ratio)
            results.append(result)
            if winner is None or ratio < winner[0]:
                winner = (ratio, cc, result)
    return winner, results


def main(a):
    torch.set_num_threads(a.threads)
    assert len(a.data) == len(a.queries)
    w = AuxWeights(a.base, "cpu")
    src = read(a.state / "index.json")
    checkpoint = a.state / "weights.pt"
    assert w.sha256 == src["base_sha256"] and file_digest(checkpoint) == src["sha256"]
    state = torch.load(checkpoint, weights_only=True, mmap=True)
    a.output.mkdir(parents=True, exist_ok=False)
    stats = [domain(a, d, q, w, state) for d, q in zip(a.data, a.queries, strict=True)]
    winner, trials = select(stats, a.ridges)
    cc = winner[1]
    out = state["out"].float()
    bias = state["out_bias"].float()
    for g in range(len(cc)):
        for rank in range(8):
            start = (2 * g + 1) * 1024 + 128 * rank
            sl = slice(start, start + 128)
            out[:, sl] += cc[g, rank, :-1].float()
            bias[sl] += cc[g, rank, -1].float()
    path = a.output / "weights.pt"
    atomic_write(path, {**state, "out": out.bfloat16(), "out_bias": bias.bfloat16()}, tensor=True)
    obj = {
        **src,
        "sha256": file_digest(path),
        "state_index_sha256": file_digest(a.state / "index.json"),
        "readout_train_cal_counts": [d["counts"] for d in stats],
        "readout_selection": winner[2],
        "readout_trials": trials,
        "readout_base": [d["error"][1].mean().item() for d in stats],
        "readout_key_kl": [d["divergence"][1].mean().item() for d in stats],
        "max_native_replay_error": [d["max_native_replay_error"] for d in stats],
        "readout_trainer_sha256": file_digest(Path(__file__)),
        "readout_input_manifest_sha256": [file_digest(d / "manifest.json") for d in a.data],
    }
    atomic_write(a.output / "index.json", obj)
    print(json.dumps({k: obj[k] for k in ("readout_selection", "readout_base", "readout_key_kl")}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "queries"):
        p.add_argument("--" + k, type=Path, nargs="+", required=True)
    for k in ("output", "base", "state"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--queries-per-doc", type=int, default=4)
    p.add_argument("--ridges", type=float, nargs="+", default=[0.1, 1.0])
    main(p.parse_args())
