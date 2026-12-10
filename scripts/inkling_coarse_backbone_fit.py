"""Fit all-position K/V residuals with causal full-depth compact Small features."""

import argparse
import json
from pathlib import Path

import torch

from kvt_vllm.inkling_coarse_backbone import ABLATION, WIDTH, features, lexical, previous_slots
from kvt_vllm.inkling_periodic_aux import positions as fixed_positions
from kvt_vllm.inkling_small_aux_map import AuxWeights
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from scripts.inkling_grid_readout_fit import load
from scripts.inkling_query_grounded_fit import attention, query_data
from scripts.inkling_question_film_fit import chosen_queries

ALPHAS = (0.25, 0.5, 1.0)


def parent_prediction(dense, weights):
    n, h = dense["prefix_length"], dense["head_length"]
    result = dense["y"][:n].clone()
    cols = [dense["y"][:n, 2 * (v // 6) + kv] for v in weights.exact for kv in (0, 1)]
    cols.append(dense["x"][:n, 4096:])
    for start in range(h, n, 512):
        stop = min(start + 512, n)
        x = torch.cat([c[start:stop] for c in cols], 1)
        out = (x @ weights.w + weights.bias).reshape(stop - start, len(weights.order), 1024)
        for i, name in enumerate(weights.order):
            visit, state = name.split(".")
            bank = int(visit) // 6
            result[start:stop, 2 * bank + (state == "cached_v")] = out[:, i]
    return result


def context(a, doc, projection, weights, checked):
    dense = load(a.data, doc["dense"], checked)
    coarse = load(a.data, doc["periodic_auxiliary"], checked)
    assert dense["uid"] == coarse["uid"] == doc["id"]
    n = dense["prefix_length"]
    assert len(dense["x"]) == n and len(coarse["y"]) == len(coarse["positions"])
    assert coarse["positions"].tolist() == fixed_positions(n, dense["head_length"])
    assert coarse["original_prefix_sha256"] == digest(dense["token_ids"][:n].tolist())
    slots = previous_slots(n, coarse["positions"])
    lex = lexical(dense["x"][:, 4096:], projection)
    parent = parent_prediction(dense, weights)
    return dense, coarse, slots, lex, parent


def design(ctx, anchor, bank, rank, rows):
    dense, coarse, slots, lex, _ = ctx
    col = slice(rank * 128, (rank + 1) * 128)
    early = dense["y"][: dense["prefix_length"], 2 * (anchor // 6) : 2 * (anchor // 6) + 2, col]
    return features(
        early,
        coarse["y"][:, 2 * (anchor // 6) : 2 * (anchor // 6) + 2, col],
        coarse["y"][:, 2 * bank : 2 * bank + 2, col],
        coarse["positions"],
        slots,
        lex,
        rows,
        dense["head_length"],
    )


def solve(gram, cross):
    g = gram.clone()
    g.diagonal(dim1=-2, dim2=-1).add_(gram.diagonal(dim1=-2, dim2=-1).clamp_min(1e-7) * 0.2 + 1e-6)
    return torch.cholesky_solve(cross, torch.linalg.cholesky(g)).float()


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    manifest = json.loads((a.data / "manifest.json").read_text())
    assert manifest["complete"] and len(manifest["docs"]) == 160
    side = {r["uid"]: r for r in json.loads(a.sidecar.read_text())["rows"]}
    fit = [d for d in manifest["docs"] if d["split"] == "fit"]
    cal = [d for d in manifest["docs"] if d["split"] == "calibration"]
    assert (len(fit), len(cal)) == (128, 32)
    weights = AuxWeights(a.parent, "cpu")
    assert weights.anchor in (5, 11)
    banks = list(range(weights.anchor // 6 + 1, 8))
    cells = len(banks) * 8
    projection = (torch.randn(4608, 32, generator=torch.Generator().manual_seed(7171)) / 4608**0.5).bfloat16()
    a.output.mkdir(parents=True, exist_ok=False)
    contract = dict(
        parent_index_sha256=weights.sha256,
        parent_weights_sha256=weights.index["selected"]["sha256"],
        anchor=weights.anchor,
        fit_ids=[d["id"] for d in fit],
        calibration_ids=[d["id"] for d in cal],
        manifest_sha256=file_digest(a.data / "manifest.json"),
        sidecar_sha256=file_digest(a.sidecar),
        sampling="256 uniformly spaced original prefix positions per doc; original opening excluded",
        ridge=0.2,
        alphas=ALPHAS,
        feature_width=WIDTH,
        ablation_indices=ABLATION,
        native_query_strata="last2 verified question positions and last2 forced-answer positions; equal category/rank weight",
        policy="native early full-position Small + full-depth fixed8of64 Small; causal previous-kept-anchor features; no selector",
        source_sha256=file_digest(Path(__file__)),
        runtime_sha256=file_digest(Path(__file__).parents[1] / "kvt_vllm/inkling_coarse_backbone.py"),
    )
    atomic_write(a.output / "contract.json", contract)
    gram = torch.zeros(cells, WIDTH, WIDTH, dtype=torch.double)
    cross = torch.zeros(cells, WIDTH, 256, dtype=torch.double)
    checked = set()
    for i, doc in enumerate(fit):
        ctx = context(a, doc, projection, weights, checked)
        dense, _, _, _, parent = ctx
        n, h = dense["prefix_length"], dense["head_length"]
        sample = torch.linspace(h, n - 1, min(256, n - h)).round().long().unique()
        xx = []
        yy = []
        for bank in banks:
            for rank in range(8):
                col = slice(rank * 128, (rank + 1) * 128)
                xx.append(design(ctx, weights.anchor, bank, rank, sample))
                yy.append(
                    (
                        dense["y"][sample, 2 * bank : 2 * bank + 2, col].float()
                        - parent[sample, 2 * bank : 2 * bank + 2, col].float()
                    ).flatten(1)
                )
        x, y = torch.stack(xx).double(), torch.stack(yy).double()
        gram.baddbmm_(x.transpose(1, 2), x, alpha=1 / len(sample))
        cross.baddbmm_(x.transpose(1, 2), y, alpha=1 / len(sample))
        if (i + 1) % 8 == 0:
            atomic_write(a.output / "progress.json", dict(phase="fit", documents=i + 1))
            print("fit", i + 1, flush=True)
    full = solve(gram, cross)
    chosen = torch.tensor(ABLATION)
    reduced = solve(gram[:, chosen][:, :, chosen], cross[:, chosen])
    ablated = torch.zeros_like(full)
    ablated[:, chosen] = reduced
    obj = dict(projection=projection, full=full, ablated=ablated)
    atomic_write(a.output / "weights.pt", obj, tensor=True)
    del gram, cross, x, y, xx, yy
    results = []
    for i, doc in enumerate(cal):
        ctx = context(a, doc, projection, weights, checked)
        dense, _, _, _, parent = ctx
        n, h = dense["prefix_length"], dense["head_length"]
        positions = torch.arange(n)
        variants = {"parent": dict(readout=0.0, key_nmse=0.0, value_nmse=0.0, top_position=0.0, top64=0.0)}
        for arm in ("full", "ablated"):
            for alpha in ALPHAS:
                variants[f"{arm}-{alpha}"] = dict(
                    readout=0.0, key_nmse=0.0, value_nmse=0.0, top_position=0.0, top64=0.0
                )
        seen = set()
        for ref in doc["query_shards"]:
            qstate = load(a.data, ref, checked)
            rank = qstate["rank"]
            assert rank not in seen
            seen.add(rank)
            col = slice(rank * 128, (rank + 1) * 128)
            for k, bank in enumerate(banks):
                cell = k * 8 + rank
                true = dense["y"][:, 2 * bank : 2 * bank + 2, col].float()
                base = parent[:, 2 * bank : 2 * bank + 2, col]
                x = design(ctx, weights.anchor, bank, rank, positions)
                predictions = {"parent": base}
                delta = {name: x @ obj[name][cell] for name in ("full", "ablated")}
                for name in delta:
                    for alpha in ALPHAS:
                        pred = base.float().clone()
                        pred[h:] += alpha * delta[name][h:].reshape(-1, 2, 128)
                        predictions[f"{name}-{alpha}"] = pred.bfloat16()
                for name, pred in predictions.items():
                    for kv, label in enumerate(("key_nmse", "value_nmse")):
                        error = (pred[h:, kv].float() - true[h:n, kv]).square().sum() / true[
                            h:n, kv
                        ].square().sum().clamp_min(1e-6)
                        variants[name][label] += float(error) / cells
                capture = qstate["visits"][6 * bank + 5]
                selections = chosen_queries(capture, side[doc["id"]])
                assert selections
                for _, idx in selections:
                    q, bias, sinks, target = query_data(capture, torch.arange(len(true)), idx)
                    teacher_lp, teacher_out = attention(q, true[:, 0], true[:, 1], bias, sinks)
                    if i == 0:
                        assert (
                            float((teacher_out - target).square().sum() / target.square().sum().clamp_min(1e-6)) < 0.006
                        )
                    # Exact and64-token-bucket argmax agreement restricted to the original prefix.
                    top = teacher_lp[..., :n].argmax(-1)
                    energy = target.square().sum(-1).clamp_min(1e-4)
                    for name, pred in predictions.items():
                        kv = torch.cat([pred.float(), true[n:]])
                        lp, out = attention(q, kv[:, 0], kv[:, 1], bias, sinks)
                        got = lp[..., :n].argmax(-1)
                        factor = 1 / (cells * len(selections))
                        variants[name]["readout"] += float(((out - target).square().sum(-1) / energy).mean()) * factor
                        variants[name]["top_position"] += float((top == got).float().mean()) * factor
                        variants[name]["top64"] += float((top // 64 == got // 64).float().mean()) * factor
        assert seen == set(range(8))
        results.append(dict(uid=doc["id"], family=doc["family"], metrics=variants))
        atomic_write(a.output / "calibration.json", results)
        atomic_write(a.output / "progress.json", dict(phase="calibration", documents=i + 1))
        print("calibration", i + 1, flush=True)
    scores = {
        name: {key: sum(r["metrics"][name][key] for r in results) / len(results) for key in value}
        for name, value in results[0]["metrics"].items()
    }
    best = min((name for name in scores if name.startswith("full-")), key=lambda name: scores[name]["readout"])
    ablation = min((name for name in scores if name.startswith("ablated-")), key=lambda name: scores[name]["readout"])
    accepted = (
        scores[best]["readout"] < 0.99 * min(scores["parent"]["readout"], scores[ablation]["readout"])
        and scores[best]["key_nmse"] + scores[best]["value_nmse"]
        <= scores["parent"]["key_nmse"] + scores["parent"]["value_nmse"]
    )
    report = dict(
        complete=True,
        format="inkling-coarse-backbone-residual-v1",
        contract=contract,
        scores=scores,
        best=best,
        best_ablation=ablation,
        nominated=best if accepted else None,
        parameters=full.numel(),
        weights_sha256=file_digest(a.output / "weights.pt"),
        frozen_local_conv_head_tail=True,
        all_original_positions_mapped=True,
        downstream_quality="pending",
        latency="pending",
    )
    atomic_write(a.output / "index.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "sidecar", "parent", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--threads", type=int, default=16)
    run(p.parse_args())
