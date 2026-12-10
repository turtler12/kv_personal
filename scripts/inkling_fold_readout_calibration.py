"""Fold suffix-query calibration into existing native-anchor K and V projections.

Queries and kernel readouts supervise training only. Value regression uses the
attention distribution actually produced by the student's keys at the original
positions, including receiver bias and sinks. The deployed map has its original
shape. Every transferred position uses the same learned per-head parameters.
"""

import argparse
import copy
import math
from pathlib import Path

import torch

from scripts.inkling_query_grounded_fit import attention, query_data, read
from scripts.inkling_ridge_fit import atomic_save, file_digest
from scripts.inkling_small_aux_fit import features, split_docs

DIM = 128


def log_probs(dot, bias, sinks):
    return torch.cat([dot + bias, sinks[..., None]], -1).log_softmax(-1)


def moments(design, residual, target):
    """Document-balanced relative squared error with one weight per query/head."""
    z = design.reshape(-1, design.shape[-1]).double()
    y = residual.reshape(-1, residual.shape[-1]).double()
    energy = target.reshape_as(y).double().square().sum(1).clamp_min(1e-4)
    weight = (len(z) * energy).rsqrt()[:, None]
    z, y = z * weight, y * weight
    return z.T @ z, z.T @ y, y.square().sum()


def fit_residual(gram, cross, ridge):
    diag = gram.diagonal().clamp_min(1e-8)
    return torch.linalg.solve(gram + ridge * torch.diag(diag), cross)


def error_at(stats, change):
    gram, cross, baseline = stats
    return (baseline - 2 * (cross * change).sum() + ((gram @ change) * change).sum()).item()


def layout(docs):
    if all("split" in d for d in docs):
        groups = [[d for d in docs if d["split"] == s] for s in ("fit", "calibration")]
        assert set(d["split"] for d in docs) == {"fit", "calibration"}
    else:
        groups = split_docs(docs)
    a, b = ({d["text_sha256"] for d in g} for g in groups)
    assert a and b and a.isdisjoint(b) and len(a) + len(b) == len(docs)
    return {d["id"]: i for i, g in enumerate(groups) for d in g}


def load_shard(folder, ref):
    p = folder / ref["file"]
    assert file_digest(p) == ref["sha256"]
    return torch.load(p, weights_only=True, mmap=True, map_location="cpu")


def student_probs(q, k_teacher, k_mapped, head, end, bias, sinks, temp):
    q = q / math.sqrt(q.shape[-1])
    kt = torch.einsum("qhd,td->qht", q, k_teacher)
    ks = kt.clone()
    ks[..., head:end] = torch.einsum("qhd,td->qht", q, k_mapped[head:end]) * temp
    return log_probs(ks, bias, sinks)


def observations(native, truth, mapped, head, end, temperatures, queries):
    full = len(truth)
    positions = (
        torch.linspace(0, len(native["positions"]) - 1, min(queries, len(native["positions"]))).round().long().unique()
    )
    q, bias, sinks, target = query_data(native, torch.arange(full), positions)
    lp, y_ref = attention(q, truth[:, 0], truth[:, 1], bias, sinks)
    ref_err = (y_ref - target).square().sum() / target.square().sum().clamp_min(1e-6)
    assert torch.isfinite(ref_err) and ref_err < 0.005, f"native attention replay failed {ref_err.item()}"
    teacher = lp.exp()
    v = truth[:, 1].clone()
    v[head:end] = mapped[head:end, 1]
    for scale in temperatures:
        sk = student_probs(q, truth[:, 0], mapped[:, 0], head, end, bias, sinks, scale)
        p = sk[..., :-1].exp()
        clip = p[..., head:end]
        z = torch.einsum("qht,td->qhd", clip, mapped[head:end, 1])
        # A value bias is multiplied by the probability of the translated prefix.
        z = torch.cat([z, clip.sum(-1, keepdim=True)], -1)
        y0 = torch.einsum("qht,td->qhd", p, v)
        delta = target - y0
        kl = (teacher * (lp - sk).masked_fill(~lp.isfinite(), 0)).sum(-1).mean()
        yield kl, moments(z, delta, target)


def measure(a, idx, weights):
    manifest = read(a.data / "manifest.json")
    assert manifest["complete"]
    docs = manifest["docs"]
    splits = layout(docs)
    anchor = idx["exact_global_visit"]
    first = (anchor + 1) // 6
    size = (2, 8 - first, 8, len(a.temperatures))
    gram = torch.zeros((*size, DIM + 1, DIM + 1), dtype=torch.double)
    cross = torch.zeros((*size, DIM + 1, DIM), dtype=torch.double)
    baseerr = torch.zeros(size, dtype=torch.double)
    diverg = torch.zeros_like(baseerr)
    counts = torch.zeros(2, dtype=torch.long)
    w, b = weights["W"].bfloat16(), weights["bias"].bfloat16()
    for doc in docs:
        split = splits[doc["id"]]
        receipt_path = a.data / (Path(doc["file"]).stem + ".receipts.json")
        if "receipts" in doc:
            assert (
                file_digest(receipt_path) == doc["receipts"]["sha256"] and doc["receipts"]["file"] == receipt_path.name
            )
        receipt = read(receipt_path)
        kv = load_shard(a.data, doc["dense"] if "dense" in doc else receipt["dense"])
        end, h = kv["prefix_length"], kv["head_length"]
        assert kv["uid"] == doc["id"] == receipt["uid"] and 0 < h < end
        x = features(kv["x"], kv["y"][:end], anchor)
        pred = torch.cat([x[i : i + 512] @ w + b for i in range(0, end, 512)]).reshape(end, -1, 1024)
        qr = receipt["queries"]
        assert kv["prompt_sha256"] == qr["prompt_sha256"] and {r["rank"] for r in qr["ranks"]} == set(range(8))
        if "split" in doc:
            assert qr["original_uid"] == doc["id"] and qr["uid"].startswith(doc["id"] + "/capture/")
            assert receipt["split"] == doc["split"] and doc["input_ids_sha256"] == qr["prompt_sha256"]
            assert {q["sha256"] for q in doc["query_shards"]} == {q["sha256"] for q in qr["ranks"]}
        else:
            assert qr["uid"] == doc["id"]
        for ref in qr["ranks"]:
            rank = ref["rank"]
            qs = load_shard(a.queries / Path(qr["directory"]).name, ref)
            assert (
                qs["uid"] == qr["uid"]
                and qs["purpose"] == "train"
                and qs["input_ids_sha256"] in (None, kv["prompt_sha256"])
            )
            cols = slice(rank * 128, (rank + 1) * 128)
            for group in range(first, 8):
                visit = 6 * group + 5
                sub = group - first
                truth = kv["y"][:, 2 * group : 2 * group + 2, cols].float()
                mapped = pred[:, 2 * sub : 2 * sub + 2, cols].float()
                results = observations(
                    qs["visits"][visit], truth, mapped, h, end, a.temperatures, a.queries_per_document
                )
                for ti, (kl, (g, c, e)) in enumerate(results):
                    cell = (split, sub, rank, ti)
                    gram[cell] += g
                    cross[cell] += c
                    baseerr[cell] += e
                    diverg[cell] += kl
        counts[split] += 1
        print("accumulated", doc["id"], counts.tolist(), flush=True)
    for i in range(2):
        for array in (gram, cross, baseerr, diverg):
            array[i] /= counts[i]
    return dict(gram=gram, cross=cross, baseerr=baseerr, diverg=diverg, docs=docs, counts=counts.tolist())


def select(a, stats, domains=None):
    gram, cross, baseerr, kl = (stats[k] for k in ("gram", "cross", "baseerr", "diverg"))
    base = a.temperatures.index(1.0)
    choices = kl[0].argmin(-1)
    variants = []
    params = []
    for calibrate_keys in (False, True):
        for ridge in a.ridges:
            for alpha in (0.0, 0.5, 1.0):
                changes = []
                report = []
                for sub in range(choices.shape[0]):
                    for rank in range(8):
                        ti = int(choices[sub, rank]) if calibrate_keys else base
                        idx = (sub, rank, ti)
                        delta = alpha * fit_residual(gram[0][idx], cross[0][idx], ridge)
                        result = error_at((gram[1][idx], cross[1][idx], baseerr[1][idx]), delta)
                        changes.append((sub, rank, a.temperatures[ti], delta))
                        report.append((result, kl[1][idx].item()))
                value, kld = torch.tensor(report, dtype=torch.double).mean(0).tolist()
                row = dict(
                    calibrate_keys=calibrate_keys,
                    ridge=ridge,
                    alpha=alpha,
                    value_readout=value,
                    key_kl=kld,
                    objective=value + 0.6 * kld,
                )
                if domains:
                    domain_metrics = []
                    for other in domains:
                        errors, kl_values = [], []
                        for sub, rank, temperature, delta in changes:
                            key = (sub, rank, a.temperatures.index(temperature))
                            errors.append(
                                error_at(tuple(other[k][1][key] for k in ("gram", "cross", "baseerr")), delta)
                            )
                            kl_values.append(other["diverg"][1][key].item())
                        val = sum(errors) / len(errors)
                        kl_mean = sum(kl_values) / len(kl_values)
                        control = (other["baseerr"][1, ..., base] + 0.6 * other["diverg"][1, ..., base]).mean().item()
                        domain_metrics.append(
                            dict(readout=val, key_kl=kl_mean, relative_objective=(val + 0.6 * kl_mean) / control)
                        )
                    row["domain_metrics"] = domain_metrics
                    row["worst_relative_objective"] = max(d["relative_objective"] for d in domain_metrics)
                variants.append(row)
                params.append(changes)
    selected = min(
        range(len(variants)), key=lambda i: variants[i].get("worst_relative_objective", variants[i]["objective"])
    )
    return variants[selected], params[selected], variants


def fold(weights, params):
    w, b = weights["W"].bfloat16().float(), weights["bias"].bfloat16().float()
    for sub, rank, temp, delta in params:
        k = 2 * sub * 1024 + rank * 128
        v = k + 1024
        w[:, k : k + 128] *= temp
        b[k : k + 128] *= temp
        transform = torch.eye(128) + delta[:-1].float()
        w[:, v : v + 128] = w[:, v : v + 128] @ transform
        b[v : v + 128] = b[v : v + 128] @ transform + delta[-1].float()
    assert torch.isfinite(w).all() and torch.isfinite(b).all()
    return dict(weights, W=w, bias=b)


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    assert 1.0 in a.temperatures and min(a.ridges) > 0
    idx = read(a.base / "index.json")
    weights = load_shard(a.base, dict(file=idx["selected"]["path"], sha256=idx["selected"]["sha256"]))
    a.output.mkdir(exist_ok=False, parents=True)
    data = measure(a, idx, weights)
    domains = None
    extra = {}
    if a.second_data is not None:
        assert a.second_queries is not None
        b = copy.copy(a)
        b.data, b.queries = a.second_data, a.second_queries
        other = measure(b, idx, weights)
        domains = [data, other]
        assert {d["text_sha256"] for d in data["docs"]}.isdisjoint(d["text_sha256"] for d in other["docs"])
        data = {**data, **{k: (data[k] + other[k]) * 0.5 for k in ("gram", "cross", "baseerr", "diverg")}}
        extra = dict(
            domain_weights=[0.5, 0.5],
            second_data_sha256=file_digest(b.data / "manifest.json"),
            second_document_splits=layout(other["docs"]),
            second_fit_cal_n=other["counts"],
            selection_across_domains="minimize worst calibrated relative error against unmapped-correction baseline",
        )
    chosen, params, variants = select(a, data, domains)
    w = fold(weights, params)
    out = a.output / "folded.pt"
    atomic_save(out, w, tensor=True)
    spec = dict(
        format="native-readout-calibration-v1",
        parent_index_sha256=file_digest(a.base / "index.json"),
        root_index_sha256=idx.get("readout_calibration", {}).get("root_index_sha256")
        or idx.get("readout_calibration", {}).get("parent_index_sha256")
        or file_digest(a.base / "index.json"),
        parent_weights_sha256=idx["selected"]["sha256"],
        source_sha256=file_digest(Path(__file__)),
        data_sha256=file_digest(a.data / "manifest.json"),
        fit_cal_n=data["counts"],
        suffix_query_positions_per_head=a.queries_per_document,
        document_splits=layout(data["docs"]),
        temperatures=a.temperatures,
        regularizations=a.ridges,
        selected=chosen,
        variants=variants,
        head_temperatures=[z[2] for z in params],
        scoring="kernel-target normalized MSE + 0.6 teacher KL; analytic pre-fold estimates",
        extra_runtime_parameters=0,
        **extra,
    )
    selected = dict(path=out.name, sha256=file_digest(out), selection_score=chosen["objective"])
    atomic_save(
        a.output / "index.json",
        dict(
            idx,
            selected=selected,
            variants=[selected],
            parent_training_index=idx["selected"],
            selection_metric=spec["scoring"],
            readout_calibration=spec,
        ),
    )
    print("selected", chosen, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "data", "queries", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--second-data", type=Path)
    p.add_argument("--second-queries", type=Path)
    p.add_argument("--queries-per-document", type=int, default=8)
    p.add_argument("--temperatures", type=float, nargs="+", default=[0.75, 1.0, 1.25, 1.6])
    p.add_argument("--ridges", type=float, nargs="+", default=[0.1, 1.0, 10.0])
    p.add_argument("--threads", type=int, default=24)
    run(p.parse_args())
