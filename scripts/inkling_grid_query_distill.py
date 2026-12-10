"""Distill joint attention over compressed slots and its output into ordinary Small K/V matrices."""

import argparse
import json
from pathlib import Path

import torch

from kvt_vllm.inkling_grid_expand import grouped_position_bias, subslots
from kvt_vllm.inkling_grid_memory import features, projected, token_features
from kvt_vllm.inkling_grid_projection_student import entries, from_entries, load_student
from kvt_vllm.inkling_transfer import atomic_write, file_digest
from scripts.inkling_grid_readout_fit import load, prepare
from scripts.inkling_query_grounded_fit import attention, query_data


def grouped_mass(native, groups, slots):
    """Map original prefix probabilities to compact slots, keeping suffix and attention sink."""
    n = len(groups)
    out = native.new_zeros(*native.shape[:-1], slots + native.shape[-1] - n)
    out.scatter_add_(-1, groups.expand(*native.shape[:-1], -1), native[..., :n])
    out[..., slots:] = native[..., n:]
    return out


def example(
    root,
    doc,
    proj,
    checked,
    student,
    count,
    compact_only,
    original_positions=False,
    slot_factor=1,
    conditional=False,
    memory_transform=None,
):
    dense, pos, groups, phi, source = prepare(root, doc, proj, checked, student)
    m, n, h = len(pos), dense["prefix_length"], dense["head_length"]
    assert m > h
    if slot_factor > 1:
        assert original_positions
        groups, owners, pos = subslots(groups, h, slot_factor)
        m = len(pos)
        x = dense["x"]
        z = projected(x, proj) if student is None else from_entries(entries(x[:, 4096:6400], student), student)
        source = source[:, owners]
        tokens = token_features(z, pos, groups)
        phi = torch.stack([features(tokens, b) for b in source])
    if memory_transform is not None:
        assert not compact_only and not original_positions and slot_factor == 1
        phi, source = memory_transform(dense, pos, groups, phi, source)
    if compact_only:
        phi[..., :128] = 0
    orig = torch.arange(len(dense["y"]))
    shifted = orig[n - m :]
    cells = [None] * 64
    for ref in doc["query_shards"]:
        shard = load(root, ref, checked)
        rank = shard["rank"]
        assert shard["uid"].split("/capture/")[0] == doc["id"] and shard["input_ids_sha256"] == dense["prompt_sha256"]
        assert shard["purpose"] == "train"
        for bank in range(8):
            c = 8 * bank + rank
            assert cells[c] is None
            record = shard["visits"][5 + 6 * bank]
            ix = (
                torch.linspace(0, len(record["positions"]) - 1, min(count, len(record["positions"])))
                .round()
                .long()
                .unique()
            )
            q, bias, sinks, truth = query_data(record, shifted, ix)
            _, original_bias, _, _ = query_data(record, orig, ix)
            if original_positions:
                bias = grouped_position_bias(original_bias, groups, m)
            real = dense["y"][:, 2 * bank : 2 * bank + 2, 128 * rank : 128 * (rank + 1)].float()
            teacher, oracle = attention(q, real[:, 0], real[:, 1], original_bias, sinks)
            assert (oracle - truth).square().sum() / truth.square().sum().clamp_min(1e-6) < 0.006
            target = grouped_mass(teacher.exp(), groups, m)
            initial = torch.cat([source[c].float(), real[n:]])
            base = torch.einsum("qhd,td->qht", q, initial[:, 0]) / 128**0.5 + bias
            logits = torch.cat([base, sinks[..., None]], -1)
            cells[c] = (q.flatten(0, 1), logits.flatten(0, 1), target.flatten(0, 1), truth.flatten(0, 1), initial[:, 1])
            if conditional:
                older_mass = teacher[..., h:n].exp()
                normalized = older_mass / older_mass.sum(-1, keepdim=True).clamp_min(1e-20)
                memory_readout = normalized @ real[h:n, 1]
                cells[c] += (memory_readout.flatten(0, 1),)
    values = [torch.stack(items).bfloat16() for items in zip(*cells, strict=True)]
    return dict(
        uid=doc["id"],
        h=h,
        m=m,
        x=phi[:, h:].bfloat16(),
        q=values[0],
        base=values[1],
        p=values[2],
        truth=values[3],
        v=values[4],
        memory_truth=values[5] if conditional else None,
    )


def losses(row, key, value):
    h, m = row["h"], row["m"]
    x = row["x"].float()
    q = row["q"].float()
    base = row["base"].float()
    probability = row["p"].float()
    probability = probability / probability.sum(-1, keepdim=True).clamp_min(1e-8)
    base[:, :, h:m] += (q @ (x @ key).transpose(1, 2)) * (128**-0.5)
    logp = base.log_softmax(-1)
    kl = (probability * (probability.clamp_min(1e-30).log() - logp.masked_fill(probability == 0, 0))).sum(-1).mean(1)
    v = row["v"].float()
    v[:, h:m] += x @ value
    predicted = logp[:, :, :-1].exp() @ v
    target = row["truth"].float()
    error = (target - predicted).square().sum(-1) / target.square().sum(-1).clamp_min(1e-4)
    metrics = [error.mean(1), kl]
    if row.get("memory_truth") is not None:
        p = probability[:, :, h:m]
        total = p.sum(-1)
        teacher = p / total[..., None].clamp_min(1e-20)
        log_cond = base[:, :, h:m].log_softmax(-1)
        pred = log_cond.exp() @ v[:, h:m]
        actual = row["memory_truth"].float()
        detail = (actual - pred).square().sum(-1) / actual.square().sum(-1).clamp_min(1e-4)
        delta = (teacher * (teacher.clamp_min(1e-30).log() - log_cond.masked_fill(teacher == 0, 0))).sum(-1)
        confidence = total / (total + 0.025)
        weights = confidence / confidence.sum(1, keepdim=True).clamp_min(1e-8)
        metrics.extend([(detail * weights).sum(1), (delta * weights).sum(1)])
    return torch.stack(metrics, dim=1)


@torch.no_grad()
def validate(rows, key, value):
    metrics = torch.stack([losses(d, key, value) for d in rows]).mean(0)
    assert torch.isfinite(metrics).all()
    labels = ("readout", "kl", "memory_readout", "memory_kl")[: metrics.shape[1]]
    return {**{k: float(col.mean()) for k, col in zip(labels, metrics.T, strict=True)}, "by_cell": metrics.tolist()}


def run(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(9013)
    meta = json.loads((a.data / "manifest.json").read_text())
    assert meta["complete"] and len(meta["docs"]) == 160
    first = json.loads((a.initial / "index.json").read_text())
    assert first["complete"] and file_digest(a.initial / "weights.pt") == first["weights_sha256"]
    st = load_student(a.projection_student) if a.projection_student else None
    st_sha = file_digest(a.projection_student / "index.json") if st else None
    assert not first.get("source_student_index_sha256") or st_sha == first["source_student_index_sha256"]
    w = torch.load(a.initial / "weights.pt", weights_only=True, mmap=True)
    fit = []
    cal = []
    checked = set()
    for j, doc in enumerate(meta["docs"]):
        example_data = example(
            a.data,
            doc,
            w["projection"],
            checked,
            st,
            a.queries,
            a.compact_only,
            a.original_positions,
            a.slot_factor,
            a.memory_weight > 0,
        )
        (fit if doc["split"] == "fit" else cal).append(example_data)
        if (j + 1) % 16 == 0:
            print("prepared", j + 1, flush=True)
    assert len(fit) == 128 and len(cal) == 32
    ss = torch.stack([x["x"].float().square().mean(1) for x in fit]).mean(0).clamp_min(0.0001).sqrt()[..., None]
    base_key = w["key"].float().clone()
    base_value = w["value"].float().clone()
    if a.compact_only:
        base_key[:, :128] = 0
        base_value[:, :128] = 0
    dk = torch.nn.Parameter(torch.zeros_like(base_key))
    dv = torch.nn.Parameter(torch.zeros_like(base_value))
    opt = torch.optim.AdamW([dk, dv], lr=a.lr, weight_decay=0.002)

    def pack():
        return base_key + dk / ss / 16, base_value + dv / ss / 16

    a.output.mkdir(parents=True, exist_ok=False)
    best = float("inf")
    scores = []

    def evaluate(step):
        nonlocal best
        with torch.no_grad():
            key, value = (v.bfloat16().float() for v in pack())
            m = validate(cal, key, value)
            score = m["readout"] + a.kl_weight * m["kl"]
            if a.memory_weight:
                score += a.memory_weight * (m["memory_readout"] + a.kl_weight * m["memory_kl"])
            scores.append(dict(step=step, objective=score, **m))
            if score < best:
                best = score
                atomic_write(
                    a.output / "weights.pt",
                    dict(projection=w["projection"], key=key.bfloat16(), value=value.bfloat16()),
                    tensor=True,
                )
            print("step", step, "readout", m["readout"], "KL", m["kl"], "score", score, flush=True)

    evaluate(0)
    step = 0
    rng = torch.Generator().manual_seed(9013)
    for _ in range(a.epochs):
        for idx in torch.randperm(len(fit), generator=rng).tolist():
            key, val = pack()
            metric = losses(fit[idx], key, val).mean(0)
            loss = metric[0] + a.kl_weight * metric[1]
            if a.memory_weight:
                loss += a.memory_weight * (metric[2] + a.kl_weight * metric[3])
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([dk, dv], 1)
            opt.step()
            step += 1
            if step % 64 == 0:
                evaluate(step)
    selected = min(scores, key=lambda s: s["objective"])
    atomic_write(a.output / "calibration.json", scores)
    atomic_write(
        a.output / "index.json",
        dict(
            format="inkling-compact-grid-readout-v1",
            complete=True,
            training="native original attention probability pooled into fixed slots and native attention output",
            initial_sha256=file_digest(a.initial / "index.json"),
            source_student_index_sha256=st_sha,
            compact_features_only=a.compact_only,
            original_position_training=a.original_positions,
            virtual_slots_per_native=a.slot_factor,
            weights_sha256=file_digest(a.output / "weights.pt"),
            training_manifest_sha256=file_digest(a.data / "manifest.json"),
            selected=selected,
            baseline=scores[0],
            parameters=sum(t.numel() for t in w.values()),
            fit_ids=[r["uid"] for r in fit],
            calibration_ids=[r["uid"] for r in cal],
            selector=False,
            queries=a.queries,
            epochs=a.epochs,
            seed=9013,
            lr=a.lr,
            kl_weight=a.kl_weight,
            memory_weight=a.memory_weight,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "initial", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--projection-student", type=Path)
    p.add_argument("--compact-only", action="store_true")
    p.add_argument("--original-positions", action="store_true")
    p.add_argument("--slot-factor", type=int, choices=(1, 2, 4), default=1)
    p.add_argument("--threads", type=int, default=24)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--queries", type=int, default=6)
    p.add_argument("--lr", type=float, default=0.004)
    p.add_argument("--memory-weight", type=float, default=0)
    p.add_argument("--kl-weight", type=float, default=0.18)
    run(p.parse_args())
