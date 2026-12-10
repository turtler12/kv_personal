"""Train fixed-history progressive cache residuals using native query readouts.

No answer string or evidence span is used. Every input position is represented;
query captures and receiver K/V serve only as training labels. Calibration source
identities are disjoint from fitting; actual QA is a separate deployment gate.
"""

import argparse
import inspect
import json
import time
from pathlib import Path

import torch
from torch import nn

from kvt_vllm.inkling_transfer import file_digest
from scripts.inkling_hybrid_anchor_fit import split_docs
from scripts.inkling_pooled_progressive import PooledProgressiveAux
from scripts.inkling_query_grounded_fit import attention, query_data
from scripts.inkling_realtext_data import load_doc
from scripts.inkling_ridge_fit import atomic_save
from scripts.inkling_small_aux_fit import features

FORMAT = "inkling-small5-pooled-progressive-readout-v1"


class Corpus(dict):
    def __init__(self, a, docs, affine):
        super().__init__()
        w, bias = affine["W"].bfloat16(), affine["bias"].bfloat16()
        assert w.shape == (6656, 14336)
        for doc in docs:
            kv, q0 = load_doc(a, doc, 0)
            queries = {0: q0}
            receipt = json.loads((a.data / doc["receipts"]["file"]).read_text())["queries"]
            for rank in range(1, 8):
                ref = next(r for r in receipt["ranks"] if r["rank"] == rank)
                assert file_digest(a.queries / Path(receipt["directory"]).name / ref["file"]) == ref["sha256"]
                _, queries[rank] = load_doc(a, doc, rank, verify=False)
            end = kv["prefix_length"]
            x = features(kv["x"], kv["y"][:end], 5)
            prior = kv["y"][:end].clone()
            for start in range(0, end, 512):
                prior[start : start + 512, 2:] = (x[start : start + 512] @ w + bias).reshape(-1, 14, 1024)
            self[doc["id"]] = dict(kv=kv, x=x, queries=queries, prior=prior)
            print("loaded", doc["id"], end, flush=True)


def readout_loss(model, doc, slots, *, query_positions=8):
    kv, x, queries, prior = (doc[k] for k in ("kv", "x", "queries", "prior"))
    head, end, full = kv["head_length"], kv["prefix_length"], len(kv["y"])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        hidden = model.encode(x)
    sampled = torch.linspace(head, end - 1, min(512, end - head)).long().unique()
    metrics = []
    for slot in slots:
        group, rank = divmod(slot, 8)
        assert group > 0, "native first global bank is not predicted"
        cols = slice(rank * 128, (rank + 1) * 128)
        capture = queries[rank]["visits"][5 + 6 * group]
        pick = (
            torch.linspace(0, len(capture["positions"]) - 1, min(query_positions, len(capture["positions"])))
            .long()
            .unique()
        )
        q, bias, sinks, target = query_data(capture, torch.arange(full), pick)
        truth = kv["y"][:, 2 * group : 2 * group + 2, cols].float()
        with torch.no_grad():
            teacher_logp, _ = attention(q, truth[:, 0], truth[:, 1], bias, sinks)
            teacher_probability = teacher_logp.exp()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            delta = model.correction(hidden, group, rank)
        adjusted = (prior[:, 2 * group : 2 * group + 2, cols].float() + delta).bfloat16().float()
        mapped = torch.cat((truth[:head], adjusted[head:end], truth[end:]), 0)
        logp, output = attention(q, mapped[:, 0], mapped[:, 1], bias, sinks)
        kl = (teacher_probability * (teacher_logp - logp).masked_fill(~teacher_logp.isfinite(), 0)).sum(-1).mean()
        readout = ((output - target).square().mean(-1) / target.square().mean(-1).clamp_min(1e-5)).mean()
        state = (
            (adjusted[sampled] - truth[sampled]).square().mean((0, 2))
            / truth[sampled].square().mean((0, 2)).clamp_min(1e-5)
        ).mean()
        metrics.append(torch.stack((kl, readout, state)))
    values = torch.stack(metrics).mean(0)
    return values @ torch.tensor([0.6, 1.0, 0.12]), values.detach()


def fit(a):
    started = time.monotonic()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    manifest = json.loads((a.data / "manifest.json").read_text())
    assert manifest["complete"]
    train, cal = split_docs(manifest["docs"])
    index = json.loads((a.base / "index.json").read_text())
    assert index["complete"] and index["exact_global_visit"] == 5
    weight_path = a.base / index["selected"]["path"]
    assert file_digest(weight_path) == index["selected"]["sha256"]
    corpus = Corpus(a, manifest["docs"], torch.load(weight_path, weights_only=True, mmap=True))
    samples = torch.cat([corpus[d["id"]]["x"][::16].float() for d in train])
    loc, inv = samples.mean(0), samples.std(0).clamp_min(1e-3).reciprocal()
    ys = torch.cat([corpus[d["id"]]["kv"]["y"][: corpus[d["id"]]["kv"]["prefix_length"] : 16].float() for d in train])
    scale = ys.reshape(-1, 8, 2, 8, 128).square().mean((0, 4)).sqrt().clamp_min(0.01).permute(0, 2, 1)
    del samples, ys
    model = PooledProgressiveAux(
        6656, a.width, loc, inv, scale, block_size=a.block_size, progressive=not a.single_stage
    )
    recipe = dict(
        format=FORMAT,
        source_visit_limit=6,
        small_aux_anchor=5,
        width=a.width,
        heads=4,
        block_size=a.block_size,
        progressive=not a.single_stage,
        stages=1 if a.single_stage else 7,
        base_sha256=file_digest(a.base / "index.json"),
        training_manifest_sha256=file_digest(a.data / "manifest.json"),
        fit_docs=[d["id"] for d in train],
        calibration_docs=[d["id"] for d in cal],
        fit_source_hashes=[d["source_prompt_sha256"] for d in train],
        calibration_source_hashes=[d["source_prompt_sha256"] for d in cal],
        seed=a.seed,
        steps=a.steps,
        learning_rate=a.lr,
        cells_per_step=a.cells,
        threads=a.threads,
        query_positions=a.query_positions,
        all_prefix_positions=True,
        explicit_answer_string_or_span_loss=False,
        native_query_labels_may_include_teacher_forced_continuations=True,
        training_query_type="actual native Small queries; not student queries",
        loss_order=["native_attention_kl", "native_readout_error", "kv_state_error"],
        loss_weights=[0.6, 1.0, 0.12],
        source_sha256=file_digest(Path(__file__)),
        model_sha256=file_digest(Path(inspect.getfile(PooledProgressiveAux))),
        parameters=sum(p.numel() for p in model.parameters()),
        actual_answer_validation="pending",
    )
    a.output.mkdir(parents=True, exist_ok=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.02)
    generator = torch.Generator().manual_seed(a.seed)
    best, trace = float("inf"), []
    for step in range(a.steps + 1):
        if step:
            doc = train[int(torch.randint(len(train), (1,), generator=generator))]
            slots = (torch.randperm(56, generator=generator)[: a.cells] + 8).tolist()
            optimizer.zero_grad(set_to_none=True)
            loss, _ = readout_loss(model, corpus[doc["id"]], slots, query_positions=a.query_positions)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        if step % a.interval == 0 or step == a.steps:
            with torch.no_grad():
                values = []
                for i, doc in enumerate(cal):
                    slots = [8 + (i * 7 + j * 13) % 56 for j in range(4)]
                    _, metrics = readout_loss(model, corpus[doc["id"]], slots, query_positions=a.query_positions)
                    values.append(metrics)
            metrics = torch.stack(values).mean(0)
            objective = float(metrics @ torch.tensor([0.6, 1.0, 0.12]))
            trace.append(
                dict(
                    step=step, objective=objective, metrics=metrics.tolist(), elapsed_seconds=time.monotonic() - started
                )
            )
            atomic_save(a.output / "trace.json", trace)
            print(json.dumps(trace[-1]), flush=True)
            if objective < best:
                best = objective
                atomic_save(
                    a.output / "weights.pt",
                    dict(state=model.state_dict(), recipe=recipe, selected_step=step),
                    tensor=True,
                )
    atomic_save(
        a.output / "complete.json",
        dict(
            recipe=recipe,
            selected_score=best,
            sha256=file_digest(a.output / "weights.pt"),
            elapsed_seconds=time.monotonic() - started,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "queries", "base", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--single-stage", action="store_true")
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--block-size", type=int, default=128)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--steps", type=int, default=384)
    p.add_argument("--interval", type=int, default=32)
    p.add_argument("--cells", type=int, default=4)
    p.add_argument("--query-positions", type=int, default=8)
    p.add_argument("--seed", type=int, default=121005)
    p.add_argument("--lr", type=float, default=0.0003)
    fit(p.parse_args())
