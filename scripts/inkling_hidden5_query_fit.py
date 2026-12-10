"""Fine-tune compact native-hidden factors on balanced true-query readouts."""

import argparse
import copy
import json
import shutil
import time
from pathlib import Path

import torch
from torch import nn

from kvt_vllm.inkling_transfer import file_digest
from scripts.inkling_hidden5_fit import FORMAT, assemble_features, load_hidden
from scripts.inkling_hybrid_anchor_fit import split_docs
from scripts.inkling_pooled_readout_fit import readout_loss
from scripts.inkling_realtext_data import load_doc
from scripts.inkling_ridge_fit import atomic_save


class HiddenFactors(nn.Module):
    def __init__(self, obj):
        super().__init__()
        self.register_buffer("loc", obj["loc"].float().clone())
        self.register_buffer("inv", obj["inv"].float().clone())
        self.A = nn.Parameter(obj["A"].float().clone())
        self.B = nn.Parameter(obj["B"].float().clone())
        self.mean_y = nn.Parameter(obj["mean_y"].float().clone())

    def encode(self, x):
        return ((x.float() - self.loc) * self.inv).bfloat16() @ self.A

    def correction(self, hidden, group, rank):
        assert 1 <= group < 8 and 0 <= rank < 8
        start = (group - 1) * 2048 + rank * 128
        return torch.stack(
            [
                hidden @ self.B[:, start + shift : start + shift + 128]
                + self.mean_y[start + shift : start + shift + 128].bfloat16()
                for shift in (0, 1024)
            ],
            dim=1,
        )


def restrict_queries(queries, wanted):
    wanted = set(wanted)
    result = {}
    for rank, query in queries.items():
        visits = {}
        for visit, capture in query["visits"].items():
            indices = [i for i, position in enumerate(capture["positions"].tolist()) if position in wanted]
            assert indices, "requested query category has no actual capture"
            visits[visit] = dict(capture)
            for name in ("positions", "q", "bias_rows", "bias_key_origins", "sinks", "target"):
                visits[visit][name] = capture[name][indices]
        result[rank] = dict(query, visits=visits)
    return result


def loss(model, doc, slots):
    if doc["balanced"]:
        values = [
            readout_loss(model, dict(doc, queries=queries), slots, query_positions=4) for queries in doc["balanced"]
        ]
        return sum(value[0] for value in values) / 2, sum(value[1] for value in values) / 2
    return readout_loss(model, doc, slots, query_positions=8)


def fit(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    started = time.monotonic()
    manifest = json.loads((a.data / "manifest.json").read_text())
    assert manifest["complete"]
    train, cal = split_docs(manifest["docs"])
    sidecar = json.loads(a.sidecar.read_text())
    positions = {row["uid"]: row for row in sidecar["rows"]}
    index = json.loads((a.initial / "index.json").read_text())
    selected = index["selected"]
    assert selected["kind"] == "reduced_rank" and index["recipe"]["format"] == FORMAT
    weight = a.initial / selected["path"]
    assert file_digest(weight) == selected["sha256"]
    obj = torch.load(weight, weights_only=True, mmap=True, map_location="cpu")
    corpus, coverage = {}, []
    for doc in manifest["docs"]:
        kv, q0 = load_doc(a, doc, 0)
        queries = {0: q0}
        for rank in range(1, 8):
            _, queries[rank] = load_doc(a, doc, rank)
        position = positions[doc["id"]]
        assert position["input_ids_sha256"] == doc["input_ids_sha256"]
        for query in queries.values():
            for capture in query["visits"].values():
                assert capture["positions"].tolist() == position["requested_capture_positions"]
        balanced = []
        if position["balanced_coverage"]:
            balanced = [
                restrict_queries(queries, position[key])
                for key in (
                    "available_question_positions",
                    "available_continuation_positions",
                )
            ]
        hidden = load_hidden(a, doc, kv).flatten(1)
        x = assemble_features(
            index["recipe"]["feature_source"], kv["y"][: len(hidden), :2].flatten(1), hidden, kv["x"][:, 4096:]
        )
        corpus[doc["id"]] = dict(
            kv=kv, x=x, queries=queries, prior=torch.zeros_like(kv["y"][: len(x)]), balanced=balanced
        )
        coverage.append(
            dict(
                uid=doc["id"],
                split=doc["split"],
                balanced=bool(balanced),
                question_positions=len(position["available_question_positions"]),
                continuation_positions=len(position["available_continuation_positions"]),
            )
        )
        print("loaded", doc["id"], "balanced", bool(balanced), flush=True)
    model = HiddenFactors(obj)
    recipe = dict(
        index["recipe"],
        query_finetune=dict(
            initial_index_sha256=file_digest(a.initial / "index.json"),
            sidecar_sha256=file_digest(a.sidecar),
            native_queries=True,
            student_queries=False,
            explicit_answer_loss=False,
            query_policy="equal question/continuation loss when both captured; original last32 objective otherwise",
            query_coverage=coverage,
            steps=a.steps,
            interval=a.interval,
            seed=a.seed,
            lr=a.lr,
            cells=4,
            loss_order=["attention_kl", "relative_readout_error", "state_error"],
            loss_weights=[0.6, 1, 0.12],
            trainable_parameters=sum(p.numel() for p in model.parameters()),
            frozen_normalization_scalars=model.loc.numel() + model.inv.numel(),
            source_sha256=file_digest(Path(__file__)),
        ),
    )
    a.output.mkdir(parents=True, exist_ok=False)
    shutil.copytree(a.initial / "native-anchor-base", a.output / "native-anchor-base")
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    generator = torch.Generator().manual_seed(a.seed)
    trace, best = [], float("inf")
    for step in range(a.steps + 1):
        if step:
            doc = train[int(torch.randint(len(train), (1,), generator=generator))]
            slots = (torch.randperm(56, generator=generator)[:4] + 8).tolist()
            optimizer.zero_grad(set_to_none=True)
            objective, _ = loss(model, corpus[doc["id"]], slots)
            objective.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        if step % a.interval == 0 or step == a.steps:
            with torch.no_grad():
                metrics = torch.stack(
                    [
                        loss(model, corpus[doc["id"]], [8 + (i * 7 + j * 13) % 56 for j in range(4)])[1]
                        for i, doc in enumerate(cal)
                    ]
                ).mean(0)
            objective = float(metrics @ torch.tensor([0.6, 1, 0.12]))
            trace.append(
                dict(
                    step=step, objective=objective, metrics=metrics.tolist(), elapsed_seconds=time.monotonic() - started
                )
            )
            atomic_save(a.output / "trace.json", trace)
            print(json.dumps(trace[-1]), flush=True)
            if objective < best:
                best = objective
                state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                atomic_save(
                    a.output / "weights.pt",
                    dict(
                        **state,
                        format=FORMAT,
                        rank=selected["rank"],
                        recipe=recipe,
                    ),
                    tensor=True,
                )
                checkpoint = copy.deepcopy(index)
                checkpoint.update(
                    recipe=recipe,
                    source_index_sha256=file_digest(a.initial / "index.json"),
                    selected_step=step,
                    readout_calibration_objective=best,
                    selection="held-calibration balanced native-query objective",
                    complete=False,
                    downstream_quality="pending",
                    latency="pending",
                )
                checkpoint["selected"] = dict(selected, path="weights.pt", sha256=file_digest(a.output / "weights.pt"))
                atomic_save(a.output / "index.json", checkpoint)
    final = json.loads((a.output / "index.json").read_text())
    final.update(complete=True, elapsed_seconds=time.monotonic() - started)
    atomic_save(a.output / "index.json", final)
    from kvt_vllm.inkling_hidden5_map import AuxWeights

    loaded = AuxWeights(a.output, "cpu")
    atomic_save(a.output / "runtime-proof.json", dict(index_sha256=loaded.hidden_sha256, loaded=True))
    atomic_save(
        a.output / "complete.json",
        dict(index_sha256=file_digest(a.output / "index.json"), selected_score=best, actual_answer_quality="pending"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "queries", "artifact-root", "sidecar", "initial", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--steps", type=int, default=192)
    p.add_argument("--interval", type=int, default=32)
    p.add_argument("--seed", type=int, default=121006)
    p.add_argument("--lr", type=float, default=0.0001)
    fit(p.parse_args())
