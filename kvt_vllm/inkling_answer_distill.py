"""Optimize sixteen global K/V correction gains on real receiver gold-token log probabilities."""

import argparse
import json
import random
import uuid
from contextlib import ExitStack
from pathlib import Path

import torch

from kvt_vllm import inkling_compact_timing as base
from kvt_vllm import inkling_depth_transfer as depth
from kvt_vllm import inkling_temporal_mapper as temporal
from kvt_vllm.inkling_cuda_arena import POOL
from kvt_vllm.inkling_pilot import check_plan
from kvt_vllm.inkling_retrieval_probe import allocate, close_link
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from scripts.inkling_ridge_fit import atomic_save
from scripts.inkling_shared_global_fit import GLOBAL


def directions(bank, resident, head):
    dev, network = resident.device, resident.temporal
    depth = resident.index["source_visit_limit"]
    visits = (5,) if depth == 6 else (5, 11)
    xs = [
        bank.tensor(f"source/{r}/{v}/{s}").flatten(1)
        for s in ("cached_k", "cached_v")
        for v in visits
        for r in range(8)
    ]
    emb = bank.tensor("embeddings").flatten(1)
    n = bank.config["length"]
    out = [
        torch.empty(n - head, 8, 2, 128, device=bank.local_buffer(f"target/{r}").device, dtype=torch.float32)
        for r in range(8)
    ]
    for lo in range(head, n, 1024):
        hi = min(n, lo + 1024)
        start = max(0, lo - 21)
        x = torch.cat([*(s[start:hi].to(dev) for s in xs), emb[start:hi].to(dev)], 1)
        with torch.autocast(dev.type, dtype=torch.bfloat16):
            encoded = network.encode(x)[lo - start :]
            y = torch.einsum("tw,grswd->tgrsd", encoded, network.output).float() * network.scale[None, :, :, :, None]
        for r in range(8):
            out[r][lo - head : hi - head].copy_(y[:, :, r])
    return out


def overlay(target, bank, delta, theta, head, tag):
    for r in range(8):
        target.claim("target", r)
        target.local_buffer(f"target/{r}").copy_(bank.local_buffer(f"target/{r}"))
        gains = theta.to(delta[r].device)
        for group, visit in enumerate(GLOBAL):
            for s, name in enumerate(("cached_k", "cached_v")):
                dest = target.tensor(f"target/{r}/{visit}/{name}").flatten(1)
                dest[head:].add_(delta[r][:, group, s] * gains[group, s])
        torch.cuda.synchronize(target.local_buffer(f"target/{r}").device)
    for r in range(8):
        target.publish("target", r, tag)


def one(a, clients, resident, job, ref, trials, stage, output):
    mini, small = clients
    original = job["boundary"]["input_ids"]
    end = job["prefix_length"]
    head = job["boundary"]["native_head_tokens"]
    uid = job["uid"]
    tag = uuid.uuid4().hex
    assert ref["teacher_correct"] and ref["original_sha256"] == digest(original) and ref["measurements"]
    teacher = ref["teacher"]["response"]["raw_output_ids"]
    records = []
    scores = []
    with ExitStack() as keep:
        n, h = (digest([tag, x]) for x in ("donor", "head"))
        bank = allocate(a.directory / "small" / n, mini, small, original[:end], keep)
        close_link(a.directory / "mini" / n, bank.directory, keep)
        opening = allocate(a.directory / "small" / h, small, small, original[:head], keep)
        small.call("/head-capture", dict(artifact=h, input_ids=original[:head], nonce=h))
        donor = mini.call("/capture", dict(artifact=n, input_ids=original[:end], nonce=n))
        mapper = depth.FastMapper(resident, bank, provenance=resident.index["run"]["provenance"], batch_rows=4096)
        mapper.run_head(n, opening.envelopes("source"), head)
        delta = directions(bank, resident, head)
        for name, theta in trials:
            exp = digest([tag, name])
            with ExitStack() as tmp:
                target = allocate(a.directory / "small" / exp, mini, small, original[:end], tmp)
                overlay(target, bank, delta, theta, head, exp)
                logp = []
                measurements = []
                for row in ref["measurements"]:
                    i, t = row["index"], row["target"]
                    ids = original + teacher[:i]
                    assert teacher[i] == t
                    obs = small.call(
                        "/training-readout",
                        dict(
                            uid=uid,
                            purpose="train",
                            input_ids=ids,
                            requested_ids=[t],
                            nonce=uuid.uuid4().hex,
                            artifact=exp,
                            prefix_length=end,
                        ),
                    )
                    assert obs["input_ids_sha256"] == digest(ids) and len(obs["load_receipts"]) == 8
                    logp.append(obs["logprobs"][str(t)])
                    measurements.append(dict(target=t, teacher_prefix=i, output=obs))
                scores.append(-sum(logp) / len(logp))
                records.append(dict(trial=name, theta=theta.tolist(), mean_nll=scores[-1], observed=measurements))
    atomic_write(
        output / (tag + ".json"),
        dict(
            uid=uid,
            stage=stage,
            original_sha256=digest(original),
            donor=donor,
            source_sha256=file_digest(Path(__file__)),
            trials=records,
        ),
    )
    return scores


@torch.inference_mode()
def train(a):
    plan = json.loads(a.plan.read_text())
    check_plan(plan)
    assert plan["synthetic"] and plan["split"] == "fit"
    jobs = {r["uid"]: r for r in plan["items"]}
    capture = json.loads((a.answers / "manifest.json").read_text())
    assert capture["complete"] and len(capture["rows"]) == 48
    refs = {r["uid"]: json.loads((a.answers / r["file"]).read_text()) for r in capture["rows"]}
    training = sorted(u for u in jobs if int(u.rsplit("/", 1)[1]) < 12)
    calibration = sorted(u for u in jobs if int(u.rsplit("/", 1)[1]) in (12, 14))
    assert len(training) == 36 and len(calibration) == 6 and not set(training) & set(calibration)
    index = json.loads((a.checkpoint / "index.json").read_text())
    design = dict(
        index_sha256=file_digest(a.checkpoint / "index.json"),
        plan=plan["plan_sha256"],
        teacher_source=file_digest(a.answers / "manifest.json"),
        seed=a.seed,
        steps=a.steps,
        delta=a.delta,
        lr=a.lr,
        training=training,
        calibration=calibration,
    )
    a.output.mkdir(parents=True, exist_ok=True)
    state_path = a.output / "state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text())
        assert state["design"] == design
    else:
        state = dict(
            design=design,
            step=0,
            theta=torch.ones(8, 2).tolist(),
            momentum=torch.zeros(8, 2).tolist(),
            variance=torch.zeros(8, 2).tolist(),
            calibration=[],
            trace=[],
        )
    clients = base.Client(a.mini_port), base.Client(a.small_port)
    assert all(c.metadata["implementation_sha256"] == depth.implementation_digest() for c in clients)
    todo = []
    while len(todo) < a.steps:
        epoch = list(training)
        random.Random(a.seed + len(todo)).shuffle(epoch)
        todo += epoch
    try:
        with temporal.resident_class(a.checkpoint, index["run"]["provenance"], device=a.device) as res:
            for i in range(state["step"], a.steps + 1):
                theta = torch.tensor(state["theta"])
                if (i % a.interval == 0 or i == a.steps) and not any(v["step"] == i for v in state["calibration"]):
                    scores = [
                        one(a, clients, res, jobs[u], refs[u], [("calibration", theta)], f"calibration-{i}", a.output)[
                            0
                        ]
                        for u in calibration
                    ]
                    state["calibration"].append(
                        dict(step=i, theta=theta.tolist(), nll=sum(scores) / len(scores), per_doc=scores)
                    )
                    atomic_write(state_path, state)
                    print("calibration", i, sum(scores) / len(scores), flush=True)
                if i == a.steps:
                    break
                u = todo[i]
                g = torch.Generator().manual_seed(a.seed + i)
                sign = 2 * torch.randint(2, (8, 2), generator=g).float() - 1
                plus, minus = one(
                    a,
                    clients,
                    res,
                    jobs[u],
                    refs[u],
                    [("plus", theta + a.delta * sign), ("minus", theta - a.delta * sign)],
                    f"fit-{i}",
                    a.output,
                )
                grad = (plus - minus) / (2 * a.delta) * sign + 0.015 * (theta - 1)
                grad = grad.clamp(-10, 10)
                m = 0.9 * torch.tensor(state["momentum"]) + 0.1 * grad
                v = 0.99 * torch.tensor(state["variance"]) + 0.01 * grad.square()
                theta = (theta - a.lr * (m / (1 - 0.9 ** (i + 1))) / ((v / (1 - 0.99 ** (i + 1))).sqrt() + 1e-6)).clamp(
                    -1.0, 3.0
                )
                state.update(step=i + 1, theta=theta.tolist(), momentum=m.tolist(), variance=v.tolist())
                state["trace"].append(dict(step=i + 1, uid=u, plus=plus, minus=minus))
                atomic_write(state_path, state)
                print("fit", i + 1, u, plus, minus, flush=True)
    finally:
        POOL.clear()
    best = min(state["calibration"], key=lambda r: r["nll"])
    source = index["temporal_global"]
    ck = torch.load(a.checkpoint / source["file"], map_location="cpu", weights_only=True)
    gains = torch.tensor(best["theta"])[:, None, :, None, None]
    ck["state"]["output"] = ck["state"]["output"] * gains
    ck["recipe"] = dict(
        ck["recipe"],
        full_receiver_answer_distillation=dict(
            step=best["step"], nll=best["nll"], source_sha256=design["index_sha256"], fit_sha256=file_digest(state_path)
        ),
    )
    atomic_save(a.output / "weights.pt", ck, tensor=True)
    atomic_save(
        a.output / "complete.json",
        dict(recipe=ck["recipe"], selected_score=best["nll"], sha256=file_digest(a.output / "weights.pt")),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("plan", "answers", "directory", "checkpoint", "output"):
        p.add_argument("--" + n, type=Path, required=True)
    p.add_argument("--mini-port", type=int, default=19630)
    p.add_argument("--small-port", type=int, default=19631)
    p.add_argument("--device", default="cuda:4")
    p.add_argument("--seed", type=int, default=881)
    p.add_argument("--steps", type=int, default=36)
    p.add_argument("--interval", type=int, default=18)
    p.add_argument("--delta", type=float, default=0.2)
    p.add_argument("--lr", type=float, default=0.08)
    train(p.parse_args())
