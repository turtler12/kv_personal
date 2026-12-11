"""Train all 16 rank-16 cache corrections against frozen Small answer logits.

Prepared examples contain native HF compact-prefix snapshots, real contextual
Mini features and native full-prefix teacher logits. Production execution needs
a resident differentiable Small receiver and a successful runtime gradient check.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch

from kvt_vllm.inkling_full_answer_mapper import FullAnswerMapper
from kvt_vllm.inkling_full_answer_parity import native_cache_parity
from kvt_vllm.inkling_full_answer_receiver import forward_kl, load_receiver
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from scripts.inkling_ridge_fit import output_lock

FORMAT = "inkling-full-answer-training-v1"


def load_example(root, row):
    path = (root / row["file"]).resolve()
    if not path.is_relative_to(root.resolve()) or file_digest(path) != row["sha256"]:
        raise ValueError("prepared example path or hash mismatch")
    item = torch.load(path, map_location="cpu", weights_only=True)
    start, suffix, answers = item["answer_start"], item["suffix_ids"], item["answer_ids"]
    if item["uid"] != row["uid"] or not 0 <= start < len(suffix) or len(suffix) - start != len(answers):
        raise ValueError("invalid prepared answer span")
    if suffix[start + 1:] != answers[:-1] or not 1 <= len(answers) <= 1024:
        raise ValueError("teacher forcing or answer-token budget mismatch")
    if item["teacher_logits"].shape[0] != len(answers):
        raise ValueError("teacher logits do not cover every answer position")
    return item


def answer_logits(mapper, receiver, item):
    device = mapper.a.device
    native = receiver.globals_from(item["prefix_snapshot"], device=device)
    mapped = mapper(item["features"].to(device), native, item["head"])
    return receiver.logits(item["prefix_snapshot"], item["suffix_ids"], global_kv=mapped,
                           logits_to_keep=len(item["answer_ids"]))


@torch.no_grad()
def generated_comparison(mapper, parent, receiver, item, *, max_new_tokens, eos_token_ids=(), reference=None):
    """Native, frozen-parent and current generated IDs on the exact same prompt.

    Native agreement is diagnostic, not a replacement for benchmark scoring.
    Native teacher answer IDs remain in the result for provenance.
    """
    suffix = item["suffix_ids"][:item["answer_start"] + 1]
    options = dict(max_new_tokens=max_new_tokens, eos_token_ids=eos_token_ids)
    if reference is None:
        native_snapshot = receiver.capture(item["original_prefix_ids"])
        answers = dict(native=receiver.generate(native_snapshot, suffix, **options))
    else:
        answers = {key: reference["answers"][key] for key in ("native", "parent")}
    for name, adapter in (("parent", parent), ("current", mapper)):
        if name in answers:
            continue
        if name == "current" and mapper is parent:
            answers[name] = answers["parent"]
            continue
        device = adapter.a.device
        kv = receiver.globals_from(item["prefix_snapshot"], device=device)
        mapped = adapter(item["features"].to(device), kv, item["head"])
        answers[name] = receiver.generate(item["prefix_snapshot"], suffix, global_kv=mapped, **options)
    return dict(answers=answers, saved_native_answer_ids=item["answer_ids"],
                generation_budget=max_new_tokens,
                budget_exhausted={key: len(value) == max_new_tokens and value[-1] not in eos_token_ids
                                  for key, value in answers.items()},
                lengths={key: len(value) for key, value in answers.items()},
                exact_native_agreement={name: answers[name] == answers["native"] for name in ("parent", "current")})


def generated_report(path, mapper, parent, receiver, rows, root, *, spec, tokens, eos_ids, references=None):
    """Resume before/after generation one held-out document at a time."""
    report = json.loads(path.read_text()) if path.exists() else dict(spec=spec, rows={})
    if report["spec"] != spec or not set(report["rows"]).issubset({r["uid"] for r in rows}):
        raise ValueError("generated-answer report belongs to another run")
    for row in rows:
        if row["uid"] in report["rows"]:
            continue
        item = load_example(root, row)
        report["rows"][row["uid"]] = generated_comparison(
            mapper, parent, receiver, item, max_new_tokens=tokens, eos_token_ids=eos_ids,
            reference=None if references is None else references[row["uid"]],
        )
        atomic_write(path, report)
    report["complete"] = True
    atomic_write(path, report)
    return report


def metrics(student, teacher, answer_ids):
    teacher = teacher.to(student.device)
    ids = torch.tensor(answer_ids, device=student.device)
    return dict(kl=float(forward_kl(student, teacher).detach()),
                disagreement=float((student.argmax(-1) != teacher.argmax(-1)).float().mean()),
                nll=float(torch.nn.functional.cross_entropy(student.float(), ids).detach()),
                positions=len(answer_ids))


def validate(mapper, receiver, rows, root, *, parent=None, generation_tokens=0, eos_token_ids=()):
    values = []
    with torch.no_grad():
        for row in rows:
            item = load_example(root, row)
            values.append(dict(uid=row["uid"], **metrics(answer_logits(mapper, receiver, item),
                                                        item["teacher_logits"], item["answer_ids"])))
            if generation_tokens:
                if parent is None:
                    raise ValueError("generated validation requires the frozen parent adapter")
                values[-1]["generation"] = generated_comparison(mapper, parent, receiver, item,
                                                                 max_new_tokens=generation_tokens,
                                                                 eos_token_ids=eos_token_ids)
    return {key: sum(v[key] for v in values) / len(values) for key in ("kl", "disagreement", "nll")} | {"rows": values}


def gradient_check(mapper, receiver, item):
    """Require full receiver loss to reach every global K/V correction and leave model weights frozen."""
    if any(p.requires_grad for p in receiver.model.parameters()):
        raise ValueError("the receiver must be frozen")
    mapper.zero_grad(set_to_none=True)
    student = answer_logits(mapper, receiver, item)
    loss = forward_kl(student, item["teacher_logits"])
    if not loss.requires_grad or not torch.isfinite(loss) or loss.detach() <= 0:
        raise RuntimeError("receiver output must retain a finite nonzero full-vocabulary gradient objective")
    loss.backward()
    gradients = {}
    for name in ("a", "b"):
        grad = getattr(mapper, name).grad
        if grad is None or not torch.isfinite(grad).all():
            raise RuntimeError(f"receiver gradient did not reach adapter {name}")
        gradients[name] = grad.detach().float().square().sum(dim=(-1, -2)).sqrt().cpu().tolist()
    if any(v <= 0 for bank in gradients["b"] for v in bank):
        raise RuntimeError("some global key/value correction has no output-loss gradient")
    if any(p.grad is not None for p in receiver.model.parameters()):
        raise RuntimeError("frozen receiver unexpectedly accumulated weight gradients")
    mapper.zero_grad(set_to_none=True)
    return dict(full_vocabulary=True, parameters=sum(p.numel() for p in mapper.parameters()),
                loss=float(loss.detach()), gradient_norms=gradients,
                zero_initialized_a_gradient_expected=True)


def run(args, *, receiver=None):
    manifest = json.loads(args.manifest.read_text())
    if manifest["format"] != FORMAT or manifest["parent_index_sha256"] != file_digest(args.parent / "index.json"):
        raise ValueError("prepared data belongs to a different mapper")
    rows = manifest["rows"]
    if len({r["uid"] for r in rows}) != len(rows) or set(r["split"] for r in rows) != {"train", "validation"}:
        raise ValueError("training and validation must have distinct example IDs")
    train = [r for r in rows if r["split"] == "train"]
    held = [r for r in rows if r["split"] == "validation"]
    if min(args.steps, args.batch, args.eval_every, args.patience) < 1 or args.warmup < 0:
        raise ValueError("invalid optimization budget")
    random.Random(args.seed).shuffle(train)
    receiver = receiver or load_receiver(args.model, revision=args.revision, device_map=args.device_map,
                                        devices=getattr(args, "receiver_devices", None),
                                        expert_storage=getattr(args, "expert_storage", "cpu"),
                                        prefill_chunk_size=getattr(args, "prefill_chunk_size", 256))
    mapper = FullAnswerMapper.from_checkpoint(args.parent, seed=args.seed).to(args.adapter_device)
    generation_tokens = getattr(args, "generation_tokens", 0)
    parent = FullAnswerMapper.from_checkpoint(args.parent, seed=args.seed).to(args.adapter_device).requires_grad_(False) if generation_tokens else None
    eos = receiver.config.eos_token_id
    eos_ids = [] if eos is None else eos if isinstance(eos, list) else [eos]
    optimizer = torch.optim.AdamW(mapper.parameters(), lr=args.lr, weight_decay=0.0)
    run_spec = dict(manifest_sha256=file_digest(args.manifest), model=args.model, revision=args.revision,
                    parent_index_sha256=manifest["parent_index_sha256"], steps=args.steps, batch=args.batch,
                    lr=args.lr, warmup=args.warmup, eval_every=args.eval_every, patience=args.patience, seed=args.seed,
                    expert_storage=getattr(args, "expert_storage", "cpu"),
                    receiver_devices=getattr(args, "receiver_devices", None),
                    prefill_chunk_size=getattr(args, "prefill_chunk_size", 256), generation_tokens=generation_tokens)
    args.output.mkdir(parents=True, exist_ok=True)
    with output_lock(args.output):
        state_path = args.output / "state.pt"
        if state_path.exists():
            state = torch.load(state_path, map_location=args.adapter_device, weights_only=True)
            if state["run_spec"] != run_spec:
                raise ValueError("resume configuration changed")
            mapper.load_state_dict(state["mapper"])
            optimizer.load_state_dict(state["optimizer"])
        else:
            state = dict(run_spec=run_spec, step=0, best_step=0, best_kl=math.inf, stale=0, validation=[])
        first = load_example(args.manifest.parent, train[0])
        parity = native_cache_parity(receiver, first["original_prefix_ids"][:96], first["suffix_ids"][:8],
                                     report_path=args.output / "native-parity.json")
        atomic_write(args.output / "native-parity.json", parity)
        check = gradient_check(mapper, receiver, first)
        atomic_write(args.output / "gradient-check.json", dict(run_spec_sha256=digest(run_spec), **check))
        before = None
        if generation_tokens:
            before = generated_report(args.output / "quality-before.json", parent, parent, receiver, held,
                                      args.manifest.parent, spec=dict(run_spec_sha256=digest(run_spec), phase="before"),
                                      tokens=generation_tokens, eos_ids=eos_ids)
        for step in range(state["step"], args.steps + 1):
            if step % args.eval_every == 0 or step == args.steps:
                if not state["validation"] or state["validation"][-1]["step"] != step:
                    result = validate(mapper, receiver, held, args.manifest.parent)
                    state["validation"].append(dict(step=step, **result))
                    if result["kl"] < state["best_kl"]:
                        state.update(best_step=step, best_kl=result["kl"], stale=0)
                        atomic_write(args.output / "best.pt", mapper.state_dict(), tensor=True)
                    else:
                        state["stale"] += 1
                    state.update(mapper=mapper.state_dict(), optimizer=optimizer.state_dict(), step=step)
                    atomic_write(state_path, state, tensor=True)
                    atomic_write(args.output / "progress.json", {k: v for k, v in state.items() if k not in ("mapper", "optimizer")})
                    print(json.dumps(dict(event="validation", step=step, kl=result["kl"])), flush=True)
                if state["stale"] >= args.patience or step == args.steps:
                    break
            optimizer.zero_grad(set_to_none=True)
            rate = args.lr * min(1.0, (step + 1) / max(1, args.warmup))
            for group in optimizer.param_groups:
                group["lr"] = rate
            total = 0.0
            for offset in range(args.batch):
                row = train[(step * args.batch + offset) % len(train)]
                item = load_example(args.manifest.parent, row)
                loss = forward_kl(answer_logits(mapper, receiver, item), item["teacher_logits"]) / args.batch
                loss.backward()
                total += float(loss.detach())
            norm = torch.nn.utils.clip_grad_norm_(mapper.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            state.update(mapper=mapper.state_dict(), optimizer=optimizer.state_dict(), step=step + 1)
            atomic_write(state_path, state, tensor=True)
            print(json.dumps(dict(event="train", step=step + 1, kl=total, grad_norm=float(norm))), flush=True)
        mapper.load_state_dict(torch.load(args.output / "best.pt", map_location=args.adapter_device, weights_only=True))
        destination = args.output / "selected"
        if not destination.exists():
            mapper.export(destination, training=dict(run_spec=run_spec, best_step=state["best_step"], best_kl=state["best_kl"]))
        if generation_tokens:
            generated_report(args.output / "quality-after.json", mapper, parent, receiver, held, args.manifest.parent,
                             spec=dict(run_spec_sha256=digest(run_spec), phase="selected-best",
                                       checkpoint_sha256=file_digest(args.output / "best.pt")),
                             tokens=generation_tokens, eos_ids=eos_ids, references=before["rows"])
        atomic_write(args.output / "complete.json", dict(complete=True, best_step=state["best_step"],
                     best_kl=state["best_kl"], stopped_at=state["step"], selected_index_sha256=file_digest(destination / "index.json")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--receiver-devices", type=lambda value: value.split(","))
    parser.add_argument("--expert-storage", choices=("cpu", "device"), default="cpu")
    parser.add_argument("--prefill-chunk-size", type=int, default=256)
    parser.add_argument("--generation-tokens", type=int, default=0,
                        help="compare held-out greedy answers before training and at selected best only")
    parser.add_argument("--adapter-device", default="cuda:0")
    parser.add_argument("--steps", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup", type=int, default=32)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
