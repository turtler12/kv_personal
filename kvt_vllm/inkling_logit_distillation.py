"""Forward-only virtual-value gate fit against real native Small top128+other outputs.

Nonbenchmark windows and 18/6/6 document partitions are frozen before any forward.
Two terminal boundaries share the same selected Mini capture and compact memory.
This is staged distribution distillation, not a latency or public answer result.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from statistics import fmean

import torch

from kvt_vllm import inkling_pilot as pilot
from kvt_vllm import inkling_selective_donor as bounded
from kvt_vllm.inkling_semantic_development import CHECKPOINT_SHA, POLICY, select
from kvt_vllm.inkling_transfer import (
    atomic_write,
    digest,
    file_digest,
    load_rank,
    save_rank,
    verify_ranks,
    wait_capture_receipts,
)
from kvt_vllm.inkling_worker import _require

GATES = (0.0, 0.5, 1.0, 1.5)
OFFSET, BASE_LENGTH, EXTENSION, TOPK = 8192, 4096, 64, 128
FORMAT = "inkling-forward-logit-gate-v1"
RIDGE_SHA = "485065f8099b4abf9582553f2a25f38e1f4af20c69e90f548d2d57f596ff4b80"
MINI_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
SMALL_REVISION = "885d78bfca61a7e9a498e33cfa7ad35850533b8c"


def prepare(documents, split, tokenizer, state, *, documents_sha256):
    expected = [uid for group in ("fit", "tune", "excluded") for uid in split[group]]
    _require(
        len(expected) == len(set(expected)) == 30
        and [len(split[k]) for k in ("fit", "tune", "excluded")] == [18, 6, 6],
        "require frozen18/6/6",
    )
    rows = {r["id"]: r for r in documents}
    _require(set(expected) == set(rows), "different training document population")
    items = []
    for uid in expected:
        row = rows[uid]
        full = row["input_ids"]
        _require(len(full) == 32768, "do not truncate or replace training documents")
        ids = full[OFFSET : OFFSET + BASE_LENGTH]
        b = dict(
            uid=uid,
            eval_id=row["family"],
            input_ids=ids,
            input_ids_sha256=digest(ids),
            native_head_tokens=12,
            mapped_context_tokens=BASE_LENGTH - 64 - 12,
            native_suffix_tokens=64,
            prompt_tokens=len(ids),
            prompt_sha256=digest([row["prompt_sha256"], OFFSET, BASE_LENGTH]),
        )
        job = pilot._job(
            uid, b, dict(max_tokens=1, temperature=1.0, seed=42, top_p=1.0, top_k=-1), item_id=uid, messages=[]
        )
        selected = select(job, tokenizer, state)
        selected["distillation"] = dict(
            document_id=uid,
            document_input_ids_sha256=row["input_ids_sha256"],
            split=next(k for k in ("fit", "tune", "excluded") if uid in split[k]),
            original_start=OFFSET,
            teacher_ids=full[OFFSET : OFFSET + BASE_LENGTH + EXTENSION],
            boundaries=[OFFSET + BASE_LENGTH, OFFSET + BASE_LENGTH + EXTENSION],
            continuation_extension=full[OFFSET + BASE_LENGTH : OFFSET + BASE_LENGTH + EXTENSION],
            gold_ids=[full[OFFSET + BASE_LENGTH], full[OFFSET + BASE_LENGTH + EXTENSION]],
            selection_uses_only_first_boundary=True,
            second_boundary_is_observed_corpus_not_sampled=True,
        )
        items.append(selected)
    declaration = dict(
        format=FORMAT,
        split={k: split[k] for k in ("fit", "tune", "excluded")},
        source_documents_sha256=documents_sha256,
        source_start=OFFSET,
        ridge_index_sha256=RIDGE_SHA,
        mini_revision=MINI_REVISION,
        small_revision=SMALL_REVISION,
        terminal_offsets=[OFFSET + BASE_LENGTH, OFFSET + BASE_LENGTH + EXTENSION],
        topk=TOPK,
        probability_numerics="raw logprobs retained; top mass >1+2e-6 rejected; other floor1e-12 then explicit partition normalization",
        objective="KL native teacher top128+other partition, not full-vocabulary KL",
        candidates=list(GATES),
        baseline=1.0,
        selector_sha256=CHECKPOINT_SHA,
        fit="minimum document-balanced KL on18; ties prefer baseline then nearest baseline",
        tune="accept only strict mean KL improvement over baseline on6",
        excluded="compare accepted gate and baseline once on6; no further selection",
        changed_state="global cached_v virtual rows only; native head and every other stream unchanged",
        positions="compact teacher/student positions differ; all gate variants share exact student IDs and positions",
        maximum_terminal_counts=dict(native_teacher=60, student=192, mini_capture=30, native_head_capture=30),
        independent_documents=30,
        correlated_terminal_boundaries=60,
        public_or_benchmark_requests=0,
        no_target_context_in_student=True,
    )
    return pilot.freeze_plan(
        dict(kind="logit-distillation", items=items, declaration=declaration, selective_policy=POLICY)
    )


def boundary_job(job, boundary):
    _require(boundary in (0, 1), "unknown supervised boundary")
    value = copy.deepcopy(job)
    if boundary:
        b = value["boundary"]
        b["input_ids"] += job["distillation"]["continuation_extension"]
        b["input_ids_sha256"] = digest(b["input_ids"])
        b["prompt_tokens"] = len(b["input_ids"])
        b["native_suffix_tokens"] += EXTENSION
    return value


def probabilities(logprobs):
    _require(
        len(logprobs) == TOPK and all(math.isfinite(x) and x <= 0 for x in logprobs), "invalid top128 probabilities"
    )
    values = [math.exp(x) for x in logprobs]
    total = math.fsum(values)
    _require(total <= 1.0 + 2e-6, "returned logprobs exceed normalized mass beyond FP32 roundoff")
    # Preserve raw returned logs in receipts; explicitly record the tiny partition
    # correction when FP32 logsoftmax roundoff exhausts the residual bucket.
    other = max(1.0 - total, 1e-12)
    normalization = total + other
    return [value / normalization for value in values] + [other / normalization]


def partition_kl(teacher, student):
    p, q = probabilities(teacher), probabilities(student)
    ptotal = math.fsum(math.exp(x) for x in teacher)
    qtotal = math.fsum(math.exp(x) for x in student)
    pnorm = ptotal + max(1.0 - ptotal, 1e-12)
    qnorm = qtotal + max(1.0 - qtotal, 1e-12)
    value = math.fsum(
        a * (lp - math.log(pnorm) - lq + math.log(qnorm)) for a, lp, lq in zip(p[:-1], teacher, student, strict=True)
    )
    value += p[-1] * (math.log(p[-1]) - math.log(q[-1]))
    _require(value >= -1e-10 and math.isfinite(value), "invalid categorical KL")
    return max(value, 0.0)


def gated_snapshot(snapshot, head, alpha):
    _require(alpha in GATES, "unfrozen gate")
    result = copy.deepcopy(snapshot)
    _require(result["prefix_length"] == head + 32, "expected32 virtual rows")
    for spec, st in zip(result["signature"], result["states"], strict=True):
        if spec["window"] is None:
            _require(st["kv_start"] == 0, "global cache start changed")
            v = st["groups"]["cached_v"]
            v[head:] = (v[head:].float() * alpha).to(v.dtype)
    return result


def gate_artifact(root, job, entry, info, alpha):
    if alpha == 1.0:
        return entry["artifact"], entry["rank_receipts"]
    prefix = job["boundary"]["input_ids"][: job["prefix_length"]]
    artifact = "gate-" + digest([entry["artifact"], [x["sha256"] for x in entry["rank_receipts"]], alpha])
    ranks = []
    for ref in entry["rank_receipts"]:
        snap = load_rank(root / "small", entry["artifact"], ref)
        changed = gated_snapshot(snap, job["boundary"]["native_head_tokens"], alpha)
        changed["translation"] = {
            **changed["translation"],
            "forward_logit_gate": dict(alpha=alpha, base_artifact=entry["artifact"], base_rank_sha256=ref["sha256"]),
        }
        ranks.append(save_rank(root / "small", artifact, changed, info["identity"], digest(prefix)))
    return artifact, ranks


def request(llm, info, root, plan, job, boundary, role, *, teacher=None, artifact=None, ranks=None, alpha=None):
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    path = root / "logits" / role / (digest([job["uid"], boundary, alpha]) + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    _require(not path.exists(), "terminal already attempted; no automatic retry")
    current = boundary_job(job, boundary)
    ids = (
        job["distillation"]["teacher_ids"][: BASE_LENGTH + boundary * EXTENSION]
        if role == "teacher"
        else current["boundary"]["input_ids"]
    )
    transfer = (
        dict(inkling_action="load", inkling_artifact=artifact, inkling_prefix_length=job["prefix_length"])
        if artifact
        else None
    )
    target = None if teacher is None else teacher["token_ids"]
    kwargs = dict(
        max_tokens=1,
        temperature=1.0,
        top_p=1.0,
        top_k=-1,
        min_p=0.0,
        repetition_penalty=1.0,
        seed=42,
        ignore_eos=True,
        detokenize=False,
        extra_args={"kv_transfer_params": transfer} if transfer else None,
    )
    if target is None:
        kwargs["logprobs"] = TOPK
    else:
        kwargs["logprob_token_ids"] = target
    record = dict(
        status="attempting",
        plan_sha256=plan["plan_sha256"],
        uid=job["uid"],
        boundary=boundary,
        original_terminal_offset=job["distillation"]["boundaries"][boundary],
        document_input_ids_sha256=job["distillation"]["document_input_ids_sha256"],
        role=role,
        alpha=alpha,
        actual_input_ids=ids,
        actual_input_ids_sha256=digest(ids),
        identity=info["identity"],
        requested_logprob_token_ids=target,
        logprobs_mode="raw_logprobs",
        sampling=kwargs,
    )
    atomic_write(path, record)
    started = time.perf_counter()
    started_ns = time.time_ns()
    try:
        output = llm.generate([TokensPrompt(prompt_token_ids=ids)], [SamplingParams(**kwargs)], use_tqdm=False)[0]
        _require(
            list(output.prompt_token_ids) == ids and output.finished and len(output.outputs) == 1,
            "different actual prompt",
        )
        result = output.outputs[0]
        record.update(
            forward_returned=True,
            observed_generated_tokens=len(result.token_ids),
            terminal_count=1 if len(result.token_ids) == 1 else 0,
        )
        _require(len(result.token_ids) == 1 and len(result.logprobs) == 1, "exact one genuine terminal required")
        probs = result.logprobs[0]
        if target is None:
            target = sorted(probs, key=lambda x: (-float(probs[x].logprob), x))[:TOPK]
        _require(
            len(target) == TOPK and len(set(target)) == TOPK and all(t in probs for t in target),
            "missing exact teacher support probability",
        )
        logs = [float(probs[t].logprob) for t in target]
        partition = probabilities(logs)
        record.update(
            status="ok",
            token_ids=target,
            logprobs=logs,
            other_probability=partition[-1],
            raw_top128_mass=math.fsum(math.exp(x) for x in logs),
            partition_other_floor=1e-12,
            partition_roundoff_tolerance=2e-6,
            sampled_token_ids=list(result.token_ids),
            request_id=output.request_id,
            terminal_count=1,
        )
        if transfer:
            internal = pilot.loaded_request_id(output, artifact, job["prefix_length"], len(ids))
            record["load_receipts"] = pilot.verify_loaded(
                root / "small", artifact, ranks, current, internal, started_ns
            )
            record["kl"] = partition_kl(teacher["logprobs"], logs)
    except BaseException as error:
        record.update(status="error", error=repr(error))
        raise
    finally:
        record["wall_seconds"] = time.perf_counter() - started
        atomic_write(path, record)
    return record


def score_summary(scores):
    return {str(alpha): fmean(values) for alpha, values in scores.items()}


def verify_captured_heads(plan, root):
    _require(
        not any((root / "logits").rglob("*.json")), "a logit request was already attempted; scoped recovery refused"
    )
    capture = json.loads((root / "mini/capture.json").read_text())
    heads = json.loads((root / "head-captures.json").read_text())
    _require(
        capture["complete"]
        and capture["plan_sha256"] == plan["plan_sha256"]
        and set(capture["records"]) == {j["uid"] for j in plan["items"]},
        "incomplete source captures",
    )
    _require(heads["terminal_count"] == len(plan["items"]) == len(heads["records"]), "incomplete native heads")
    by_uid = {r["uid"]: r for r in heads["records"]}
    _require(set(by_uid) == set(capture["records"]), "head document mismatch")
    mini = json.loads((root / "mini/engine.json").read_text())["identity"]
    small = json.loads((root / "small/engine.json").read_text())["identity"]
    for job in plan["items"]:
        ids = job["selective"]["donor_input_ids"]
        actual = verify_ranks(root / "mini", job["memory"]["source_artifact"], mini, len(ids), digest(ids), 1)
        _require(actual == capture["records"][job["uid"]]["rank_receipts"], "source receipts changed")
        actual = verify_ranks(
            root / "small", job["head_artifact"], small, 12, digest(job["boundary"]["input_ids"][:12]), 8
        )
        _require(actual == by_uid[job["uid"]]["ranks"], "native head receipts changed")
    return heads["records"]


def small_stage(args, plan, root):
    _require(file_digest(args.checkpoint / "index.json") == RIDGE_SHA, "different baseline ridge checkpoint")
    _require(
        json.loads(args.engine_config.read_text()).get("max_logprobs") == TOPK,
        "engine must permit exact128 probabilities",
    )
    reused_heads = verify_captured_heads(plan, root) if getattr(args, "resume_captures", False) else None
    args.role = "small"
    args.max_model_len = 8192
    llm, info = pilot.open_engine(args, root / "small", plan)
    if reused_heads is not None:
        heads = reused_heads
        saved = json.loads((root / "mapping.json").read_text())
        _require(
            saved["plan_sha256"] == plan["plan_sha256"] and set(saved["items"]) == {j["uid"] for j in plan["items"]},
            "finish CPU mapping before resumed model requests",
        )
    else:
        # Each document has its own actual12-token opening; no context is forwarded here.
        heads = []
        for job in plan["items"]:
            ids = job["boundary"]["input_ids"][:12]
            artifact = job["head_artifact"]
            intent = root / "small" / (artifact + ".intent.json")
            _require(not intent.exists(), "native head already attempted")
            atomic_write(intent, dict(uid=job["uid"], input_ids_sha256=digest(ids)))
            pilot.native_generate(
                llm, ids, {}, capture=True, transfer=dict(inkling_action="capture", inkling_artifact=artifact)
            )
            wait_capture_receipts(root / "small", artifact, args.tp)
            heads.append(
                dict(
                    uid=job["uid"],
                    ranks=verify_ranks(root / "small", artifact, info["identity"], 12, digest(ids), args.tp),
                )
            )
            atomic_write(root / "head-captures.json", dict(records=heads, terminal_count=len(heads)))
        bounded.map_memory(args, plan, root, policy=POLICY)
    mapping = json.loads((root / "mapping.json").read_text())["items"]
    teachers = {}
    for job in plan["items"]:
        for boundary in (0, 1):
            teachers[job["uid"], boundary] = request(llm, info, root, plan, job, boundary, "teacher")
    artifact_cache = {}
    student_count = 0

    def evaluate(split, alphas):
        nonlocal student_count
        scores = {alpha: [] for alpha in alphas}
        documents = []
        for job in plan["items"]:
            if job["distillation"]["split"] != split:
                continue
            means = {}
            for alpha in alphas:
                key = (job["uid"], alpha)
                if key not in artifact_cache:
                    artifact_cache[key] = gate_artifact(root, job, mapping[job["uid"]], info, alpha)
                artifact, ranks = artifact_cache[key]
                verify_ranks(
                    root / "small",
                    artifact,
                    info["identity"],
                    job["prefix_length"],
                    digest(job["boundary"]["input_ids"][: job["prefix_length"]]),
                    args.tp,
                )
                records = [
                    request(
                        llm,
                        info,
                        root,
                        plan,
                        job,
                        b,
                        "student",
                        teacher=teachers[job["uid"], b],
                        artifact=artifact,
                        ranks=ranks,
                        alpha=alpha,
                    )
                    for b in (0, 1)
                ]
                student_count += 2
                means[str(alpha)] = fmean(r["kl"] for r in records)
                scores[alpha].append(means[str(alpha)])
            documents.append(dict(uid=job["uid"], kl=means))
        report = dict(means=score_summary(scores), documents=documents, student_terminals=student_count)
        atomic_write(root / (split + "-scores.json"), report)
        return scores, report

    fit, fit_report = evaluate("fit", GATES)
    selected = min(GATES, key=lambda a: (fmean(fit[a]), abs(a - 1.0), a))
    atomic_write(root / "frozen-fit-choice.json", dict(alpha=selected, fit=fit_report, selection_scope="fit18 only"))
    tune, tune_report = evaluate("tune", list(dict.fromkeys([1.0, selected])))
    accepted = selected != 1.0 and fmean(tune[selected]) < fmean(tune[1.0])
    atomic_write(root / "frozen-tune-decision.json", dict(alpha=selected, accepted=accepted, tune=tune_report))
    excluded, excluded_report = evaluate("excluded", list(dict.fromkeys([1.0, selected])) if accepted else [1.0])
    improves = accepted and fmean(excluded[selected]) < fmean(excluded[1.0])
    report = dict(
        format=FORMAT,
        plan_sha256=plan["plan_sha256"],
        declaration=plan["declaration"],
        alpha=selected,
        tune_accepted=accepted,
        excluded_improves=improves,
        fit=fit_report,
        tune=tune_report,
        excluded=excluded_report,
        native_teacher_terminals=len(teachers),
        student_terminals=student_count,
        native_head_capture_terminals=len(heads),
        current_process_native_head_terminals=0 if reused_heads is not None else len(heads),
        reused_native_head_terminals=len(heads) if reused_heads is not None else 0,
        resumed_verified_captures=reused_heads is not None,
        mini_capture_terminals=len(plan["items"]),
        outcome="disabling-memory ablation improved"
        if improves and selected == 0
        else "eligible for separately declared answer pilot"
        if improves
        else "negative; stop without answer requests",
    )
    atomic_write(
        root / "adapter.json",
        dict(
            format=FORMAT,
            alpha=selected,
            plan_sha256=plan["plan_sha256"],
            eligible=improves and selected != 0,
            scope="global virtual cached_v only",
        ),
    )
    atomic_write(root / "report.json", report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "capture", "small", "resume-map", "small-resume"])
    for key in ("directory", "documents", "split", "selector", "tokenizer", "engine-config", "checkpoint"):
        p.add_argument("--" + key, type=Path)
    p.add_argument("--model")
    p.add_argument("--revision")
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--batch-tokens", type=int, default=1024)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p.add_argument("--max-model-len", type=int)
    a = p.parse_args()
    if a.mode == "prepare":
        from tokenizers import Tokenizer

        from scripts.inkling_ridge_capture import documents

        _require(file_digest(a.selector) == CHECKPOINT_SHA, "unfrozen selector")
        state = torch.load(a.selector, map_location="cpu", weights_only=True, mmap=True)
        tokenizer = Tokenizer.from_file(str(a.tokenizer))
        tokenizer.no_padding()
        tokenizer.no_truncation()
        plan = prepare(
            documents(a.documents),
            json.loads(a.split.read_text()),
            tokenizer,
            state,
            documents_sha256=file_digest(a.documents),
        )
        pilot.bind_root(a.directory, plan)
        atomic_write(a.directory / "declaration.json", plan["declaration"])
    else:
        plan = json.loads((a.directory / "plan.json").read_text())
        pilot.check_plan(plan)
        _require(plan["kind"] == "logit-distillation" and plan["declaration"]["format"] == FORMAT, "foreign pilot")
        root = pilot.bind_root(a.directory, plan)
        if a.mode == "resume-map":
            verify_captured_heads(plan, root)
            _require(file_digest(a.checkpoint / "index.json") == RIDGE_SHA, "different baseline ridge")
            bounded.map_memory(a, plan, root, policy=POLICY, reuse_completed=True)
            atomic_write(
                root / "mapping-recovery.json",
                dict(
                    complete=True,
                    plan_sha256=plan["plan_sha256"],
                    reused_mini_terminals=30,
                    reused_head_terminals=30,
                    new_model_requests=0,
                ),
            )
            return
        a.resume_captures = a.mode == "small-resume"
        expected_revision = MINI_REVISION if a.mode == "capture" else SMALL_REVISION
        _require(a.revision == expected_revision and a.tp == (1 if a.mode == "capture" else 8), "unfrozen model/layout")
        if a.mode == "capture":
            bounded.capture(a, plan, root)
        else:
            small_stage(a, plan, root)


if __name__ == "__main__":
    main()
