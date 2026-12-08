"""Measure a warm replica serving cold prompts; never reuse a prompt cache."""

import json
import os
import time

from tokenizers import Tokenizer

from kvt_vllm import inkling_compact_timing as base
from kvt_vllm import inkling_linked_runtime as linked
from kvt_vllm import inkling_selective_timing as selective
from kvt_vllm.inkling_linked_evidence import POLICY, select
from kvt_vllm.inkling_pilot import _job, check_plan
from kvt_vllm.inkling_transfer import atomic_write, digest
from kvt_vllm.inkling_worker import _require
from scripts.inkling_linked_screen import PLAN, receiver_proof_view
from scripts.inkling_long_quality_inputs import CHECKPOINT, MODEL_PINS
from scripts.inkling_long_quality_score import verify_mapped_answer

IMPLEMENTATION = "19d71b25f6c29c5a9114d00064f624239bc864330381b4c90fe1145899eef05d"
ORDER = ((0, 1, 2), (1, 2, 0), (2, 0, 1))


def warm_job():
    ids = [1000 + i % 113 for i in range(65000)]
    b = dict(
        input_ids=ids,
        input_ids_sha256=digest(ids),
        prompt_sha256=digest(ids),
        native_head_tokens=12,
        mapped_context_tokens=len(ids) - 76,
        native_suffix_tokens=64,
        prompt_tokens=len(ids),
    )
    return _job("synthetic-kernel-warmup", b, dict(max_tokens=1, temperature=0, seed=42), item_id="warmup", messages=[])


def measure(args):
    bundle = json.loads(args.inputs.read_text())
    plan = bundle["plan"]
    check_plan(plan)
    jobs = [j for j in plan["items"] if j["declared_window"] == 65536]
    _require(
        plan["plan_sha256"] == PLAN
        and len(jobs) == 3
        and set(bundle) == {"plan", "windows", "freeze"}
        and bundle["windows"] == [65536],
        "expected exact original64K candidate",
    )
    mini, small = base.Client(args.mini_port), base.Client(args.small_port)
    for client, role in ((mini, "mini"), (small, "small")):
        _require(
            client.metadata["implementation_sha256"] == IMPLEMENTATION
            and client.metadata["identity"]["model_revision"] == MODEL_PINS[role]
            and client.metadata["settings"]["enable_prefix_caching"] is False
            and client.metadata["hostname"] == os.uname().nodename,
            "wrong service or prefix caching enabled",
        )
    mapper = selective.ResidentSelective(args.checkpoint, mini.metadata, small.metadata, args.device)
    _require(mapper.checkpoint_sha256 == CHECKPOINT, "wrong mapper")
    mapper.adapter_id = digest([POLICY, CHECKPOINT])
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    warm = warm_job()
    _require(
        all(warm["boundary"]["input_ids"][0] != j["boundary"]["input_ids"][0] for j in jobs),
        "warmup has a shared prompt prefix",
    )
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    dep = dict(
        mini=mini.metadata,
        small=small.metadata,
        policy=POLICY,
        adapter_id=mapper.adapter_id,
        implementation_sha256=IMPLEMENTATION,
        plan_sha256=PLAN,
        freeze_sha256=digest(bundle["freeze"]),
    )
    atomic_write(out / "deployment.json", dep)
    draws = [("warmup", warm)] + [
        (f"cycle{cycle}-position{pos}", jobs[idx])
        for cycle, indices in enumerate(ORDER)
        for pos, idx in enumerate(indices)
    ]
    records = []
    nonces = set()
    source_requests = set()
    target_requests = set()
    for label, job in draws:
        with (out / (label + ".intent.json")).open("x") as f:
            json.dump(dict(label=label, uid=job["uid"], original=job["boundary"]["input_ids_sha256"]), f)
        began = time.time_ns()
        r = selective.measure_one(
            job,
            "selective-transfer",
            mini,
            small,
            mapper,
            tokenizer,
            args.directory,
            prepare_job=select,
            parallel_head=True,
        )
        r.update(
            policy=POLICY,
            scope="warm-replica-cold-prompt-linked-v1",
            label=label,
            started_ns=began,
            deployment_sha256=digest([mini.metadata, small.metadata, CHECKPOINT, POLICY]),
        )
        atomic_write(out / (label + ".json"), r)
        _require(
            r["status"] == "ok" and r["client_ttft_ms"] > 0 and r["nonce"] not in nonces, "failed or reused request"
        )
        nonces.add(r["nonce"])
        proofs = r["capture"]["actual_qkv_proofs"]
        source_id = r["capture"]["artifact"]
        target_id = r["terminal"]["load_receipts"][0]["request_id"]
        _require(
            len(proofs) == 4
            and source_id not in source_requests
            and target_id not in target_requests
            and not r["native_head_amortized"],
            "fresh source, target and opening required",
        )
        source_requests.add(source_id)
        target_requests.add(target_id)
        if label != "warmup":
            want = bundle["freeze"][job["uid"]]
            expected = dict(
                bounded_donor_ids_sha256=want["donor"],
                bounded_donor_tokens=len(r["selective"]["donor_input_ids"]),
                forced_receiver_ids_sha256=want["receiver"],
                forced_native_evidence_spans=want["spans"],
            )
            verify_mapped_answer(receiver_proof_view(r, dep, timing=True), expected, mapper.adapter_id)
        records.append(
            dict(
                label=label,
                uid=job["uid"],
                client_ttft_ms=r["client_ttft_ms"],
                nonce=r["nonce"],
                original_input_ids_sha256=job["boundary"]["input_ids_sha256"],
                new_source_artifact=source_id,
                target_request_id=target_id,
            )
        )
    atomic_write(
        out / "summary.json",
        dict(
            complete=True,
            records=records,
            warmup_ms=records[0]["client_ttft_ms"],
            warmup_prompt_sha256=warm["boundary"]["input_ids_sha256"],
            requests_per_cycle=3,
            timed_total_ms=sum(r["client_ttft_ms"] for r in records[1:]),
            order=ORDER,
            independent_questions=3,
            measured_requests=9,
            quality_from_same_frozen_implementation=True,
        ),
    )


if __name__ == "__main__":
    base.main(service_class=linked.Service, measure_fn=measure, description=__doc__)
