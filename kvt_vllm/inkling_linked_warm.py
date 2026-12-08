"""Measure a warm replica serving cold prompts; never reuse a prompt cache."""

import json
import os
import time
from functools import partial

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
LONG_IMPLEMENTATION = "acb9d9275f343f94a8ff850e6ca802d29a810f0870f9d69ab42254dd5f7c7b0e"
LONG_ORDER = ((0, 1, 2, 3, 4, 5), (3, 2, 5, 4, 1, 0), (4, 5, 0, 1, 2, 3))


def protocol(bundle, length):
    plan = bundle["plan"]
    check_plan(plan)
    long = length == 262144
    windows = [131072, 262144] if long else [65536]
    _require(
        length in (65536, 262144)
        and plan["plan_sha256"] == PLAN
        and set(bundle) == {"plan", "windows", "freeze"}
        and bundle["windows"] == windows,
        "unexpected frozen warm protocol",
    )
    if long:
        indexed = {(j["declared_window"], j["source_task"]): j for j in plan["items"]}
        jobs = [indexed[window, family] for family in ("niah_single_1", "vt", "fwe") for window in windows]
    else:
        jobs = [j for j in plan["items"] if j["declared_window"] == 65536]
    _require(
        len(jobs) == (6 if long else 3) and {j["uid"] for j in jobs} == set(bundle["freeze"]),
        "warm benchmark population differs",
    )
    return jobs, LONG_ORDER if long else ORDER, LONG_IMPLEMENTATION if long else IMPLEMENTATION


def fresh_native_requests(record, seen):
    head = record["native_head_capture"]
    groups = {
        "source": (record["capture"]["rank_receipts"], 4),
        "head": (head["rank_receipts"], 8),
        "target": (record["terminal"]["load_receipts"], 8),
    }
    keys = {}
    for role, (rows, count) in groups.items():
        ids = {r["request_id"] for r in rows}
        _require(
            sorted(r["rank"] for r in rows) == list(range(count)) and len(ids) == 1,
            "physical ranks disagree about native request",
        )
        native_id = next(iter(ids))
        _require(
            isinstance(native_id, str) and native_id and native_id not in seen[role],
            "native request reused across cold probes",
        )
        keys[role] = native_id
    _require(
        keys["head"] != keys["target"] and keys["head"] not in seen["target"] and keys["target"] not in seen["head"],
        "native head reused as receiver request",
    )
    audits = head["audits"]
    _require(
        sorted(a["rank"] for a in audits) == list(range(8))
        and all(a["request_id"] == keys["head"] and a["all_states_bitwise_equal"] for a in audits),
        "missing same-forward native opening parity proofs",
    )
    for role, native_id in keys.items():
        seen[role].add(native_id)
    return keys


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
    jobs, order, implementation = protocol(bundle, args.length)
    is_long = args.length == 262144
    _require(linked.implementation() == implementation, "measurement source differs from pinned service")
    mini, small = base.Client(args.mini_port), base.Client(args.small_port)
    for client, role in ((mini, "mini"), (small, "small")):
        _require(
            client.metadata["implementation_sha256"] == implementation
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
        implementation_sha256=implementation,
        plan_sha256=PLAN,
        freeze_sha256=digest(bundle["freeze"]),
    )
    atomic_write(out / "deployment.json", dep)
    draws = [("warmup", warm)] + [
        (f"cycle{cycle}-position{pos}", jobs[idx])
        for cycle, indices in enumerate(order)
        for pos, idx in enumerate(indices)
    ]
    records = []
    nonces = set()
    source_requests = set()
    target_requests = set()
    head_requests = set()
    native_requests = {role: set() for role in ("source", "head", "target")}
    for label, job in draws:
        with (out / (label + ".intent.json")).open("x") as f:
            json.dump(dict(label=label, uid=job["uid"], original=job["boundary"]["input_ids_sha256"]), f)
        began = time.time_ns()
        dispatch = {}
        selection = partial(linked.routed_selection, receipt=dispatch) if is_long and label != "warmup" else select
        r = selective.measure_one(
            job,
            "selective-transfer",
            mini,
            small,
            mapper,
            tokenizer,
            args.directory,
            prepare_job=selection,
            parallel_head=True,
        )
        if is_long and label != "warmup":
            _require(
                dispatch.get("route") == "transfer" and dispatch["full_original_cpu_routing_ms"] >= 0,
                "missing charged original dispatch",
            )
            r["original_router"] = dispatch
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
        if is_long:
            fresh_native_requests(r, native_requests)
            head = r["native_head_capture"]
            _require(
                head["artifact"] not in head_requests and head["native_head_tokens"] == 12 and not head["reused"],
                "native opening reused across probes",
            )
            head_requests.add(head["artifact"])
        if label != "warmup" or is_long:
            if label == "warmup":
                actual = select(job, tokenizer)
                want = dict(
                    donor=digest(actual["selective"]["donor_input_ids"]),
                    receiver=digest(actual["boundary"]["input_ids"]),
                    spans=actual["memory"]["native_evidence_spans"],
                )
            else:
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
            requests_per_cycle=len(jobs),
            timed_total_ms=sum(r["client_ttft_ms"] for r in records[1:]),
            order=order,
            independent_questions=len(jobs),
            measured_requests=len(jobs) * len(order),
            quality_from_same_frozen_implementation=True,
        ),
    )


if __name__ == "__main__":
    base.main(service_class=linked.Service, measure_fn=measure, description=__doc__)
