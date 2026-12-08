"""Cold transfer, full answers and matched evidence ablation on three frozen 64K inputs."""

import json
import os
import time
import uuid
from functools import partial
from pathlib import Path

from tokenizers import Tokenizer

from kvt_vllm import inkling_compact_timing as base
from kvt_vllm import inkling_lexical_parallel_timing as packed
from kvt_vllm import inkling_long_quality_runtime as long
from kvt_vllm import inkling_selective_timing as selective
from kvt_vllm.inkling_linked_evidence import POLICY, select
from kvt_vllm.inkling_pilot import check_plan
from kvt_vllm.inkling_selective_donor import lexical_evidence
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import _require
from scripts.inkling_lexical_route import route
from scripts.inkling_long_quality_inputs import CHECKPOINT, MODEL_PINS
from scripts.inkling_long_quality_score import PLAN

SCOPE = "linked-evidence-64k-repair-screen-v1"


def implementation():
    return digest(
        [
            packed.implementation(),
            long.implementation(),
            file_digest(Path(__file__)),
            file_digest(Path(__file__).with_name("inkling_linked_evidence.py")),
            POLICY,
        ]
    )


def routed_selection(job, tokenizer, receipt):
    """Dispatch against the original full input before building linked memory."""
    b = job["boundary"]
    head, end = b["native_head_tokens"], job["prefix_length"]
    start = time.perf_counter()
    lexical = lexical_evidence(b["input_ids"], head, end, tokenizer)
    decision = route(lexical["ranking"], lexical["ranges"], head, end)
    receipt.update(
        route=decision["route"],
        reason=decision["reason"],
        full_original_cpu_routing_ms=1000 * (time.perf_counter() - start),
    )
    _require(decision["route"] == "transfer", "fixed lexical service routes this question to native")
    return select(job, tokenizer)


class Service(long.Service, packed.Service):
    scope = SCOPE

    def implementation_digest(self):
        return implementation()


def measure(args):
    bundle = json.loads(args.inputs.read_text())
    scope = SCOPE if args.length == 65536 else "linked-evidence-long6-v1"
    _require(
        set(bundle) == {"plan", "freeze", "windows"}
        and bundle["windows"] == [args.length]
        and args.length in (65536, 131072, 262144),
        "unexpected candidate bundle",
    )
    plan = bundle["plan"]
    check_plan(plan)
    jobs = [job for job in plan["items"] if job["declared_window"] == args.length]
    _require(
        plan["plan_sha256"] == PLAN and len(jobs) == 3 and {j["uid"] for j in jobs} == set(bundle["freeze"]),
        "population or original prompt changed",
    )
    mini, small = base.Client(args.mini_port), base.Client(args.small_port)
    for role, client in [("mini", mini), ("small", small)]:
        _require(
            client.metadata["hostname"] == os.uname().nodename
            and client.metadata["identity"]["model_revision"] == MODEL_PINS[role]
            and client.metadata["implementation_sha256"] == implementation(),
            "wrong serving deployment",
        )
    mapper = selective.ResidentSelective(args.checkpoint, mini.metadata, small.metadata, args.device)
    _require(mapper.checkpoint_sha256 == CHECKPOINT, "wrong mapper")
    mapper.adapter_id = digest([POLICY, mapper.checkpoint_sha256])
    tok = Tokenizer.from_file(str(args.tokenizer))
    tok.no_padding()
    tok.no_truncation()
    args.output.mkdir(parents=True, exist_ok=False)
    atomic_write(
        args.output / "deployment.json",
        dict(
            mini=mini.metadata,
            small=small.metadata,
            mapper_sha256=CHECKPOINT,
            checkpoint_sha256=CHECKPOINT,
            adapter_id=mapper.adapter_id,
            plan_sha256=plan["plan_sha256"],
            implementation_sha256=implementation(),
            policy=POLICY,
            scope=scope,
            freeze_sha256=digest(bundle["freeze"]),
        ),
    )
    records = []
    for job in jobs:
        uid = job["uid"]
        expected = bundle["freeze"][uid]
        original_sha = job["boundary"]["input_ids_sha256"]
        for arm in ("timing", "mapped", "evidence_only"):
            stem = digest([uid, arm])
            with (args.output / (stem + ".intent.json")).open("x") as handle:
                json.dump(dict(uid=uid, arm=arm, original_input_ids_sha256=original_sha), handle)
            if arm == "evidence_only":
                actual = select(job, tok)
                ids = actual["replay"]["compressed_input_ids"]
                _require(digest(ids) == expected["control"], "evidence ablation changed")
                terminal = small.call("/answer", dict(nonce=uuid.uuid4().hex, input_ids=ids, job=job))
                _require(terminal["actual_input_ids"] == ids and not terminal["load_receipts"], "unexpected ablation")
                result = dict(
                    status="ok",
                    uid=uid,
                    original_input_ids_sha256=original_sha,
                    actual_target_input_ids=ids,
                    terminal=terminal,
                    client_ttft_ms=None,
                )
            else:
                receiver = small if arm == "timing" else long.AnswerClient(small, job)
                dispatch = {}
                prepare = select if args.length == 65536 else partial(routed_selection, receipt=dispatch)
                result = selective.measure_one(
                    job,
                    "selective-transfer",
                    mini,
                    receiver,
                    mapper,
                    tok,
                    args.directory,
                    prepare_job=prepare,
                    parallel_head=True,
                )
                _require(
                    result["status"] == "ok"
                    and result["selective"]["donor_input_ids_sha256"] == expected["donor"]
                    and result["compact_input_ids_sha256"] == expected["receiver"]
                    and result["memory"]["native_evidence_spans"] == expected["spans"],
                    "changed physical candidate inputs",
                )
                if dispatch:
                    result["original_router"] = dispatch
                if arm == "mapped":
                    result = long.answer_record(result, scope=scope)
            result.update(
                arm=arm,
                policy=POLICY,
                scope=scope,
                deployment_sha256=digest([mini.metadata, small.metadata, CHECKPOINT, POLICY]),
            )
            name = stem + ".json"
            atomic_write(args.output / name, result)
            records.append(dict(uid=uid, arm=arm, file=name))
    atomic_write(
        args.output / "summary.json",
        dict(records=records, plan_sha256=plan["plan_sha256"], policy=POLICY, scope=scope, complete=True),
    )


if __name__ == "__main__":
    base.main(service_class=Service, measure_fn=measure, description=__doc__)
