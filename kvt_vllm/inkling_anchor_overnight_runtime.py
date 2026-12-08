"""One cold raw timing per window using the unchanged anchor-v2 selector."""

import json
import os
import time
from pathlib import Path

from tokenizers import Tokenizer

from kvt_vllm import inkling_compact_timing as base
from kvt_vllm import inkling_linked_anchor_runtime as anchor
from kvt_vllm import inkling_selective_timing as selective
from kvt_vllm.inkling_linked_anchors import POLICY, select
from kvt_vllm.inkling_pilot import check_plan
from kvt_vllm.inkling_selective_donor import lexical_evidence
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import _require
from scripts.inkling_confirmation_release import CHECKPOINT_SHA256
from scripts.inkling_lexical_route import route
from scripts.inkling_long_quality_inputs import MODEL_PINS

SCOPE = "anchor-v2-raw-512k-max-cold-timing-v1"
LENGTHS = (524288, 1048575)
SELECTOR_SHA = "f3f485d7a8a4f03099c6beeec56b4d6c1e27e708117278fc2652256b2582d0fe"


def implementation():
    return digest([anchor.implementation(), file_digest(Path(__file__)), POLICY, SCOPE])


class Service(anchor.Service):
    scope = SCOPE

    def implementation_digest(self):
        return implementation()


def selection(job, tokenizer, receipt):
    b = job["boundary"]
    head = b["native_head_tokens"]
    end = job["prefix_length"]
    started = time.perf_counter()
    lexical = lexical_evidence(b["input_ids"], head, end, tokenizer)
    decision = route(lexical["ranking"], lexical["ranges"], head, end)
    receipt.update(decision, full_original_cpu_routing_ms=1000 * (time.perf_counter() - started))
    # No claim that a forced intervention was selected by the service router.
    return select(job, tokenizer)


def measure(args):
    bundle = json.loads(args.inputs.read_text())
    plan = bundle["plan"]
    check_plan(plan)
    _require(
        args.length in LENGTHS
        and bundle["selector_sha256"] == SELECTOR_SHA
        and file_digest(Path(anchor.__file__).with_name("inkling_linked_anchors.py")) == SELECTOR_SHA,
        "wrong overnight selector/window",
    )
    [job] = [j for j in plan["items"] if j["declared_window"] == args.length]
    expected = bundle["freeze"][job["uid"]]
    _require(
        job["uid"] == f"realtext-0-{args.length}" and len(job["boundary"]["input_ids"]) == args.length,
        "changed exact raw sweep IDs",
    )
    mini, small = base.Client(args.mini_port), base.Client(args.small_port)
    for role, client, world in [("mini", mini, 4), ("small", small, 8)]:
        _require(
            client.metadata["hostname"] == os.uname().nodename
            and client.metadata["identity"]["model_revision"] == MODEL_PINS[role]
            and client.metadata["implementation_sha256"] == implementation()
            and client.metadata["identity"]["world"] == world,
            "wrong actual packed deployment",
        )
    _require(
        small.metadata["settings"]["max_model_len"] == 8192 and mini.metadata["settings"]["max_model_len"] == 2049,
        "wrong compact capacity",
    )
    mapper = selective.ResidentSelective(args.checkpoint, mini.metadata, small.metadata, args.device)
    _require(mapper.checkpoint_sha256 == CHECKPOINT_SHA256, "changed frozen ridge")
    mapper.adapter_id = digest([POLICY, mapper.checkpoint_sha256])
    tok = Tokenizer.from_file(str(args.tokenizer))
    tok.no_padding()
    tok.no_truncation()
    args.output.mkdir(parents=True, exist_ok=False)
    atomic_write(
        args.output / "deployment.json",
        dict(
            scope=SCOPE,
            policy=POLICY,
            mini=mini.metadata,
            small=small.metadata,
            mapper_sha256=mapper.adapter_id,
            checkpoint_sha256=mapper.checkpoint_sha256,
            implementation_sha256=implementation(),
            plan_sha256=plan["plan_sha256"],
            freeze_sha256=digest(bundle["freeze"]),
            no_quality_or_confirmation_claim=True,
            cold_first_request_included=True,
        ),
    )
    with (args.output / "request.intent.json").open("x") as stream:
        json.dump(
            dict(
                uid=job["uid"],
                original_input_ids_sha256=job["boundary"]["input_ids_sha256"],
                model_requests=dict(mini=1, native_head=1, receiver=1),
                automatic_retry=False,
            ),
            stream,
        )
    dispatch = {}
    result = selective.measure_one(
        job,
        "selective-transfer",
        mini,
        small,
        mapper,
        tok,
        args.directory,
        prepare_job=lambda j, t: selection(j, t, dispatch),
        parallel_head=True,
    )
    result.update(
        scope=SCOPE,
        policy=POLICY,
        original_router=dispatch,
        forced_intervention=dispatch.get("route") != "transfer",
        service_transfer=dispatch.get("route") == "transfer",
        raw_text_timing_only=True,
        no_quality_claim=True,
        deployment_sha256=digest([mini.metadata, small.metadata, CHECKPOINT_SHA256, POLICY]),
    )
    atomic_write(args.output / "request.json", result)
    _require(
        result["status"] == "ok"
        and result["selective"]["donor_input_ids_sha256"] == expected["donor"]
        and result["compact_input_ids_sha256"] == expected["receiver"]
        and result["memory"]["native_evidence_spans"] == expected["spans"],
        "actual forced/routed input differs",
    )
    _require(
        result["capture"]["source_prompt_tokens"] <= 1024
        and len(result["terminal"]["load_receipts"]) == 8
        and all(r["prefill_complete"] for r in result["terminal"]["load_receipts"]),
        "missing actual transfer proof",
    )
    atomic_write(
        args.output / "summary.json",
        dict(
            complete=True,
            n=1,
            uid=job["uid"],
            original_tokens=args.length,
            original_input_ids_sha256=job["boundary"]["input_ids_sha256"],
            policy=POLICY,
            scope=SCOPE,
            original_router=dispatch,
            forced_intervention=result["forced_intervention"],
            service_transfer=result["service_transfer"],
            client_ttft_ms=result["client_ttft_ms"],
            pure_engine_prefill_ms=result.get("pure_engine_prefill_ms"),
            timing_scope="cold includes full-original routing/selection, real bounded donor, fresh native head, mapping/copies, receiver first token",
            no_quality_or_confirmation_claim=True,
            full_native_control_is_separate_stock_compiled=True,
        ),
    )


if __name__ == "__main__":
    base.main(service_class=Service, measure_fn=measure, description=__doc__)
