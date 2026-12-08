"""Question-bearing long diagnostics: separate full answers and streamed TTFT.

Only the frozen lexical router qualifies as the service policy. Forced bounded
transfer is a separate diagnostic when routing selects native. References are
never accepted by this runtime; scoring occurs after all requests finish.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path

from kvt_vllm import inkling_compact_timing as base
from kvt_vllm import inkling_lexical_panel_timing as lexical
from kvt_vllm import inkling_selective_timing as selective
from kvt_vllm.inkling_pilot import check_plan
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import _require
from scripts.inkling_long_quality_inputs import CHECKPOINT, MODEL_PINS, TASKS, WINDOWS, specification

SCOPE = "question-bearing-generated-ruler-long9-lexical-v1"


def implementation():
    return digest([lexical.implementation(), file_digest(Path(__file__))])


def validate_bundle(bundle, length):
    _require(set(bundle) == {"plan", "routes", "index"}, "runtime bundle must exclude references")
    plan, frozen, index = (bundle[k] for k in ("plan", "routes", "index"))
    check_plan(plan)
    _require(index["specification"] == specification(), "generation specification differs")
    _require(length in WINDOWS and len(plan["items"]) == 9, "invalid frozen population")
    _require(index["plan_sha256"] == frozen["original_plan_sha256"] == plan["plan_sha256"], "plan binding differs")
    _require(
        frozen["routing_policy"] == lexical.POLICY and frozen["checkpoint_sha256"] == CHECKPOINT,
        "wrong policy or trained weights",
    )
    _require(
        digest({k: v for k, v in frozen.items() if k != "route_freeze_sha256"})
        == frozen["route_freeze_sha256"]
        == index["route_freeze_sha256"],
        "route freeze differs",
    )
    jobs = [j for j in plan["items"] if j["declared_window"] == length]
    _require(len(jobs) == 3 and {j["source_task"] for j in jobs} == set(TASKS), "incomplete task mix")
    for j in plan["items"]:
        _require(j["generation"] == {"temperature": 0, "seed": 42, "max_tokens": 128}, "answer budget differs")
        _require(
            frozen["routes"][j["uid"]]["original_input_ids_sha256"] == digest(j["boundary"]["input_ids"]),
            "frozen original IDs differ",
        )
    return jobs, frozen


class Service(selective.Service):
    scope = SCOPE
    answer_budget = 128

    def implementation_digest(self):
        return implementation()

    def request(self, route, body, emit):
        if route != "/answer":
            return super().request(route, body, emit)
        _require(body["deployment_sha256"] == self.metadata["deployment_sha256"], "deployment changed")
        nonce, ids, job = body["nonce"], body["input_ids"], body["job"]
        _require(len(nonce) == 32 and all(c in "0123456789abcdef" for c in nonce), "invalid nonce")
        _require(
            isinstance(ids, list)
            and all(type(t) is int and t >= 0 for t in ids)
            and 1 < len(ids)
            and len(ids) + self.answer_budget <= self.maximum,
            "answer exceeds actual engine capacity",
        )
        _require(
            job["generation"] == {"temperature": 0, "seed": 42, "max_tokens": self.answer_budget}, "generation differs"
        )
        _require(not any(k in job for k in ("references", "answers", "gold")), "reference leakage")
        # This endpoint is deliberately blocking and never emits a first-token event.
        self.clocks.pop(nonce, None)
        artifact, prefix = body.get("artifact"), body.get("prefix_length", 0)
        ranks = transfer = None
        if artifact:
            _require(self.role == "small" and 0 < prefix < len(ids), "invalid transferred answer")
            ranks = self.verify_target(artifact, prefix, ids)
            transfer = dict(inkling_action="load", inkling_artifact=artifact, inkling_prefix_length=prefix)
        else:
            _require(prefix == 0, "unbacked transferred prefix")
        began, started_ns = time.perf_counter(), time.time_ns()
        result = base.pilot.native_generate(self.llm, ids, job["generation"], transfer=transfer)
        _require(0 < len(result.outputs[0].token_ids) <= self.answer_budget, "missing/over-budget native answer")
        loaded = []
        actual = dict(job, boundary=dict(job["boundary"], input_ids=ids, input_ids_sha256=digest(ids)))
        if artifact:
            request_id = base.pilot.loaded_request_id(result, artifact, prefix, len(ids))
            loaded = base.pilot.verify_loaded(
                self.root,
                artifact,
                ranks,
                dict(boundary=dict(input_ids=ids), prefix_length=prefix),
                request_id,
                started_ns,
            )
        parsed = base.pilot.parsed_quality(self.llm, actual, result.outputs[0], self.info["identity"]["model_revision"])
        return dict(
            token_ids=list(result.outputs[0].token_ids),
            response=parsed,
            request_id=result.request_id,
            actual_input_ids=ids,
            actual_input_ids_sha256=digest(ids),
            load_receipts=loaded,
            elapsed_generation_ms=1000 * (time.perf_counter() - began),
            client_ttft_ms=None,
            identity=self.info["identity"],
            deployment_sha256=self.metadata["deployment_sha256"],
            prefill_timing=dict(prefill_to_logits_ms=None, basis="full-answer request; not a timing sample"),
        )


class AnswerClient:
    """Reuse identical donor/map execution, replacing only the receiver endpoint."""

    def __init__(self, client, job):
        self.client, self.job, self.metadata = client, job, client.metadata

    def call(self, route, body):
        return self.client.call(route, body)

    def generate(self, body, on_complete):
        result = self.client.call("/answer", dict(body, job=self.job))
        on_complete(result["token_ids"])
        return result


def answer_record(record, *, scope=SCOPE):
    # The shared orchestrator's callback runs at completion for AnswerClient.
    # Remove every misleading first-token field before persisting any record.
    record = dict(record)
    for key in (
        "client_ttft_ms",
        "receiver_suffix_to_first_token_ms",
        "prefill_to_logits_ms",
        "pure_engine_prefill_ms",
    ):
        record.pop(key, None)
    record.update(
        scope=scope,
        measurement_kind="full_answer_separate_from_timing",
        client_ttft_ms=None,
        answer_end_to_end_ms=record["request_through_receipt_ms"],
    )
    return record


def verify_route(record, frozen):
    expected = frozen["routes"][record["uid"]]
    _require(
        record["status"] == "ok" and record["original_input_ids_sha256"] == expected["original_input_ids_sha256"],
        "failed or foreign request",
    )
    if record["arm"] == "routed":
        _require(record["route"]["route"] == expected["route"], "CPU route changed")
    if "capture" in record:
        _require(
            record["selective"]["donor_input_ids_sha256"] == expected["bounded_donor_ids_sha256"]
            and record["compact_input_ids_sha256"] == expected["forced_receiver_ids_sha256"]
            and record["memory"]["native_evidence_spans"] == expected["forced_native_evidence_spans"],
            "bounded geometry changed",
        )
        _require(
            0 < record["capture"]["source_prompt_tokens"] <= 2048
            and sorted(r["rank"] for r in record["terminal"]["load_receipts"]) == list(range(8)),
            "missing actual donor/target proof",
        )


def standalone(args, bundle, jobs, role, *, scope=SCOPE, identity=implementation):
    client = base.Client(args.mini_port if role == "mini" else args.small_port)
    _require(
        client.metadata["implementation_sha256"] == identity() and not args.output.exists(),
        "wrong or repeated standalone",
    )
    _require(
        client.metadata["role"] == role and client.metadata["identity"]["model_revision"] == MODEL_PINS[role],
        "wrong reference model",
    )
    args.output.mkdir(parents=True)
    atomic_write(
        args.output / "deployment.json",
        dict(
            scope=scope,
            deployment=client.metadata,
            plan_sha256=bundle["plan"]["plan_sha256"],
            standalone=True,
            batch_size=1,
        ),
    )
    records = []
    for job in jobs:
        uid = job["uid"]
        for phase in ["timing", "answer"] if role == "small" else ["answer"]:
            nonce = uuid.uuid4().hex
            name = digest([uid, phase, "standalone-" + role])
            with (args.output / (name + ".intent.json")).open("x") as f:
                json.dump(dict(uid=uid, phase=phase, role=role), f)
            body = dict(nonce=nonce, input_ids=job["boundary"]["input_ids"])
            began = time.perf_counter()
            if phase == "answer":
                terminal = client.call("/answer", dict(body, job=job))
                receipt = dict(client_ttft_ms=None, answer_end_to_end_ms=1000 * (time.perf_counter() - began))
            else:
                client.call("/begin", dict(nonce=nonce))
                receipt = {}

                def first(tokens, receipt=receipt, began=began):
                    receipt.update(client_ttft_ms=1000 * (time.perf_counter() - began), token_ids=tokens)

                terminal = client.generate(body, first)
                _require(receipt["token_ids"] == terminal["token_ids"], "native stream mismatch")
                receipt["prefill_to_logits_ms"] = terminal["prefill_timing"]["prefill_to_logits_ms"]
            receipt.update(
                uid=uid,
                source_task=job["source_task"],
                scope=scope,
                arm="native_" + role,
                measurement_kind=phase,
                standalone=True,
                standalone_mode="eager native API",
                deployment_sha256=client.metadata["deployment_sha256"],
                identity=client.metadata["identity"],
                nonce=nonce,
                status="ok",
                terminal=terminal,
                original_input_ids_sha256=job["boundary"]["input_ids_sha256"],
                actual_input_ids=job["boundary"]["input_ids"],
                full_original_input=True,
                full_native_reference_never_used_as_donor=True,
                generation=dict(job["generation"]),
            )
            atomic_write(args.output / (name + ".json"), receipt)
            records.append(dict(uid=uid, phase=phase, file=name + ".json"))
    atomic_write(
        args.output / "summary.json",
        dict(
            scope=scope,
            role=role,
            standalone=True,
            declared_window=args.length,
            records=records,
            complete_answers=len(jobs),
            complete_timing_controls=len(jobs) if role == "small" else 0,
            plan_sha256=bundle["plan"]["plan_sha256"],
        ),
    )


def measure(args, *, bundle_validator=validate_bundle, scope=SCOPE, identity=implementation):
    from tokenizers import Tokenizer

    bundle = json.loads(args.inputs.read_text())
    jobs, frozen = bundle_validator(bundle, args.length)
    phase = os.environ.get("INKLING_LONG_PHASE", "paired")
    if phase in {"native-mini", "native-small"}:
        return standalone(args, bundle, jobs, phase.removeprefix("native-"), scope=scope, identity=identity)
    _require(phase == "paired", "invalid long phase")
    mini, small = base.Client(args.mini_port), base.Client(args.small_port)
    _require(mini.metadata["hostname"] == small.metadata["hostname"] == os.uname().nodename, "not same host")
    _require(all(c.metadata["implementation_sha256"] == identity() for c in (mini, small)), "code differs")
    _require(
        all(
            c.metadata["identity"]["model_revision"] == MODEL_PINS[role]
            for c, role in [(mini, "mini"), (small, "small")]
        ),
        "actual model revision differs",
    )
    _require(
        mini.metadata["settings"]["max_model_len"] == 2049 and not args.output.exists(), "wrong donor/repeated output"
    )
    args.output.mkdir(parents=True)
    mapper = selective.ResidentSelective(args.checkpoint, mini.metadata, small.metadata, args.device)
    _require(mapper.checkpoint_sha256 == CHECKPOINT, "wrong frozen ridge")
    tok = Tokenizer.from_file(str(args.tokenizer))
    tok.no_padding()
    tok.no_truncation()
    atomic_write(
        args.output / "deployment.json",
        dict(
            scope=scope,
            mini=mini.metadata,
            small=small.metadata,
            plan_sha256=bundle["plan"]["plan_sha256"],
            route_freeze_sha256=frozen["route_freeze_sha256"],
            mapper_sha256=CHECKPOINT,
            implementation_sha256=identity(),
            batch_size=1,
            native_control_scope="co-resident Small; standalone optimized Small recorded separately",
        ),
    )
    pairs, answers = [], []
    for i, job in enumerate(jobs):
        uid = job["uid"]
        rows = {}
        for phase in ("timing", "answer"):
            arms = (
                (("native-small", "routed") if i % 2 == 0 else ("routed", "native-small"))
                if phase == "timing"
                else ("routed",)
            )
            for arm in arms:
                name = digest([uid, phase, arm])
                with (args.output / (name + ".intent.json")).open("x") as f:
                    json.dump(dict(uid=uid, phase=phase, arm=arm), f)
                receiver = small if phase == "timing" else AnswerClient(small, job)
                r = lexical.run_request(job, arm, mini, receiver, mapper, tok, args.directory)
                r.update(scope=scope, measurement_kind="streamed_first_token", source_task=job["source_task"])
                if phase == "answer":
                    r = answer_record(r, scope=scope)
                atomic_write(args.output / (name + ".json"), r)
                verify_route(r, frozen)
                rows[phase, arm] = r
            if rows[phase, "routed"]["route"]["route"] == "native":
                arm = "forced-bounded-diagnostic"
                name = digest([uid, phase, arm])
                with (args.output / (name + ".intent.json")).open("x") as f:
                    json.dump(dict(uid=uid, phase=phase, arm=arm), f)
                receiver = small if phase == "timing" else AnswerClient(small, job)
                r = selective.measure_one(job, "selective-transfer", mini, receiver, mapper, tok, args.directory)
                if phase == "answer":
                    r = answer_record(r, scope=scope)
                r.update(scope=scope, arm=arm, source_task=job["source_task"], qualifies_router_policy=False)
                atomic_write(args.output / (name + ".json"), r)
                verify_route(r, frozen)
            else:
                atomic_write(
                    args.output / (digest([uid, phase, "forced-bounded-diagnostic"]) + ".json"),
                    dict(
                        uid=uid,
                        reused_routed_record=digest([uid, phase, "routed"]) + ".json",
                        new_model_requests=0,
                        qualifies_router_policy=False,
                    ),
                )
        n, r = (rows["timing", arm] for arm in ("native-small", "routed"))
        pairs.append(
            dict(
                uid=uid,
                task=job["source_task"],
                original_input_ids_sha256=job["boundary"]["input_ids_sha256"],
                actual_prompt_tokens=len(job["boundary"]["input_ids"]),
                route=r["route"]["route"],
                native_client_ttft_ms=n["client_ttft_ms"],
                routed_client_ttft_ms=r["client_ttft_ms"],
                native_prefill_to_logits_ms=n["prefill_to_logits_ms"],
                routed_prefill_to_logits_ms=r["prefill_to_logits_ms"],
                native_record=digest([uid, "timing", "native-small"]) + ".json",
                routed_record=digest([uid, "timing", "routed"]) + ".json",
                forced_diagnostic_record=digest([uid, "timing", "forced-bounded-diagnostic"]) + ".json",
            )
        )
        answers.append(
            dict(
                uid=uid,
                native_small="../../../standalone/"
                + str(args.length)
                + "/small/measurements/"
                + digest([uid, "answer", "standalone-small"])
                + ".json",
                routed=digest([uid, "answer", "routed"]) + ".json",
                forced_diagnostic=digest([uid, "answer", "forced-bounded-diagnostic"]) + ".json",
            )
        )
    atomic_write(
        args.output / "summary.json",
        dict(
            scope=scope,
            declared_window=args.length,
            complete_pairs=len(jobs),
            plan_sha256=bundle["plan"]["plan_sha256"],
            route_freeze_sha256=frozen["route_freeze_sha256"],
            pairs=pairs,
            answers=answers,
            native_mini_answers="separate standalone phase",
            quality_is_separate_from_timing=True,
            forced_diagnostic_qualifies_router=False,
            ratio_of_total_elapsed=sum(p["native_client_ttft_ms"] for p in pairs)
            / sum(p["routed_client_ttft_ms"] for p in pairs),
        ),
    )


if __name__ == "__main__":
    base.main(service_class=Service, measure_fn=measure, description=__doc__)
