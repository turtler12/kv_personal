"""Forced linked intervention on unchanged natural LongBench inputs; zero routed transfer coverage."""

import json
import os
import uuid
from pathlib import Path

from tokenizers import Tokenizer

from kvt_vllm import inkling_compact_timing as base
from kvt_vllm import inkling_lexical_parallel_timing as packed
from kvt_vllm import inkling_long_quality_runtime as long
from kvt_vllm import inkling_selective_timing as selective
from kvt_vllm.inkling_linked_evidence import POLICY, select
from kvt_vllm.inkling_natural_quality_runtime import validate_bundle as validate_natural
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import _require
from scripts.inkling_long_quality_inputs import CHECKPOINT, MODEL_PINS

SCOPE = "natural-linked-forced-long4-v1"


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


class Service(long.Service, packed.Service):
    scope = SCOPE

    def implementation_digest(self):
        return implementation()


def measure(
    args,
    *,
    windows=(131072, 262144),
    scope=SCOPE,
    identity=None,
    requests=None,
    extra_bundle_keys=(),
    selector=None,
    policy=None,
    bundle_validator=None,
    mapper_factory=None,
):
    selector = selector or select
    policy = policy or POLICY
    identity = identity or implementation
    bundle = json.loads(args.inputs.read_text())
    _require(
        set(bundle) == {"natural", "freeze", "windows", *extra_bundle_keys}
        and bundle["windows"] == list(windows)
        and args.length in bundle["windows"],
        "foreign natural linked bundle",
    )
    jobs, _ = (bundle_validator or validate_natural)(bundle["natural"], args.length)
    plan = bundle["natural"]["plan"]
    _require(
        len(bundle["freeze"]) == 2 * len(windows) and all(j["uid"] in bundle["freeze"] for j in jobs),
        "missing natural linked freeze",
    )
    mini, small = base.Client(args.mini_port), base.Client(args.small_port)
    for role, client in [("mini", mini), ("small", small)]:
        _require(
            client.metadata["hostname"] == os.uname().nodename
            and client.metadata["identity"]["model_revision"] == MODEL_PINS[role]
            and client.metadata["implementation_sha256"] == identity(),
            "wrong serving deployment",
        )
    mapper = (mapper_factory or selective.ResidentSelective)(
        args.checkpoint, mini.metadata, small.metadata, args.device
    )
    _require(mapper.checkpoint_sha256 == CHECKPOINT, "wrong mapper")
    mapper.adapter_id = digest([policy, mapper.checkpoint_sha256])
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
            implementation_sha256=identity(),
            policy=policy,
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
            if requests is not None and (uid, arm) not in requests:
                continue
            stem = digest([uid, arm])
            with (args.output / (stem + ".intent.json")).open("x") as handle:
                json.dump(dict(uid=uid, arm=arm, original_input_ids_sha256=original_sha), handle)
            if arm == "evidence_only":
                actual = selector(job, tok)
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
                result = selective.measure_one(
                    job,
                    "selective-transfer",
                    mini,
                    receiver,
                    mapper,
                    tok,
                    args.directory,
                    prepare_job=selector,
                    parallel_head=True,
                )
                _require(
                    result["status"] == "ok"
                    and result["selective"]["donor_input_ids_sha256"] == expected["donor"]
                    and result["compact_input_ids_sha256"] == expected["receiver"]
                    and result["memory"]["native_evidence_spans"] == expected["spans"],
                    "changed physical candidate inputs",
                )
                if arm == "mapped":
                    result = long.answer_record(result, scope=scope)
            result.update(
                arm=arm,
                original_route="native",
                forced_intervention=True,
                qualifies_router_policy=False,
                policy=policy,
                scope=scope,
                deployment_sha256=digest([mini.metadata, small.metadata, CHECKPOINT, policy]),
            )
            name = stem + ".json"
            atomic_write(args.output / name, result)
            records.append(dict(uid=uid, arm=arm, file=name))
    atomic_write(
        args.output / "summary.json",
        dict(
            records=records,
            plan_sha256=plan["plan_sha256"],
            policy=policy,
            scope=scope,
            complete=True,
            service_transfer_n=0,
            forced_intervention_n=2,
            confirmation_release_authority=False,
        ),
    )


if __name__ == "__main__":
    base.main(service_class=Service, measure_fn=measure, description=__doc__)
