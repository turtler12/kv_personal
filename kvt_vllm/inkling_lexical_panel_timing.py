"""Cold native Small and CPU-routed bounded transfer on all 64 real development prompts."""

import json
import os
import time
import uuid
from pathlib import Path
from statistics import median

from kvt_vllm import inkling_compact_timing as base
from kvt_vllm import inkling_selective_timing as selective
from kvt_vllm.inkling_pilot import check_plan
from kvt_vllm.inkling_selective_donor import lexical_evidence, selected_job
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from scripts.inkling_lexical_route import POLICY, route

SCOPE = "lexical-concentration-dev64-cold-ttft-v1"
FROZEN = "4f8fe72bb9dc97e07c44c385d94244146dee92ec09616ccfeab044a1e9322263"


def implementation():
    from scripts import inkling_lexical_route

    return digest(
        [selective.implementation_sha(), file_digest(Path(__file__)), file_digest(Path(inkling_lexical_route.__file__))]
    )


class Service(selective.Service):
    scope = SCOPE

    def implementation_digest(self):
        return implementation()


def run_request(
    j,
    arm,
    mini,
    small,
    mapper,
    tokenizer,
    directory,
    *,
    clock=time.perf_counter,
    measure=selective.measure_one,
    prepare_job=None,
):
    start = clock()
    nonce = uuid.uuid4().hex
    small.call("/begin", dict(nonce=nonce))
    dispatch_start = clock()
    b = j["boundary"]
    h, end = b["native_head_tokens"], j["prefix_length"]
    decision = dict(route="control", reason="native-control")
    selection = None
    if arm == "routed":
        if end - h < POLICY["min_context"]:
            decision = route([], [], h, end)
        else:
            selection = lexical_evidence(b["input_ids"], h, end, tokenizer)
            decision = route(selection["ranking"], selection["ranges"], h, end)
    elif arm != "native-small":
        raise ValueError("unknown treatment")
    charged_ms = 1000 * (clock() - dispatch_start)
    # Both native fallback and transfer retain the one client clock that began
    # before lexical ranking. Reuse the actual ranking for donor construction.
    first = True

    def first_clock():
        nonlocal first
        if first:
            first = False
            return start
        return clock()

    transferred = decision["route"] == "transfer"
    r = measure(
        j,
        "selective-transfer" if transferred else "native-small",
        mini,
        small,
        mapper,
        tokenizer,
        directory,
        clock=first_clock,
        begun_nonce=nonce,
        prepare_job=prepare_job or (lambda job, tok: selected_job(job, tok, selection)),
    )
    r.update(arm=arm, scope=SCOPE, route=decision, lexical_routing_ms=charged_ms)
    if r["status"] == "ok":
        r["actual_donor_tokens"] = r["capture"]["source_prompt_tokens"] if transferred else 0
        if transferred:
            assert len(r["terminal"]["load_receipts"]) == 8 and 0 < r["actual_donor_tokens"] <= 2048
        else:
            assert "capture" not in r
    return r


def summarize(pairs):
    def stats(v):
        n = sum(p["native_ms"] for p in v)
        r = sum(p["routed_ms"] for p in v)
        return dict(
            n=len(v),
            input_tokens=sum(p["tokens"] for p in v),
            native_ms=n,
            routed_ms=r,
            ratio_of_total_elapsed=n / r if r else None,
            median_paired_speedup=median(p["native_ms"] / p["routed_ms"] for p in v) if v else None,
        )

    return dict(
        overall=stats(pairs),
        by_route={name: stats([p for p in pairs if p["route"] == name]) for name in ("transfer", "native")},
        by_length={
            str(upper): stats([p for p in pairs if lower <= p["tokens"] < upper])
            for lower, upper in [(0, 1024), (1024, 4096), (4096, 8192), (8192, 16384), (16384, 32768)]
        },
    )


def measure(
    args,
    *,
    measurement=selective.measure_one,
    scope=SCOPE,
    identity=implementation,
    prepare_job=None,
    donor_policy=None,
    expected_selections=None,
    canonical_plan_sha=None,
):
    from tokenizers import Tokenizer

    # The input bundle contains only the frozen original plan and precomputed
    # routes for verification. Decisions during timing use original tokens.
    bundle = json.loads(args.inputs.read_text())
    plan = bundle["plan"]
    check_plan(plan)
    routes = bundle["frozen_file"].encode()
    import hashlib

    assert hashlib.sha256(routes).hexdigest() == FROZEN
    frozen = json.loads(routes)
    plan_sha = canonical_plan_sha or plan["plan_sha256"]
    assert len(plan["items"]) == 64 and plan_sha == frozen["original_plan_sha256"]
    if canonical_plan_sha is not None:
        assert (
            plan["source_plan_sha256"] == canonical_plan_sha
            and plan["reference_data_excluded"]
            and "quality" not in plan
        )
    assert frozen["policy"] == POLICY and not args.output.exists()
    mini, small = base.Client(args.mini_port), base.Client(args.small_port)
    assert mini.metadata["hostname"] == small.metadata["hostname"] == os.uname().nodename
    assert all(
        c.metadata["implementation_sha256"] == identity() and c.metadata["directory"] == str(args.directory)
        for c in [mini, small]
    )
    assert max(len(j["boundary"]["input_ids"]) for j in plan["items"]) < small.metadata["settings"]["max_model_len"]
    assert mini.metadata["settings"]["max_model_len"] == 2049
    args.output.mkdir(parents=True)
    mapper = selective.ResidentSelective(args.checkpoint, mini.metadata, small.metadata, args.device)
    if donor_policy is not None:
        mapper.adapter_id = digest([donor_policy, mapper.checkpoint_sha256])
    tok = Tokenizer.from_file(str(args.tokenizer))
    tok.no_padding()
    tok.no_truncation()
    atomic_write(
        args.output / "deployment.json",
        dict(
            scope=scope,
            mini=mini.metadata,
            small=small.metadata,
            plan_sha256=plan_sha,
            runtime_plan_sha256=plan["plan_sha256"],
            frozen_route_sha256=FROZEN,
            implementation_sha256=identity(),
            mapper_sha256=mapper.checkpoint_sha256,
            mapper_resident_bytes=mapper.resident_bytes,
            policy=POLICY,
            batch_size=1,
        ),
    )
    pairs = []
    for i, j in enumerate(plan["items"]):
        results = {}
        for arm in ("native-small", "routed") if i % 2 == 0 else ("routed", "native-small"):
            with (args.output / (digest([j["uid"], arm]) + ".intent.json")).open("x") as f:
                json.dump(dict(uid=j["uid"], arm=arm), f)
            r = run_request(
                j, arm, mini, small, mapper, tok, args.directory, measure=measurement, prepare_job=prepare_job
            )
            if donor_policy is not None:
                r.update(
                    policy=donor_policy,
                    deployment_sha256=digest([mini.metadata, small.metadata, mapper.checkpoint_sha256, donor_policy]),
                )
            if (
                expected_selections is not None
                and arm == "routed"
                and r["status"] == "ok"
                and r["route"]["route"] == "transfer"
            ):
                expected = expected_selections[j["uid"]]
                assert r["selective"]["donor_input_ids_sha256"] == expected["donor"]
                assert r["compact_input_ids_sha256"] == expected["receiver"]
                assert r["memory"]["native_evidence_spans"] == expected["spans"]
            r["scope"] = scope
            atomic_write(args.output / (r["nonce"] + ".json"), r)
            assert r["status"] == "ok", r.get("error")
            if arm == "routed":
                assert frozen["routes"][j["uid"]]["original_sha256"] == r["original_input_ids_sha256"]
                assert frozen["routes"][j["uid"]]["route"] == r["route"]["route"]
            results[arm] = r
        n, t = results["native-small"], results["routed"]
        pairs.append(
            dict(
                uid=j["uid"],
                tokens=len(j["boundary"]["input_ids"]),
                route=t["route"]["route"],
                native_ms=n["client_ttft_ms"],
                routed_ms=t["client_ttft_ms"],
                donor_tokens=t["actual_donor_tokens"],
                native_end_to_end_prefill_to_logits_ms=n["prefill_to_logits_ms"],
                routed_end_to_end_prefill_to_logits_ms=t["prefill_to_logits_ms"],
            )
        )
    atomic_write(
        args.output / "summary.json",
        dict(
            scope=scope,
            policy=POLICY,
            pairs=pairs,
            complete_pairs=len(pairs),
            **summarize(pairs),
            timing_scope="original tokens before CPU dispatch to streamed first token; cold batch-one requests on warm resident models; real native controls",
        ),
    )


if __name__ == "__main__":
    base.main(service_class=Service, measure_fn=measure, description=__doc__)
