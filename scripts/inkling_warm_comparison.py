"""Strict saved-evidence join for warmed stock and linked64K, with no model calls."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import statistics
import tarfile
import time
from datetime import datetime
from pathlib import Path

from scripts import inkling_vllm_native_timing as native
from scripts.inkling_confirmation_release import CHECKPOINT_SHA256, verify_deployment
from scripts.inkling_confirmation_run import R2, publish_file, read, save, sha
from scripts.inkling_linked_screen import receiver_proof_view
from scripts.inkling_long_quality_score import verify_mapped_answer
from scripts.inkling_quality import digest
from scripts.inkling_stock_warm64 import ORDERS, PLAN

PRIOR_QA = "cb97528ad11a43d6e550c7851205bbd7e881aef66a036aae25e2b3a63d7d71a9"
WARM_SHA = "dea1d0459864eefbab9c90f4f4b830dc5d2a2bad4427a8e5df2eb51e0f44d215"


def members(root, candidate=False):
    receipt = read(root / "verified.json")
    archive = root / ("raw.tgz" if candidate else "evidence.tar.gz")
    if (
        sha(archive) != receipt["sha256"]
        or (candidate and not receipt["complete"])
        or (not candidate and not receipt["readback_verified"])
    ):
        raise ValueError("archive incomplete or changed")
    data = {}
    with tarfile.open(archive) as t:
        for m in t.getmembers():
            if not m.isfile() or m.name in data or Path(m.name).is_absolute() or ".." in Path(m.name).parts:
                raise ValueError("unsafe or duplicate archive member")
            content = t.extractfile(m).read()
            if m.name in receipt.get("files", {}) and hashlib.sha256(content).hexdigest() != receipt["files"][m.name]:
                raise ValueError("archived member changed")
            data[m.name] = json.loads(content) if m.name.endswith(".json") else content
    return data, receipt


def break_even(stock_ms, candidate_ms, stock_overhead_ms, candidate_overhead_ms):
    saving = stock_ms - candidate_ms
    if saving <= 0:
        return dict(requests=None, per_request_saving_ms=saving, reason="no steady request saving")
    extra = candidate_overhead_ms - stock_overhead_ms
    return dict(
        requests=max(0, math.ceil(extra / saving)),
        per_request_saving_ms=saving,
        extra_candidate_overhead_ms=extra,
        assumption="Measured mean service times remain stationary; projection, not a throughput measurement.",
    )


def compare(
    stock,
    candidate,
    *,
    selected_jobs=None,
    orders=ORDERS,
    profile_window=65536,
    previous_qa=PRIOR_QA,
    require_dispatch=False,
):
    native.configure_profile("small")
    freeze = stock["predeclaration.json"]
    jobs = freeze["jobs"]
    bundle = candidate["runtime-only.json"]
    selected = (
        selected_jobs
        if selected_jobs is not None
        else [j for j in bundle["plan"]["items"] if j["declared_window"] == 65536]
    )
    width = len(selected)
    count = sum(map(len, orders))
    if len(orders) != 3 or any(sorted(order) != list(range(width)) for order in orders):
        raise ValueError("not three balanced cycles")
    if (
        freeze["original_plan_sha256"] != PLAN
        or selected != jobs
        or freeze["orders"] != orders
        or freeze["warmup"]["input_ids_sha256"] != WARM_SHA
        or (previous_qa is not None and candidate["quality-gate.json"]["previous_receipt_sha256"] != previous_qa)
    ):
        raise ValueError("changed inputs, order, synthetic warmup or quality pin")
    sprefix = "measurements/"
    cprefix = f"profiles/{profile_window}/measurements/"
    sdep = stock["deployment.json"]
    cdep = candidate[cprefix + "deployment.json"]
    cs = candidate[cprefix + "summary.json"]
    if (
        cs["warmup_prompt_sha256"] != WARM_SHA
        or cs["order"] != orders
        or cs["measured_requests"] != count
        or len(cs["records"]) != count + 1
        or not cs["complete"]
        or cdep["plan_sha256"] != PLAN
        or cdep["freeze_sha256"] != digest(bundle["freeze"])
        or cdep["small"]["hostname"] != sdep["hostname"]
    ):
        raise ValueError("foreign candidate deployment or incomplete run")
    policy = cdep["policy"]
    adapter = digest([policy, CHECKPOINT_SHA256])
    if cdep["adapter_id"] != adapter:
        raise ValueError("candidate adapter differs")
    identity = verify_deployment(
        dict(cdep, batch_size=1, checkpoint_sha256=CHECKPOINT_SHA256),
        dict(donor_policy=policy),
        mini_world=4,
    )
    if sdep["command"] != stock["baseline-deployment.json"]["command"] or sdep["revision"] != native.REVISION:
        raise ValueError("stock deployment changed from original compiled baseline")
    native.configure_profile("small")
    # Read only physical JSON records, not intents or summaries.
    sr = [
        v
        for k, v in stock.items()
        if k.startswith(sprefix) and k.endswith(".json") and isinstance(v, dict) and "client_request_id" in v
    ]
    if len(sr) != count + 1 or len({r["client_request_id"] for r in sr}) != count + 1:
        raise ValueError("stock request count/identity differs")
    sw = next(r for r in sr if r["phase"] == "warmup")
    srows = {(r["cycle"], r["position"]): r for r in sr if r["phase"] == "benchmark"}
    if len(srows) != count or sw["input_ids_sha256"] != WARM_SHA:
        raise ValueError("stock warmup or schedule differs")
    for r in sr:
        rid = r["client_request_id"]
        ids = r["actual_input_ids"]
        before, after = [
            native.metrics(gzip.decompress(stock[sprefix + rid + "." + p + ".metrics.gz"]).decode())
            for p in ["before", "after"]
        ]
        evidence = native.metric_evidence(before, after, len(ids))
        tokens = [t for f in r["frames"] for choice in f.get("choices", []) for t in (choice.get("token_ids") or [])]
        if (
            not evidence["verified"]
            or evidence != r["metrics"]
            or r["status"] != "ok"
            or r["deployment_sha256"] != digest(sdep)
            or r["input_ids_sha256"] != digest(ids)
            or r["usage"]["prompt_tokens"] != len(ids)
            or r["usage"]["completion_tokens"] != 1
            or len(tokens) != 1
            or tokens != r["first_token_ids"]
            or any(f.get("id") != "cmpl-" + rid for f in r["frames"])
        ):
            raise ValueError("stock request lacks exact identity/uncached metric/stream proof")
    allc = [candidate[cprefix + r["label"] + ".json"] for r in cs["records"]]
    seen_nonce = set()
    seen_source = set()
    seen_target = set()
    seen_head = set()
    for i, r in enumerate(allc):
        original = (
            freeze["warmup"]["input_ids"]
            if i == 0
            else jobs[orders[(i - 1) // width][(i - 1) % width]]["boundary"]["input_ids"]
        )
        uid = "synthetic-kernel-warmup" if i == 0 else jobs[orders[(i - 1) // width][(i - 1) % width]]["uid"]
        donor = r["selective"]["donor_input_ids"]
        target = r["actual_target_input_ids"]
        head = r["native_head_capture"]
        expected = dict(
            bounded_donor_ids_sha256=digest(donor),
            bounded_donor_tokens=len(donor),
            forced_receiver_ids_sha256=digest(target),
            forced_native_evidence_spans=r["memory"]["native_evidence_spans"],
        )
        if i:
            if require_dispatch:
                audit = r["original_router"]
                if audit["route"] != "transfer" or not 0 < audit["full_original_cpu_routing_ms"] <= r["client_ttft_ms"]:
                    raise ValueError("actual original CPU dispatch omitted from warmed request")
            want = bundle["freeze"][uid]
            expected.update(
                bounded_donor_ids_sha256=want["donor"],
                forced_receiver_ids_sha256=want["receiver"],
                forced_native_evidence_spans=want["spans"],
            )
        proof = receiver_proof_view(r, cdep, timing=True)
        verify_mapped_answer(proof, expected, adapter)
        target_id = r["terminal"]["load_receipts"][0]["request_id"]
        if (
            r["status"] != "ok"
            or r["uid"] != uid
            or r["original_input_ids_sha256"] != digest(original)
            or r["deployment_sha256"] != identity
            or r["policy"] != policy
            or len(donor) > policy["donor_total_budget"]
            or r["native_head_amortized"]
            or head["reused"]
            or r["nonce"] in seen_nonce
            or r["capture"]["artifact"] in seen_source
            or target_id in seen_target
            or head["artifact"] in seen_head
            or len(r["token_ids"]) != 1
            or r["token_ids"] != r["terminal"]["token_ids"]
            or not math.isfinite(r["client_ttft_ms"])
            or r["client_ttft_ms"] <= 0
        ):
            raise ValueError("candidate reused source/target/head or changed original inputs")
        audits = head["audits"]
        if sorted(p["rank"] for p in audits) != list(range(8)) or any(
            not p["all_states_bitwise_equal"] or p["prefix_length"] != 12 or p["prefix_sha256"] != digest(original[:12])
            for p in audits
        ):
            raise ValueError("fresh exact native opening proof missing")
        seen_nonce.add(r["nonce"])
        seen_source.add(r["capture"]["artifact"])
        seen_target.add(target_id)
        seen_head.add(head["artifact"])
    pairs = []
    for cycle, order in enumerate(orders):
        for position, index in enumerate(order):
            job = jobs[index]
            s = srows[cycle, position]
            c = allc[1 + cycle * width + position]
            if (
                s["uid"] != job["uid"]
                or s["actual_input_ids"] != job["boundary"]["input_ids"]
                or c["label"] != f"cycle{cycle}-position{position}"
            ):
                raise ValueError("paired schedule or exact original IDs differ")
            pairs.append(
                dict(
                    uid=job["uid"],
                    task=job["source_task"],
                    declared_window=job["declared_window"],
                    cycle=cycle,
                    position=position,
                    original_input_ids_sha256=job["boundary"]["input_ids_sha256"],
                    native_client_ttft_ms=s["ttft_ms"],
                    candidate_client_ttft_ms=c["client_ttft_ms"],
                    native_over_candidate=s["ttft_ms"] / c["client_ttft_ms"],
                    stock_request_id=s["client_request_id"],
                    candidate_nonce=c["nonce"],
                )
            )
    sn = sum(p["native_client_ttft_ms"] for p in pairs)
    cn = sum(p["candidate_client_ttft_ms"] for p in pairs)
    # Align startup endpoints to first synthetic request; both include setup work.
    ss = 1000 * (
        datetime.fromisoformat(sw["utc_started"]).timestamp()
        - datetime.fromisoformat(sdep["started"].replace("Z", "+00:00")).timestamp()
    )
    cs_start = 1000 * candidate["startup.json"]["profile_start_to_warmup_seconds"]
    cw = allc[0]["client_ttft_ms"]
    result = dict(
        scope=(
            "linked service including original CPU dispatch after synthetic warmup"
            if require_dispatch
            else "forced linked-transfer path after synthetic warmup; original lexical routing decision is excluded"
        ),
        deployed_cpu_dispatch_included=require_dispatch,
        complete=True,
        n_timing_pairs=count,
        unique_original_questions=width,
        repeats_per_question=3,
        order=orders,
        total_native_ms=sn,
        total_candidate_ms=cn,
        native_over_candidate_total=sn / cn,
        by_cycle=[
            dict(
                cycle=i,
                native_over_candidate=sum(p["native_client_ttft_ms"] for p in pairs if p["cycle"] == i)
                / sum(p["candidate_client_ttft_ms"] for p in pairs if p["cycle"] == i),
            )
            for i in range(3)
        ],
        by_uid={
            j["uid"]: dict(
                native_median_ms=statistics.median(p["native_client_ttft_ms"] for p in pairs if p["uid"] == j["uid"]),
                candidate_median_ms=statistics.median(
                    p["candidate_client_ttft_ms"] for p in pairs if p["uid"] == j["uid"]
                ),
            )
            for j in jobs
        },
        warmup=dict(input_ids_sha256=WARM_SHA, original_tokens=65000, native_ms=sw["ttft_ms"], candidate_ms=cw),
        startup=dict(
            native_container_start_to_first_warmup_ms=ss,
            candidate_launch_to_first_warmup_ms=cs_start,
            boundary_caveat="Native begins at Docker container start; candidate begins immediately before its launch helper. Both end at first synthetic request.",
        ),
        break_even_warmup_only=break_even(sn / count, cn / count, sw["ttft_ms"], cw),
        break_even_startup_and_warmup=break_even(sn / count, cn / count, ss + sw["ttft_ms"], cs_start + cw),
        old_zero_warm_native_triplet_ms=freeze["baseline"]["zero_warm_total_ms"],
        caches_cold_every_request=True,
        new_quality_queries=0,
        prior_quality_receipt_sha256=previous_qa,
        confirmation_release_authority=False,
        uncertainty=f"{width} questions, repeated three times; repetitions are not {count} independent quality examples.",
    )
    return result, pairs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stock", type=Path, required=True)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    while not all((r / "verified.json").exists() for r in [a.stock, a.candidate]):
        save(a.output / "status.json", dict(stage="waiting_both_complete_verified_warmed_runs", new_model_queries=0))
        time.sleep(20)
    sm, sr = members(a.stock)
    cm, cr = members(a.candidate, True)
    native.configure_profile("small")
    result, pairs = compare(sm, cm)
    save(a.output / "summary.json", result)
    save(a.output / "pairs.json", pairs)
    save(
        a.output / "source-receipts.json",
        dict(
            stock=sr,
            candidate=cr,
            stock_sha256=sha(a.stock / "verified.json"),
            candidate_sha256=sha(a.candidate / "verified.json"),
            script_sha256=sha(Path(__file__)),
        ),
    )
    prefix = R2 + "/latency/linked-versus-stock-warmed64k"
    files = ["summary.json", "pairs.json", "source-receipts.json"]
    for n in files:
        publish_file(a.output / n, prefix + "/" + n)
    save(a.output / "verified.json", dict(readback_verified=True, files={n: sha(a.output / n) for n in files}))
    publish_file(a.output / "verified.json", prefix + "/verified.json")
    save(
        a.output / "status.json",
        dict(stage="complete", receipt=prefix + "/verified.json", receipt_sha256=sha(a.output / "verified.json")),
    )


if __name__ == "__main__":
    main()
