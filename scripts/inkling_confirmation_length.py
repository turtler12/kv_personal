"""Explicit length-specific lexical timing qualification on frozen question-bearing inputs."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import tarfile
from pathlib import Path

from scripts.inkling_confirmation_release import (
    CHECKPOINT_SHA256,
    SMALL_REVISION,
    sha,
    verify_deployment,
    verify_transfer_pair,
)
from scripts.inkling_confirmation_run import IMAGE
from scripts.inkling_lexical_route import POLICY
from scripts.inkling_long_quality_inputs import TASKS, WINDOWS, specification
from scripts.inkling_quality import digest

SCOPE = "question-bearing-generated-ruler-long9-lexical-v1"


def archive_members(root, receipt_sha256):
    root = Path(root)
    receipt = json.loads((root / "verified.json").read_text())
    archive = root / "long9-evidence.tar.gz"
    if (
        sha(root / "verified.json") != receipt_sha256
        or not receipt["readback_verified"]
        or sha(archive) != receipt["sha256"]
    ):
        raise ValueError("long-context evidence lacks its pinned full R2 readback")
    members = {}
    with tarfile.open(archive) as stream:
        for member in stream.getmembers():
            if (
                not member.isfile()
                or member.name in members
                or Path(member.name).is_absolute()
                or ".." in Path(member.name).parts
            ):
                raise ValueError("unsafe or duplicate long-context archive member")
            data = stream.extractfile(member).read()
            if member.name in receipt["files"] and hashlib.sha256(data).hexdigest() != receipt["files"][member.name]:
                raise ValueError("long-context member digest differs")
            # Answer references are not needed for latency qualification.
            if member.name.endswith(".json") and not member.name.startswith("offline-scoring/"):
                members[member.name] = json.loads(data)
            elif member.name.endswith(".metrics.gz"):
                members[member.name] = data
    return members


def verify_stock(members, jobs, plan_sha256, length, hostname, *, expected_count=3):
    from scripts import inkling_vllm_native_timing as native

    prefix = f"stock-small/{length}/"
    deployment, summary = (members[prefix + n] for n in ("deployment.json", "summary.json"))
    argv = deployment["command"]
    if (
        deployment["revision"] != SMALL_REVISION
        or deployment["image"] != IMAGE
        or deployment["hostname"] != hostname
        or "--enforce-eager" in argv
        or "--no-enable-prefix-caching" not in argv
        or any(argv[argv.index(k) + 1] != v for k, v in (("--tensor-parallel-size", "8"), ("--max-num-seqs", "1")))
        or any(v.splitlines()[0] != SMALL_REVISION for v in deployment["download_metadata"].values())
    ):
        raise ValueError("long stock baseline is not the pinned optimized native model")
    if (
        summary["plan_sha256"] != plan_sha256
        or len(jobs) != expected_count
        or summary["n"] != expected_count
        or len(summary["rows"]) != expected_count
        or {r["uid"] for r in summary["rows"]} != set(jobs)
    ):
        raise ValueError("stock baseline does not cover the exact expected questions")
    native.configure_profile("small")
    clocks = {}
    for row in summary["rows"]:
        uid = row["uid"]
        b = jobs[uid]["boundary"]
        key = digest(uid)
        raw = members[prefix + key + ".json"]
        before, after = [
            native.metrics(gzip.decompress(members[prefix + key + "." + phase + ".metrics.gz"]).decode())
            for phase in ("before", "after")
        ]
        proof = native.metric_evidence(before, after, len(b["input_ids"]))
        if (
            raw["status"] != "ok"
            or raw["uid"] != uid
            or raw["item_id"] != uid
            or raw["plan_sha256"] != plan_sha256
            or raw["actual_input_ids"] != b["input_ids"]
            or raw["input_ids_sha256"] != b["input_ids_sha256"]
            or raw["original_input_ids_sha256"] != b["input_ids_sha256"]
            or raw["deployment_sha256"] != digest(deployment)
            or raw["usage"]["prompt_tokens"] != len(b["input_ids"])
            or raw["usage"]["completion_tokens"] != 1
            or len(raw["first_token_ids"]) != 1
            or not proof["verified"]
            or raw["metrics"] != proof
            or row["client_ttft_ms"] != raw["ttft_ms"]
            or row["engine_prefill_ms"] != proof["engine_prefill_ms"]
            or not row["engine_prefill_verified"]
            or row["original_input_ids_sha256"] != b["input_ids_sha256"]
            or row["actual_prompt_tokens"] != len(b["input_ids"])
            or not math.isfinite(raw["ttft_ms"])
            or raw["ttft_ms"] <= 0
        ):
            raise ValueError("stock request lacks matching native full-compute/streaming evidence")
        clocks[uid] = raw["ttft_ms"]
    if not math.isclose(sum(clocks.values()), summary["total_client_ttft_ms"], rel_tol=1e-10):
        raise ValueError("stock baseline total differs")
    return clocks, deployment


def verify_length(members, request, quality, *, require_benefit=True):
    length = request["timing_window"]
    if length not in WINDOWS:
        raise ValueError("only frozen64K/128K/256K windows can qualify")
    bundle = members["runtime-only.json"]
    plan, frozen, index = (bundle[k] for k in ("plan", "routes", "index"))
    if (
        set(bundle) != {"plan", "routes", "index"}
        or plan["plan_sha256"] != digest({k: v for k, v in plan.items() if k != "plan_sha256"})
        or plan["plan_sha256"] != request["long_context_plan_sha256"]
        or frozen["route_freeze_sha256"] != digest({k: v for k, v in frozen.items() if k != "route_freeze_sha256"})
        or frozen["route_freeze_sha256"] != request["long_context_route_sha256"]
        or frozen["original_plan_sha256"] != plan["plan_sha256"]
        or index["plan_sha256"] != plan["plan_sha256"]
        or index["route_freeze_sha256"] != frozen["route_freeze_sha256"]
        or index["specification"] != specification()
        or frozen["routing_policy"] != POLICY
        or frozen["donor_policy"] != quality["donor_policy"]
        or frozen["checkpoint_sha256"] != CHECKPOINT_SHA256
        or not plan["reference_data_excluded"]
    ):
        raise ValueError("long-context inputs, predeclared policy or checkpoint changed")
    gate = members["quality-gate.json"]
    if (
        not gate["valid"]
        or not gate["generated_before_answers"]
        or gate["approved_plan_sha256"] != plan["plan_sha256"]
        or gate["input_manifest_sha256"] != request["long_context_input_manifest_sha256"]
    ):
        raise ValueError("long input manifest was not pinned before its requests")
    jobs = {j["uid"]: j for j in plan["items"]}
    if len(jobs) != 9 or len(plan["items"]) != 9 or set(frozen["routes"]) != set(jobs):
        raise ValueError("need the unchanged nine-case generated population")
    for window in WINDOWS:
        subset = [j for j in jobs.values() if j["declared_window"] == window]
        if len(subset) != 3 or {j["source_task"] for j in subset} != set(TASKS):
            raise ValueError("length comparison changed its predeclared task mix")
        for j in subset:
            ids = j["boundary"]["input_ids"]
            if (
                not 0.9 * window <= len(ids) <= window - 128
                or digest(ids) != j["boundary"]["input_ids_sha256"]
                or j["generation"] != dict(temperature=0, seed=42, max_tokens=128)
            ):
                raise ValueError("long original input length/identity/budget differs")
    prefix = f"profiles/{length}/measurements/"
    deployment, summary = (members[prefix + n] for n in ("deployment.json", "summary.json"))
    if (
        deployment["scope"] != SCOPE
        or summary["scope"] != SCOPE
        or deployment["plan_sha256"] != plan["plan_sha256"]
        or summary["plan_sha256"] != plan["plan_sha256"]
        or deployment["route_freeze_sha256"] != frozen["route_freeze_sha256"]
        or summary["route_freeze_sha256"] != frozen["route_freeze_sha256"]
        or deployment["mapper_sha256"] != CHECKPOINT_SHA256
    ):
        raise ValueError("long timing deployment names another policy/input")
    donor_deployment = dict(deployment, policy=quality["donor_policy"], checkpoint_sha256=CHECKPOINT_SHA256)
    identity = verify_deployment(donor_deployment, quality, mini_world=4)
    selected = {u: j for u, j in jobs.items() if j["declared_window"] == length}
    if (
        summary["complete_pairs"] != 3
        or len(summary["pairs"]) != 3
        or {p["uid"] for p in summary["pairs"]} != set(selected)
    ):
        raise ValueError("require all three original families at the selected length")
    standalone_prefix = f"standalone/{length}/small/measurements/"
    standalone = members[standalone_prefix + "deployment.json"]["deployment"]
    if (
        standalone["identity"]["model_revision"] != SMALL_REVISION
        or standalone["identity"]["world"] != 8
        or standalone["hostname"] != deployment["small"]["hostname"]
        or standalone["settings"]["enable_prefix_caching"]
    ):
        raise ValueError("dedicated native baseline has another model/host or prefix reuse")
    stock_clocks, stock_deployment = verify_stock(
        members, selected, plan["plan_sha256"], length, deployment["small"]["hostname"]
    )
    pairs = []
    for entry in summary["pairs"]:
        uid = entry["uid"]
        j = selected[uid]
        b = j["boundary"]
        route = frozen["routes"][uid]
        n, c = [members[prefix + digest([uid, "timing", arm]) + ".json"] for arm in ("native-small", "routed")]
        for row in (n, c):
            if (
                row["scope"] != SCOPE
                or row["measurement_kind"] != "streamed_first_token"
                or row["status"] != "ok"
                or row["deployment_sha256"] != identity
                or row["original_input_ids_sha256"] != b["input_ids_sha256"]
                or row["prompt_tokens"] != len(b["input_ids"])
                or row["terminal"]["token_ids"] != row["token_ids"]
                or not math.isfinite(row["client_ttft_ms"])
                or row["client_ttft_ms"] <= 0
            ):
                raise ValueError("not a successful original-question streamed timing pair")
        if (
            n["arm"] != "native-small"
            or n["terminal"]["injected_tokens"] != 0
            or n["terminal"]["native_prompt_tokens"] != len(b["input_ids"])
            or n["actual_donor_tokens"] != 0
        ):
            raise ValueError("native control did not compute the full original")
        if (
            c["arm"] != "routed"
            or c["route"]["route"] != route["route"]
            or route["original_input_ids_sha256"] != b["input_ids_sha256"]
        ):
            raise ValueError("forced transfer cannot stand in for the frozen router")
        for k in ("reason", "lexical_score_mass", "evidence_fraction", "density_lift"):
            if k in route and (
                not math.isclose(c["route"][k], route[k], rel_tol=1e-10, abs_tol=1e-12)
                if isinstance(route[k], float)
                else c["route"][k] != route[k]
            ):
                raise ValueError("actual long routing features changed")
        if route["route"] == "transfer":
            verify_transfer_pair(n, c, donor_deployment, quality, context_tokens=len(b["input_ids"]), mini_world=4)
            if (
                digest(c["selective"]["donor_input_ids"]) != route["bounded_donor_ids_sha256"]
                or len(c["selective"]["donor_input_ids"]) != route["bounded_donor_tokens"]
                or c["actual_donor_tokens"] != route["bounded_donor_tokens"]
                or digest(c["actual_target_input_ids"]) != route["forced_receiver_ids_sha256"]
                or c["memory"]["native_evidence_spans"] != route["forced_native_evidence_spans"]
            ):
                raise ValueError("long transfer changed frozen donor/evidence geometry")
        elif (
            route["route"] != "native"
            or c["actual_donor_tokens"] != 0
            or any(k in c for k in ("capture", "translation", "native_head_capture"))
            or c["terminal"]["injected_tokens"] != 0
            or c["terminal"]["native_prompt_tokens"] != len(b["input_ids"])
        ):
            raise ValueError("fallback did hidden donor work")
        d = members[standalone_prefix + digest([uid, "timing", "standalone-small"]) + ".json"]
        if (
            d["scope"] != SCOPE
            or d["measurement_kind"] != "timing"
            or d["arm"] != "native_small"
            or d["status"] != "ok"
            or d["actual_input_ids"] != b["input_ids"]
            or d["original_input_ids_sha256"] != b["input_ids_sha256"]
            or d["identity"] != standalone["identity"]
            or d["deployment_sha256"] != standalone["deployment_sha256"]
            or d["terminal"]["injected_tokens"] != 0
            or d["terminal"]["native_prompt_tokens"] != len(b["input_ids"])
            or d["token_ids"] != d["terminal"]["token_ids"]
            or not math.isfinite(d["client_ttft_ms"])
            or d["client_ttft_ms"] <= 0
        ):
            raise ValueError("dedicated native timing lacks exact original request proof")
        if (
            entry["native_client_ttft_ms"] != n["client_ttft_ms"]
            or entry["routed_client_ttft_ms"] != c["client_ttft_ms"]
            or entry["original_input_ids_sha256"] != b["input_ids_sha256"]
            or entry["actual_prompt_tokens"] != len(b["input_ids"])
            or entry["route"] != route["route"]
        ):
            raise ValueError("long summary differs from actual clocks")
        pairs.append(
            dict(
                uid=uid,
                task=j["source_task"],
                original_input_ids_sha256=b["input_ids_sha256"],
                tokens=len(b["input_ids"]),
                route=route["route"],
                native_ms=n["client_ttft_ms"],
                routed_ms=c["client_ttft_ms"],
                standalone_native_ms=d["client_ttft_ms"],
                optimized_native_ms=stock_clocks[uid],
            )
        )
    transferred = [p for p in pairs if p["route"] == "transfer"]
    if not transferred:
        raise ValueError("no genuine routed transfers at this length")
    ratios = {
        name: {
            key: sum(p[key] for p in rows) / sum(p["routed_ms"] for p in rows)
            for key in ("native_ms", "standalone_native_ms", "optimized_native_ms")
        }
        for name, rows in [("all_three", pairs), ("genuine_transfers", transferred)]
    }
    benefit = (
        all(v > 1 for group in ratios.values() for v in group.values())
        and ratios["all_three"]["optimized_native_ms"] >= 1.5
    )
    if require_benefit and not benefit:
        raise ValueError("no measured length-specific service AND transfer benefit against both native baselines")
    return dict(
        claim_scope="frozen_question_bearing_length",
        declared_window=length,
        n=3,
        genuine_transfer_n=len(transferred),
        native_fallback_n=3 - len(transferred),
        genuine_transfer_original_token_fraction=sum(p["tokens"] for p in transferred)
        / sum(p["tokens"] for p in pairs),
        ratios=ratios,
        benefit_measured=benefit,
        paired=pairs,
        standalone_deployment=standalone,
        standalone_optimized=not standalone["settings"]["enforce_eager"],
        optimized_native_deployment=stock_deployment,
        optimized_native_comparison_required=True,
        minimum_total_optimized_native_speedup=1.5,
        development_panel_speed_claim=False,
        official_website_score_claim=False,
        synthetic_diagnostic=True,
        forced_transfer_used_for_qualification=False,
    )
