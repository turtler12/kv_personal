"""Separate once-only lexical-routing confirmation release; no sealed IO before gates."""

from __future__ import annotations

import argparse
import copy
import fcntl
import gzip
import hashlib
import json
import math
import statistics
import tarfile
import time
from pathlib import Path

from scripts.inkling_confirmation_gate import DEVELOPMENT_MANIFEST_SHA256, SEALED_MANIFEST_SHA256
from scripts.inkling_confirmation_release import (
    CHECKPOINT_SHA256,
    SMALL_REVISION,
    sha,
    verify_deployment,
    verify_quality,
    verify_transfer_pair,
)
from scripts.inkling_confirmation_run import (
    ARCHIVE_SHA,
    BASE,
    IMAGE,
    Runner,
    publish_file,
    read,
    save,
    verify_runtime,
)
from scripts.inkling_lexical_route import POLICY as ROUTER
from scripts.inkling_quality import digest
from scripts.inkling_service_decomposition import apply_lexical_route

FROZEN = "4f8fe72bb9dc97e07c44c385d94244146dee92ec09616ccfeab044a1e9322263"
GLOBAL_RELEASE = BASE / "confirmation/release-intent.json"
SCOPE = "lexical-concentration-dev64-cold-ttft-v1"
SCOPES = {SCOPE, "lexical-concentration-dev64-packed-concurrent-cold-v1"}


def verify_lexical_quality(native, paired, frozen, plans):
    if native["quality"]["manifest"]["manifest_sha256"] != DEVELOPMENT_MANIFEST_SHA256:
        raise ValueError("wrong frozen development panel")
    baseline = []
    for row in paired:
        restored = copy.deepcopy(row)
        restored["answers"]["mapped"] = restored.pop("unconditional_bounded_response")
        restored["flags"] = restored.pop("unconditional_bounded_flags")
        restored.pop("lexical_route", None)
        baseline.append(restored)
    evidence = verify_quality(native["quality"]["manifest"], baseline, require_qualified=False)
    report, expected, fallback, transfer = apply_lexical_route(native, baseline, frozen, plans, FROZEN)
    if expected != paired or len(transfer) != 22 or len(fallback) != 42:
        raise ValueError("actual selected answers differ from predeclared lexical dispatch")
    quality = report["service_quality"]
    if not quality["operational_near_target_point_estimate"]:
        raise ValueError("lexical development gap/retention does not qualify")
    evidence.update(
        quality=quality,
        routing_policy=ROUTER,
        routing_freeze_sha256=FROZEN,
        genuine_transfer_n=22,
        native_fallback_n=42,
        source_jobs={j["uid"]: j for p in plans for j in p["items"]},
    )
    return evidence


def panel_members(directory, expected_receipt):
    directory = Path(directory)
    receipt = read(directory / "verified.json")
    if sha(directory / "verified.json") != expected_receipt or not receipt["readback_verified"]:
        raise ValueError("need pinned timing full-readback receipt")
    archive = directory / "paired-panel.tar.gz"
    if sha(archive) != receipt["archive_sha256"]:
        raise ValueError("timing archive changed")
    result = {}
    with tarfile.open(archive) as stream:
        entries = stream.getmembers()
        if len(entries) != len(receipt["files"]) or {m.name for m in entries} != set(receipt["files"]):
            raise ValueError("timing archive membership differs")
        for entry in entries:
            if not entry.isfile() or Path(entry.name).is_absolute() or ".." in Path(entry.name).parts:
                raise ValueError("unsafe timing member")
            data = stream.extractfile(entry).read()
            if hashlib.sha256(data).hexdigest() != receipt["files"][entry.name]:
                raise ValueError("timing member SHA differs")
            if entry.name.endswith(".json"):
                result[entry.name] = json.loads(data)
    return result


def verify_panel(native, frozen, deployment, summary, attempts, quality, *, require_benefit=True, allowed_scopes=None):
    if (
        deployment["scope"] not in (SCOPES if allowed_scopes is None else allowed_scopes)
        or summary["scope"] != deployment["scope"]
        or deployment["plan_sha256"] != native["plan_sha256"]
        or deployment["frozen_route_sha256"] != FROZEN
        or deployment["policy"] != ROUTER
        or summary["policy"] != ROUTER
        or deployment["mapper_sha256"] != CHECKPOINT_SHA256
        or deployment["batch_size"] != 1
    ):
        raise ValueError("timing names another routed service, panel, or checkpoint")
    donor_deployment = dict(deployment, policy=quality["donor_policy"], checkpoint_sha256=CHECKPOINT_SHA256)
    mini_world = 4  # Both serialized and packed deployed services use Mini TP4.
    identity = verify_deployment(donor_deployment, quality, mini_world=mini_world)
    originals = {j["uid"]: j for j in native["items"]}
    if len(originals) != 64 or set(frozen["routes"]) != set(originals):
        raise ValueError("full-panel timing requires frozen64")
    indexed = {(r["uid"], r["arm"]): r for r in attempts}
    if (
        len(attempts) != 128
        or len(indexed) != 128
        or set(indexed) != {(u, a) for u in originals for a in ("native-small", "routed")}
    ):
        raise ValueError("require128 actual requests covering64 native/routed pairs")
    by_uid = {p["uid"]: p for p in summary["pairs"]}
    if len(by_uid) != 64 or len(summary["pairs"]) != 64 or summary["complete_pairs"] != 64:
        raise ValueError("incomplete timing summary")
    pairs = []
    for uid, job in originals.items():
        n, c = indexed[uid, "native-small"], indexed[uid, "routed"]
        b = job["boundary"]
        route = frozen["routes"][uid]
        for row in (n, c):
            if (
                row["status"] != "ok"
                or row["scope"] != deployment["scope"]
                or row["deployment_sha256"] != identity
                or row["policy"] != quality["donor_policy"]
                or row["prompt_tokens"] != len(b["input_ids"])
                or row["original_input_ids_sha256"] != b["input_ids_sha256"]
                or not math.isfinite(row["client_ttft_ms"])
                or row["client_ttft_ms"] <= 0
                or row["terminal"]["token_ids"] != row["token_ids"]
            ):
                raise ValueError("failed, foreign, or unmatched raw timing request")
        if (
            n["route"]["route"] != "control"
            or n["terminal"]["injected_tokens"] != 0
            or n["terminal"]["native_prompt_tokens"] != len(b["input_ids"])
            or n["actual_donor_tokens"] != 0
            or "capture" in n
        ):
            raise ValueError("native control is not an actual original full prompt")
        if c["route"]["route"] != route["route"] or not 0 <= c["lexical_routing_ms"] <= c["client_ttft_ms"]:
            raise ValueError("routed timing decision/cost differs from frozen service")
        for key in ("reason", "lexical_score_mass", "evidence_fraction", "density_lift"):
            if key in route:
                value = c["route"].get(key)
                if (
                    (not math.isclose(value, route[key], rel_tol=1e-10, abs_tol=1e-12))
                    if isinstance(route[key], float)
                    else value != route[key]
                ):
                    raise ValueError("actual CPU dispatch features differ")
        if route["route"] == "transfer":
            verify_transfer_pair(
                n, c, donor_deployment, quality, context_tokens=len(b["input_ids"]), mini_world=mini_world
            )
            expected = quality["source_jobs"][uid]
            if (
                c["selective"]["donor_input_ids"] != expected["selective"]["donor_input_ids"]
                or c["actual_target_input_ids"] != expected["boundary"]["input_ids"]
                or c["memory"]["bins"] != expected["memory"]["bins"]
            ):
                raise ValueError("timing transferred a different frozen donor/receiver/bin selection")
            if c["actual_donor_tokens"] != len(c["selective"]["donor_input_ids"]):
                raise ValueError("actual bounded donor count differs")
        elif (
            c["actual_donor_tokens"] != 0
            or any(k in c for k in ("capture", "translation", "native_head_capture"))
            or c["terminal"]["injected_tokens"] != 0
            or c["terminal"]["native_prompt_tokens"] != len(b["input_ids"])
        ):
            raise ValueError("native fallback secretly performs donor/mapping work")
        actual = dict(
            uid=uid,
            tokens=len(b["input_ids"]),
            route=route["route"],
            native_ms=n["client_ttft_ms"],
            routed_ms=c["client_ttft_ms"],
            donor_tokens=c["actual_donor_tokens"],
        )
        if any(by_uid[uid][key] != value for key, value in actual.items()):
            raise ValueError("summary pair differs from raw timing clocks")
        pairs.append(actual)

    def stats(values):
        n, c = sum(v["native_ms"] for v in values), sum(v["routed_ms"] for v in values)
        return dict(
            n=len(values),
            input_tokens=sum(v["tokens"] for v in values),
            native_ms=n,
            routed_ms=c,
            ratio_of_total_elapsed=n / c if c else None,
            median_paired_speedup=statistics.median(v["native_ms"] / v["routed_ms"] for v in values)
            if values
            else None,
        )

    overall = stats(pairs)
    groups = {mode: stats([v for v in pairs if v["route"] == mode]) for mode in ("transfer", "native")}
    if overall != summary["overall"] or groups != summary["by_route"] or groups["transfer"]["n"] != 22:
        raise ValueError("summary coverage/total timing differs from actual requests")
    benefit = overall["ratio_of_total_elapsed"] > 1 and groups["transfer"]["ratio_of_total_elapsed"] > 1
    if require_benefit and not benefit:
        raise ValueError("no measured full-panel AND genuine-transfer benefit")
    return dict(
        claim_scope="frozen_development_panel",
        overall=overall,
        by_route=groups,
        genuine_transfer_case_fraction=22 / 64,
        genuine_transfer_original_token_fraction=groups["transfer"]["input_tokens"] / overall["input_tokens"],
        benefit_measured=benefit,
        source_mapping_head_transport_and_routing_charged=True,
        startup_excluded=True,
        one_timing_trial_per_original_question=True,
        no_length_sweep_or_population_claim=True,
        paired=pairs,
    )


def verify_standalone(directory, expected_receipt, native, timing, timing_deployment, *, require_benefit=True):
    """Compare same original questions to the separately optimized native engine."""
    from scripts import inkling_vllm_native_timing as native_metrics

    directory = Path(directory)
    receipt = read(directory / "verified.json")
    archive = directory / "standalone-panel.tar.gz"
    if (
        sha(directory / "verified.json") != expected_receipt
        or not receipt["readback_verified"]
        or sha(archive) != receipt["sha256"]
    ):
        raise ValueError("unverified optimized standalone archive")
    members = {}
    with tarfile.open(archive) as stream:
        for entry in stream.getmembers():
            if (
                not entry.isfile()
                or entry.name in members
                or Path(entry.name).is_absolute()
                or ".." in Path(entry.name).parts
            ):
                raise ValueError("unsafe standalone archive")
            members[entry.name] = stream.extractfile(entry).read()
    if hashlib.sha256(members["summary.json"]).hexdigest() != receipt["summary_sha256"]:
        raise ValueError("standalone summary differs from immutable receipt")
    summary, deployment = [json.loads(members[k]) for k in ("summary.json", "deployment.json")]
    argv = deployment["command"]
    if (
        deployment["revision"] != SMALL_REVISION
        or deployment["image"] != IMAGE
        or deployment["hostname"] != timing_deployment["small"]["hostname"]
        or "--enforce-eager" in argv
        or "--no-enable-prefix-caching" not in argv
        or any(argv[argv.index(k) + 1] != v for k, v in (("--tensor-parallel-size", "8"), ("--max-num-seqs", "1")))
        or any(v.splitlines()[0] != SMALL_REVISION for v in deployment["download_metadata"].values())
    ):
        raise ValueError("standalone is not the pinned optimized native Small deployment")
    original = {j["uid"]: j for j in native["items"]}
    observed = {r["uid"]: r for r in summary["rows"]}
    if (
        summary["plan_sha256"] != native["plan_sha256"]
        or summary["n"] != 64
        or len(summary["rows"]) != 64
        or set(observed) != set(original)
    ):
        raise ValueError("standalone does not cover the exact development64")
    native_metrics.configure_profile("small")
    paired = []
    routed = {p["uid"]: p for p in timing["paired"]}
    for uid, job in original.items():
        key = digest(uid)
        row = json.loads(members[key + ".json"])
        b = job["boundary"]
        before = native_metrics.metrics(gzip.decompress(members[key + ".before.metrics.gz"]).decode())
        after = native_metrics.metrics(gzip.decompress(members[key + ".after.metrics.gz"]).decode())
        proof = native_metrics.metric_evidence(before, after, len(b["input_ids"]))
        if (
            row["item_id"] != uid
            or row["status"] != "ok"
            or row["input_ids_sha256"] != b["input_ids_sha256"]
            or row["context_tokens"] != len(b["input_ids"])
            or row["usage"]["prompt_tokens"] != len(b["input_ids"])
            or row["usage"]["completion_tokens"] != 1
            or len(row["first_token_ids"]) != 1
            or not proof["verified"]
            or row["metrics"] != proof
            or row["ttft_ms"] != observed[uid]["ttft_ms"]
            or observed[uid]["original_sha256"] != b["input_ids_sha256"]
            or observed[uid]["tokens"] != len(b["input_ids"])
            or observed[uid]["first_token"] != row["first_token_ids"][0]
            or observed[uid]["server_prefill_ms"] != proof["engine_prefill_ms"]
            or observed[uid]["server_prefill_verified"] is not True
            or not math.isfinite(row["ttft_ms"])
            or row["ttft_ms"] <= 0
        ):
            raise ValueError("standalone request lacks matching native compute/streaming evidence")
        paired.append(
            dict(
                uid=uid,
                route=routed[uid]["route"],
                standalone_native_ms=row["ttft_ms"],
                routed_ms=routed[uid]["routed_ms"],
                ratio=row["ttft_ms"] / routed[uid]["routed_ms"],
            )
        )
    if not math.isclose(summary["total_ttft_ms"], sum(r["standalone_native_ms"] for r in paired), rel_tol=1e-10):
        raise ValueError("standalone total differs from individual clocks")
    overall = sum(r["standalone_native_ms"] for r in paired) / sum(r["routed_ms"] for r in paired)
    transferred = [r for r in paired if r["route"] == "transfer"]
    transfer = sum(r["standalone_native_ms"] for r in transferred) / sum(r["routed_ms"] for r in transferred)
    if require_benefit and (overall <= 1 or transfer <= 1):
        raise ValueError("routed service has no full-panel and transfer benefit versus optimized standalone")
    return dict(
        status="matched_optimized_native64",
        n=64,
        overall_ratio_of_total_elapsed=overall,
        transfer_ratio_of_total_elapsed=transfer,
        paired=paired,
        receipt_sha256=expected_receipt,
        deployment=deployment,
        historical_synthetic32k_used=False,
    )


def verify_long_quality(request):
    from scripts.inkling_long_quality_score import load_archive, qualify_window, score_members

    root = Path(request["long_quality_directory"])
    receipt = read(root / "verified.json")
    names = ("summary.json", "paired.jsonl", "source-receipt.json", "scorer-pins.json")
    if (
        sha(root / "verified.json") != request["long_quality_receipt_sha256"]
        or not receipt["readback_verified"]
        or any(receipt["files"][name] != sha(root / name) for name in names)
    ):
        raise ValueError("same-window quality lacks pinned official readback")
    members, source, _ = load_archive(Path(request["timing_directory"]))
    if read(root / "source-receipt.json") != source:
        raise ValueError("long quality and timing use different evidence archives")
    summary, paired = score_members(members)
    if (
        read(root / "summary.json") != summary
        or [json.loads(line) for line in (root / "paired.jsonl").read_text().splitlines()] != paired
    ):
        raise ValueError("saved long quality differs from canonical recomputation")
    qualification = qualify_window(paired, request["timing_window"])
    if not qualification["qualified"]:
        raise ValueError("same-window n3 quality fails predeclared retention/gap rule")
    return qualification


def qualify(request, config):
    verify_runtime(request, config)
    selection_pin = "a8f7ab4b4511a34fb6e5cd0fc24b02b6e74e20cbafb2fcacf9dc4d10ca555480"
    if request["selection_policy_sha256"] != selection_pin or sha(config["selection_policy_file"]) != selection_pin:
        raise ValueError("pre-answer release-selection rule changed")
    source = Path(request["development_directory"])
    receipt = read(source / "verified.json")
    if (
        sha(source / "verified.json") != request["development_receipt_sha256"]
        or not receipt["readback_verified"]
        or any(receipt["files"][n] != sha(source / n) for n in ("paired.jsonl", "summary.json", "router-freeze.json"))
        or sha(source / "router-freeze.json") != FROZEN
    ):
        raise ValueError("unverified selected development policy")
    native = read(config["development_plan"])
    frozen = read(source / "router-freeze.json")
    plans = [read(Path(config["component_plans"]) / (p + ".json")) for p in frozen["source_plan_sha256"]]
    paired = [json.loads(line) for line in (source / "paired.jsonl").read_text().splitlines()]
    quality = verify_lexical_quality(native, paired, frozen, plans)
    if quality["donor_policy"] != config["donor_policy"] or quality["mapper_sha256"] != digest(
        [config["donor_policy"], CHECKPOINT_SHA256]
    ):
        raise ValueError("staged donor policy differs")
    scope = request.get("timing_claim_scope", "frozen_development_panel")
    if scope == "frozen_question_bearing_length":
        from scripts.inkling_confirmation_length import archive_members, verify_length

        members = archive_members(request["timing_directory"], request["timing_receipt_sha256"])
        timing = verify_length(members, request, quality)
        timing["same_window_quality"] = verify_long_quality(request)
        standalone = dict(
            scope="same three question-bearing originals at the declared length",
            deployment=timing["standalone_deployment"],
            optimized=timing["standalone_optimized"],
            full_development_panel_claim=False,
        )
    elif scope == "frozen_development_panel":
        members = panel_members(request["timing_directory"], request["timing_receipt_sha256"])

        def unique(suffix):
            found = [v for k, v in members.items() if k.endswith(suffix)]
            if len(found) != 1:
                raise ValueError("ambiguous timing member " + suffix)
            return found[0]

        deployment, summary = unique("measurements/deployment.json"), unique("measurements/summary.json")
        attempts = [v for v in members.values() if isinstance(v, dict) and "nonce" in v and "client_ttft_ms" in v]
        timing = verify_panel(native, frozen, deployment, summary, attempts, quality)
        standalone = verify_standalone(
            request["standalone_directory"], request["standalone_receipt_sha256"], native, timing, deployment
        )
    else:
        raise ValueError("unknown explicit timing claim scope")
    body = dict(
        format="inkling-lexical-confirmation-release-v1",
        quality_qualified=True,
        speed_qualified=True,
        sealed_manifest_sha256=SEALED_MANIFEST_SHA256,
        sealed_archive_sha256=ARCHIVE_SHA,
        checkpoint_index_sha256=CHECKPOINT_SHA256,
        donor_policy=quality["donor_policy"],
        mapper_sha256=quality["mapper_sha256"],
        routing_policy=ROUTER,
        development_routing_freeze_sha256=FROZEN,
        development_qualification=quality["quality"],
        timing_qualification=timing,
        request=request,
        runtime_config=config,
        once_only=True,
        sealed_payloads_read=False,
        confirmation_queried=False,
        native_batch_size=8,
        mapped_batch_size=1,
        standalone_comparison=standalone,
    )
    return dict(body, freeze_sha256=digest(body))


class LexicalRunner(Runner):
    publication_scope = "confirmation/lexical"
    preparation_module = "kvt_vllm.inkling_confirmation_lexical"

    def claim_release(self, freeze):
        # Same exclusive file used by the already staged length-only runner.
        save(
            GLOBAL_RELEASE,
            dict(
                freeze_sha256=freeze["freeze_sha256"],
                run_root=str(self.root),
                policy="lexical-concentration",
                released_unix=time.time(),
                once_only=True,
            ),
            exclusive=True,
        )
        super().claim_release(freeze)
        publish_file(GLOBAL_RELEASE, self.remote("global-release-intent.json"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=BASE / "confirmation-lexical")
    p.add_argument("--check-waiting-once", action="store_true")
    args = p.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    lock = (args.root / "supervisor.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if GLOBAL_RELEASE.exists() or (args.root / "release-intent.json").exists():
        raise ValueError("sealed panel already released by one candidate")
    config = read(args.root / "runtime-config.json")
    runner = LexicalRunner(args.root, config)
    while not (args.root / "release-request.json").exists():
        if GLOBAL_RELEASE.exists():
            raise ValueError("another candidate released sealed panel")
        runner.status("waiting_frozen_lexical_selection_request", sealed_payloads_read=False, model_queries=0)
        if args.check_waiting_once:
            return
        time.sleep(30)
    runner.status("validating_lexical_development_and_matched_panel_timing")
    freeze = qualify(read(args.root / "release-request.json"), config)
    runner.execute(freeze)


if __name__ == "__main__":
    main()
