"""Once-only repeated-anchor service confirmation, gated by prospective long clocks.

This is separate from the genuine-only prospective16 study and never changes its
threshold. All input IO before qualified execute concerns public development.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import math
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path

from scripts.inkling_anchor_reference_repair import repair_reference
from scripts.inkling_bounded_service import native_equivalent, selective_work
from scripts.inkling_confirmation_gate import DEVELOPMENT_MANIFEST_SHA256, SEALED_MANIFEST_SHA256
from scripts.inkling_confirmation_lexical import FROZEN, GLOBAL_RELEASE, LexicalRunner
from scripts.inkling_confirmation_linked import rows, verified_directory, verify_router_snapshot
from scripts.inkling_confirmation_release import CHECKPOINT_SHA256, sha
from scripts.inkling_confirmation_run import ARCHIVE_SHA, BASE, IMAGE, publish_file, read, save, verify_runtime
from scripts.inkling_lexical_route import POLICY as ROUTER
from scripts.inkling_paired_quality import summarize
from scripts.inkling_quality import digest
from scripts.inkling_score_candidate import plan_digest

REGISTRATION = "4f764b93d98aa313d22565901da16c1521fd96416d9d6d1fee886f460603af31"
DEV_RECEIPT = "19d67cea5b2c1995bb2b0a245274aa14d59bb48adf92544022a0dda687b74a92"
DEV_PLAN = "229b3504d4ca6b7ba700036522468641406d9ffbe72091951a71285a17faf4e3"
SELECTOR = "f3f485d7a8a4f03099c6beeec56b4d6c1e27e708117278fc2652256b2582d0fe"
MAPPER = "a3f65d88042a68f723207f142c6d78e83c24b601f4553e3843cfeab819f8ed09"
LONG_PLAN = "9b61928fe8b607a06afca2efd1d12d077db15d881195fc6d15b3244daa69a29c"
WINDOWS = (131072, 262144)


def development(source, native, anchor_plan, refs, policy, original_declaration):
    source = Path(source)
    verified_directory(source, DEV_RECEIPT)
    manifest = native["quality"]["manifest"]
    if (
        manifest["manifest_sha256"] != DEVELOPMENT_MANIFEST_SHA256
        or len(native["items"]) != 64
        or plan_digest({k: v for k, v in native.items() if k != "plan_sha256"}) != native["plan_sha256"]
        or anchor_plan["plan_sha256"] != DEV_PLAN
        or plan_digest({k: v for k, v in anchor_plan.items() if k != "plan_sha256"}) != DEV_PLAN
        or anchor_plan["selective_policy"] != policy
        or anchor_plan["selector_sha256"] != SELECTOR
        or digest([policy, CHECKPOINT_SHA256]) != MAPPER
    ):
        raise ValueError("wrong frozen development/native/anchor policy")
    verify_router_snapshot(source)
    done = read(source / "completion-audit.json")
    if not (done["complete"] and done["n"] == 32 and done["answers"] == 64 and done["plan_sha256"] == DEV_PLAN):
        raise ValueError("actual development32 incomplete")
    declaration = read(source / "linked-declaration.json")
    if declaration != original_declaration:
        # This second file is a runtime-pinned exact copy of the original pre-answer
        # declaration, not an independently mutable reconstruction of its fields.
        raise ValueError("original anchor declaration differs")
    router = read(source / "router-freeze.json")["routes"]
    paired = rows(source / "paired.jsonl")
    originals = {j["uid"]: j for j in native["items"]}
    jobs = {j["uid"]: j for j in anchor_plan["items"]}
    if len(paired) != 64 or {r["uid"] for r in paired} != set(originals) or set(router) != set(originals):
        raise ValueError("incomplete development service64")
    count = 0
    for row in paired:
        uid, answers = row["uid"], row["answers"]
        for arm in ("small", "big"):
            if not native_equivalent(answers[arm], refs[arm][uid]):
                raise ValueError("native reference differs")
        if router[uid]["route"] == "transfer":
            count += 1
            actual = copy.deepcopy(row["unconditional_linked_response"])
            attempt = actual["runtime_attempt"]
            if (
                actual["source_plan_sha256"] != DEV_PLAN
                or attempt["mapping_receipt"]["translation"]["mapper_sha256"] != MAPPER
                or sorted(r["rank"] for r in attempt["load_receipts"]) != list(range(8))
                or not all(r["prefill_complete"] for r in attempt["load_receipts"])
            ):
                raise ValueError("different adapter or missing actual eight-rank transfer")
            work = selective_work(jobs[uid], actual, originals[uid]["boundary"], policy)
            if work != row["source_work"]:
                raise ValueError("actual source work differs")
            expected = dict(actual, response_reused=True, dispatch_freeze_sha256=FROZEN)
        else:
            expected = dict(
                answers["big"],
                arm="mapped",
                response_reused=True,
                dispatch_freeze_sha256=FROZEN,
                candidate_kind="native_full_prompt_fallback",
                execution_mode="native_full_prompt_fallback",
            )
        if row["route"] != router[uid] or answers["mapped"] != expected:
            raise ValueError("service answer differs from unchanged fixed dispatch")
    if count != 22:
        raise ValueError("development genuine22/native42 changed")
    quality = summarize(manifest, [r["answers"][a] for r in paired for a in ("small", "big", "mapped")])
    if (
        quality["candidate_minus_small_pp"] < -3
        or quality["native_small_full_credit"] != 49
        or quality["native_small_full_credit_retained"] < 0.95
    ):
        raise ValueError("repeated-anchor service64 quality gate failed")
    return dict(
        quality=quality,
        genuine_transfer_n=22,
        native_fallback_n=42,
        source_receipt_sha256=DEV_RECEIPT,
        observed_development_not_prospective=True,
        genuine_only_prospective16_gate_unchanged=True,
    )


def long_verdict(summary, paired, window, policy):
    if (
        window not in WINDOWS
        or summary["declared_window"] != window
        or summary["n"] != 3
        or len(paired) != 3
        or len({r["uid"] for r in paired}) != 3
        or summary["plan_sha256"] != LONG_PLAN
        or summary["selector_sha256"] != SELECTOR
        or summary["mapper_sha256"] != MAPPER
        or summary["policy"] != policy
        or summary["registration_sha256"] != REGISTRATION
        or not summary["cold_request_verified"]
        or not summary["timing"]["same_host"]
        or summary["timing"]["native_scope"] != "compiled standalone Small TP8; exact original IDs"
    ):
        raise ValueError("foreign/noncold/unregistered anchor window")
    if {r["source_task"] for r in paired} != {"niah_single_1", "vt", "fwe"}:
        raise ValueError("require all three predeclared canonical tasks")
    full = lost = 0
    native_total = candidate_total = gap = 0.0
    for row in paired:
        n, c = row["answers"]["native_small"], row["answers"]["mapped"]
        for answer in (n, c, row["answers"]["evidence_only"]):
            if not isinstance(answer["score"], (int, float)) or not math.isfinite(answer["score"]):
                raise ValueError("incomplete actual answer score")
        full += n["score"] == 1
        lost += n["score"] == 1 and c["score"] < 1
        gap += c["score"] - n["score"]
        timing = row["timing"]
        router = timing["original_router"]
        ns, ms = row["stock_client_ttft_ms"], row["mapped_client_ttft_ms"]
        if (
            not all(math.isfinite(x) and x > 0 for x in (ns, ms))
            or ms != timing["client_ttft_ms"]
            or router["route"] != "transfer"
            or not 0 < router["full_original_cpu_routing_ms"] <= ms
            or row["original_input_ids_sha256"] != timing["original_input_ids_sha256"]
            or timing["native_head_amortized"]
        ):
            raise ValueError("missing same-ID cold routing/head/TTFT evidence")
        native_total += ns
        candidate_total += ms
    ratio = native_total / candidate_total
    metric = dict(
        qualified=full >= 1 and lost == 0 and 100 * gap / 3 >= -3 and ratio >= 1.5,
        window=window,
        n=3,
        native_full_credit=full,
        lost_native_full_credit=lost,
        mean_score_gap_pp=100 * gap / 3,
        total_stock_over_candidate_ttft=ratio,
        stock_total_client_ttft_ms=native_total,
        mapped_total_client_ttft_ms=candidate_total,
        same_host_compiled_stock=True,
        original_cpu_router_and_true_donor_charged=True,
        first_request_included=True,
        full_panel_speed_claim=False,
    )
    if (
        summary["native_full_credit_count"] != full
        or summary["retained_native_full_credit"] != full - lost
        or not math.isclose(summary["mapped_minus_native_pp"], metric["mean_score_gap_pp"], abs_tol=1e-10)
        or not math.isclose(summary["timing"]["stock_total_client_ttft_ms"], native_total, abs_tol=1e-7)
        or not math.isclose(summary["timing"]["mapped_total_client_ttft_ms"], candidate_total, abs_tol=1e-7)
    ):
        raise ValueError("summary differs from all three paired raw results")
    return metric


def verify_long(directory, pin, window, config):
    directory = Path(directory)
    receipt = read(directory / "complete.json")
    if (
        sha(directory / "complete.json") != pin
        or not receipt["readback_verified"]
        or receipt["registration_sha256"] != REGISTRATION
        or receipt["window"] != window
        or receipt["verifier"]
        != dict(
            module="scripts.inkling_anchor_speed_verify",
            function="verify_long",
            source_sha256=sha(Path(config["code"]) / "scripts/inkling_anchor_speed_verify.py"),
        )
        or sha(directory / "evidence.tar.gz") != receipt["archive_sha256"]
    ):
        raise ValueError("unverified prospective anchor archive")
    with tempfile.TemporaryDirectory(prefix="anchor-eligibility-") as temp:
        root = Path(temp)
        with tarfile.open(directory / "evidence.tar.gz") as stream:
            names = set()
            for member in stream.getmembers():
                relative = Path(member.name)
                if not member.isfile() or relative.is_absolute() or ".." in relative.parts or member.name in names:
                    raise ValueError("unsafe/duplicate anchor evidence member")
                names.add(member.name)
                raw = stream.extractfile(member).read()
                if receipt["files"].get(member.name) != hashlib.sha256(raw).hexdigest():
                    raise ValueError("anchor evidence member SHA differs")
                target = root / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(raw)
            if names != set(receipt["files"]):
                raise ValueError("anchor evidence archive membership differs")
        if sha(root / "preflight.json") != receipt["preflight_sha256"]:
            raise ValueError("pre-answer registration proof changed")
        repair_reference(root, BASE / "long9-preliminary" / str(window))
        # The pinned verifier recomputes every score from original references and
        # actual generations and validates source/head/target + stock metrics.
        subprocess.run(
            [
                "sudo",
                "-n",
                "docker",
                "run",
                "--rm",
                "--runtime",
                "runc",
                "--cpus",
                "4",
                "--memory",
                "16g",
                "-e",
                "NVIDIA_VISIBLE_DEVICES=void",
                "-e",
                "PYTHONPATH=/code",
                "-v",
                config["code"] + ":/code:ro",
                "-v",
                str(root) + ":/evidence:ro",
                "-v",
                config["tokenizer"] + ":/tokenizer.json:ro",
                "--entrypoint",
                "python3",
                IMAGE,
                "-P",
                "-m",
                "scripts.inkling_anchor_speed_verify",
                "--root",
                "/evidence",
                "--tokenizer",
                "/tokenizer.json",
            ],
            check=True,
        )
        return long_verdict(
            read(root / "quality/summary.json"), rows(root / "quality/paired.jsonl"), window, config["donor_policy"]
        )


def qualify(request, config):
    verify_runtime(request, config)
    if sha(config["registration_file"]) != REGISTRATION or request["registration_sha256"] != REGISTRATION:
        raise ValueError("preregistered anchor protocol differs")
    refs = {}
    for arm in ("small", "big"):
        directory = Path(config["native_reference_directories"][arm])
        verified_directory(
            directory, config["native_reference_receipts"][arm], native_role="mini" if arm == "small" else "small"
        )
        refs[arm] = {r["uid"]: r for r in rows(directory / "bcb-day2-20261208/scored.jsonl")}
    quality = development(
        Path(config["development_directory"]),
        read(config["development_plan"]),
        read(config["anchor_development_plan"]),
        refs,
        config["donor_policy"],
        read(config["anchor_declaration"]),
    )
    dry = read(config["development_dry_run"])
    if (
        not dry["valid"]
        or not dry["development_only"]
        or dry["model_requests"] != 0
        or dry["sealed_payloads_read"]
        or dry["n_transfer"] != 22
        or dry["n_native_fallback"] != 42
        or dry["selector_sha256"] != SELECTOR
        or dry["mapper_sha256"] != MAPPER
    ):
        raise ValueError("missing actual development-only runtime dry run")
    decisions = []
    for window in WINDOWS:
        evidence = request["long_windows"][str(window)]
        verdict = verify_long(evidence["directory"], evidence["receipt_sha256"], window, config)
        decisions.append(verdict)
        if verdict["qualified"]:
            if request["timing_window"] != window:
                raise ValueError("not the first qualifying window")
            break
    if not decisions[-1]["qualified"]:
        raise ValueError("no qualifying prospective anchor window")
    body = dict(
        format="inkling-anchor-service-confirmation-release-v1",
        quality_qualified=True,
        speed_qualified=True,
        sealed_manifest_sha256=SEALED_MANIFEST_SHA256,
        sealed_archive_sha256=ARCHIVE_SHA,
        checkpoint_index_sha256=CHECKPOINT_SHA256,
        donor_policy=config["donor_policy"],
        mapper_sha256=MAPPER,
        selector_sha256=SELECTOR,
        routing_policy=ROUTER,
        development_routing_freeze_sha256=FROZEN,
        development_qualification=quality,
        timing_qualification=decisions[-1],
        long_window_decisions=decisions,
        registration_sha256=REGISTRATION,
        request=request,
        runtime_config=config,
        once_only=True,
        sealed_payloads_read=False,
        confirmation_queried=False,
        native_batch_size=8,
        mapped_batch_size=1,
        independent_prospective16_unchanged=True,
    )
    return dict(body, freeze_sha256=digest(body))


class AnchorRunner(LexicalRunner):
    publication_scope = "confirmation/repeated-anchor-service"
    preparation_module = "kvt_vllm.inkling_confirmation_anchor"

    def container(self, phase, args, *, gpu=None):
        if phase == "map":
            args = [
                "-m",
                "kvt_vllm.inkling_linked_anchor_development",
                "map",
                "--directory",
                "/run/candidate",
                "--checkpoint",
                "/checkpoint",
            ]
        return super().container(phase, args, gpu=gpu)


def fetch_public_window(root, window, remote):
    directory = root / "long-evidence" / str(window)
    complete = directory / "complete.json"
    if complete.exists():
        return directory
    process = subprocess.run(["rclone", "cat", remote + "/complete.json"], capture_output=True)
    if process.returncode or not process.stdout.strip():
        return None
    receipt = json.loads(process.stdout)
    if (
        not receipt.get("readback_verified")
        or receipt.get("registration_sha256") != REGISTRATION
        or receipt.get("window") != window
    ):
        raise ValueError("foreign published public window")
    directory.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["rclone", "copyto", "--immutable", remote + "/evidence.tar.gz", str(directory / "evidence.tar.gz")], check=True
    )
    if sha(directory / "evidence.tar.gz") != receipt["archive_sha256"]:
        raise ValueError("downloaded public evidence differs")
    save(complete, receipt, exclusive=True)
    return directory


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=BASE / "confirmation-anchor")
    p.add_argument("--check-waiting-once", action="store_true")
    a = p.parse_args()
    a.root.mkdir(parents=True, exist_ok=True)
    own = (a.root / "supervisor.lock").open("a")
    fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = read(a.root / "runtime-config.json")
    runner = AnchorRunner(a.root, config)
    while True:
        if (a.root / "release-intent.json").exists():
            # Preserve the original claimant's status and receipts on restart.
            print("This runner already claimed its once-only release; no restart", flush=True)
            return
        if GLOBAL_RELEASE.exists():
            runner.status("global_confirmation_already_claimed", sealed_payloads_read=False, model_queries=0)
            return
        request = dict(runtime_config_sha256=digest(config), registration_sha256=REGISTRATION, long_windows={})
        decisions = []
        for window in WINDOWS:
            directory = fetch_public_window(a.root, window, config["long_window_remotes"][str(window)])
            if directory is None:
                break
            request["long_windows"][str(window)] = dict(
                directory=str(directory), receipt_sha256=sha(directory / "complete.json")
            )
            verdict = verify_long(directory, sha(directory / "complete.json"), window, config)
            decisions.append(verdict)
            save(a.root / ("window-" + str(window) + "-qualification.json"), verdict)
            if verdict["qualified"]:
                request["timing_window"] = window
                freeze = qualify(request, config)
                save(a.root / "release-request.json", request, exclusive=True)
                publish_file(a.root / "release-request.json", runner.remote("release-request.json"))
                runner.execute(freeze)
                return
        if len(decisions) == 2:
            runner.status(
                "rejected_prospective_anchor_speed", sealed_payloads_read=False, model_queries=0, decisions=decisions
            )
            return
        runner.status(
            "waiting_prospective_anchor_speed", sealed_payloads_read=False, model_queries=0, decisions=decisions
        )
        if a.check_waiting_once:
            return
        time.sleep(30)


if __name__ == "__main__":
    main()
