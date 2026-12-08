"""Once-only linked confirmation; explicit dev64 and preregistered long-window gates."""

from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import os
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path

from scripts.inkling_bounded_service import native_equivalent, selective_work
from scripts.inkling_confirmation_gate import DEVELOPMENT_MANIFEST_SHA256, SEALED_MANIFEST_SHA256
from scripts.inkling_confirmation_lexical import FROZEN, GLOBAL_RELEASE, LexicalRunner
from scripts.inkling_confirmation_release import CHECKPOINT_SHA256, sha
from scripts.inkling_confirmation_run import ARCHIVE_SHA, BASE, IMAGE, read, verify_runtime
from scripts.inkling_lexical_route import POLICY as ROUTER
from scripts.inkling_paired_quality import summarize
from scripts.inkling_quality import digest
from scripts.inkling_score_candidate import plan_digest

ELIGIBILITY = "834f2256f62469164620c539e1f8f5707b387136d9ed2de59b5b97b806a79752"
PLAN = "8796a62c7e4ba6ba6a80fa39fc91135300b4c16c3e27084e5f9af19816df2544"
MAPPER = "93df63701b0e8b7be207e318271e84ac57cdddb5022e9fd0753cce8009677cf7"
SELECTOR = "6cfc8e81fbab18a2df20b919f6f7add5eb0b208a675fb5b81dc552b0048711fe"
ROUTER_CONTENT = "c01070c6e45920416bb69898a61795cb81e508249e26aa3c2abecdbfaea1c1d9"
LONG_FREEZE = "f579eced9df5c0bb362c000bccfda233a1c7c29f84ebb3afcf6858b5e4e64ce3"


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def verified_directory(directory, expected, *, native_role=None):
    directory = Path(directory)
    receipt = read(directory / "verified.json")
    if native_role is None:
        verified = receipt.get("readback_verified") is True
    else:
        verified = (
            native_role in {"mini", "small"}
            and receipt.get("r2_readback_verified") is True
            and receipt.get("fully_scored") is True
            and receipt.get("n") == 64
            and receipt.get("role") == native_role
        )
    if sha(directory / "verified.json") != expected or not verified:
        raise ValueError("unverified or unpinned official evidence")
    for name, pin in receipt["files"].items():
        p = Path(name)
        if p.is_absolute() or ".." in p.parts or sha(directory / p) != pin:
            raise ValueError("published evidence changed: " + name)
    return receipt


def verify_router_snapshot(source):
    # The official union republishes JSON with sorted formatting. Bind its entire
    # semantic content to the original pre-answer router, as well as its source pin.
    if (
        digest(read(source / "router-freeze.json")) != ROUTER_CONTENT
        or read(source / "summary.json")["dispatch_sha256"] != FROZEN
    ):
        raise ValueError("dispatch changed")


def verify_development(source, native, linked_plan, references, policy):
    manifest = native["quality"]["manifest"]
    if manifest["manifest_sha256"] != DEVELOPMENT_MANIFEST_SHA256 or len(native["items"]) != 64:
        raise ValueError("wrong development panel")
    if (
        linked_plan["plan_sha256"] != PLAN
        or plan_digest({k: v for k, v in linked_plan.items() if k != "plan_sha256"}) != PLAN
    ):
        raise ValueError("linked development plan differs")
    if linked_plan["selective_policy"] != policy or linked_plan["linked_selector_sha256"] != SELECTOR:
        raise ValueError("linked policy differs")
    verify_router_snapshot(source)
    done = read(source / "completion-audit.json")
    if not done["complete"] or done["n"] != 32 or done["answers"] != 64:
        raise ValueError("linked32 raw pairs incomplete")
    declaration = read(source / "linked-declaration.json")
    if declaration["freeze_sha256"] != "fadc77a6b6d60e673a3a5fe04b5f16be950820aee0e89b90ffdf1344270766c9":
        raise ValueError("pre-answer declaration changed")
    router = read(source / "router-freeze.json")["routes"]
    paired = rows(source / "paired.jsonl")
    jobs = {j["uid"]: j for j in linked_plan["items"]}
    originals = {j["uid"]: j for j in native["items"]}
    if len(paired) != 64 or {r["uid"] for r in paired} != set(originals) or set(router) != set(originals):
        raise ValueError("incomplete service64")
    counted = 0
    for row in paired:
        uid = row["uid"]
        a = row["answers"]
        original = originals[uid]
        for arm in ("small", "big"):
            if not native_equivalent(a[arm], references[arm][uid]):
                raise ValueError("genuine native reference changed")
        selected = router[uid]["route"] == "transfer"
        if selected:
            counted += 1
            actual = copy.deepcopy(row["unconditional_linked_response"])
            if (
                actual["source_plan_sha256"] != PLAN
                or actual["runtime_attempt"]["mapping_receipt"]["translation"]["mapper_sha256"] != MAPPER
            ):
                raise ValueError("selected answer was produced by another adapter")
            selective_work(jobs[uid], actual, original["boundary"], policy)
            expected = dict(actual, arm="mapped", response_reused=True, dispatch_freeze_sha256=FROZEN)
        else:
            expected = dict(
                a["big"],
                arm="mapped",
                response_reused=True,
                dispatch_freeze_sha256=FROZEN,
                candidate_kind="native_full_prompt_fallback",
                execution_mode="native_full_prompt_fallback",
            )
        if a["mapped"] != expected or row["route"] != router[uid]:
            raise ValueError("service answer does not follow frozen dispatch")
    if counted != 22:
        raise ValueError("genuine coverage differs from frozen22")
    quality = summarize(manifest, [r["answers"][a] for r in paired for a in ("small", "big", "mapped")])
    if (
        quality["candidate_minus_small_pp"] < -3
        or quality["native_small_full_credit"] != 49
        or quality["lost_native_small_full_credit"] > 2
    ):
        raise ValueError("complete development does not qualify")
    return quality


def long_verdict(summary, paired, window):
    if window not in (131072, 262144) or summary["n"] != 3 or summary["declared_window"] != window or len(paired) != 3:
        raise ValueError("unregistered long window; posthoc64K cannot qualify")
    if summary["post_hoc_development_repair"] or summary["mapper_sha256"] != MAPPER:
        raise ValueError("posthoc or foreign long candidate")
    full = lost = 0
    for row in paired:
        n, c = row["answers"]["small"]["score"], row["answers"]["linked_mapped"]["score"]
        full += n == 1
        lost += n == 1 and c < 1
        audit = row["timing"]["original_router"]
        if (
            audit["route"] != "transfer"
            or not 0 < audit["full_original_cpu_routing_ms"] <= row["timing"]["client_ttft_ms"]
        ):
            raise ValueError("missing actual original CPU dispatch cost")
    gap = 100 * sum(r["answers"]["linked_mapped"]["score"] - r["answers"]["small"]["score"] for r in paired) / 3
    ratio = sum(r["stock_client_ttft_ms"] for r in paired) / sum(r["timing"]["client_ttft_ms"] for r in paired)
    qualified = full >= 1 and lost == 0 and gap >= -3 and ratio >= 1.5
    return dict(
        qualified=qualified,
        n=3,
        window=window,
        native_full_credit=full,
        lost_native_full_credit=lost,
        mean_score_gap_pp=gap,
        total_stock_over_candidate_ttft=ratio,
        original_cpu_dispatch_charged=True,
        co_resident_native="unavailable: compact receiver differs from historical serial deployment",
        full_panel_speed_claim=False,
        long_window_generalization_confirmed_by_sealed64=False,
    )


def verify_long(directory, receipt_pin, window, config):
    directory = Path(directory)
    receipt = verified_directory(directory, receipt_pin)
    archive = directory / "linked-evidence.tar.gz"
    if (
        sha(archive) != receipt["sha256"]
        or not receipt["quality_complete"]
        or sha(directory / "long6-freeze.json") != LONG_FREEZE
    ):
        raise ValueError("unverified preregistered long evidence")
    with tempfile.TemporaryDirectory(prefix="linked-eligibility-") as tmp:
        root = Path(tmp)
        with tarfile.open(archive) as stream:
            names = set()
            for entry in stream.getmembers():
                if (
                    not entry.isfile()
                    or Path(entry.name).is_absolute()
                    or ".." in Path(entry.name).parts
                    or entry.name in names
                ):
                    raise ValueError("unsafe/duplicate archived member")
                names.add(entry.name)
                data = stream.extractfile(entry).read()
                if entry.name in receipt["files"] and hashlib.sha256(data).hexdigest() != receipt["files"][entry.name]:
                    raise ValueError("archived evidence differs")
                target = root / entry.name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
            if not set(receipt["files"]) <= names:
                raise ValueError("archive omits published evidence")
        before = {n: sha(root / "quality" / n) for n in ("summary.json", "paired.jsonl")}
        # Re-run the pinned official scorer and physical cache/stock-metrics verifier on a scratch copy.
        code = "from pathlib import Path; from scripts.inkling_linked_screen import score; score(Path('/evidence'),Path('/tokenizer.json'))"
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
                "--user",
                f"{os.getuid()}:{os.getgid()}",
                "-e",
                "PYTHONPATH=/code",
                "-e",
                "OMP_NUM_THREADS=4",
                "-v",
                config["code"] + ":/code:ro",
                "-v",
                str(root) + ":/evidence",
                "-v",
                str(BASE / "models/Mini/tokenizer.json") + ":/tokenizer.json:ro",
                "--entrypoint",
                "python3",
                IMAGE,
                "-c",
                code,
            ],
            check=True,
        )
        if any(sha(root / "quality" / n) != pin for n, pin in before.items()):
            raise ValueError("official long score/proof reproduction differs")
        return long_verdict(read(root / "quality/summary.json"), rows(root / "quality/paired.jsonl"), window)


def qualify(request, config):
    verify_runtime(request, config)
    if request["eligibility_sha256"] != ELIGIBILITY or sha(config["eligibility_file"]) != ELIGIBILITY:
        raise ValueError("pre-answer eligibility changed")
    source = Path(request["development_directory"])
    verified_directory(source, request["development_receipt_sha256"])
    refs = {}
    for arm in ("small", "big"):
        directory = Path(config["native_reference_directories"][arm])
        verified_directory(
            directory, config["native_reference_receipts"][arm], native_role="mini" if arm == "small" else "small"
        )
        refs[arm] = {r["uid"]: r for r in rows(directory / "bcb-day2-20261208/scored.jsonl")}
    quality = verify_development(
        source, read(config["development_plan"]), read(config["linked_development_plan"]), refs, config["donor_policy"]
    )
    if digest([config["donor_policy"], CHECKPOINT_SHA256]) != MAPPER:
        raise ValueError("staged mapper differs")
    selected = request["timing_window"]
    if selected not in (131072, 262144):
        raise ValueError("unregistered window")
    decisions = []
    for window in (131072, 262144):
        evidence = request["long_windows"][str(window)]
        verdict = verify_long(evidence["directory"], evidence["receipt_sha256"], window, config)
        decisions.append(verdict)
        if verdict["qualified"]:
            if window != selected:
                raise ValueError("request did not select first qualifying window")
            break
        if window == selected:
            raise ValueError("selected long window does not qualify")
    body = dict(
        format="inkling-linked-confirmation-release-v1",
        quality_qualified=True,
        speed_qualified=True,
        sealed_manifest_sha256=SEALED_MANIFEST_SHA256,
        sealed_archive_sha256=ARCHIVE_SHA,
        checkpoint_index_sha256=CHECKPOINT_SHA256,
        donor_policy=config["donor_policy"],
        mapper_sha256=MAPPER,
        linked_selector_sha256=SELECTOR,
        routing_policy=ROUTER,
        development_routing_freeze_sha256=FROZEN,
        development_qualification=quality,
        timing_qualification=decisions[-1],
        long_window_decisions=decisions,
        eligibility_sha256=ELIGIBILITY,
        request=request,
        runtime_config=config,
        once_only=True,
        sealed_payloads_read=False,
        confirmation_queried=False,
        native_batch_size=8,
        mapped_batch_size=1,
    )
    return dict(body, freeze_sha256=digest(body))


class LinkedRunner(LexicalRunner):
    publication_scope = "confirmation/linked"
    preparation_module = "kvt_vllm.inkling_confirmation_linked"

    def container(self, phase, args, *, gpu=None):
        if phase == "map":
            args = [
                "-m",
                "kvt_vllm.inkling_linked_development",
                "map",
                "--directory",
                "/run/candidate",
                "--checkpoint",
                "/checkpoint",
            ]
        return super().container(phase, args, gpu=gpu)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=BASE / "confirmation-linked")
    p.add_argument("--check-waiting-once", action="store_true")
    a = p.parse_args()
    a.root.mkdir(parents=True, exist_ok=True)
    lock = (a.root / "supervisor.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if GLOBAL_RELEASE.exists() or (a.root / "release-intent.json").exists():
        raise ValueError("shared sealed panel already claimed")
    config = read(a.root / "runtime-config.json")
    runner = LinkedRunner(a.root, config)
    while not (a.root / "release-request.json").exists():
        if GLOBAL_RELEASE.exists():
            raise ValueError("another candidate claimed sealed panel")
        runner.status("waiting_frozen_linked_selection_request", sealed_payloads_read=False, model_queries=0)
        if a.check_waiting_once:
            return
        time.sleep(30)
    freeze = qualify(read(a.root / "release-request.json"), config)
    runner.execute(freeze)


if __name__ == "__main__":
    main()
