"""Quality-gated64 matched linked-service clocks, queued behind confirmation/long work."""

from __future__ import annotations

import argparse
import copy
import fcntl
import json
import shutil
import tarfile
import time
from pathlib import Path

from scripts.inkling_confirmation_lexical import FROZEN, verify_panel, verify_standalone
from scripts.inkling_confirmation_linked import (
    MAPPER,
    SELECTOR,
    verified_directory,
    verify_development,
)
from scripts.inkling_confirmation_linked import (
    PLAN as LINKED_PLAN,
)
from scripts.inkling_confirmation_run import BASE, publish_file, read, save, sha
from scripts.inkling_long_quality_runner import acquire
from scripts.inkling_quality import digest
from scripts.inkling_score_candidate import plan_digest
from scripts.inkling_selective_timing_runner import run_profile

SCOPE = "linked-passage-fixed22-dev64-packed-cold-v1"
ORIGINAL = "2837f7b788336c5244f3113b097747cf2c71b2e71f6d9478e879561689875d93"


def references(config):
    result = {}
    for arm, path in config["native_reference_directories"].items():
        directory = Path(path)
        verified_directory(
            directory, config["native_reference_receipts"][arm], native_role="mini" if arm == "small" else "small"
        )
        result[arm] = {r["uid"]: r for r in rows(directory / "bcb-day2-20261208/scored.jsonl")}
    return result


def rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def prepare(config):
    root = Path(config["output"])
    root.mkdir(parents=True, exist_ok=True)
    native = read(config["development_plan"])
    linked = read(config["linked_development_plan"])
    router_file = Path(config["router_file"])
    frozen = read(router_file)
    if native["plan_sha256"] != ORIGINAL or linked["plan_sha256"] != LINKED_PLAN or sha(router_file) != FROZEN:
        raise ValueError("wrong frozen originals or selector")
    selected = {u for u, r in frozen["routes"].items() if r["route"] == "transfer"}
    if len(selected) != 22:
        raise ValueError("frozen22 coverage differs")
    jobs = {j["uid"]: j for j in linked["items"]}
    if not selected <= set(jobs):
        raise ValueError("linked source plan omits selected original")
    runtime = {k: copy.deepcopy(v) for k, v in native.items() if k not in ("quality", "plan_sha256")}
    runtime.update(kind="matched-latency", source_plan_sha256=ORIGINAL, reference_data_excluded=True)
    runtime["plan_sha256"] = plan_digest(runtime)
    frozen_jobs = {
        u: dict(
            donor=digest(jobs[u]["selective"]["donor_input_ids"]),
            receiver=digest(jobs[u]["boundary"]["input_ids"]),
            spans=jobs[u]["memory"]["native_evidence_spans"],
        )
        for u in sorted(selected)
    }
    bundle = dict(
        plan=runtime,
        frozen_file=router_file.read_text(),
        linked_selector_sha256=SELECTOR,
        linked_policy=linked["selective_policy"],
        linked_freeze=frozen_jobs,
    )
    path = Path(config["inputs"])
    if path.exists() and read(path) != bundle:
        raise ValueError("predeclared runtime inputs changed")
    if not path.exists():
        save(path, bundle, exclusive=True)
    predecl = dict(
        scope=SCOPE,
        runtime_input_sha256=sha(path),
        original_plan_sha256=ORIGINAL,
        mapper_sha256=MAPPER,
        original_route_freeze_sha256=FROZEN,
        planned_native_controls=64,
        planned_service_requests=64,
        genuine_transfer=22,
        native_fallback=42,
        additional_native_head_captures=22,
        bounded_mini_requests=22,
        output_tokens_each=1,
        interleaved_order="native/routed on even original index, routed/native on odd index",
        synthetic_warmup_requests=0,
        first_request_startup_effects_retained=True,
        request_caches_fresh=True,
        automatic_retries=False,
        confirmation_release_authority=False,
        priority="Shared confirmation and all declared long/natural/warmed work precede this diagnostic.",
    )
    p = root / "predeclaration.json"
    if p.exists() and read(p) != predecl:
        raise ValueError("predeclaration changed")
    if not p.exists():
        save(p, predecl, exclusive=True)
    for name in ("inputs.json", "config.json", "predeclaration.json"):
        publish_file(root / name, config["archive"] + "/freeze/" + name)
    return native, linked, frozen


def confirmation_priority_clear(base):
    guard = base / "confirmation/release-intent.json"
    if guard.exists():
        owner = Path(read(guard).get("run_root", str(base / "confirmation")))
        status = owner / "status.json"
        return status.exists() and read(status).get("stage") == "complete"
    old = base / "confirmation-lexical/selection-status.json"
    new = base / "confirmation-linked/selection-status.json"
    return (
        old.exists()
        and read(old).get("stage") == "no_candidate_qualified"
        and new.exists()
        and read(new).get("stage") in ("rejected_complete_development", "rejected_all_preregistered_long_windows")
    )


def wait_priority(config, root):
    while True:
        pending = []
        for name in config["priority_status_files"]:
            p = Path(name)
            if not p.exists() or read(p).get("stage") != "complete":
                pending.append(name)
        if not confirmation_priority_clear(BASE):
            pending.append("shared confirmation selection/run")
        if not pending:
            return
        save(root / "status.json", dict(stage="waiting_higher_priority_work", pending=pending, model_queries=0))
        time.sleep(30)


def run(config):
    root = Path(config["output"])
    native, linked, frozen = prepare(config)
    with (root / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        quality = Path(config["quality"])
        while not (quality / "status.json").exists() or read(quality / "status.json").get("stage") != "complete":
            save(root / "status.json", dict(stage="waiting_complete_linked_dev64_quality", model_queries=0))
            time.sleep(30)
        receipt_pin = sha(quality / "verified.json")
        verified_directory(quality, receipt_pin)
        try:
            qualified = verify_development(quality, native, linked, references(config), linked["selective_policy"])
        except ValueError as error:
            if str(error) != "complete development does not qualify":
                raise
            save(
                root / "quality-gate.json",
                dict(valid=False, reason=str(error), receipt_sha256=receipt_pin, model_queries=0),
            )
            publish_file(root / "quality-gate.json", config["archive"] + "/quality-gate.json")
            save(root / "status.json", dict(stage="skipped_quality_gate", model_queries=0))
            return
        save(
            root / "quality-gate.json",
            dict(
                valid=True,
                quality_verified_sha256=receipt_pin,
                qualification=qualified,
                runtime_input_sha256=sha(Path(config["inputs"])),
                score_threshold_applied=True,
            ),
        )
        wait_priority(config, root)
        config["panel_intent"] = dict(
            planned_native_controls=64,
            planned_service_requests=64,
            planned_selective_requests=22,
            planned_native_fallback_requests=42,
            additional_native_head_captures=22,
            bounded_donor_forwards=22,
            max_donor_tokens=1024,
            planned_candidate_arm=SCOPE,
            length_semantics="32768 engine capacity; actual64 original lengths",
        )
        with acquire(config, root):
            if not confirmation_priority_clear(BASE):
                raise ValueError("confirmation acquired priority before launch")
            save(root / "status.json", dict(stage="running_matched_dev64_pairs"))
            run_profile(config, dict(length=32768, small_kv_bytes=13 * 2**30, mini_kv_bytes=6 * 2**30), root)
        profile = root / "profiles/32768"
        outcome = read(profile / "outcome.json")
        if outcome["status"] != "complete":
            raise ValueError("actual matched profile failed; no automatic repeat")
        directory = profile / "measurements"
        deployment = read(directory / "deployment.json")
        summary = read(directory / "summary.json")
        attempts = [read(p) for p in directory.glob("*.json") if "nonce" in read(p) and "client_ttft_ms" in read(p)]
        q = dict(
            donor_policy=linked["selective_policy"],
            mapper_sha256=MAPPER,
            source_jobs={j["uid"]: j for j in linked["items"]},
        )
        matched = verify_panel(
            native, frozen, deployment, summary, attempts, q, require_benefit=False, allowed_scopes={SCOPE}
        )
        stock = verify_standalone(
            config["stock_directory"],
            config["stock_receipt_sha256"],
            native,
            matched,
            deployment,
            require_benefit=False,
        )
        save(root / "matched-comparison.json", matched)
        save(root / "stock-comparison.json", stock)
        source = rows(quality / "paired.jsonl")
        timings = {r["uid"]: r for r in matched["paired"]}
        standalone = {r["uid"]: r for r in stock["paired"]}
        for row in source:
            row.update(matched_timing=timings[row["uid"]], historical_stock_comparison=standalone[row["uid"]])
        (root / "qa-by-uid.jsonl").write_text(
            "".join(json.dumps(r, sort_keys=True) + "\n" for r in sorted(source, key=lambda r: r["uid"]))
        )
        for name in ("summary.json", "verified.json"):
            shutil.copyfile(quality / name, root / ("quality-" + name))
        save(
            root / "measurement-conditions.json",
            dict(
                scope=SCOPE,
                n=64,
                co_resident="MiniTP4 on0–3,SmallTP8 on0–7; same8H100host; eager packed backend; Small13GiBKV",
                native_standalone="historical verified stock compiled SmallTP8 on the same host and exact64original IDs",
                clocks="full original CPU dispatch+linked selection+fresh donor/head+mapping/copies+receiver first token",
                startup="Model/mapper setup excluded from request clocks, actual launch/outcome/metadata archived separately",
                quality_placement="Saved staged QA: MiniTP1, SmallTP8 batch8; timing uses MiniTP4 and SmallTP8 batch1. Same frozen IDs, policy and checkpoint; no new quality claim from these one-token clocks.",
                no_synthetic_prewarm=True,
                all_requests_retained=True,
                fresh_caches_each_request=True,
                confirmation_release_authority=False,
                quality_verified_sha256=receipt_pin,
            ),
        )
        archive = root / "paired-panel.tar.gz"
        files = [
            p
            for p in root.rglob("*")
            if p.is_file()
            and not p.is_relative_to(root / "code")
            and p.suffix in (".json", ".jsonl", ".log")
            and p.name not in ("status.json", "verified.json")
        ]
        with tarfile.open(archive, "w:gz") as stream:
            for p in sorted(files):
                stream.add(p, arcname=p.relative_to(root), recursive=False)
        publish_file(archive, config["archive"] + "/paired-panel.tar.gz")
        save(
            root / "verified.json",
            dict(
                readback_verified=True,
                archive_sha256=sha(archive),
                files={str(p.relative_to(root)): sha(p) for p in files},
                confirmation_release_authority=False,
            ),
        )
        publish_file(root / "verified.json", config["archive"] + "/verified.json")
        save(root / "status.json", dict(stage="complete", receipt_sha256=sha(root / "verified.json")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    a = p.parse_args()
    c = read(a.config)
    try:
        run(c)
    except BaseException as error:
        save(Path(c["output"]) / "status.json", dict(stage="failed", error=repr(error), automatic_retry=False))
        raise
