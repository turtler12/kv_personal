"""Natural linked intervention: strict linked-window gates and serialized native reference reuse."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import shutil
import tarfile
import time
from pathlib import Path

from scripts import inkling_long_quality_runner as common
from scripts import inkling_natural_quality_runner as natural
from scripts.inkling_compact_timing_runner import save
from scripts.inkling_linked_screen import (
    CHECKPOINT,
    FOLLOWUP_SHA,
    digest,
    read,
    sha,
    verify_followup,
)
from scripts.inkling_linked_screen import (
    PLAN as RULER_PLAN,
)
from scripts.inkling_linked_screen import (
    jobs as ruler_jobs,
)
from scripts.inkling_long_quality_stock import run as stock
from scripts.inkling_selective_timing_runner import run_profile

MODULE = "kvt_vllm.inkling_linked_natural_runtime"
WINDOWS = (131072, 262144)
SELECTOR = "6cfc8e81fbab18a2df20b919f6f7add5eb0b208a675fb5b81dc552b0048711fe"


def prepare(frozen, tokenizer, *, windows=WINDOWS):
    from tokenizers import Tokenizer

    from kvt_vllm import inkling_linked_evidence
    from kvt_vllm.inkling_linked_evidence import POLICY, select
    from kvt_vllm.inkling_natural_quality_runtime import validate_bundle

    manifest = read(frozen / "manifest.json")
    for name, expected in manifest["files"].items():
        if Path(name).name != name or sha(frozen / name) != expected:
            raise ValueError("natural original frozen bytes changed")
    bundle = {
        k: read(frozen / name)
        for k, name in (
            ("plan", "runtime-plan.json"),
            ("routes", "routes.json"),
            ("index", "index.json"),
            ("predeclaration", "predeclaration.json"),
        )
    }
    if sha(Path(inkling_linked_evidence.__file__)) != SELECTOR:
        raise ValueError("linked winning selector bytes changed")
    tok = Tokenizer.from_file(str(tokenizer))
    tok.no_padding()
    tok.no_truncation()
    freeze = {}
    for window in windows:
        jobs, _ = validate_bundle(bundle, window)
        for job in jobs:
            actual = select(job, tok)
            freeze[job["uid"]] = dict(
                donor=digest(actual["selective"]["donor_input_ids"]),
                receiver=digest(actual["boundary"]["input_ids"]),
                control=digest(actual["replay"]["compressed_input_ids"]),
                spans=actual["memory"]["native_evidence_spans"],
            )
    result = dict(natural=bundle, freeze=freeze, windows=list(windows))
    declaration = dict(
        format="natural-linked-forced-long4-v1",
        plan_sha256=natural.PLAN,
        input_manifest_sha256=sha(frozen / "manifest.json"),
        runtime_sha256=digest(result),
        selector_sha256=SELECTOR,
        policy=POLICY,
        mapper_sha256=digest([POLICY, CHECKPOINT]),
        original_service_transfer_coverage=dict(transferred=0, total=6),
        eligible_intervention_windows=list(WINDOWS),
        forced_intervention_is_service=False,
        new_synthetic_inputs=0,
        uniform_generation_cap=128,
        evidence_controls=True,
        cold_native_opening_charged=True,
        sealed_access=False,
        confirmation_release_authority=False,
        qualification=dict(
            followup_freeze_sha256=FOLLOWUP_SHA,
            n=3,
            stock_speedup_min=1.5,
            native_full_credit_min=1,
            lost_native_full_credit_max=0,
            average_gap_min=-0.03,
        ),
    )
    return result, declaration


def stage_offline(frozen, root):
    """Publish immutable scorer-only inputs before any per-window completion."""
    manifest = read(frozen / "manifest.json")
    target = root / "offline-scoring"
    target.mkdir(parents=True, exist_ok=True)
    for name, expected in {**manifest["files"], "manifest.json": sha(frozen / "manifest.json")}.items():
        if Path(name).name != name or sha(frozen / name) != expected:
            raise ValueError("scorer input bytes differ from frozen manifest")
        dest = target / ("input-manifest.json" if name == "manifest.json" else name)
        if dest.exists() and sha(dest) != expected:
            raise ValueError("previous scorer input changed")
        if not dest.exists():
            shutil.copy2(frozen / name, dest)


def publish(config, root):
    # The live scorer inputs already live under root; archive them exactly once.
    package = root / "long9-evidence.tar.gz"
    if not package.exists():
        with tarfile.open(package.with_suffix(".partial"), "w:gz") as archive:
            for path in sorted(root.rglob("*")):
                if (
                    path.is_file()
                    and not path.is_relative_to(root / "code")
                    and path.suffix in {".json", ".jsonl", ".log", ".gz"}
                    and path not in {package, root / "verified.json"}
                ):
                    archive.add(path, arcname=path.relative_to(root))
        package.with_suffix(".partial").replace(package)
    common.publish(config, root)


def gate(directory, window):
    if not (directory / "verified.json").exists():
        return None
    receipt = read(directory / "verified.json")
    if not receipt.get("readback_verified") or not receipt.get("quality_complete"):
        return None
    for name, expected in receipt["files"].items():
        rel = Path(name)
        if rel.is_absolute() or ".." in rel.parts or sha(directory / rel) != expected:
            raise ValueError("linked qualification physical evidence changed")
    required = {"quality/summary.json", "quality/paired.jsonl", "long6-freeze.json", "runtime-only.json"}
    if not required <= set(receipt["files"]):
        raise ValueError("incomplete linked qualification receipt")
    bundle = read(directory / "runtime-only.json")
    verify_followup(directory, bundle, window)
    summary = read(directory / "quality/summary.json")
    rows = [json.loads(s) for s in (directory / "quality/paired.jsonl").read_text().splitlines() if s]
    expected = set(ruler_jobs(bundle["plan"], window))
    if (
        summary["n"] != 3
        or summary["declared_window"] != window
        or summary["plan_sha256"] != RULER_PLAN
        or len(rows) != 3
        or {r["uid"] for r in rows} != expected
    ):
        raise ValueError("wrong linked qualification population")
    if (
        summary["mapper_sha256"] != "93df63701b0e8b7be207e318271e84ac57cdddb5022e9fd0753cce8009677cf7"
        or digest([summary["policy"], CHECKPOINT]) != summary["mapper_sha256"]
    ):
        raise ValueError("linked qualification policy differs")
    native = [r["answers"]["small"]["score"] for r in rows]
    candidate = [r["answers"]["linked_mapped"]["score"] for r in rows]
    stock_ms = sum(r["stock_client_ttft_ms"] for r in rows)
    candidate_ms = sum(r["timing"]["client_ttft_ms"] for r in rows)
    if any(not math.isfinite(x) or not 0 <= x <= 1 for x in native + candidate) or any(
        not math.isfinite(x) or x <= 0 for r in rows for x in (r["stock_client_ttft_ms"], r["timing"]["client_ttft_ms"])
    ):
        raise ValueError("nonfinite qualification quality/timing")
    retained = sum(a == 1 and b < 1 for a, b in zip(native, candidate, strict=True))
    gap = (sum(candidate) - sum(native)) / 3
    qualified = sum(x == 1 for x in native) >= 1 and retained == 0 and gap >= -0.03 and stock_ms / candidate_ms >= 1.5
    return dict(
        qualified=qualified,
        declared_window=window,
        n=3,
        native_full_credit=sum(x == 1 for x in native),
        lost_native_full_credit=retained,
        average_gap=gap,
        stock_over_linked_total=stock_ms / candidate_ms,
        verified_sha256=sha(directory / "verified.json"),
        summary_sha256=sha(directory / "quality/summary.json"),
        confirmation_release_authority=False,
    )


def phase_directory(root, window, phase):
    return root / "stock-small" / str(window) if phase == "stock-small" else root / "standalone" / str(window) / phase


def reference_state(directory):
    if (directory / "outcome.json").exists():
        if read(directory / "outcome.json")["status"] != "complete":
            raise ValueError("failed native phase must be reviewed; no repeat")
        return "complete"
    if directory.exists() and any(directory.iterdir()):
        raise ValueError("previously attempted native phase lacks completion; no repeat")
    return "missing"


def validate_reference(directory, phase, jobs, revision, *, plan_sha256=natural.PLAN):
    """Check original physical requests before accepting a completed phase for reuse."""
    summary = read(directory / ("summary.json" if phase == "stock-small" else "measurements/summary.json"))
    if summary["plan_sha256"] != plan_sha256:
        raise ValueError("native reference belongs to a different plan")
    if phase == "stock-small":
        if summary["n"] != len(jobs):
            raise ValueError("stock reference count changed")
        deployment = read(directory / "deployment.json")
        if deployment["revision"] != revision or "--enforce-eager" in deployment["command"]:
            raise ValueError("stock reference is not the expected compiled native model")
    else:
        if summary["complete_answers"] != len(jobs):
            raise ValueError("native reference answer count changed")
        deployment = read(directory / "measurements/deployment.json")["deployment"]
        if deployment["identity"]["model_revision"] != revision:
            raise ValueError("native reference revision differs")
    for job in jobs:
        uid = job["uid"]
        name = (
            "answers/" + digest(uid)
            if phase == "stock-small"
            else "measurements/" + digest([uid, "answer", "standalone-" + phase])
        )
        row = read(directory / (name + ".json"))
        ids = job["boundary"]["input_ids"]
        if (
            row["uid"] != uid
            or row["status"] != "ok"
            or row["actual_input_ids"] != ids
            or row["original_input_ids_sha256"] != digest(ids)
            or row["terminal"]["actual_input_ids"] != ids
            or not 0 < len(row["terminal"]["token_ids"]) <= 128
            or row["terminal"]["response"]["finish"] not in {"stop", "length"}
        ):
            raise ValueError("native answer IDs, generation or completion differs")
        if phase == "stock-small" and row["generation"] != job["generation"]:
            raise ValueError("native stock generation budget differs")


def snapshot(source, target):
    target.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for p in sorted(source.rglob("*")):
        if not p.is_file() or p.suffix not in {".json", ".jsonl", ".gz", ".log"}:
            continue
        name = p.relative_to(source)
        dest = target / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and sha(dest) != sha(p):
            raise ValueError("reference snapshot changed")
        if not dest.exists():
            shutil.copy2(p, dest)
        hashes[str(name)] = sha(dest)
    return hashes


def write_profile_gate(root, bundle, declaration, decisions):
    """Bind the shared launcher to the actual frozen natural panel and its gates."""
    if set(decisions) != set(WINDOWS) or any(d["declared_window"] != w for w, d in decisions.items()):
        raise ValueError("natural qualification population differs")
    value = dict(
        scope=declaration["format"],
        declaration_sha256=digest(declaration),
        runtime_sha256=digest(bundle),
        plan_sha256=natural.PLAN,
        checkpoint_sha256=CHECKPOINT,
        qualifications={str(w): d for w, d in decisions.items()},
        forced_intervention=True,
        original_service_transfers=0,
        confirmation_release_authority=False,
    )
    path = root / "quality-gate.json"
    if path.exists() and read(path) != value:
        raise ValueError("natural profile gate changed")
    if not path.exists():
        save(path, value)
    return value


def profile_intent(bundle, window, decision):
    jobs = [j for j in bundle["natural"]["plan"]["items"] if j["declared_window"] == window]
    if not decision["qualified"] or len(jobs) != 2 or len({j["uid"] for j in jobs}) != 2:
        raise ValueError("natural profile requires qualified exact two-question panel")
    return dict(
        planned_prompt_ids=[j["uid"] for j in jobs],
        planned_native_controls=2,
        planned_selective_requests=4,
        planned_native_fallback_requests=0,
        additional_native_head_captures=4,
        bounded_donor_forwards=4,
        planned_candidate_arm="forced-linked-intervention",
        max_donor_tokens=1024,
        planned_timing_requests=2,
        planned_mapped_answers=2,
        planned_evidence_only_answers=2,
        qualification_sha256=digest(decision),
        confirmation_release_authority=False,
    )


def run(config):
    root = Path(config["output"])
    original = Path(config["original_natural_root"])
    with (root / "supervisor.lock").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bundle = read(root / "runtime-only.json")
        declaration = read(root / "predeclaration.json")
        if digest(bundle) != declaration["runtime_sha256"] or digest(declaration) != config["declaration_sha256"]:
            raise ValueError("natural linked freeze changed")
        save(root / "status.json", dict(stage="waiting_for_original_natural_terminal"))
        while not (original / "status.json").exists() or read(original / "status.json").get("stage") not in {
            "complete",
            "failed",
            "error",
        }:
            time.sleep(20)
        # Serializes against any attempted original-run recovery as well as this lane.
        with (original / "supervisor.lock").open("a") as predecessor:
            fcntl.flock(predecessor, fcntl.LOCK_EX)
            decisions = {}
            for window in WINDOWS:
                (root / str(window)).mkdir(exist_ok=True)
                save(root / "status.json", dict(stage="waiting_for_linked_window_qualification", window=window))
                while True:
                    decision = gate(Path(config["linked_followup_root"]) / str(window), window)
                    if decision is not None:
                        break
                    time.sleep(20)
                save(root / str(window) / "qualification.json", decision)
                decisions[window] = decision
            if any(d["qualified"] for d in decisions.values()):
                write_profile_gate(root, bundle, declaration, decisions)
            for window in WINDOWS:
                decision = decisions[window]
                if not decision["qualified"]:
                    continue
                ref_config = read(original / "config.json")
                ref_config.update(
                    code=config["code"],
                    inputs=str(original / "runtime-only.json"),
                    backend_module="kvt_vllm.inkling_natural_quality_runtime",
                    native_case_count=2,
                    stock_case_count=2,
                    stock_full_answers=True,
                    stock_container_prefix="inkling-natural-linked-reference",
                )
                original_bundle = read(original / "runtime-only.json")
                if original_bundle != bundle["natural"]:
                    raise ValueError("native reference source plan differs")
                spec = next(p for p in ref_config["profiles"] if p["length"] == window)
                reuse = {}
                for phase in ("mini", "small", "stock-small"):
                    directory = phase_directory(original, window, phase)
                    state = reference_state(directory)
                    save(root / "status.json", dict(stage="native_reference_" + state, window=window, phase=phase))
                    if state == "missing":
                        claim = original / "linked-reference-claims" / f"{window}-{phase}.json"
                        claim.parent.mkdir(exist_ok=True)
                        with claim.open("x") as f:
                            json.dump(
                                dict(owner=str(root), window=window, phase=phase, original_plan_sha256=natural.PLAN), f
                            )
                        with common.acquire(config, root):
                            if phase == "stock-small":
                                stock(ref_config, spec, original, original_bundle)
                            else:
                                common.standalone(ref_config, spec, original, phase)
                    if reference_state(directory) != "complete":
                        raise ValueError("native phase incomplete")
                    validate_reference(
                        directory,
                        phase,
                        [j for j in original_bundle["plan"]["items"] if j["declared_window"] == window],
                        ref_config["revisions"]["small" if phase == "stock-small" else phase],
                    )
                    reuse[phase] = dict(
                        prior_state=state,
                        original_path=str(directory),
                        files=snapshot(directory, root / str(window) / "references" / phase),
                    )
                save(root / str(window) / "reference-reuse.json", reuse)
                candidate = dict(
                    config,
                    inputs=str(root / "runtime-only.json"),
                    backend_module=MODULE,
                    separate_profile_stores=True,
                    panel_intent=profile_intent(bundle, window, decision),
                )
                save(root / "status.json", dict(stage="queued_for_gpu_lease", window=window))
                with common.acquire(config, root):
                    run_profile(
                        candidate,
                        dict(
                            length=window,
                            small_kv_bytes=13 * 2**30,
                            mini_kv_bytes=6 * 2**30,
                            receiver_max_model_len=8192,
                        ),
                        root,
                    )
                    if read(root / "profiles" / str(window) / "outcome.json")["status"] != "complete":
                        raise ValueError("natural linked profile failed")
                save(
                    root / str(window) / "model-complete.json",
                    dict(complete=True, n=2, forced_intervention=True, service_transfer_n=0),
                )
        save(root / "status.json", dict(stage="model_work_complete_gpu_released", confirmation_release_authority=False))
        publish(config, root)
        save(root / "status.json", dict(stage="complete", readback_verified=True, confirmation_release_authority=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "run"])
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    cfg = read(args.config)
    if args.mode == "prepare":
        bundle, decl = prepare(Path(cfg["frozen_inputs"]), Path(cfg["models"]) / "Mini/tokenizer.json")
        if digest(decl) != cfg["declaration_sha256"]:
            raise ValueError("natural linked pre-query freeze mismatch")
        stage_offline(Path(cfg["frozen_inputs"]), Path(cfg["output"]))
        save(Path(cfg["output"]) / "runtime-only.json", bundle)
        save(Path(cfg["output"]) / "predeclaration.json", decl)
    else:
        try:
            run(cfg)
        except BaseException as error:
            save(Path(cfg["output"]) / "status.json", dict(stage="failed", error=repr(error), automatic_retry=False))
            raise
