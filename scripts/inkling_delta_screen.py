"""Finite exact-state delta dev4 screen; no quality answers, tuning or sealed data."""

from __future__ import annotations

import argparse
import copy
import fcntl
import json
import subprocess as sp
import tarfile
import time
from pathlib import Path

from scripts.inkling_compact_timing_runner import save
from scripts.inkling_long_quality_runner import acquire
from scripts.inkling_long_quality_stock import run as stock_run
from scripts.inkling_selective_timing_runner import run_profile, sha

ORIGINAL_PLAN = "2837f7b788336c5244f3113b097747cf2c71b2e71f6d9478e879561689875d93"
ROUTES = "4f8fe72bb9dc97e07c44c385d94244146dee92ec09616ccfeab044a1e9322263"
SELECTOR = "f3f485d7a8a4f03099c6beeec56b4d6c1e27e708117278fc2652256b2582d0fe"


def read(p):
    return json.loads(Path(p).read_text())


def prepare(config):
    from tokenizers import Tokenizer

    from kvt_vllm import inkling_linked_anchor_runtime as anchor
    from kvt_vllm.inkling_delta_runtime import SCOPE, implementation
    from kvt_vllm.inkling_pilot import check_plan, freeze_plan
    from kvt_vllm.inkling_transfer import digest
    from scripts.inkling_confirmation_release import CHECKPOINT_SHA256

    root = Path(config["output"])
    root.mkdir(parents=True, exist_ok=True)
    if (root / "runtime-only.json").exists():
        raise ValueError("already frozen")
    original = read(config["original_plan"])
    check_plan(original)
    if (
        original["plan_sha256"] != ORIGINAL_PLAN
        or sha(config["frozen_routes"]) != ROUTES
        or sha(Path(anchor.__file__).with_name("inkling_linked_anchors.py")) != SELECTOR
    ):
        raise ValueError("original development policy inputs changed")
    routes = read(config["frozen_routes"])["routes"]
    jobs = [copy.deepcopy(j) for j in original["items"] if routes[j["uid"]]["route"] == "transfer"][:4]
    assert len(jobs) == 4
    tok = Tokenizer.from_file(config["tokenizer"])
    tok.no_padding()
    tok.no_truncation()
    frozen = {}
    for j in jobs:
        j["declared_window"] = 32768
        selected = anchor.routed_selection(j, tok, {})
        assert selected["prefix_length"] == 44 and len(selected["memory"]["bins"]) == 32
        frozen[j["uid"]] = dict(
            donor=digest(selected["selective"]["donor_input_ids"]),
            receiver=digest(selected["boundary"]["input_ids"]),
            spans=selected["memory"]["native_evidence_spans"],
        )
    plan = freeze_plan(
        dict(
            kind="matched-latency",
            items=jobs,
            original_plan_sha256=ORIGINAL_PLAN,
            selection="first four original ordered frozen-transfer IDs; no scores consulted",
        )
    )
    save(root / "runtime-only.json", dict(plan=plan, freeze=frozen, scope=SCOPE))
    save(
        root / "quality-gate.json",
        dict(
            valid=True,
            timing_and_physical_equivalence_only=True,
            no_quality_or_confirmation_authority=True,
            plan_sha256=plan["plan_sha256"],
            original_plan_sha256=ORIGINAL_PLAN,
            frozen_routes_sha256=ROUTES,
            checkpoint_sha256=CHECKPOINT_SHA256,
            selector_sha256=SELECTOR,
            implementation_sha256=implementation(),
            exact_head_sha256=digest(jobs[0]["boundary"]["input_ids"][:12]),
            requests=dict(
                compiled_stock=4,
                current_v2=8,
                delta=8,
                bounded_donor=16,
                delta_native_head_on_miss=1,
                current_native_head=8,
            ),
            rules=dict(
                all_four_greedy_tokens_equal=True,
                physical_all_states_all_ranks=True,
                no_retry=True,
                stop_on_parity_failure=True,
                cold="first actual delta including native head/template construction and physical audit",
                warm="four pairs after verified four-case parity; setup reported separately",
            ),
        ),
    )


def export(config):
    root = Path(config["output"])
    dest = Path(config["export"])
    dest.mkdir(parents=True, exist_ok=True)
    files = {}
    with tarfile.open(dest / "evidence.tar.gz", "w:gz") as tf:
        for p in sorted(root.rglob("*")):
            if (
                p.is_file()
                and "code" not in p.relative_to(root).parts
                and "store" not in p.relative_to(root).parts
                and p.suffix in (".json", ".jsonl", ".log", ".gz")
            ):
                name = str(p.relative_to(root))
                tf.add(p, arcname=name)
                files[name] = sha(p)
    save(
        dest / "export-complete.json",
        dict(archive_sha256=sha(dest / "evidence.tar.gz"), files=files, no_confirmation_authority=True),
    )


def summarize(config):
    root = Path(config["output"])
    measure = root / "profiles/32768/measurements"
    stock = root / "stock-small/32768"
    result = dict(
        scope="exact-state delta dev4",
        stock_status=read(stock / "outcome.json"),
        candidate_status=read(root / "profiles/32768/outcome.json"),
        no_quality_claim=True,
    )
    if result["candidate_status"]["status"] == "complete":
        result.update(read(measure / "summary.json"))
        assert read(measure / "parity.json")["passed"] and result["mapped_requests"] == 16
        delta = next(r for r in result["records"] if r["label"] == result["cold_first_template_record"])
        result["cold_first_delta_with_setup_and_audit_ms"] = delta["client_ttft_ms"]
        result["current_v2_over_delta_warm_total"] = (
            result["warm_totals"]["current_v2"] / result["warm_totals"]["delta"]
        )
        if result["stock_status"]["status"] == "complete":
            stock_summary = read(stock / "summary.json")
            assert {r["uid"] for r in stock_summary["rows"]} == {r["uid"] for r in result["records"]}
            deployment = read(stock / "deployment.json")
            measured = read(measure / "deployment.json")
            assert deployment["hostname"].strip() == measured["small"]["hostname"] == measured["mini"]["hostname"]
            assert "--enforce-eager" not in deployment["command"]
            originals = {
                j["uid"]: j["boundary"]["input_ids"] for j in read(root / "runtime-only.json")["plan"]["items"]
            }
            for row in stock_summary["rows"]:
                raw = read(stock / row["raw"])
                assert raw["actual_input_ids"] == originals[row["uid"]] and raw["metrics"]["verified"]
            result["compiled_stock_total_ms"] = stock_summary["total_client_ttft_ms"]
            result["compiled_stock_over_delta_warm_total"] = (
                stock_summary["total_client_ttft_ms"] / result["warm_totals"]["delta"]
            )
            result["stock_and_candidate_clocks_different_sessions_same_host"] = True
    save(root / "summary.json", result)


def run(config):
    root = Path(config["output"])
    with (root / "supervisor.lock").open("a") as own:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name, pin in config["source_sha256"].items():
            if sha(Path(config["code"]) / name) != pin:
                raise ValueError("source changed " + name)
        assert read(root / "quality-gate.json")["valid"]
        spec = dict(
            length=32768,
            receiver_max_model_len=8192,
            native_max_model_len=32769,
            small_kv_bytes=13 * (1 << 30),
            mini_kv_bytes=6 * (1 << 30),
        )
        for name in ("stock", "candidate"):
            outcome = root / (name + "-phase-outcome.json")
            if outcome.exists():
                continue
            if (root / (name + "-phase-intent.json")).exists():
                save(outcome, dict(status="interrupted_previous_attempt", automatic_retry=False))
                continue
            save(root / "status.json", dict(stage="queued_for_gpu_lease", phase=name))
            lease = acquire(config, root)
            try:
                with (root / (name + "-phase-intent.json")).open("x") as f:
                    json.dump(dict(phase=name, automatic_retry=False), f)
                save(root / "status.json", dict(stage="running", phase=name))
                if name == "stock":
                    stock_run(config, spec, root, read(root / "runtime-only.json"))
                else:
                    run_profile(config, spec, root)
                save(outcome, dict(status="terminal"))
            except Exception as error:
                save(outcome, dict(status="error", error=repr(error)))
            finally:
                lease.close()
        try:
            summarize(config)
        except Exception as error:
            save(root / "verification-error.json", dict(error=repr(error)))
        save(root / "status.json", dict(stage="terminal", gpu_lease_released=True, quality_requests=0))
        export(config)


def publish(config):
    from scripts.inkling_anchor_speed_publish import publish_cell

    root = Path(config["output"])
    root.mkdir(parents=True, exist_ok=True)
    with (root / "publisher.lock").open("a") as own:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (root / "publication.json").exists():
            return
        while True:
            result = sp.run(
                ["rsync", "-rt", "--partial", "-e", config["ssh"], config["source"].rstrip("/") + "/", str(root) + "/"],
                stdout=sp.PIPE,
                stderr=sp.STDOUT,
                text=True,
            )
            (root / "last-pull.log").write_text(result.stdout)
            if result.returncode == 0 and (root / "export-complete.json").exists():
                break
            time.sleep(30)
        publish_cell(root, config["archive"])
        save(root / "status.json", dict(stage="complete", readback_verified=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "run", "publish"])
    p.add_argument("--config", type=Path, required=True)
    a = p.parse_args()
    {"prepare": prepare, "run": run, "publish": publish}[a.mode](read(a.config))
