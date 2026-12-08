"""Final finite stock-only prewarm: one synthetic request and four fixed originals."""

from __future__ import annotations

import argparse
import fcntl
import gzip
import json
import shutil
import subprocess as sp
import time
from pathlib import Path

from scripts import inkling_stock_warm64 as common
from scripts.inkling_compact_timing_runner import save
from scripts.inkling_delta_screen import publish
from scripts.inkling_delta_stock_recovery import PLAN, actual_candidate, check_origin, digest, export, read
from scripts.inkling_long_quality_runner import acquire
from scripts.inkling_selective_timing_runner import sha

SCOPE = "delta-dev4-final-solo-stock-prewarm1-then-fixed4-v1"
WARM_TOKENS = 16384
TERMINAL = ("model_complete_waiting_native_budget_join", "failed")


def freeze(bundle, candidate, baseline):
    plan = bundle["plan"]
    assert plan["plan_sha256"] == PLAN == digest({k: v for k, v in plan.items() if k != "plan_sha256"})
    jobs = plan["items"]
    assert len(jobs) == 4 and [j["uid"] for j in jobs] == [r["uid"] for r in candidate["rows"]]
    ids = [1000 + i % 113 for i in range(WARM_TOKENS)]
    for job in jobs:
        actual = job["boundary"]["input_ids"]
        assert digest(actual) == job["boundary"]["input_ids_sha256"] and actual[:12] != ids[:12]
        assert len(actual) < WARM_TOKENS < 32769
    return dict(
        scope=SCOPE,
        original_plan_sha256=PLAN,
        jobs=jobs,
        orders=[[0, 1, 2, 3]],
        warmup=dict(
            input_ids=ids,
            input_ids_sha256=digest(ids),
            token_count=WARM_TOKENS,
            generator="[1000+i%113 for i in range(16384)]",
            benchmark_text_used=False,
            no_benchmark_prefix_overlap=True,
        ),
        synthetic_warmup_requests=1,
        benchmark_timing_requests=4,
        new_delta_requests=0,
        new_current_v2_requests=0,
        output_tokens_each=1,
        batch_size=1,
        prefix_caching=False,
        automatic_retry=False,
        maximum_model_length=32769,
        sampling=dict(temperature=0, seed=42, max_tokens=1, n=1, ignore_eos=True, return_token_ids=True),
        baseline=baseline,
        preserved_candidate=candidate,
        startup_and_warmup_excluded_from_warm_ratios=True,
        relative_original_uid_order_matches_existing_warm_delta=True,
        no_quality_or_confirmation_authority=True,
        final_timing_lane=True,
        no_further_automatic_experiments=True,
    )


def check_baseline(config):
    base = Path(config["stock_baseline"])
    for name, pin in config["baseline_files"].items():
        assert sha(base / name) == pin, "stock baseline changed: " + name
    assert read(base / "stock-small/32768/outcome.json")["status"] == "complete"
    return base


def prepare(config):
    old = check_origin(config)
    base = check_baseline(config)
    root = Path(config["output"])
    root.mkdir(parents=True, exist_ok=True)
    assert not (root / "predeclaration.json").exists(), "already frozen"
    candidate = actual_candidate(old)
    baseline = {
        name: sha(base / "stock-small/32768" / name) for name in ("deployment.json", "launch.json", "summary.json")
    }
    value = freeze(read(old / "runtime-only.json"), candidate, baseline)
    save(root / "predeclaration.json", value)
    for name, pin in config["baseline_files"].items():
        target = root / "baseline-reference" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(base / name, target)
        assert sha(target) == pin
    save(
        root / "input-freeze.json",
        dict(
            predeclaration_sha256=sha(root / "predeclaration.json"),
            original_files=config["original_files"],
            baseline_files=config["baseline_files"],
            collector_sha256=sha(Path(common.__file__)),
            native_collector_sha256=sha(Path(common.native.__file__)),
            model_calls=0,
        ),
    )


def wait_priority(config):
    root = Path(config["output"])
    while True:
        path = Path(config["cap_status"])
        if path.exists() and read(path).get("stage") in TERMINAL:
            return
        save(root / "status.json", dict(stage="waiting_active_cap_terminal", priority=str(path), new_model_requests=0))
        time.sleep(30)


def verify_record(directory, raw, ids, deployment, phase, position):
    assert raw["status"] == "ok" and raw["actual_input_ids"] == ids and raw["original_input_ids_sha256"] == digest(ids)
    assert raw["phase"] == phase and raw["position"] == position and raw["prefix_caching"] is False
    assert len(raw["first_token_ids"]) == 1 and raw["deployment_sha256"] == digest(deployment)
    rid = raw["client_request_id"]
    assert all(f["id"] == "cmpl-" + rid for f in raw["frames"])
    with gzip.open(directory / (rid + ".before.metrics.gz"), "rt") as f:
        before = common.native.metrics(f.read())
    with gzip.open(directory / (rid + ".after.metrics.gz"), "rt") as f:
        after = common.native.metrics(f.read())
    evidence = common.native.metric_evidence(before, after, len(ids))
    assert evidence["verified"]
    return evidence


def summarize(config):
    old = check_origin(config)
    base = check_baseline(config)
    root = Path(config["output"])
    value = read(root / "predeclaration.json")
    assert value == freeze(read(old / "runtime-only.json"), actual_candidate(old), value["baseline"])
    dep = read(root / "deployment.json")
    prior = read(base / "stock-small/32768/deployment.json")
    assert dep["command"] == prior["command"] and dep["hostname"] == prior["hostname"]
    assert (
        dep["image"] == prior["image"]
        and dep["revision"] == prior["revision"]
        and dep["model_config_sha256"] == prior["model_config_sha256"]
    )
    assert "--enforce-eager" not in dep["command"] and "--no-enable-prefix-caching" in dep["command"]
    measurement = root / "measurements"
    rid = digest([SCOPE, sha(root / "predeclaration.json")])[:16]
    common.native.configure_profile("small")
    warm = read(measurement / (rid + "-warm.json"))
    verify_record(measurement, warm, value["warmup"]["input_ids"], dep, "warmup", None)
    rows = []
    for i, job in enumerate(value["jobs"]):
        raw = read(measurement / (rid + f"-p{i}.json"))
        assert raw["uid"] == job["uid"]
        proof = verify_record(measurement, raw, job["boundary"]["input_ids"], dep, "benchmark", i)
        original = value["preserved_candidate"]["rows"][i]
        rows.append(
            dict(
                original,
                stock_warm_client_ttft_ms=raw["ttft_ms"],
                stock_warm_engine_prefill_ms=proof["engine_prefill_ms"],
                stock_warm_over_delta=raw["ttft_ms"] / original["warm_delta_ms"],
                stock_request_id=raw["client_request_id"],
            )
        )
    assert len(list(measurement.glob("*.intent.json"))) == 5
    total = sum(r["stock_warm_client_ttft_ms"] for r in rows)
    result = dict(
        scope=SCOPE,
        complete=True,
        n=4,
        rows=rows,
        orders=value["orders"],
        synthetic_warmup_requests=1,
        benchmark_timing_requests=4,
        new_delta_requests=0,
        new_current_v2_requests=0,
        stock_warm_total_client_ttft_ms=total,
        preserved_delta_warm_total_ms=value["preserved_candidate"]["warm_delta_total_ms"],
        preserved_current_v2_warm_total_ms=value["preserved_candidate"]["warm_current_v2_total_ms"],
        stock_warm_over_delta_total=total / value["preserved_candidate"]["warm_delta_total_ms"],
        preserved_cold_delta_setup_and_audit_ms=value["preserved_candidate"]["cold_delta_setup_and_audit_ms"],
        stock_startup_seconds=read(root / "startup.json")["seconds"],
        stock_synthetic_warmup_ttft_ms=warm["ttft_ms"],
        stock_synthetic_warmup_request_ms=warm["request_ms"],
        stock_synthetic_warmup_prefill_ms=warm["metrics"]["engine_prefill_ms"],
        same_host=dep["hostname"].strip(),
        baseline_compiled=True,
        prefix_caching=False,
        timing_scope="one synthetic warmup then four fresh full-original stock requests, paired by unchanged IDs with previously measured warm delta/current",
        synthetic_input_independent_of_panel=True,
        no_quality_or_confirmation_authority=True,
        previous_zero_warm_stock_and_failed_attempt_unchanged=True,
        no_further_automatic_experiments=True,
    )
    save(root / "summary.json", result)
    return result


def run(config):
    root = Path(config["output"])
    with (root / "supervisor.lock").open("a") as own:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not (root / "intent.json").exists(), "already attempted, no retry"
        for name, pin in config["source_sha256"].items():
            assert sha(Path(config["code"]) / name) == pin
        old = check_origin(config)
        base = check_baseline(config)
        value = read(root / "predeclaration.json")
        assert value == freeze(read(old / "runtime-only.json"), actual_candidate(old), value["baseline"])
        while True:
            wait_priority(config)
            save(root / "status.json", dict(stage="queued_for_shared_gpu_lease", model_requests=5))
            lease = acquire(config, root)
            if read(config["cap_status"]).get("stage") in TERMINAL:
                break
            lease.close()
        cid = None
        try:
            with (root / "intent.json").open("x") as f:
                json.dump(
                    dict(predeclaration_sha256=sha(root / "predeclaration.json"), requests=5, automatic_retry=False), f
                )
            native = common.native
            native.configure_profile("small")
            native.MAX_MODEL_LEN = 32769
            native.CONTAINER = config["container"]
            native.URL = "http://127.0.0.1:" + str(config["port"])
            command = read(base / "stock-small/32768/launch.json")["command"][:]
            command[command.index("--name") + 1] = native.CONTAINER
            command[command.index("-p") + 1] = f"127.0.0.1:{config['port']}:8000"
            assert (
                common.IMAGE in command and "--enforce-eager" not in command and "--no-enable-prefix-caching" in command
            )
            started = time.monotonic()
            save(root / "status.json", dict(stage="starting_compiled_stock"))
            cid = sp.check_output(command, text=True).strip()
            save(root / "launch.json", dict(command=command, cid=cid))
            deadline = time.monotonic() + 1800
            while True:
                assert (
                    sp.check_output(
                        ["sudo", "-n", "docker", "inspect", cid, "--format", "{{.State.Running}}"], text=True
                    ).strip()
                    == "true"
                )
                try:
                    native.fetch("/health")
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("compiled stock startup") from None
                    time.sleep(5)
            dep = native.deployment()
            prior = read(base / "stock-small/32768/deployment.json")
            assert dep["command"] == prior["command"] and dep["hostname"] == prior["hostname"]
            save(root / "deployment.json", dep)
            save(root / "startup.json", dict(seconds=time.monotonic() - started))
            rid = digest([SCOPE, sha(root / "predeclaration.json")])[:16]
            save(root / "status.json", dict(stage="synthetic_warmup", benchmark_requests_completed=0))
            common.collect_one(
                root / "measurements",
                value["warmup"]["input_ids"],
                "synthetic-nonpanel-16384",
                rid + "-warm",
                dep,
                "warmup",
            )
            for i, job in enumerate(value["jobs"]):
                save(root / "status.json", dict(stage="warmed_stock4", position=i, benchmark_requests_completed=i))
                common.collect_one(
                    root / "measurements",
                    job["boundary"]["input_ids"],
                    job["uid"],
                    rid + f"-p{i}",
                    dep,
                    "benchmark",
                    0,
                    i,
                )
            save(root / "outcome.json", dict(status="complete", requests=5, benchmark_requests=4, synthetic_requests=1))
        except Exception as error:
            save(root / "outcome.json", dict(status="error", error=repr(error), automatic_retry=False))
        finally:
            if cid:
                sp.run(["sudo", "-n", "docker", "stop", "-t", "20", cid], check=True, stdout=sp.DEVNULL, timeout=40)
                with (root / "server.log").open("w") as f:
                    sp.run(["sudo", "-n", "docker", "logs", cid], stdout=f, stderr=sp.STDOUT, timeout=30)
            lease.close()
        if read(root / "outcome.json")["status"] == "complete":
            try:
                summarize(config)
            except Exception as error:
                save(root / "verification-error.json", dict(error=repr(error)))
        save(
            root / "status.json", dict(stage="terminal", gpu_lease_released=True, no_further_automatic_experiments=True)
        )
        export(config)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "run", "publish", "summarize"])
    p.add_argument("--config", type=Path, required=True)
    a = p.parse_args()
    {"prepare": prepare, "run": run, "publish": publish, "summarize": summarize}[a.mode](read(a.config))
