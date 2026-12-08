"""One synthetic warmup and balanced exact-ID stock compiled Small 64K timings."""

from __future__ import annotations

import argparse
import fcntl
import gzip
import json
import statistics
import subprocess as sp
import tarfile
import time
from pathlib import Path

from scripts import inkling_vllm_native_timing as native
from scripts.inkling_confirmation_run import IMAGE, publish_file, read, save, sha
from scripts.inkling_long_quality_runner import acquire
from scripts.inkling_quality import digest

PLAN = "9b61928fe8b607a06afca2efd1d12d077db15d881195fc6d15b3244daa69a29c"
ORDERS = [[0, 1, 2], [1, 2, 0], [2, 0, 1]]
SCOPE = "stock-small-64k-synthetic-prewarm-balanced9-v1"


def freeze(bundle, baseline):
    plan = bundle["plan"]
    if plan["plan_sha256"] != PLAN or digest({k: v for k, v in plan.items() if k != "plan_sha256"}) != PLAN:
        raise ValueError("foreign frozen long9 plan")
    jobs = [j for j in plan["items"] if j["declared_window"] == 65536]
    if len(jobs) != 3 or len({j["uid"] for j in jobs}) != 3:
        raise ValueError("need exact three original64K jobs")
    ids = [1000 + i % 113 for i in range(65000)]
    for j in jobs:
        original = j["boundary"]["input_ids"]
        if digest(original) != j["boundary"]["input_ids_sha256"] or ids[:12] == original[:12] or ids == original:
            raise ValueError("warm input overlaps benchmark prefix or original IDs changed")
    warm = dict(
        input_ids=ids,
        input_ids_sha256=digest(ids),
        token_count=len(ids),
        head_tokens=12,
        body_tokens=64924,
        tail_tokens=64,
        generator="[1000+i%113 for i in range(65000)]",
        benchmark_text_used=False,
        no_benchmark_prefix_overlap=True,
    )
    return dict(
        scope=SCOPE,
        original_plan_sha256=PLAN,
        jobs=jobs,
        warmup=warm,
        orders=ORDERS,
        synthetic_warmup_requests=1,
        benchmark_timing_requests=9,
        output_tokens_each=1,
        batch_size=1,
        prefix_caching=False,
        automatic_retry=False,
        baseline=baseline,
        startup_and_warmup_excluded_from_warmed_request_ratios=True,
        confirmation_release_authority=False,
    )


def collect_one(root, ids, uid, request_id, deployment, phase, cycle=None, position=None):
    root.mkdir(parents=True, exist_ok=True)
    with (root / (request_id + ".intent.json")).open("x") as f:
        json.dump(dict(uid=uid, request_id=request_id, input_ids_sha256=digest(ids), phase=phase), f)
    before = native.fetch("/metrics")
    native.native(native.metrics(before))
    record = native.stream_request(
        dict(input_ids=ids, id=uid, prompt_sha256=digest(ids)), return_token_ids=True, request_id=request_id
    )
    deadline = time.monotonic() + 20
    while True:
        after = native.fetch("/metrics")
        metrics = native.metric_evidence(native.metrics(before), native.metrics(after), len(ids))
        if metrics["verified"] or time.monotonic() >= deadline:
            break
        time.sleep(0.25)
    tokens = [t for f in record["frames"] for c in f.get("choices", []) for t in (c.get("token_ids") or [])]
    record.update(
        uid=uid,
        phase=phase,
        cycle=cycle,
        position=position,
        actual_input_ids=ids,
        original_input_ids_sha256=digest(ids),
        first_token_ids=tokens,
        metrics=metrics,
        deployment_sha256=digest(deployment),
        fresh_request_cache=True,
        prefix_caching=False,
    )
    for name, text in [("before", before), ("after", after)]:
        with gzip.open(root / (request_id + "." + name + ".metrics.gz"), "wt") as f:
            f.write(text)
    save(root / (request_id + ".json"), record)
    if record["status"] != "ok" or not metrics["verified"] or len(tokens) != 1:
        raise ValueError("actual stock request/uncached prefill proof failed: " + request_id)
    native.native(native.metrics(after))
    return record


def summary(records, warmup, startup_seconds, predeclaration_sha):
    if len(records) != 9 or len({r["client_request_id"] for r in records}) != 9:
        raise ValueError("incomplete or repeated warmed requests")
    by_uid = {u: [r for r in records if r["uid"] == u] for u in {r["uid"] for r in records}}
    if len(by_uid) != 3 or any(len(v) != 3 for v in by_uid.values()):
        raise ValueError("unbalanced actual sample counts")
    cycles = [
        dict(cycle=i, order=ORDERS[i], total_client_ttft_ms=sum(r["ttft_ms"] for r in records if r["cycle"] == i))
        for i in range(3)
    ]
    return dict(
        scope=SCOPE,
        n=9,
        unique_prompts=3,
        synthetic_warmup_requests=1,
        predeclaration_sha256=predeclaration_sha,
        startup_seconds=startup_seconds,
        synthetic_warmup_ttft_ms=warmup["ttft_ms"],
        synthetic_warmup_request_ms=warmup["request_ms"],
        synthetic_warmup_engine_prefill_ms=warmup["metrics"]["engine_prefill_ms"],
        cycles=cycles,
        total_warmed_client_ttft_ms=sum(r["ttft_ms"] for r in records),
        mean_triplet_total_ms=sum(r["ttft_ms"] for r in records) / 3,
        per_uid={
            u: dict(
                n=3,
                median_client_ttft_ms=statistics.median(r["ttft_ms"] for r in v),
                median_engine_prefill_ms=statistics.median(r["metrics"]["engine_prefill_ms"] for r in v),
                attempts=[r["client_request_id"] for r in v],
            )
            for u, v in by_uid.items()
        },
        prefix_caching=False,
        all_original_tokens_computed_each_request=True,
        previous_zero_warm_result_unchanged=True,
        no_quality_claim=True,
        confirmation_release_authority=False,
    )


def prepare(config, *, build_freeze=freeze, baseline_window=65536):
    root = Path(config["output"])
    root.mkdir(parents=True, exist_ok=True)
    source = Path(config["baseline_root"])
    bundle = read(source / "runtime-only.json")
    old = source / "stock-small" / str(baseline_window)
    baseline = dict(
        deployment_sha256=sha(old / "deployment.json"),
        summary_sha256=sha(old / "summary.json"),
        launch_sha256=sha(old / "launch.json"),
        zero_warm_total_ms=read(old / "summary.json")["total_client_ttft_ms"],
    )
    value = build_freeze(bundle, baseline)
    path = root / "predeclaration.json"
    if path.exists():
        if read(path) != value:
            raise ValueError("predeclaration changed")
    else:
        save(path, value)
    for name in ["deployment.json", "summary.json", "launch.json"]:
        save(root / ("baseline-" + name), read(old / name))
    save(
        root / "source-pins.json", dict(script_sha256=sha(Path(__file__)), collector_sha256=sha(Path(native.__file__)))
    )
    prefix = config["archive"]
    for name in [
        "predeclaration.json",
        "source-pins.json",
        "config.json",
        "baseline-deployment.json",
        "baseline-summary.json",
        "baseline-launch.json",
    ]:
        publish_file(root / name, prefix + "/freeze/" + name)
    save(root / "freeze-verified.json", dict(readback_verified=True, predeclaration_sha256=sha(path)))
    publish_file(root / "freeze-verified.json", prefix + "/freeze/verified.json")
    return value


def run(config, *, build_freeze=freeze, summarize=summary, window=65536, orders=ORDERS, scope=SCOPE):
    root = Path(config["output"])
    value = prepare(config, build_freeze=build_freeze, baseline_window=window)
    benchmark_requests = sum(map(len, orders))
    with (root / "supervisor.lock").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (root / "intent.json").exists():
            raise ValueError("existing attempt: no automatic repeat")
        save(root / "status.json", dict(stage="waiting_shared_gpu_lease", requests=benchmark_requests + 1))
        with acquire(config, root):
            save(
                root / "intent.json",
                dict(
                    predeclaration_sha256=sha(root / "predeclaration.json"),
                    requests=benchmark_requests + 1,
                    automatic_retry=False,
                ),
            )
            native.configure_profile("small")
            native.MAX_MODEL_LEN = window + 1
            native.CONTAINER = config["container"]
            native.URL = "http://127.0.0.1:" + str(config["port"])
            command = read(root / "baseline-launch.json")["command"][:]
            command[command.index("--name") + 1] = native.CONTAINER
            command[command.index("-p") + 1] = f"127.0.0.1:{config['port']}:8000"
            if IMAGE not in command or "--enforce-eager" in command or "--no-enable-prefix-caching" not in command:
                raise ValueError("baseline is not exact stock compiled configuration")
            cid = None
            started = time.monotonic()
            records = []
            try:
                save(root / "status.json", dict(stage="starting_stock_compiled_small"))
                cid = sp.check_output(command, text=True).strip()
                save(root / "launch.json", dict(cid=cid, command=command))
                deadline = time.monotonic() + 1800
                while True:
                    if (
                        sp.check_output(
                            ["sudo", "-n", "docker", "inspect", cid, "--format", "{{.State.Running}}"], text=True
                        ).strip()
                        != "true"
                    ):
                        raise RuntimeError("stock container stopped")
                    try:
                        native.fetch("/health")
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise TimeoutError("stock startup") from None
                        time.sleep(5)
                startup = time.monotonic() - started
                deployment = native.deployment()
                baseline = read(root / "baseline-deployment.json")
                if deployment["command"] != baseline["command"] or deployment["hostname"] != baseline["hostname"]:
                    raise ValueError("actual stock launch or host differs from original baseline")
                save(root / "deployment.json", deployment)
                save(root / "startup.json", dict(seconds=startup))
                run_id = digest([scope, sha(root / "predeclaration.json")])[:16]
                save(root / "status.json", dict(stage="synthetic_warmup", benchmark_requests_completed=0))
                warm = collect_one(
                    root / "measurements",
                    value["warmup"]["input_ids"],
                    "synthetic-nonbenchmark",
                    run_id + "-warm",
                    deployment,
                    "warmup",
                )
                for cycle, order in enumerate(orders):
                    for position, index in enumerate(order):
                        job = value["jobs"][index]
                        rid = f"{run_id}-c{cycle}-p{position}"
                        save(
                            root / "status.json",
                            dict(
                                stage="warmed_benchmark_timing",
                                cycle=cycle,
                                position=position,
                                benchmark_requests_completed=len(records),
                            ),
                        )
                        records.append(
                            collect_one(
                                root / "measurements",
                                job["boundary"]["input_ids"],
                                job["uid"],
                                rid,
                                deployment,
                                "benchmark",
                                cycle,
                                position,
                            )
                        )
                save(root / "summary.json", summarize(records, warm, startup, sha(root / "predeclaration.json")))
                save(
                    root / "outcome.json",
                    dict(status="complete", benchmark_requests=benchmark_requests, synthetic_requests=1),
                )
            finally:
                if cid:
                    sp.run(["sudo", "-n", "docker", "stop", "-t", "20", cid], check=True, stdout=sp.DEVNULL, timeout=40)
                    with (root / "server.log").open("w") as f:
                        sp.run(["sudo", "-n", "docker", "logs", cid], stdout=f, stderr=sp.STDOUT, timeout=30)
        save(root / "status.json", dict(stage="publishing_gpu_released"))
        files = [
            p
            for p in root.rglob("*")
            if p.is_file()
            and p.suffix in [".json", ".gz", ".log"]
            and "code" not in p.relative_to(root).parts
            and p.name != "evidence.tar.gz"
        ]
        archive = root / "evidence.tar.gz"
        with tarfile.open(archive, "w:gz") as t:
            for p in sorted(files):
                t.add(p, arcname=p.relative_to(root), recursive=False)
        publish_file(archive, config["archive"] + "/evidence.tar.gz")
        save(
            root / "verified.json",
            dict(
                readback_verified=True,
                sha256=sha(archive),
                files={str(p.relative_to(root)): sha(p) for p in files},
                confirmation_release_authority=False,
            ),
        )
        publish_file(root / "verified.json", config["archive"] + "/verified.json")
        save(
            root / "status.json",
            dict(
                stage="complete",
                receipt=config["archive"] + "/verified.json",
                receipt_sha256=sha(root / "verified.json"),
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--prepare-only", action="store_true")
    a = p.parse_args()
    c = read(a.config)
    try:
        if a.prepare_only:
            prepare(c)
        else:
            run(c)
    except BaseException as e:
        save(Path(c["output"]) / "status.json", dict(stage="failed", error=repr(e), automatic_retry=False))
        raise
