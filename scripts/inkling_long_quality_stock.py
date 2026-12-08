"""Stock compiled Small controls for the frozen three-task long9 length cells."""

import gzip
import json
import subprocess as sp
import time

from scripts import inkling_vllm_native_timing as native
from scripts.inkling_compact_timing_runner import save


def collect(root, jobs, plan_sha, deployment):
    assert len(jobs) == 3 and len({j["uid"] for j in jobs}) == 3
    report = []
    for job in jobs:
        b = job["boundary"]
        ids = b["input_ids"]
        uid = job["uid"]
        assert native.sha(native.canonical(ids)) == b["input_ids_sha256"]
        key = native.sha(native.canonical(uid))
        with (root / (key + ".intent.json")).open("x") as f:
            json.dump(dict(uid=uid, original_sha256=b["input_ids_sha256"]), f)
        before = native.fetch("/metrics")
        native.native(native.metrics(before))
        row = native.stream_request(
            dict(input_ids=ids, id=uid, prompt_sha256=b["prompt_sha256"]), return_token_ids=True
        )
        deadline = time.monotonic() + 20
        while True:
            after = native.fetch("/metrics")
            evidence = native.metric_evidence(native.metrics(before), native.metrics(after), len(ids))
            if evidence["verified"] or time.monotonic() >= deadline:
                break
            time.sleep(0.25)
        tokens = [
            t for frame in row["frames"] for choice in frame.get("choices", []) for t in (choice.get("token_ids") or [])
        ]
        row.update(
            metrics=evidence,
            first_token_ids=tokens,
            uid=uid,
            source_task=job["source_task"],
            original_input_ids_sha256=b["input_ids_sha256"],
            actual_input_ids=ids,
            deployment_sha256=native.sha(native.canonical(deployment)),
            plan_sha256=plan_sha,
        )
        for label, txt in [("before", before), ("after", after)]:
            with gzip.open(root / (key + "." + label + ".metrics.gz"), "wt") as f:
                f.write(txt)
        save(root / (key + ".json"), row)
        if row["status"] != "ok" or len(tokens) != 1 or not evidence["verified"]:
            raise ValueError("stock native first-token/uncached compute proof failed: " + uid)
        report.append(
            dict(
                uid=uid,
                task=job["source_task"],
                original_input_ids_sha256=b["input_ids_sha256"],
                actual_prompt_tokens=len(ids),
                client_ttft_ms=row["ttft_ms"],
                engine_prefill_ms=evidence["engine_prefill_ms"],
                engine_prefill_verified=True,
                raw=key + ".json",
            )
        )
    save(
        root / "summary.json",
        dict(
            n=3,
            scope="stock compiled standalone Small TP8, exact frozen generated question IDs",
            plan_sha256=plan_sha,
            rows=report,
            total_client_ttft_ms=sum(r["client_ttft_ms"] for r in report),
            pure_engine_prefill_is_not_client_ttft=True,
        ),
    )


def run(config, spec, root, bundle):
    directory = root / "stock-small" / str(spec["length"])
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "outcome.json").exists():
        if json.loads((directory / "outcome.json").read_text())["status"] != "complete":
            raise ValueError("prior stock failure")
        return
    with (directory / "intent.json").open("x") as f:
        json.dump(dict(length=spec["length"], requests=3, automatic_retry=False), f)
    native.configure_profile("small")
    native.MAX_MODEL_LEN = spec["length"] + 1
    native.CONTAINER = "inkling-long9-stock-small-" + str(spec["length"])
    native.URL = "http://127.0.0.1:" + str(config["stock_port"])
    command = [
        "sudo",
        "-n",
        "docker",
        "run",
        "-d",
        "--name",
        native.CONTAINER,
        "--gpus",
        "all",
        "--ipc=host",
        "-p",
        f"127.0.0.1:{config['stock_port']}:8000",
        "-v",
        config["models"] + "/Small:/models/Small:ro",
        config["image"],
        "/models/Small",
        "--served-model-name",
        native.MODEL,
        "--tensor-parallel-size",
        "8",
        "--max-model-len",
        str(spec["length"] + 1),
        "--gpu-memory-utilization",
        "0.96",
        "--max-num-seqs",
        "1",
        "--no-enable-prefix-caching",
        "--enable-chunked-prefill",
        "--reasoning-parser",
        "inkling",
        "--language-model-only",
    ]
    cid = None
    outcome = dict(status="error")
    try:
        cid = sp.check_output(command, text=True).strip()
        save(directory / "launch.json", dict(command=command, cid=cid))
        deadline = time.monotonic() + 1800
        while time.monotonic() < deadline:
            assert (
                sp.check_output(
                    ["sudo", "-n", "docker", "inspect", cid, "--format", "{{.State.Running}}"], text=True
                ).strip()
                == "true"
            )
            try:
                if native.fetch("/health") is not None:
                    break
            except OSError:
                time.sleep(5)
        else:
            raise TimeoutError("stock native server startup")
        deployment = native.deployment()
        assert "--enforce-eager" not in deployment["command"]
        save(directory / "deployment.json", deployment)
        jobs = [j for j in bundle["plan"]["items"] if j["declared_window"] == spec["length"]]
        collect(directory, jobs, bundle["plan"]["plan_sha256"], deployment)
        outcome["status"] = "complete"
    except Exception as e:
        outcome["error"] = repr(e)
    finally:
        if cid:
            sp.run(["sudo", "-n", "docker", "stop", "-t", "20", cid], check=True, stdout=sp.DEVNULL, timeout=40)
            with (directory / "server.log").open("w") as f:
                sp.run(["sudo", "-n", "docker", "logs", cid], stdout=f, stderr=sp.STDOUT, timeout=30)
        outcome["only_owned_container_stopped"] = cid
        save(directory / "outcome.json", outcome)
    if outcome["status"] != "complete":
        raise RuntimeError(outcome)
