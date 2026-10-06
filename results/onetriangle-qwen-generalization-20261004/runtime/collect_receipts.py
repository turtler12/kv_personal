#!/usr/bin/env python3
"""Collect a bounded deployment and smoke receipt from the remote service."""

from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
from urllib.request import urlopen

ROOT = Path("/home/ubuntu/onetriangle-qwen-generalization-20261004")
BASE = "http://127.0.0.1:8776"


def get(name: str) -> dict:
    with urlopen(f"{BASE}/api/{name}", timeout=10) as response:
        return json.load(response)


def output(*command: str) -> str:
    return subprocess.check_output(command, text=True).strip()


events = [json.loads(line) for line in (ROOT / "results/events.jsonl").read_text().splitlines()]
actions = {event["action"]: event["result"] for event in events if event["action"] in {"prefill", "transfer", "decode"}}
transfer = actions["transfer"]
decode = actions["decode"]
smoke = {
    "schema": "onetriangle.runtime-smoke.v1",
    "observed_at_utc": datetime.now(timezone.utc).isoformat(),
    "request": {
        "source_model": "qwen3-8b",
        "target_model": "qwen3-32b",
        "transfer_call": "transfer(prefill_result, 'qwen3-32b')",
        "context": "The deployment codeword is granite.",
        "query": "What is the deployment codeword? Reply with only the codeword.",
        "max_new_tokens": 12,
    },
    "results": actions,
    "assertions": {
        "two_argument_transfer_defaulted_to_mapped": transfer["mode"] == "mapped",
        "mapped_receiver_prefill_tokens_zero": transfer["target_prefill_tokens"] == 0,
        "mapper_sha256_matches_frozen_v4": transfer["mapper"]["sha256"] == "f57dc3d14946fa30189ff340c080fd22fc450d874479af4e6e04417a56f57e8c",
        "decoded_expected_answer": decode["text"].strip() == "granite",
        "decode_finished_with_eos": decode["finish_reason"] == "eos",
    },
}
(ROOT / "runtime/smoke-receipt.json").write_text(json.dumps(smoke, indent=2) + "\n")

deployment = {
    "schema": "onetriangle.runtime-deployment.v1",
    "observed_at_utc": datetime.now(timezone.utc).isoformat(),
    "host": "209.20.157.40",
    "listen": "127.0.0.1:8776",
    "launch": json.loads((ROOT / "runtime/server-run/launched.json").read_text()),
    "health": get("health"),
    "models": get("models"),
    "gpu_inventory": output(
        "nvidia-smi",
        "--query-gpu=index,uuid,memory.used,memory.total",
        "--format=csv,noheader,nounits",
    ).splitlines(),
    "service_processes": output(
        "ps",
        "-o",
        "pid,ppid,stat,etime,cmd",
        "-p",
        "2501022,2501030",
    ).splitlines(),
    "foreign_activity": output(
        "pgrep", "-af", "train_length_adaptation_v1.py"
    ).splitlines(),
    "model_cache_bytes": int(output("du", "-sb", "/dev/shm/onetriangle-qwen-cache").split()[0]),
    "measurement_note": "Co-running activity uses physical GPUs 0-3. This receipt proves functional deployment on independently admitted GPUs 4-6; it is not a host-isolated or production-comparative latency result.",
}
(ROOT / "runtime/deployment-receipt.json").write_text(json.dumps(deployment, indent=2) + "\n")
