#!/usr/bin/env python3
"""Collect versioned telemetry-patch deployment receipts."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
from urllib.request import urlopen

ROOT = Path("/home/ubuntu/onetriangle-qwen-generalization-20261004")
RUNTIME = ROOT / "runtime"
BASE = "http://127.0.0.1:8776"


def get(name: str) -> dict:
    with urlopen(f"{BASE}/api/{name}", timeout=10) as response:
        return json.load(response)


def output(*command: str) -> str:
    return subprocess.check_output(command, text=True).strip()


def token_hash(ids: list[int]) -> str:
    payload = json.dumps(ids, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


now = datetime.now(timezone.utc).isoformat()
raw = json.loads((RUNTIME / "smoke-v2-raw.json").read_text())
transfer = raw["transfer"]
decode = raw["decode"]
health = get("health")
assert health["ready"] and health["sessions"] == 0 and health["cache_bytes"] == 0
smoke = {
    "schema": "onetriangle.runtime-smoke.v2",
    "observed_at_utc": now,
    "request": {
        "source_model": "qwen3-8b",
        "target_model": "qwen3-32b",
        "transfer_call": "transfer(prefill_result, 'qwen3-32b')",
        "context": "The deployment codeword is granite.",
        "query": "What is the deployment codeword? Reply with only the codeword.",
        "max_new_tokens": 12,
    },
    "results": raw,
    "assertions": {
        "two_argument_transfer_defaulted_to_mapped": transfer["mode"] == "mapped",
        "mapped_receiver_prefill_tokens_zero": transfer["target_prefill_tokens"] == 0,
        "mapper_sha256_matches_frozen_v4": transfer["mapper"]["sha256"] == "f57dc3d14946fa30189ff340c080fd22fc450d874479af4e6e04417a56f57e8c",
        "decoded_expected_answer": decode["text"].strip() == "granite",
        "decode_finished_with_eos": decode["finish_reason"] == "eos",
        "suffix_token_ids_present": bool(decode["suffix_token_ids"]),
        "suffix_token_sha256_verified": token_hash(decode["suffix_token_ids"]) == decode["suffix_token_sha256"],
        "sessions_cleared": health["sessions"] == 0 and health["cache_bytes"] == 0,
    },
}
assert all(smoke["assertions"].values())
(RUNTIME / "smoke-receipt-v2.json").write_text(json.dumps(smoke, indent=2) + "\n")

launch = json.loads((RUNTIME / "server-run-v2/launched.json").read_text())
lease_state = {}
for gpu in (4, 5, 6):
    result = subprocess.run(
        ["flock", "-n", f"/tmp/onetriangle-gpu-{gpu}.lock", "-c", "true"],
        check=False,
    )
    lease_state[str(gpu)] = "held" if result.returncode else "unheld"
assert set(lease_state.values()) == {"held"}
deployment = {
    "schema": "onetriangle.runtime-deployment.v2",
    "observed_at_utc": now,
    "host": "209.20.157.40",
    "listen": "127.0.0.1:8776",
    "base_receipt": "deployment-receipt-v1.json",
    "engine_sha256": hashlib.sha256((ROOT / "demos/onetriangle-transfer/engine.py").read_bytes()).hexdigest(),
    "launch": launch,
    "health": health,
    "models": get("models"),
    "gpu_leases": lease_state,
    "gpu_inventory": output(
        "nvidia-smi",
        "--query-gpu=index,uuid,memory.used,memory.total",
        "--format=csv,noheader,nounits",
    ).splitlines(),
    "service_processes": output(
        "ps", "-o", "pid,ppid,stat,etime,cmd", "-p", f"{launch['supervisor_pid']},{launch['pid']}"
    ).splitlines(),
    "measurement_note": "Co-running activity uses physical GPUs 0-3. This receipt proves functional deployment on independently admitted GPUs 4-6; it is not a host-isolated or production-comparative latency result.",
}
assert deployment["engine_sha256"] == "11b7d62c1bb98b6e30541abdf79fd4b3936863477ebdd9bc15f5b06b5253d361"
(RUNTIME / "deployment-receipt-v2.json").write_text(json.dumps(deployment, indent=2) + "\n")
