"""One bounded sweep after genuine successful selective32K, yielding to WAN.

Keeps native Small's original capacity table and full original input. Mini's
engine capacity is2049 and every actual donor input is at most2048. No32K
repeat, automatic retries, truncation, or release of confirmation inputs.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import shutil
import signal
import time
from datetime import datetime, timezone
from pathlib import Path

from scripts.inkling_selective_timing_runner import (
    CHECKPOINT_SHA,
    check_saved_gate,
    gpu_idle,
    predecessor_running,
    run_profile,
    save,
    sha,
)

UTC = timezone.utc  # noqa: UP017 -- host Python3.10
LENGTHS = (1024, 4096, 8192, 16384, 65536, 131072, 262144, 524288, 1048575)


def successful_seed(root):
    profile = root / "profiles/32768"
    outcome = json.loads((profile / "outcome.json").read_text())
    deployment = json.loads((profile / "measurements/deployment.json").read_text())
    if outcome["status"] != "complete" or deployment["checkpoint_sha256"] != CHECKPOINT_SHA:
        raise ValueError("initial selective32K did not complete with the frozen mapper")
    paths = sorted((profile / "measurements").glob("*.json"))
    samples = [json.loads(p.read_text()) for p in paths]
    samples = [r for r in samples if all(k in r for k in ["nonce", "uid", "arm", "status"])]
    wanted = {(f"realtext-{i}-32768", arm) for i in range(3) for arm in ["native-small", "selective-transfer"]}
    if len(samples) != 6 or {(r["uid"], r["arm"]) for r in samples} != wanted:
        raise ValueError("initial32K lacks exactly all six actual measurements")
    ratios = []
    for uid in sorted({uid for uid, arm in wanted}):
        pair = {r["arm"]: r for r in samples if r["uid"] == uid}
        native, selective = pair["native-small"], pair["selective-transfer"]
        if any(
            r["status"] != "ok"
            or not isinstance(r.get("client_ttft_ms"), (int, float))
            or not math.isfinite(r["client_ttft_ms"])
            or r["client_ttft_ms"] <= 0
            for r in pair.values()
        ):
            raise ValueError("initial32K has a failed/unmeasured actual attempt")
        if (
            native["original_input_ids_sha256"] != selective["original_input_ids_sha256"]
            or native["deployment_sha256"] != selective["deployment_sha256"]
        ):
            raise ValueError("initial32K pair is not same-input/same-deployment")
        capture = selective["capture"]
        if not 0 < capture["source_prompt_tokens"] <= 2048 or capture["original_full_prompt_forwarded"] is not False:
            raise ValueError("initial donor was not genuinely bounded")
        if sorted(r["rank"] for r in capture["actual_qkv_proofs"]) != [0, 1, 2, 3]:
            raise ValueError("initial source lacks actual four-rank QKV proofs")
        loads = selective["terminal"]["load_receipts"]
        if sorted(r["rank"] for r in loads) != list(range(8)) or not all(r["prefill_complete"] for r in loads):
            raise ValueError("initial receiver lacks physical eight-rank completion")
        ratios.append(
            dict(uid=uid, native_over_selective_client_ttft=native["client_ttft_ms"] / selective["client_ttft_ms"])
        )
    return dict(
        valid=True,
        actual_pairs=3,
        ratios=ratios,
        success_is_measurement_not_speed_threshold=True,
        checkpoint_sha256=CHECKPOINT_SHA,
        source_files={
            str(p.relative_to(root)): sha(p) for p in [root / "config.json", profile / "outcome.json", *paths]
        },
    )


def profile_specs(capacity):
    lookup = {p["length"]: p for p in capacity["profiles"]}
    if set(LENGTHS) - set(lookup):
        raise ValueError("existing native Small capacity table lacks required lengths")
    return [
        dict(
            length=n,
            small_kv_bytes=lookup[n]["small_kv_bytes"],
            mini_kv_bytes=6442450944,
            source="unchanged original Small profile; bounded Mini sixGiB reservation",
        )
        for n in LENGTHS
    ]


def priority_reason(config, length, *, now=None):
    if predecessor_running(config["wait_sessions"]):
        return "yielding_to_existing_quality"
    wan_path = Path(config["wan_status"]) if config.get("wan_status") else None
    if wan_path is not None and wan_path.exists():
        wan = json.loads(wan_path.read_text())
        if wan.get("stage") == "running" and type(wan.get("pid")) is int:
            try:
                os.kill(wan["pid"], 0)
            except ProcessLookupError:
                pass
            else:
                return "yielding_to_active_wan"
    now = now or datetime.now(UTC)
    if length > 262144 and now < datetime.fromisoformat(config["overnight_not_before_utc"]):
        return "waiting_for_overnight_window"
    return None


def main():
    def terminate(*_):
        raise SystemExit("owned selective sweep terminated")

    for event in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(event, terminate)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    root, seed = Path(config["output"]), Path(config["seed32_root"])
    root.mkdir(parents=True, exist_ok=True)
    with (root / "supervisor.lock").open("a") as own:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while not (seed / "profiles/32768/outcome.json").exists():
            save(
                root / "status.json",
                dict(stage="waiting_for_genuine_selective32k", pid=os.getpid(), new_model_requests=0),
            )
            time.sleep(30)
        try:
            gate = successful_seed(seed)
        except (KeyError, ValueError, OSError) as error:
            save(
                root / "status.json",
                dict(stage="blocked_initial32k_not_valid", error=repr(error), new_model_requests=0),
            )
            return
        save(root / "seed32-gate.json", gate)
        shutil.copyfile(seed / "quality-gate.json", root / "quality-gate.json")
        shutil.copyfile(seed / "quality-audit.log", root / "quality-audit.log")
        check_saved_gate(config, root)
        capacity = json.loads(Path(config["capacity_config"]).read_text())
        specs = profile_specs(capacity)
        save(
            root / "capacity-provenance.json",
            dict(
                source=config["capacity_config"],
                source_sha256=sha(config["capacity_config"]),
                profiles=specs,
                mini_max_model_len=2049,
                small_full_original_native_controls=True,
            ),
        )
        for spec in specs:
            length = spec["length"]
            while True:
                reason = priority_reason(config, length)
                if reason:
                    save(root / "status.json", dict(stage=reason, length=length, pid=os.getpid()))
                    time.sleep(30)
                    continue
                with Path(config["gpu_lock"]).open("a") as lease:
                    try:
                        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        save(
                            root / "status.json",
                            dict(stage="waiting_for_shared_gpu_lease", length=length, pid=os.getpid()),
                        )
                        time.sleep(10)
                        continue
                    if gpu_idle() and not priority_reason(config, length):
                        check_saved_gate(config, root)
                        save(root / "status.json", dict(stage="running", length=length, pid=os.getpid()))
                        run_profile(config, spec, root)
                        break
                time.sleep(30)
        save(
            root / "status.json",
            dict(
                stage="terminal",
                pid=os.getpid(),
                lengths=list(LENGTHS),
                repeated32k=False,
                gpu_lease_released=True,
                all_primary_gpus_idle=gpu_idle(),
            ),
        )


if __name__ == "__main__":
    main()
