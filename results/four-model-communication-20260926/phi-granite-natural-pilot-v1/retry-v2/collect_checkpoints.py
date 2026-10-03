"""Retrieve only the two completed task adapters for independent CPU replay."""

from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parent
REMOTE = "ubuntu@192.222.52.111"
OPTS = [
    "-o",
    "BatchMode=yes",
    "-o",
    "ConnectTimeout=8",
    "-o",
    "StrictHostKeyChecking=yes",
    "-o",
    "ServerAliveInterval=15",
    "-o",
    "ServerAliveCountMax=2",
]


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    protocol_path = ROOT / "protocol-h100-v2.json"
    protocol = json.loads(protocol_path.read_text())
    local_run = ROOT / "retrieved-v1/h100/run-v1"
    exit_record = json.loads(local_run.with_suffix(".exit.json").read_text())
    if (
        exit_record.get("returncode") != 0
        or exit_record.get("driver_running") is not False
        or exit_record.get("protocol_sha256") != sha(protocol_path)
    ):
        raise ValueError("checkpoints require completed successful bound execution")
    remote_training = Path(protocol["output_root"]) / "run-v1/recipient/training"
    expected_parent = Path(
        "/home/ubuntu/model-mesh-20260926/phi-granite-natural-pilot-v1/attempt-v2/h100/run-v1/recipient/training"
    )
    if remote_training != expected_parent:
        raise ValueError("checkpoint retrieval scope changed")
    records = []
    for step in (0, 128):
        stem = f"step-{step:05d}"
        record = json.loads(
            (local_run / "recipient/training" / (stem + ".json")).read_text()
        )
        if (
            set(record) != {"path", "bytes", "sha256"}
            or Path(record["path"]) != expected_parent / (stem + ".pt")
            or not isinstance(record["bytes"], int)
            or not 0 < record["bytes"] < (1 << 30)
            or len(record["sha256"]) != 64
            or any(
                character not in "0123456789abcdef" for character in record["sha256"]
            )
        ):
            raise ValueError("checkpoint binding or bounded size changed")
        records.append(record)
    if shutil.disk_usage(local_run).free < sum(row["bytes"] for row in records) + (
        10 << 30
    ):
        raise ValueError("checkpoint retrieval would violate local disk reserve")
    for record in records:
        destination = local_run / "recipient/training" / Path(record["path"]).name
        if destination.exists():
            if (
                destination.stat().st_size != record["bytes"]
                or sha(destination) != record["sha256"]
            ):
                raise ValueError("existing local checkpoint differs")
            continue
        partial = destination.with_suffix(".pt.partial")
        with partial.open("xb"):
            pass
        subprocess.run(
            ["scp", *OPTS, REMOTE + ":" + record["path"], str(partial)], check=True
        )
        if (
            partial.stat().st_size != record["bytes"]
            or sha(partial) != record["sha256"]
        ):
            raise ValueError(
                "retrieved checkpoint hash or size differs; partial retained"
            )
        partial.rename(destination)
    receipt = {
        "unix": time.time(),
        "host": REMOTE,
        "checkpoints": records,
        "source_caches_retrieved": False,
        "base_model_weights_retrieved": False,
        "quality_certified": False,
    }
    with (ROOT / "checkpoint-retrieval-v1.json").open("x") as stream:
        json.dump(receipt, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
