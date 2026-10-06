"""Read-only replay of completed paired-training metadata before endpoint hashing."""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
ORIGINAL_SHA256 = "4ece1fa69c3bac3e7a9d48b9e37404c88ec529aa129b5d8f9e5474f498c3957b"
CONFIG_SHA256 = "0f4ff22e99a62654a324952686c8cb5ad1eaf4746e19b1d92aa04bdd2189ebf5"


def load_collector() -> Any:
    path = ROOT / "collect_training_producer_contract_v3.py"
    spec = importlib.util.spec_from_file_location("paired_training_recovery_v3", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def metadata_only_script(collector: Any) -> str:
    script = collector.REMOTE_CHECK
    start = script.index("\nclaim=root/") + 1
    end = script.index("\nFLAGS=", start) + 1
    script = script[:start] + script[end:]
    marker = "endpoint_bindings={};endpoint_stats={}"
    assert script.count(marker) == 1
    script = script.split(marker)[0]
    script += (
        "signal.alarm(0)\n"
        "print(json.dumps({'files':metadata,'bindings':metadata_bindings,"
        "'installed':installed,'config_sha256':config_sha,"
        "'source_stats':source_stats,'starting_stat':starting_stat,"
        "'seeded_stat':seeded_stat,'task_pids_absent':sorted(pids),"
        "'endpoint_files_hashed':0,'historical_tensor_files_hashed':0,"
        "'contains_tensors':False,'recovery':recovery},sort_keys=True))\n"
    )
    assert "\nclaim=root/" not in script
    assert "oldclaim=root/'collector-once.claim'" in script
    assert "FLAGS={'quality_certified':False" in script
    assert "O_CREAT" not in script
    assert "endpoint-hash-complete" not in script
    assert "for arm,endpoint,path in endpoint_rows:" not in script
    return script


def main() -> None:
    collector = load_collector()
    if collector.sha256(ROOT / "collect_training.py") != ORIGINAL_SHA256:
        raise RuntimeError("immutable failed collector changed")
    if (
        collector.sha256(ROOT / "prehash-producer-contract-v2-error.json")
        != "3a784682370b139725e4037de156b4d604ee56fa81d37b8e9429ddce6aa7b0f8"
    ):
        raise RuntimeError("immutable v2 metadata replay failure changed")
    failed = json.loads((ROOT / "paired-training-collector-error-v1.json").read_bytes())
    if (
        failed.get("collector_sha256") != ORIGINAL_SHA256
        or failed.get("stdout_tail") != ""
        or "takes 3 positional arguments but 4 were given"
        not in failed.get("stderr_tail", "")
    ):
        raise RuntimeError("original prehash failure evidence changed")
    import operate_training

    remote_root = Path(str(operate_training.REMOTE))
    installed = collector.validate_upload_manifest(
        collector.read_regular(ROOT / "upload-manifest-v1.json"),
        ROOT / "upload-v1",
        remote_root / "code-v1",
    )
    if installed["protocol-gh200-v1.json"] != CONFIG_SHA256:
        raise RuntimeError("fixed paired training config changed")
    script = metadata_only_script(collector)
    script_digest = hashlib.sha256(script.encode()).hexdigest()
    recovery = collector.recovery_context(script)
    raw_path = ROOT / "prehash-producer-contract-v3-response.json"
    receipt_path = ROOT / "prehash-producer-contract-v3-validation.json"
    error_path = ROOT / "prehash-producer-contract-v3-error.json"
    if receipt_path.exists():
        raise FileExistsError("metadata prehash replay already accepted")
    if raw_path.exists():
        raw = collector.read_regular(raw_path)
    else:
        if error_path.exists():
            raise FileExistsError("preserved metadata prehash failure exists")
        try:
            response = operate_training.transport()._remote_python(
                "gh200",
                script,
                [str(remote_root), json.dumps(installed), json.dumps(recovery)],
                timeout=600,
            )
        except BaseException as failure:
            collector.record_failure(error_path, failure)
            raise
        raw = response.stdout.encode()
        collector.publish_exclusive(raw_path, raw)
    payload = json.loads(raw)
    names = collector.expected_metadata_inventory()
    if (
        set(payload)
        != {
            "files",
            "bindings",
            "installed",
            "config_sha256",
            "source_stats",
            "starting_stat",
            "seeded_stat",
            "task_pids_absent",
            "endpoint_files_hashed",
            "historical_tensor_files_hashed",
            "contains_tensors",
            "recovery",
        }
        or set(payload["files"]) != names
        or set(payload["bindings"]) != names
        or payload["installed"] != installed
        or payload["config_sha256"] != CONFIG_SHA256
        or payload["endpoint_files_hashed"] != 0
        or payload["historical_tensor_files_hashed"] != 0
        or payload["contains_tensors"] is not False
        or payload["recovery"] != recovery
        or len(payload["source_stats"]) != 960
        or payload["task_pids_absent"] != [543695, 543696]
    ):
        raise ValueError("metadata-only replay contract changed")
    decoded = {}
    for name, encoded in payload["files"].items():
        value = base64.b64decode(encoded, validate=True)
        if (
            collector.raw_binding(remote_root / "attempt-v1" / name, value)
            != payload["bindings"][name]
        ):
            raise ValueError("metadata binding changed")
        decoded[name] = value
    config = json.loads((ROOT / "upload-v1/protocol-gh200-v1.json").read_bytes())
    collector.validate_decoded_metadata(decoded, config, remote_root)
    receipt = {
        "schema": "qwen-granite-paired-training-producer-contract-v3-prehash/v1",
        "verdict": "PASS_ACTUAL_METADATA_REPLAY_BEFORE_ENDPOINT_HASHES",
        "response": collector.raw_binding(raw_path, raw),
        "remote_script_sha256": script_digest,
        "collector_sha256": collector.sha256(
            ROOT / "collect_training_producer_contract_v3.py"
        ),
        "recovery": recovery,
        "config_sha256": CONFIG_SHA256,
        "metadata_files": len(decoded),
        "source_files_statted": 960,
        "endpoint_files_hashed": 0,
        "historical_tensor_files_hashed": 0,
        **collector.FLAGS,
    }
    collector.publish_exclusive(
        receipt_path, (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode()
    )
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
