"""Import the exact staged graph and validate inputs without initializing CUDA."""

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import tempfile


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--local-relocate", action="store_true")
    args = parser.parse_args()
    original = args.protocol.read_bytes()
    require(
        hashlib.sha256(original).hexdigest() == args.sha256, "protocol hash changed"
    )
    protocol = json.loads(original)
    stage = Path(__file__).resolve().parent
    if args.local_relocate:
        for value in protocol.values():
            records = (
                list(value.values())
                if isinstance(value, dict) and "path" not in value
                else [value]
            )
            for record in records:
                if isinstance(record, dict) and set(record) == {
                    "path",
                    "bytes",
                    "sha256",
                }:
                    candidate = stage / Path(record["path"]).name
                    if candidate.is_file():
                        record["path"] = str(candidate)
    import torch

    require(not torch.cuda.is_initialized(), "CUDA initialized before CPU preflight")
    # Load the runtime before the transfer subclass, then every remaining sibling.
    importlib.import_module("roster_runtime")
    driver = importlib.import_module("pilot_driver")
    imported = {}
    for key, filename in driver.CODE_FILES.items():
        module = importlib.import_module(filename[:-3])
        if module.__file__ is None:
            raise RuntimeError("imported module has no bound file")
        actual = Path(module.__file__).resolve()
        wanted = stage / filename
        require(actual == wanted, "imported module path differs from bound sibling")
        raw = actual.read_bytes()
        require(len(raw) == protocol["code"][key]["bytes"], "code byte count changed")
        require(
            hashlib.sha256(raw).hexdigest() == protocol["code"][key]["sha256"],
            "code hash changed",
        )
        imported[key] = protocol["code"][key]["sha256"]
    if args.local_relocate:
        with tempfile.TemporaryDirectory(prefix="selected-layer-preflight-") as folder:
            path = Path(folder) / "protocol.json"
            raw = json.dumps(protocol, indent=2, sort_keys=True).encode()
            path.write_bytes(raw)
            validated, payload = driver.validate_protocol(
                path, hashlib.sha256(raw).hexdigest()
            )
    else:
        validated, payload = driver.validate_protocol(args.protocol, args.sha256)
    require(not torch.cuda.is_initialized(), "CPU preflight initialized CUDA")
    require(
        validated["train_cases"] == 2048
        and validated["dev_cases"] == 64
        and len(payload["initialization_ids"]) == 16,
        "case inventory changed",
    )
    print(
        json.dumps(
            {
                "schema": "multisource-receiver-cpu-preflight/v1",
                "input_protocol_sha256": args.sha256,
                "local_path_relocation_only": args.local_relocate,
                "modules": imported,
                "train_cases": validated["train_cases"],
                "dev_cases": validated["dev_cases"],
                "initialization_cases": len(payload["initialization_ids"]),
                "cuda_initialized": False,
                "gpu_started": False,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
