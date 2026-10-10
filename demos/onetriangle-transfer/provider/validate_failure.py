"""Corrupt a private COPY of a synthetic cache; require request-only failure."""

import argparse
import json
from pathlib import Path
import shutil
from urllib.request import urlopen
import uuid

from validate_decoder import post


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exchange", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepared = json.loads(args.prepared.read_text())
    cache_id = uuid.uuid4().hex
    destination = args.exchange / cache_id
    shutil.copytree(args.exchange / prepared["cache_id"], destination)
    try:
        manifest = json.loads((destination / "manifest.json").read_text())
        manifest["cache_id"] = cache_id
        (destination / "manifest.json").write_text(json.dumps(manifest))
        path = destination / manifest["files"][-1]["name"]
        with path.open("r+b") as stream:
            stream.seek(-1, 2)
            byte = stream.read(1)
            stream.seek(-1, 2)
            stream.write(bytes([byte[0] ^ 1]))
        payload = {
            "model": "qwen3-32b",
            "prompt": prepared["prompt_token_ids"],
            "temperature": 0,
            "max_tokens": 32,
            "kv_transfer_params": {"onetriangle_cache_id": cache_id},
        }
        rejected = post("http://127.0.0.1:8791", payload)
        with urlopen("http://127.0.0.1:8791/health", timeout=5) as response:
            health = response.status
        del payload["kv_transfer_params"]
        recovered = post("http://127.0.0.1:8791", payload)
        passed = (
            rejected["status"] >= 400
            and health == 200
            and recovered["status"] == 200
            and recovered["response"]["choices"][0]["text"].strip() == "rev-7197.744"
        )
        report = {
            "passed": passed,
            "corrupt_request": rejected,
            "health_after": health,
            "native_after": recovered,
        }
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report))
        if not passed:
            raise SystemExit("request failure isolation validation failed")
    finally:
        shutil.rmtree(destination)


if __name__ == "__main__":
    main()
