"""Make real HTTP requests to the pinned decoder and retain unedited responses."""

import argparse
import json
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def post(base_url, payload):
    request = Request(
        base_url + "/v1/completions",
        json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    try:
        with urlopen(request, timeout=300) as response:
            status, body = response.status, json.load(response)
    except HTTPError as error:
        status, body = error.code, error.read().decode()
    return {
        "status": status,
        "decoder_http_ms": (time.perf_counter() - start) * 1000,
        "response": body,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8791")
    parser.add_argument("--expected", default="rev-7197.744")
    args = parser.parse_args()
    prepared = json.loads(args.prepared.read_text())
    payload = {
        "model": "qwen3-32b",
        "prompt": prepared["prompt_token_ids"],
        "temperature": 0,
        "max_tokens": 32,
        "seed": 0,
    }
    results = []
    for mode in ("normal", "onetriangle", "onetriangle", "normal"):
        wire = dict(payload)
        if mode == "onetriangle":
            wire["kv_transfer_params"] = {"onetriangle_cache_id": prepared["cache_id"]}
        item = {"mode": mode, **post(args.base_url, wire)}
        item["correct"] = (
            item["status"] == 200
            and item["response"]["choices"][0]["text"].strip() == args.expected
        )
        results.append(item)
        args.output.write_text(
            json.dumps({"prepared": prepared, "requests": results}, indent=2) + "\n"
        )
        print(json.dumps(item), flush=True)
        if item["status"] != 200:
            break
    if len(results) != 4 or not all(item["correct"] for item in results):
        raise SystemExit("decoder integration validation failed")


if __name__ == "__main__":
    main()
