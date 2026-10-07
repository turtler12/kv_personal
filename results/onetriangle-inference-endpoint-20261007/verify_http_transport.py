"""Exercise the live loopback endpoint after the sequential benchmark finishes."""
import concurrent.futures
import json
from pathlib import Path
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

HERE = Path(__file__).parent
OUTPUT = HERE / "http-transport-v3.json"
if OUTPUT.exists():
    raise SystemExit("refusing to overwrite evidence")
base = "http://127.0.0.1:8780"
example = json.loads((HERE / "example-request.json").read_text())


def call(payload=None, path="/v1/chat/completions"):
    req = Request(base + path,
                  data=json.dumps(payload).encode() if payload is not None else None,
                  headers={"Content-Type": "application/json"})
    started = time.perf_counter()
    try:
        with urlopen(req, timeout=120) as response:
            status, body = response.status, json.load(response)
    except HTTPError as error:
        status, body = error.code, json.load(error)
    return {"status": status, "body": body, "client_total_ms": (time.perf_counter()-started)*1000}


barrier = threading.Barrier(2)
long_request = {**example, "context": example["context"] * 6, "mode": "normal", "max_tokens": 1}


def overlapping():
    barrier.wait()
    return call(long_request)


with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
    futures = [executor.submit(overlapping) for _ in range(2)]
    overlap = [future.result() for future in futures]
checks = {"real_overlap_200_and_429": sorted(row["status"] for row in overlap) == [200, 429]}
general = call({"model": "qwen3-32b", "messages": [{"role": "user", "content": "What is 2 + 2? Answer with only the number."}], "max_tokens": 8})
checks["default_native_recovery"] = general["status"] == 200 and general["body"]["onetriangle"]["mode"] == "normal" and general["body"]["choices"][0]["message"]["content"].strip() == "4"
missing_context = call({k: v for k, v in example.items() if k != "context"})
checks["unsupported_mapped_chat_rejected"] = missing_context["status"] == 400
too_long = call({**example, "context": example["context"] * 8})
checks["over_budget_rejected"] = too_long["status"] == 400
recovery = call(example)
checks["mapped_recovery_after_errors"] = recovery["status"] == 200 and recovery["body"]["choices"][0]["message"]["content"].strip() == "rev-7197.744"
health = call(path="/api/health")
checks["no_retained_session_cache"] = health["body"]["sessions"] == health["body"]["cache_bytes"] == 0
short_example = call({**example, "context": "The release owner is Ari Cho.", "messages": [{"role": "user", "content": "Who is the release owner? Answer with the name only."}]})
result = {"checks": checks, "passed": all(checks.values()), "overlap": overlap,
          "general_chat": general, "missing_context": missing_context, "too_long": too_long,
          "mapped_recovery": recovery, "final_health": health, "readme_short_example": short_example}
OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(checks, indent=2))
raise SystemExit(0 if result["passed"] else 1)
