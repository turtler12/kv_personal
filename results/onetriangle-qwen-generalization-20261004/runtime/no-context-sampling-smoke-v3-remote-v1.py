from __future__ import annotations
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
import sys
sys.path.insert(0, "demos/onetriangle-transfer")
from onetriangle import Client

BASE = "http://127.0.0.1:8777"
CONTEXT = "Synthetic runtime check. The fixed category is mineral."
QUERY = "Invent one short codename for the fixed category. Return only the codename."
OUTPUT = Path("results/onetriangle-qwen-generalization-20261004/runtime/no-context-sampling-smoke-v3-remote-v1.json")
REFERENCE = {
    "seed17_first": [6217, 261, 632, 151645],
    "seed91_intervening": [6217, 261, 473, 151645],
    "seed17_repeated": [6217, 261, 632, 151645],
    "greedy": [35052, 45941, 151645],
    "top_k_one": [35052, 45941, 151645],
}
POLICIES = {
    "seed17_first": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": 17},
    "seed91_intervening": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": 91},
    "seed17_repeated": {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": 17},
    "greedy": {"temperature": 0.0, "top_p": 1.0, "top_k": 0},
    "top_k_one": {"temperature": 0.6, "top_p": 0.95, "top_k": 1, "seed": 123},
}

def health():
    with urlopen(BASE + "/api/health", timeout=30) as response:
        return json.load(response)

def main():
    if OUTPUT.exists():
        raise RuntimeError(f"refusing to overwrite {OUTPUT}")
    before = health()
    client = Client(BASE, timeout=600)
    cache = None
    decodes = {}
    try:
        cache = client.prefill("qwen3-32b", CONTEXT)
        for name, policy in POLICIES.items():
            decodes[name] = client.decode(cache, QUERY, max_new_tokens=16, **policy)
    finally:
        if cache is not None:
            client.delete(cache)
    after = health()
    observed = {name: value["generation_token_ids"] for name, value in decodes.items()}
    source_keys = ("prefill_tokens", "transfer_native_tokens", "transfer_refresh_tokens", "decode_forward_tokens")
    source_delta = {key: after["telemetry"]["qwen3-8b"][key] - before["telemetry"]["qwen3-8b"][key] for key in source_keys}
    artifact = {
        "schema": "onetriangle.sampling-smoke.no-context-singleton.v3",
        "context": CONTEXT,
        "query": QUERY,
        "model": "qwen3-32b",
        "physical_gpu": 7,
        "prefill": cache,
        "decodes": decodes,
        "observed_generation_token_ids": observed,
        "sharded_reference_generation_token_ids": REFERENCE,
        "comparisons": {
            "same_seed_after_intervening_equal": observed["seed17_first"] == observed["seed17_repeated"],
            "different_seed_differs": observed["seed17_first"] != observed["seed91_intervening"],
            "top_k_one_equals_greedy": observed["top_k_one"] == observed["greedy"],
            "singleton_equals_sharded_all_arms": observed == REFERENCE,
            "singleton_equals_sharded_by_arm": {name: observed[name] == REFERENCE[name] for name in REFERENCE},
        },
        "health_before": before,
        "health_after": after,
        "source_telemetry_delta": source_delta,
        "sessions_clean": after["sessions"] == 0 and after["cache_bytes"] == 0,
        "probability_telemetry_available": False,
        "probability_telemetry_note": "The deployed decode API does not expose logits or token probabilities; raw generated token IDs and exact sampling policies are preserved.",
    }
    OUTPUT.write_text(json.dumps(artifact, indent=2) + "\n")
    print(json.dumps({"output": str(OUTPUT), "sha256": hashlib.sha256(OUTPUT.read_bytes()).hexdigest(), "comparisons": artifact["comparisons"], "source_telemetry_delta": source_delta, "sessions_clean": artifact["sessions_clean"]}))

if __name__ == "__main__":
    main()
