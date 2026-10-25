"""Pod: per-pool stats + the stage-1 selection check with each pool's own tokenizer (KVT_HOT = the staging root)."""
import json
import statistics
from collections import Counter

from kvt.config.load import load_globals, load_model
from kvt.data.pool import load_rule
from kvt.data.sources import read_pin
from kvt.models.chat import encode
from kvt.models.registry import load_tokenizer

rule = load_rule()
_m, _s, v1 = read_pin("generic-mix-v1")
v1_parts = {p for r in v1 for p in r["parts"]}
v1_docs = {tuple(r["parts"]) for r in v1}
for pin, model in rule.builds.items():
    man, sha, rows = read_pin(pin)
    tok = load_tokenizer(load_model(model), cache_dir="/root/hf-hub")
    n = [len(encode(tok, r["text"].strip())) for r in rows]
    assert n == [r["n_tokens"] for r in rows]
    parts = {p for r in rows for p in r["parts"]}
    same_docs = sum(tuple(r["parts"]) in v1_docs for r in rows)
    same_ids = sum(a["id"] == b["id"] for a, b in zip(rows, v1))
    # v1's docs counted in THIS tokenizer (how many would reach 32768)
    v1_n = [len(encode(tok, r["text"].strip())) for r in v1]
    print(json.dumps({"pin": pin, "sha256": sha, "manifest_tokenizer": man["provenance"]["count_tokenizer"],
                      "docs": len(rows), "per_family": dict(Counter(r["family"] for r in rows)),
                      "tokens_min": min(n), "tokens_median": statistics.median(n), "tokens_max": max(n),
                      "first232_min": min(n[:232]),
                      "units_used": len(parts), "units_shared_with_v1": len(parts & v1_parts),
                      "v1_units": len(v1_parts), "docs_with_v1_parts": same_docs, "same_ids_as_v1": same_ids,
                      "v1_docs_reaching_32768_in_this_tokenizer": sum(x >= 32768 for x in v1_n),
                      "v1_first232_reaching_32768": sum(x >= 32768 for x in v1_n[:232]),
                      "v1_min_in_this_tokenizer": min(v1_n)}))
