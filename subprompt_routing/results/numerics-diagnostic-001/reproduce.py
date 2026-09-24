"""Replay a retained native token trace to check attention numerics, not quality.

Run from the repository root with PYTHONPATH=.:research. Both models remain
resident, as in the paired experiment. The original trace is teacher-forced so
SDPA and eager see identical input tokens. Diagnostic overhead is not latency
evidence. No gold answer is sent to the model.
"""

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import transformers

from subprompt_routing.__main__ import load_router
from subprompt_routing.workflow import append_tokens, canonical_prefix, suffix, task_prompt

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--attention", choices=["sdpa", "eager"], required=True)
parser.add_argument("--output", required=True)
args = parser.parse_args()
out = Path(args.output)
if out.exists():
    raise ValueError("Diagnostic output must be new")
run = Path("subprompt_routing/results/ledger-evidence-route-smoke-001")
config = json.loads((run / "protocol.json").read_text())["config"]
case = json.loads((run / "cases.json").read_text())[0]
row = next(json.loads(line) for line in (run / "rows.jsonl").read_text().splitlines()
           if json.loads(line)["arm"] == "native_cached")
trace = row["answers"][0]["token_ids"]
router, _ = load_router(SimpleNamespace(device="mps"), config)
backend = router.target
backend.model.set_attn_implementation(args.attention)
backend.attention_implementation = args.attention
text = canonical_prefix(case["context"])
prefix_ids, tail = append_tokens(backend.tokenizer, text, suffix(
    task_prompt(case["tasks"][0]["question"]), final_answer=False, thinking=True))
prefix = backend.prefill(prefix_ids)
cache = prefix.fork()
report: dict[str, Any] = {
    "scope": "Teacher-forced numerical diagnostic, not a quality or latency benchmark",
    "attention": args.attention, "torch": torch.__version__,
    "transformers": transformers.__version__, "platform": platform.platform(),
    "target": config["target"], "dtype": config["dtype"],
    "prefix_tokens": len(prefix_ids), "suffix_tokens": len(tail),
    "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    "input_sha256": {name: hashlib.sha256((run / name).read_bytes()).hexdigest()
                     for name in ("protocol.json", "cases.json", "rows.jsonl")},
    "started_unix": time.time(), "checked_forwards": 0,
    "first_nonfinite": None, "first_argmax_difference": None,
}
for index in range(min(420, len(trace))):
    tokens = tail if index == 0 else [trace[index - 1]]
    past = len(prefix_ids) if index == 0 else len(prefix_ids) + len(tail) + index - 1
    with torch.inference_mode():
        result = backend._forward(torch.tensor([tokens], device="mps"),
                                  past_key_values=cache, past_length=past)
    cache = result.past_key_values
    logits = result.logits[0, -1]
    report["checked_forwards"] += 1
    if not bool(torch.isfinite(logits).all().item()):
        report["first_nonfinite"] = {
            "prediction_index": index, "past_tokens": past,
            "total_kv_tokens": past + len(tokens),
            "nan_logits": int(torch.isnan(logits).sum().item()),
            "inf_logits": int(torch.isinf(logits).sum().item()),
            "vocab_size": int(logits.numel()),
        }
        break
    actual = int(logits.argmax().item())
    if actual != trace[index] and report["first_argmax_difference"] is None:
        report["first_argmax_difference"] = {"prediction_index": index,
                                             "recorded": trace[index], "actual": actual}
report["completed_unix"] = time.time()
out.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report), flush=True)
