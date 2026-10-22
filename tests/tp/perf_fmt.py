"""Format perf_scout RESULT lines (stdin) as one line each (tp-perf1 scout)."""
import json
import sys

for line in sys.stdin:
    if not line.startswith("RESULT"):
        print(line.rstrip()[:300])
        continue
    r = json.loads(line[7:])
    print(r["model"], f"tp{r['tp']}", r["ar"], "sync" if r["sync_steps"] else "async", "load", r["load1"], "wall",
          r["wall_s"], "fill", r["fill_s"], "cap", r["capture_s"], "dec ms/step", r["decode_ms_per_step"],
          "dec tok/s", r["decode_tok_per_s"], "replay", r.get("replay_gpu_ms"), "launch ms", r.get("replay_host_ms"), "sha", r["stats"].get("tokens_sha"), flush=True)
