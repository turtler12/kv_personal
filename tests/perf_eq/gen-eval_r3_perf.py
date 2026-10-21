"""Round-3 gen-eval sanity timing on the pod: ``kvt perf`` answers + eval twice in one process (the second run is
warm), each after the GPU is idle (other agents share the pod). Usage: ``python tests/perf_eq/gen-eval_r3_perf.py <tag>
[n]``; prints one JSON line per run."""

import importlib.util
import json
import sys
from pathlib import Path

from kvt.perf import perf

spec = importlib.util.spec_from_file_location("gpu_check", Path(__file__).with_name("gen-eval_r3_gpu_check.py"))
check = importlib.util.module_from_spec(spec)   # type: ignore[arg-type]
sys.modules["gpu_check"] = check                # its dataclasses look the module up
spec.loader.exec_module(check)   # type: ignore[union-attr]
tag, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8
for rep in range(2):
    for stage in ("answers", "eval"):
        idle = check.wait_idle()
        out = perf("qwen3-1.7b__qwen3-8b", stage, n=n, map_name="sup1k")
        print(json.dumps({"tag": tag, "rep": rep, "stage": stage, "gpu_idle": idle, **out}), flush=True)
