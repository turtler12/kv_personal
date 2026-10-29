"""Round-3 plan check: every step of a pipeline with its result key and done state (no runner, no GPU).

    python scripts/improve_r3_plan.py configs/pipelines/improve-r3-qwen.toml
"""
from __future__ import annotations

import sys
from pathlib import Path

from kvt.pipeline.dag import load_context, plan


def main() -> int:
    dag = plan(load_context(Path(sys.argv[1])))
    new = 0
    for k, s in dag.steps.items():
        try:
            rk = s.result_key()
        except Exception as e:  # noqa: BLE001
            rk = f"? ({type(e).__name__})"
        d = s.done()
        new += not d
        print(f"{'done' if d else 'NEW '}  {k}  result_key={rk}")
    print(f"new steps: {new}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
