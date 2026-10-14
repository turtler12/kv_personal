#!/usr/bin/env python3
"""GPU smoke of kvt/reason_sft.py TASK MODE (instructions/1013_sweep_lora.md, Code item 8; owner decision: this GPU
smoke replaces the CPU exactness test). Run it as a queue job with DEV write roots, e.g.

    KVT_REASON_MAPPER_ROOT=/workspace/lambda_OT/dev1013/lora/mappers python tools/smoke_reason_sft.py --task bamboo \\
        --name lorasmoke_bamboo_r3 --items 2 --steps 2 --gen-reason-root /workspace/lambda_OT/dev1013/lora/reason

(the traces are read from the real reason root exactly as a real fit finds them -- KVT_REASON_ROOT must be UNSET;
only the LoRA store and the generation results (KVT_REASON_ROOT of the kvt.reason subprocess) are redirected). Checks:
  (a) the fit's step-0 val trace KL (A + LoRA with B = 0) equals KL(B native || A native) on the same rows, computed
      here independently (fresh A without any LoRA, the continuation logits sliced by TraceItem.rows, own KL code);
  (b) one training step changes the val KL;
  (c) the saved LoRA merges and A generates (python -m kvt.reason ... --arms A@lora:<name>);
  (d) a second fit under the same name is refused (non-zero exit, nothing overwritten).
Prints one JSON summary line (peak GPU memory and s/step from the fit record).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def run(cmd: list[str], env: dict | None = None) -> tuple[int, str]:
    print("$ " + " ".join(cmd), flush=True)
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=env)
    out = p.stdout + p.stderr
    print(out[-6000:], flush=True)
    return p.returncode, out


def independent_kl(task: str, items: int, trace_tokens: int, n_heldout: int, device: str,
                   kernel: str | None = None) -> list[float]:
    """Per val item: KL(B native || A native) over the trace rows, without the fit code / full_forward_kl. ``kernel``
    None = transformers' default SDPA path (masked); "flash"/"cudnn" = the fit's attention (use_causal_sdpa)."""
    import torch

    from kvt.registry import load_model
    from kvt.task_stage2 import load_trace_items

    b = load_model("8B", device=device, dtype="bfloat16")
    val, _ = load_trace_items(task, "val", b.tokenizer, "8B", trace_tokens, expect=n_heldout)
    val = val[:items]
    a = load_model("1.7B", device=device, dtype="bfloat16")
    if kernel:
        from kvt.reason_sft import use_causal_sdpa

        use_causal_sdpa(a.model, kernel)
        use_causal_sdpa(b.model, kernel)
    out = []
    with torch.no_grad():
        for it in val:
            x = torch.tensor([list(it.ids)], device=device)
            cont = len(it.ids) - it.split
            tl = b.model(input_ids=x, use_cache=False, logits_to_keep=cont).logits[0][it.rows].float()
            sl = a.model(input_ids=x, use_cache=False, logits_to_keep=cont).logits[0][it.rows].float()
            lt, ls = torch.log_softmax(tl, -1), torch.log_softmax(sl, -1)
            out.append(float((lt.exp() * (lt - ls)).sum(-1).mean()))
    del a, b
    torch.cuda.empty_cache()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="bamboo")
    ap.add_argument("--name", required=True)
    ap.add_argument("--rank", type=int, default=3)
    ap.add_argument("--items", type=int, default=2)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--eval-bench", default=None, help="default: kvt.taskdata.EVAL_BENCH[task]")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--gen-reason-root", required=True, help="dev KVT_REASON_ROOT for the generation check only")
    a = ap.parse_args()
    for k, v in (("KVT_REASON_MAPPER_ROOT", os.environ.get("KVT_REASON_MAPPER_ROOT", "")),
                 ("--gen-reason-root", a.gen_reason_root)):
        if not v.startswith("/workspace/lambda_OT/dev"):
            raise SystemExit(f"{k} must point at a dev root (got {v!r})")
    if os.environ.get("KVT_REASON_ROOT"):
        raise SystemExit("unset KVT_REASON_ROOT: the traces are found under the real reason root")
    from kvt.reason_sft import lora_paths
    from kvt.taskdata import EVAL_BENCH

    py = sys.executable
    cfg = f"sweeps/1013_task_{a.task}_kvlingo.json"
    fit = [py, "-m", "kvt.reason_sft", "--task", a.task, "--task-config", cfg, "--rank", str(a.rank), "--out", a.name,
           "--smoke-items", str(a.items), "--smoke-steps", str(a.steps), "--device", a.device]
    summary: dict = {"name": a.name, "task": a.task, "rank": a.rank}
    t0 = time.time()
    rc, _ = run(fit)
    summary["fit_rc"], summary["fit_wall_s"] = rc, round(time.time() - t0, 1)
    out, rec_path = lora_paths(a.name)
    rec = json.loads(rec_path.read_text())
    curve = {int(k): v for k, v in json.loads(rec["es_curve"]).items()}
    summary.update({"curve": curve, "es_best_step": rec["es_best_step"], "n_params": rec["n_params"],
                    "peak_gpu_gb": rec["peak_gpu_gb"], "peak_gpu_reserved_gb": rec["peak_gpu_reserved_gb"],
                    "s_per_step": rec["s_per_step"], "lora_sha256": rec["lora_sha256"]})
    # (a)
    kernel = rec.get("attention", "x:flash").split(":")[-1]
    ind = independent_kl(a.task, a.items, rec["args"]["trace_tokens"], rec["args"]["n_heldout"], a.device, kernel)
    ref = sum(ind) / len(ind)
    rel = abs(curve[0] - ref) / max(abs(ref), 1e-12)
    hf = independent_kl(a.task, a.items, rec["args"]["trace_tokens"], rec["args"]["n_heldout"], a.device, None)
    ref_hf = sum(hf) / len(hf)
    summary["a_step0_vs_independent"] = {"fit_step0": curve[0], "independent_same_kernel": ref, "kernel": kernel,
                                         "per_item": ind, "rel": rel, "ok": rel < 1e-3,
                                         "independent_hf_default_sdpa": ref_hf,
                                         "rel_vs_hf_default": abs(curve[0] - ref_hf) / max(abs(ref_hf), 1e-12)}
    # (b)
    summary["b_one_step_changes"] = {"step0": curve[0], "step1": curve.get(1), "ok": curve.get(1) is not None
                                     and curve[1] != curve[0]}
    # (d) refusal: nothing changes on disk
    before = (out.stat().st_mtime if out.exists() else None, rec_path.stat().st_mtime)
    rc2, txt = run(fit)
    after = (out.stat().st_mtime if out.exists() else None, rec_path.stat().st_mtime)
    summary["d_overwrite_refused"] = {"rc": rc2, "ok": rc2 != 0 and "REFUSED" in txt and before == after}
    # (c)
    if out.exists():
        ev = a.eval_bench or EVAL_BENCH[a.task]
        rc3, txt3 = run([py, "-m", "kvt.reason", "--bench", ev, "--prefill", "1.7B", "--decode", "8B", "--arms",
                         f"A@lora:{a.name}", "--examples", "2", "--max-new", "64", "--batch", "2", "--seed", "0"],
                       env={**os.environ, "KVT_REASON_ROOT": a.gen_reason_root})
        files = sorted((Path(a.gen_reason_root) / ev / "1.7B-to-8B").glob(f"A@lora_{a.name}-*.jsonl"))
        rows = [r for x in files[-1].read_text().splitlines() if "\"id\"" in x
                for r in [json.loads(x)] if "id" in r] if files else []
        summary["c_generation"] = {"rc": rc3, "file": str(files[-1]) if files else None, "rows": len(rows),
                                   "texts": [r.get("text", "")[:160] for r in rows],
                                   "ok": rc3 == 0 and len(rows) == 2 and all(r.get("text") for r in rows)}
    else:
        summary["c_generation"] = {"ok": None, "why": "selected step 0 = A: no safetensors (rerun with more steps)"}
    print("SMOKE_SUMMARY " + json.dumps(summary), flush=True)
    return 0 if all(summary[k]["ok"] for k in ("a_step0_vs_independent", "b_one_step_changes",
                                                "d_overwrite_refused", "c_generation")) else 1


if __name__ == "__main__":
    raise SystemExit(main())
