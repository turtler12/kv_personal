"""Downstream scores of mapper FILES (e.g. trajectory snapshots) on the evaluate-benchmark specs -- the A->B(ctx)
arm of ``kvt evaluate-benchmark`` (same rows, prompts, amortized context prefill, scoring), without the store.

Per row: correct, and the label's log-probability renormalised over the options (log p of the right option), so
small changes between checkpoints are visible below accuracy's resolution. Results: one JSON per mapper in
--out-dir (resumable: mappers whose JSON already holds every requested benchmark are skipped).

    python tools/ckpt_eval.py --prefill 1.7B --decode 4B --mapper-glob '/dev/shm/lot/traj/kv/step*.safetensors' \\
        --benchmarks needle2s_1k needle2s_8k needle2s_16k needle2s_32k --letters quality_d50q10 contractnli_d50q10 \\
        --examples 100 --out-dir /dev/shm/lot/traj/kv/eval
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv: list[str] | None = None) -> int:
    import torch

    from kvt.benchmarks import get_specs, load_benchmark_rows
    from kvt.benchmarks.spec import with_letter_options
    from kvt.evaluate_benchmark import _PrefixCache, _transfer_split_result
    from kvt.mapper import load_mapper_artifact
    from kvt.modeling import QwenRotaryAdapter
    from kvt.registry import load_model

    ap = argparse.ArgumentParser(prog="tools/ckpt_eval.py")
    ap.add_argument("--prefill", required=True)
    ap.add_argument("--decode", required=True)
    ap.add_argument("--mapper", action="append", default=[], help="name=path (repeatable)")
    ap.add_argument("--mapper-glob", default=None, help="glob of mapper files; name = file stem")
    ap.add_argument("--benchmarks", nargs="*", default=[], help="option-text format (needle)")
    ap.add_argument("--letters", nargs="*", default=[], help="lettered-MC format (long QA)")
    ap.add_argument("--examples", type=int, required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(argv)

    mappers = [tuple(m.split("=", 1)) for m in a.mapper]
    if a.mapper_glob:
        mappers += [(Path(p).stem, p) for p in sorted(glob.glob(a.mapper_glob))]
    specs = get_specs(a.benchmarks) + [with_letter_options(s) for s in get_specs(a.letters)]
    rows = {s.name: load_benchmark_rows(s, examples=a.examples) for s in specs}
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    src = load_model(a.prefill, device=a.device, dtype="bfloat16").model.eval()
    bundle = load_model(a.decode, device=a.device, dtype="bfloat16")
    dst, dtok = bundle.model.eval(), bundle.tokenizer
    srope, trope = QwenRotaryAdapter(src), QwenRotaryAdapter(dst)

    for name, path in mappers:
        f = out_dir / f"{name}.json"
        done = json.loads(f.read_text()) if f.exists() else {}
        todo = [s for s in specs if s.name not in done]
        if not todo:
            continue
        t0 = time.time()
        art = load_mapper_artifact(path, device=a.device)
        for spec in todo:
            prefixes = _PrefixCache(None)
            res = []
            with torch.inference_mode():
                for row in rows[spec.name]:
                    r = _transfer_split_result(src, dst, dtok, art, row, prefixes, split="ctx", bridge="mapped",
                                               srope=srope, trope=trope)
                    nll = [float(x) for x in r["choice_nll"]]
                    lse = max(-x for x in nll) + math.log(sum(math.exp(-x - max(-y for y in nll)) for x in nll))
                    res.append({"id": row.exact_id, "correct": bool(r["correct"]), "logp": -nll[row.label] - lse})
            prefixes.clear()
            done[spec.name] = {"acc": sum(x["correct"] for x in res) / len(res),
                               "logp": sum(x["logp"] for x in res) / len(res), "rows": res}
        f.write_text(json.dumps({**done, "path": path}))
        del art
        torch.cuda.empty_cache()
        summ = "  ".join(f"{k}: {v['acc']:.3f}/{v['logp']:.3f}" for k, v in done.items() if isinstance(v, dict))
        print(f"[ckpt_eval] {name} ({time.time() - t0:.0f}s)  {summ}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
