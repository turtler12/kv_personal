"""Post-hoc table over the out/*.jsonl rows (real finish = turn ends with a stop token; loop = stopped by kvt's loop
rule before the budget, or the tail loops at the budget). Fixes the run's flag for loop-stopped rows (pad = stop id)."""
import glob, json, os, sys, zlib
sys.path.insert(0, os.path.dirname(__file__))
from zebra_diag import is_looping  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-0.8B", revision="2fc06364715b967f1860aea9cf38778875588b17")
for f in sorted(glob.glob(os.path.join(sys.argv[1], "*.jsonl"))):
    rows = [json.loads(l) for l in open(f)]
    if not rows:
        continue
    n = len(rows); fin = loop = closed = corr = budget_out = 0; tl = []
    for r in rows:
        t = r["text"]
        real = t.endswith("<|im_end|>") or t.endswith("<|endoftext|>")
        ids = tok(t, add_special_tokens=False)["input_ids"]
        budget = 8192 if "8k" in f else 4096
        lp = (not real) and (r["gen_tokens"] < budget or is_looping(ids))
        fin += real; loop += lp; closed += "</think>" in t; corr += bool(real and r["correct"])
        budget_out += (not real) and not lp
        tl.append(len(zlib.compress(t[-3000:].encode())) / max(1, len(t[-3000:].encode())))
    print(f"{os.path.basename(f):24s} n={n:2d} finished={fin:2d} think_closed={closed:2d} loop_stopped={loop:2d} "
          f"budget_out_no_loop={budget_out:2d} correct={corr:2d} max_gen={max(r['gen_tokens'] for r in rows)} "
          f"tail_zlib_med={sorted(tl)[len(tl)//2]:.2f}")
