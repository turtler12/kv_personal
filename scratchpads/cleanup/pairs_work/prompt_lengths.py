"""PAIRS: prompt token lengths (context + question, Qwen3 chat-free count) of every dataset's eval items."""
import statistics

from kvt.config.load import load_evals, load_globals, load_model
from kvt.evals.benches import bench
from kvt.models.registry import load_tokenizer

reg, rules = load_evals(), load_globals()
tok = load_tokenizer(load_model("qwen3-8b"), local_files_only=True)
for d, modes in reg.datasets.items():
    spec = reg.evals[f"{d}@{modes[0]}"]
    items = bench(spec.bench).items("eval", prompt=spec.prompt, rules=rules, filter_tok=tok)
    n = [len(tok(it.context + it.question)["input_ids"]) for it in items[:300]]
    ctx = [len(tok(it.context)["input_ids"]) for it in items[:300]]
    print(f"{d:12s} items {len(items):4d}  prompt tokens median {statistics.median(n):7.0f}  p10 "
          f"{sorted(n)[len(n) // 10]:6d}  p90 {sorted(n)[9 * len(n) // 10]:6d}  max {max(n):6d}  context median "
          f"{statistics.median(ctx):7.0f}")
