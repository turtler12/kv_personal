"""Q35-S2RUN: build (and cache on hot) the stage-2 examples of map sup1k_s2 on CPU; print the counts and notes."""
import json
from kvt.fit import config_context, fit_inputs, stage2_data

PAIR, MAP = "qwen3.5-0.8b__qwen3.5-4b", "sup1k_s2"
fi = fit_inputs(config_context((PAIR,)), PAIR, MAP)
d = stage2_data(fi)
pl = sorted(len(e.prefix) for e in d.train)
cl = sorted(sum(e.mask) for e in d.train)
print("S2DATA " + json.dumps({"n_train": len(d.train), "n_heldout": len(d.heldout), "sha": d.sha,
                              "prefix_p50": pl[len(pl) // 2], "prefix_max": pl[-1], "sup_mean": sum(cl) / len(cl),
                              "sup_max": cl[-1], "notes": d.notes}, default=str))
