"""nu sweep table (markdown + JSON) from the sweep's table.json: nu, held-out NLL of token L-1, pooled and per-slot
held-out NRMSE, per-slot in-sample (train) NRMSE and solve fallbacks when recorded, solve seconds.
Usage: python s1_sweep_table.py <table.json> <out_dir> [<prefix>]"""
import json
import sys
from pathlib import Path

t = json.loads(Path(sys.argv[1]).read_text())
out = Path(sys.argv[2])
prefix = sys.argv[3] if len(sys.argv) > 3 else "nu_sweep"
rows = t["rows"]
slots = [s for s in rows[0]["nrmse_slots"]]
train = "nrmse_train" in rows[0]
best = min((r for r in rows if r["heldout_nll"] is not None), key=lambda r: r["heldout_nll"])
md = [f"# Stage-1 nu sweep {t['pair']}:{t['map']} (nu in blocks of (L, L, L, F))", "",
      f"docs {t['docs']} (sha {t['docs_sha']}), stats {t['stats_key']}, {t['selection_docs']} select docs at stride "
      f"{t['select_stride']}; fixed {json.dumps(t['fixed'], sort_keys=True)}", "",
      "Held-out NLL = mean over select docs of the NLL of token L-1 (mapped cache of [0, L-2), receiver decodes L-2).",
      "NRMSE cells: held-out" + (" / in-sample (train rows, read off the moments)" if train else "") + ".", "",
      "| nu | held-out NLL | NRMSE pooled | " + " | ".join(f"NRMSE {s}" for s in slots) +
      (" | solve fallbacks" if train else "") + " | solve s |",
      "|---|---|---|" + "---|" * len(slots) + ("---|" if train else "") + "---|"]


def cell(r, s):
    v = f"{r['nrmse_slots'][s] if s != 'pooled' else r['nrmse']:.4f}"
    return v + (f" / {r['nrmse_train'][s]:.4f}" if train else "")


for r in rows:
    nll = "invalid" if r["heldout_nll"] is None else f"{r['heldout_nll']:.4f}"
    md.append(f"| {r['nu']} | {nll} | {cell(r, 'pooled')} | " + " | ".join(cell(r, s) for s in slots) +
              (f" | {json.dumps(r['solve_fallbacks']) or '{}'}" if train else "") + f" | {r['solve_s']:.1f} |")
md += ["", f"Best nu by held-out NLL: {best['nu']} ({best['heldout_nll']:.4f})."]
out.mkdir(parents=True, exist_ok=True)
(out / f"{prefix}.md").write_text("\n".join(md) + "\n")
(out / f"{prefix}.json").write_text(json.dumps(t, indent=1))
print("\n".join(md))
