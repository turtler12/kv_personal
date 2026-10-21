"""nu sweep table (markdown + JSON) from the sweep's table.json: nu, held-out NLL of token L-1, pooled and per-slot
NRMSE, solve seconds. Usage: python s1_sweep_table.py <table.json> <out_dir>"""
import json
import sys
from pathlib import Path

t = json.loads(Path(sys.argv[1]).read_text())
out = Path(sys.argv[2])
rows = t["rows"]
slots = list(rows[0]["nrmse_slots"])
best = min((r for r in rows if r["heldout_nll"] is not None), key=lambda r: r["heldout_nll"])
md = [f"# Stage-1 nu sweep {t['pair']}:{t['map']} (nu in blocks of (L, L, L, F))", "",
      f"docs {t['docs']} (sha {t['docs_sha']}), stats {t['stats_key']}, {t['selection_docs']} select docs at stride "
      f"{t['select_stride']}; fixed {json.dumps(t['fixed'], sort_keys=True)}", "",
      "Held-out NLL = mean over select docs of the NLL of token L-1 (mapped cache of [0, L-2), receiver decodes L-2).",
      "", "| nu | held-out NLL | NRMSE pooled | " + " | ".join(f"NRMSE {s}" for s in slots) + " | solve s |",
      "|---|---|---|" + "---|" * len(slots) + "---|"]
for r in rows:
    nll = "invalid" if r["heldout_nll"] is None else f"{r['heldout_nll']:.4f}"
    md.append(f"| {r['nu']} | {nll} | {r['nrmse']:.4f} | " +
              " | ".join(f"{r['nrmse_slots'][s]:.4f}" for s in slots) + f" | {r['solve_s']:.1f} |")
md += ["", f"Best nu by held-out NLL: {best['nu']} ({best['heldout_nll']:.4f})."]
out.mkdir(parents=True, exist_ok=True)
(out / "nu_sweep.md").write_text("\n".join(md) + "\n")
(out / "nu_sweep.json").write_text(json.dumps(t, indent=1))
print("\n".join(md))
