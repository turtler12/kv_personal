#!/usr/bin/env python3
"""Write <plots>/doc.md: what every plotted method was trained on (corpus, docs, tokens/doc, stride) and,
per benchmark, how many documents exist / are evaluated / are used for eval-matched training.
Generated from the same SERIES / EVALMATCHED / CALIBRATIONS definitions the plots use, so it is
regenerated (and stays correct) every time tools/bench_plot.py runs.
"""

from __future__ import annotations

import re
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kvt.calibration import CALIBRATIONS  # noqa: E402

# defaults of the learned stages (kvt/attn_calib.py AttnCalibConfig, kvt/distill.py DistillConfig)
CAL_DOCS, CAL_HELD, CAL_EPOCHS, KV_STEPS, KV_HELD, KV_LEN = 50, 25, 4, 400, 25, 1024
BENCH_LABEL = {"quality": "QuALITY", "contractnli": "ContractNLI", "bamboo_paperqa_16k": "BAMBOO PaperQA-16k",
               "longhealth": "LongHealth"}
MATCHED_SOURCE = {"quality": "QuALITY train+validation articles", "contractnli": "ContractNLI train+val+test contracts",
                  "bamboo_paperqa_16k": "BAMBOO paperqa_4k+16k papers", "longhealth": "—"}
CORPUS = {"quality": "quality", "contractnli": "contractnli", "bamboo_paperqa_16k": "bamboo", "longhealth": None}


def _nth(n: int) -> str:
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def _k(n: int) -> str:
    return f"{n // 1024}k" if n % 1024 == 0 else str(n)


def stage1(calib: str) -> str:
    s = CALIBRATIONS[calib]
    corpus = "FineWeb-Edu" if s.dataset.dataset_id.startswith("HuggingFaceFW") else "this benchmark's own docs"
    samples = s.train_sequences * (s.sequence_length // s.capture_stride)
    return (f"{corpus}: {s.train_sequences} docs × {_k(s.sequence_length)} tok, every {_nth(s.capture_stride)} "
            f"token ({samples / 1000:.0f}k samples); +{s.selection_prompts} held-out docs")


def stage2(method: str, calib: str) -> str:
    tag = CALIBRATIONS[calib].tag
    if method == "heterofold":
        if "nocal" in tag:
            return "none (Recolor only)"
        m = re.search(r"hf-d(\d+)(?:-cs(\d+)k)?", tag or "")
        docs = int(m[1]) if m else CAL_DOCS
        L = int(m[2]) * 1024 if m and m[2] else CALIBRATIONS[calib].sequence_length
        ep = re.search(r"-e(\d+)", tag or "")
        passes = int(ep[1]) if ep else CAL_EPOCHS
        return (f"attention calibration: {docs} more docs × {_k(L)} tok (+{CAL_HELD} held-out), "
                f"**{passes} pass{'es' if passes != 1 else ''} per doc**, rank-16")
    if method == "ridge_distill":
        m = re.search(r"kv-r(\d+)-d(\d+)", tag or "")
        r, d = (int(m[1]), int(m[2])) if m else (16, 200)
        st = re.search(r"-s(\d+)", tag or "")
        L = re.search(r"-L(\d+)k", tag or "")
        steps = int(st[1]) if st else KV_STEPS
        return (f"logit distillation: {d} more docs × {L[1] + 'k' if L else _k(KV_LEN)} tok (+{KV_HELD} held-out), "
                f"{steps} steps × 8 docs = **{steps * 8 / d:.1f} passes per doc**, rank-{r} adapter")
    return "none (closed form)"


def method_row(label: str, method: str, calib: str) -> str:
    first = {"ridge": "ridge", "heterofold": "Recolor", "ridge_distill": "relative-depth ridge"}[method]
    return f"| `{label}` | {first} on {stage1(calib)} | {stage2(method, calib)} |"


def bench_rows() -> list[str]:
    from kvt import evalmatched
    from kvt.benchmarks import get_specs, load_benchmark_rows
    from kvt.benchmarks.spec import with_letter_options

    out = []
    for bench, corpus in CORPUS.items():
        rows = load_benchmark_rows(with_letter_options(get_specs([bench])[0]), examples=500)
        n_docs = len({r.context for r in rows})
        if corpus is None:  # every patient is evaluated -> 2-fold patient split
            n1, n2 = (len(evalmatched.records(f)) for f in ("longhealth_f1", "longhealth_f2"))
            s = CALIBRATIONS["evalmatched-longhealth_f1"]
            out.append(f"| {BENCH_LABEL[bench]} | {len(rows)} questions / {n_docs} patients | 2-fold patient split: "
                       f"{n1} / {n2} windows × 2k from patients 1–10 / 11–20; each fold's mapper scored only on the "
                       f"other 10 patients | {s.train_sequences} + {s.selection_prompts} held-out × 2k per fold |")
            continue
        try:
            avail = len(evalmatched.records(corpus))
        except FileNotFoundError:
            avail = 0
        s = CALIBRATIONS.get(f"evalmatched-{corpus}")
        used = f"{s.train_sequences} + {s.selection_prompts} held-out × {_k(s.sequence_length)}" if s else "—"
        out.append(f"| {BENCH_LABEL[bench]} | {len(rows)} questions / {n_docs} docs | {avail} ({MATCHED_SOURCE[bench]}, "
                   f"eval docs removed) | {used} |")
    return out


# One line per plot file: what it answers. Takeaways live in the report (reports/1006_hetero_kvlingo.md).
PLOT_INDEX = [
    ("<benchmark>_1.7B-4B-8B.png", "accuracy per benchmark (short QA: hellaswag/piqa/arc_challenge; long QA: quality/"
     "contractnli/bamboo_paperqa_16k/longhealth) for every method and pair, natives in grey, eval-matched as ×"),
    ("needle_1.7B-to-4B.png", "needle retrieval vs context length (1k–32k), frozen confirmation set, final methods"),
    ("needle_1.7B-4B_ntrain_sweep.png", "OLD learned-stage docs sweeps (KVLingo at fixed 400 steps: passes per doc "
     "shrink as docs grow); superseded by scaling_1.7B-4B.png"),
    ("scaling_evals_1.7B-4B.png", "do more docs help the EVALS? The same scaling-sweep mappers scored on HellaSwag "
     "and ContractNLI (1.7B→4B), one column per stage; grey dashed = natives"),
    ("scaling_evals_1.7B-8B.png", "CONCLUSIVE 1.7B→8B scaling (one knob per line; stride, context length and passes per doc "
     "fixed). Rows: needle (1k-32k pooled), LongHealth, ContractNLI, HellaSwag. Columns: Recolor base docs 50/100/200 × 16k; "
     "HeteroFold calibration docs 50/200/500 × 1k at 4 epochs (× = Recolor alone); KVLingo distillation docs 200/500/1000(/2000) "
     "at 6.4 passes/doc (red ▲ = 200-doc base). Dashed = 1.7B / 8B natives."),
    ("methods_1.7B-8B.png", "NEW METHODS vs baselines on 1.7B→8B. KVLingo family: same base, adapters, 500 docs, 400 steps and "
     "checkpoint selection (held-out final KL); only the training target changes: per-layer attention output (all / every 4 layers, "
     "with or without the final KL), attention-map KL, hidden state, and 1k vs 4k distillation context. Plus ridge vs "
     "retrieval-weighted ridge (closed form). Left: needle by length; right: QA accuracy."),
    ("scaling_1.7B-4B.png", "does MORE DATA help? Left: Recolor base needle vs total fit samples (more docs at 16k, "
     "more docs at 4k, longer docs; stride 16 fixed). Middle: HeteroFold calibration docs at the same 4 epochs. "
     "Right: KVLingo distillation docs at the same 6.4 passes/doc. Grey = old fixed-step KVLingo sweep"),
]


def write(out_dir: Path, series: list, evalmatched_series: list) -> Path:
    lines = [
        "# What is in the plots",
        "",
        f"_Auto-generated by `tools/plot_doc.py` with every plot refresh ({datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC)._",
        "",
        "**Scaling-sweep design** (`scaling_1.7B-4B.png`; user rules):",
        "- One knob per line, everything else fixed. The capture stride is 16 throughout, and total samples may grow.",
        "- **More docs at the SAME epochs (passes per doc):** each method keeps its canonical epochs and only the",
        "  dataset grows.",
        "  - HeteroFold calibration: 4 epochs.",
        "  - KVLingo distillation: 6.4 passes per doc, so steps = docs × 6.4 / 8 (e.g. 500 docs → 400 steps,",
        "    1000 → 800).",
        "- The grey KVLingo line is the OLD sweep. It fixed 400 steps, so passes per doc shrank as docs grew; that",
        "  mixes more data with less training per doc.",
        "- Learned-stage docs are disjoint from the base-fit docs by identity.",
        "",
        "| plot | what it shows |",
        "|---|---|",
        *[f"| `{f}` | {d} |" for f, d in PLOT_INDEX],
        "",
        "**Reading the benchmark plots** (`<benchmark>_1.7B-4B-8B.png`): x = answering model. LongHealth was",
        "added later and is run on 1.7B→8B only (natives 1.7B and 8B).",
        "- Grey = native models.",
        "- Filled diamond = transfer 1.7B→4B (at 4B) or 4B→8B (at 8B).",
        "- Hollow diamond = 1.7B→8B (right-most column; dashed line = 1.7B native).",
        "- × = eval-matched fit (long-QA plots only).",
        "- Every point scores the same questions; error bars = 95% bootstrap over questions.",
        "",
        "**Method names** = `method-stage-<docs>x<tokens per doc>`.",
        "- Stage 1 is a closed-form map fit on cached KV pairs. A \"sample\" = one token position, taken every Nth token.",
        "- Stage 2 is a learned correction on more docs (always disjoint from the stage-1 docs).",
        "",
        "| method | stage 1 (closed form) | stage 2 (learned) |",
        "|---|---|---|",
    ]
    lines += [method_row(lbl, m, c) for lbl, m, c, *_ in series]
    for lbl, m, calibs, *_ in evalmatched_series:
        any_calib = next(iter(calibs.values()))
        if any_calib.startswith("FOLDS:"):
            any_calib = "evalmatched-longhealth_f1" + any_calib[6:]
        row = method_row(lbl, m, any_calib).replace(
            f"{CALIBRATIONS[any_calib].train_sequences} docs", "N docs (see benchmarks table)", 1)
        if m == "ridge_distill":  # stage-2 doc count differs per benchmark
            row = re.sub(r"logit distillation: \d+ more docs(.*?), \d+ steps",
                         r"logit distillation: the rest of the benchmark's docs\1, 6.4 passes/doc", row)
        lines.append(row + f" ← only on {', '.join(BENCH_LABEL[b] for b in calibs)}")
    lines += [
        "",
        "**Eval-matched (×)**: one mapper PER benchmark, trained only on that benchmark's own documents, minus",
        "every document the eval scores. It is evaluated only on that benchmark. Within a benchmark all methods",
        "use the same stage-1 docs.",
        "",
        "| benchmark | evaluated | docs available for eval-matched training | eval-matched stage-1 docs |",
        "|---|---|---|---|",
    ]
    try:
        lines += bench_rows()
    except Exception as e:  # never block plotting on the doc
        lines.append(f"| (benchmark counts unavailable: {type(e).__name__}) | | | |")
    lines += [
        "",
        "Learned-stage docs for eval-matched KVLingo = the remaining docs of that benchmark (QuALITY 156,",
        "ContractNLI 404), with steps set to 6.4 passes per doc like the FineWeb sibling (500 docs, 400 steps).",
        "BAMBOO has none left, so it has no KVLingo and HeteroFold is Recolor-only.",
    ]
    path = out_dir / "doc.md"
    path.write_text("\n".join(lines) + "\n")
    return path
