# kvt QA benchmarks

Each benchmark is scored by **per-option continuation NLL**: the prompt is prefilled
(on the decode model, or bridged from the prefill model), each answer option is scored as
a continuation, and the prediction is the **argmin-NLL** option. Accuracy = fraction
correct. Examples are selected **deterministically** (fixed namespace), so `--examples N`
always picks the same N rows, and `N` composes with the per-prompt cache.

Chance is computed per benchmark as the **mean of 1/n_options over the rows** (exact for
variable-option sets like ARC) — used only for the floor-normalized retention column.

Built-in: `piqa` (2 opts), `hellaswag` (4), `arc_challenge` (~4), `arc_easy` (~4),
`quality` (4; long-context reading comprehension, ~5k-token articles).

## Adding a benchmark (drop ONE file — no other edits)

Create `kvt/benchmarks/<name>.py` that calls `register(mc_benchmark(...))`. It
auto-registers on import, so `kvt evaluate-benchmark --benchmarks <name>` and the heatmaps
pick it up immediately. Template:

```python
from .spec import mc_benchmark, register

register(mc_benchmark(
    "openbookqa",                      # <- becomes the --benchmarks name
    dataset_id="allenai/openbookqa",
    revision="<pin a 40-hex commit sha>",
    hf_name="main",                    # dataset config name (or omit)
    split="test",                      # or "validation"
    question_key="question_stem",      # metadata field used as the prompt
    choices=lambda m: [" " + t for t in m["choices"]["text"]],   # -> list[str], space-prefixed
    label="answerKey",                 # int-label metadata key, OR a fn(m)->correct index:
    #   label=lambda m: list(m["choices"]["label"]).index(m["answerKey"]),
    metadata_keys=("question_stem", "choices", "answerKey"),      # fields to carry through
    num_choices=4,                     # nominal (informational)
    examples=500,                      # default; override with --examples
    prompt_template="{text}",          # or "Question: {text}\nAnswer:" for QA-style
))
```

Then run, e.g.:
```bash
kvt evaluate-benchmark --prefill 0.6B --decode 1.7B --benchmarks openbookqa --examples 100
kvt plot --benchmarks piqa hellaswag arc_challenge openbookqa --models 0.6B 1.7B 4B
```

Pin the dataset `revision` to a real commit (e.g. from
`https://huggingface.co/api/datasets/<id>` → `sha`) so selection is reproducible.

**Context + question prompts (split prefill).** When the prompt spans more than the single
`question_key` field (reading comprehension: article **and** question), pass `context=lambda m: ...`
and `tail=lambda m: ...` (both or neither) instead of `prompt_template`. The prompt becomes
`context + tail`; the fields they read must be listed in `metadata_keys`. Carrying the two
spans lets the transfer arm choose **where model A hands off to model B**:
- **A→B(ctx)** — A prefills the **context** only (e.g. the article); B runs the **tail** (the
  question) and then scores the options. The long context is computed once on the cheap model.
- **A→B** — A prefills the **whole prompt**; B only decodes the answer (the historical boundary).

Both arms are reported automatically for any split benchmark. See `quality.py` for a worked
example (it also shows decoding a 1-indexed `gold_label` and a defensive article-length cap).

## Arms reported (prefill → decode)
- **A→A** native small (floor) · **A→B(ctx)** mapped transfer, context-only prefill (split
  benchmarks only) · **A→B** mapped transfer, full prefill · **A→B(direct)** optional raw copy ·
  **B→B** native big (ceiling). `retention` = (A→B − chance)/(B→B − chance); split benchmarks
  also report `retention(ctx)` for the context-only arm.
