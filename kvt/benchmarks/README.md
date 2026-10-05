# kvt QA benchmarks

Each benchmark is scored by **per-option continuation NLL**: the prompt is prefilled
(on the decode model, or bridged from the prefill model), each answer option is scored as
a continuation, and the prediction is the **argmin-NLL** option. Accuracy = fraction
correct. Examples are selected **deterministically** (fixed namespace), so `--examples N`
always picks the same N rows, and `N` composes with the per-prompt cache.

Chance is computed per benchmark as the **mean of 1/n_options over the rows** (exact for
variable-option sets like ARC) — used only for the floor-normalized retention column.

Built-in: `piqa` (2 opts), `hellaswag` (4), `arc_challenge` (~4), `arc_easy` (~4).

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

## Arms reported (prefill → decode)
- **A→A** native small (floor) · **A→B** mapped transfer · **A→B(direct)** optional raw copy ·
  **B→B** native big (ceiling). `retention` = (A→B − chance)/(B→B − chance).
