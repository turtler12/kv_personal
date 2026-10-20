# ifc R2-evals (R4): `kvt/evals/base.py` (CORE)

Worked around locally (BenchBase simply no longer matches the stale Protocol text); please apply.

## 1. `Bench` protocol: templates are the eval's, not the bench's
What: `Bench.items(self, which: ItemSet, *, prompt: PromptTemplate, rules: GlobalsConfig, filter_tok=None)`.
Delete `Bench.extract` and `Bench.check`. In the docstring, say that `version` covers loader logic only.
Why:
- Templates moved into `EvalSpec.prompt`, so two evals of one bench render different texts.
- The loaders read limits from `rules.bench(name)`, the namespace from `rules.items`, and the train cap from
  `rules.items.train_cap`.
- In-run letter parsing is `kvt.scoring.common.Reply(fmt, thinking, after_think, answer_pattern, boxed_fallback)`:
  `.cut` (strip_think/strip_stops) and then `.letter`. That is the same rule the letter scorer re-applies. The answer
  rule lives in `PromptTemplate.answer_pattern`, not in the bench. Free text is the scorer's job.

Proposed diff:
```python
class Bench(Protocol):
    """A kept benchmark loader (``kvt/evals/benches``). ``version`` = the loader logic's version (enters result_key;
    templates are hashed with the eval, limits with the globals); ``items`` renders the eval set with the eval's
    ``prompt`` and applies the length filters with the pinned filter tokenizer (critic #13); task splits exist when
    ``task_splits``."""

    name: str
    version: str
    task_splits: bool

    def items(self, which: ItemSet, *, prompt: PromptTemplate, rules: GlobalsConfig,
              filter_tok: PreTrainedTokenizerBase | None = None) -> Sequence[BenchItem]: ...
```

## 2. `ArmRef` docstring
`PairConfig.evals.arms` -> `PairConfig.arms`.

## 3. Optional config simplification (configs/evals/short_on.toml, CORE)
The prompts now come per eval, so `zebralogic_cot` no longer needs its own bench. It could be
`bench = "zebralogic"` with its own `[zebralogic_cot.prompt]`, and the `zebralogic_cot` entry in
`kvt/evals/benches/__init__.py` would go.
- It changes `result_key`. The keys are re-keyed by migration anyway.
- `own_task` stays correct: zebralogic_cot is thinking off, and the zebralogic traces are thinking on.
- I did not do this. It is a config change, and migrate may match on bench names.
