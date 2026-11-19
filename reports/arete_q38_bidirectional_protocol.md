# Qwen3.8-27B and Arete-27B bidirectional cache transfer

## Question

Does the receiver follow the behavioral tendencies of its own weights or the sibling model whose mapped cache supplies
the context state? The experiment separates four conditions: native Qwen3.8, native Arete, Arete decoding from a
Qwen3.8-mapped cache, and Qwen3.8 decoding from an Arete-mapped cache.

## Controls

- Both models use the same pinned Qwen3.8 tokenizer, chat rendering, prompt ids, thinking-off mode, and sampling profile.
- Arete is the Qwen3.8-27B architecture after full-weight supervised fine-tuning. Its checkpoint omits the unused MTP
  head, while the repository's text-only loader already drops vision and MTP weights for both models.
- Generic map hyperparameters are selected only on held-out generic boundary loss and stage-2 KL, never on the value
  evaluation.
- The first quality gate is the existing `screen9chat` n=100 suite. Behavioral claims require the dedicated held-out
  value set and paired comparisons against each receiver's native arm.

## Training

1. Run a stage-1 `nu` sweep over 1, 2, and 4 in each direction. The models have identical layer geometry, so `nu=1`
   is the one-to-one hypothesis, while 2 and 4 test whether neighboring sibling layers improve boundary loss. Start with
   token features. If the token-feature covariance does not fit host RAM, use the otherwise identical no-token recipes and
   record the memory gate rather than enabling an unvalidated slow or lossy path.
2. Fit the selected stage-1 map, retaining token features when the covariance fits the declared host-memory envelope.
3. Train the canonical rank-16 forward-KL adapter from the stage-1 initialization, preserving the best held-out
   checkpoint by the repository's early-stopping rule.
4. If transfer quality remains below the native receiver, contrast rank 16 against rank 32 and full-map refinement,
   changing one knob at a time and retaining the held-out winner.

## Acceptance metrics

- Held-out boundary NLL and cache-slot NRMSE for stage 1.
- Held-out forward KL for stage 2.
- Existing transfer benchmarks: paired score difference versus receiver native, exact/normalized answer agreement,
  and breakdown by context length.
- Value evaluation: factual recall, refusal/non-answer rate, state-framing rate, and direction of movement from the
  receiver native toward the source native.

Mapped-cache output is never called receiver-quality output solely because cache cosine or tensor error is strong.

## Reproducible execution

From a configured GPU host with `KVT_HOT` and `KVT_DURABLE` set by `scripts/env.sh`:

```bash
# Preferred canonical sweep.
python -m kvt fit --pair qwen3.8-27b__arete-27b --map sup1k_s2_tok --nu 1,2,4
python -m kvt fit --pair arete-27b__qwen3.8-27b --map sup1k_s2_tok --nu 1,2,4

# Host-memory fallback, preserving the same docs, objective, ridge rule, and nu grid.
python -m kvt fit --pair qwen3.8-27b__arete-27b --map sup1k_s2 --nu 1,2,4
python -m kvt fit --pair arete-27b__qwen3.8-27b --map sup1k_s2 --nu 1,2,4
```

On the four-H100 RunPod used on November 19, 2026, the preferred forward token-feature sweep loaded both models but its
sharded float64 moments exceeded the 2 TiB host-RAM envelope and one rank received `SIGKILL`. The no-token sweep is the
predeclared memory fallback. It changes only `stage1.token_features`; it does not use the behavioral set for selection.

For each direction, select the lowest valid held-out boundary NLL. Break a practically tied NLL in favor of lower pooled NRMSE,
then lower `nu`. The sweep writes all three stage-1 units, so the selected stage-2 recipe reuses the exact fitted base.
For token-feature sweeps choose `sup1k_nu1_tok`, `sup1k_s2_tok`, or `sup1k_nu4_tok`. For the memory fallback choose
`sup1k_nu1`, `sup1k_s2`, or `sup1k_nu4`. Set each job's `maps` entry to its selected recipe before the full run, record that
one-line change, then execute:

```bash
python -m kvt run configs/pipelines/arete-q38-bidirectional.toml --plan
python -m kvt up configs/pipelines/arete-q38-bidirectional.toml
python -m kvt wait configs/pipelines/arete-q38-bidirectional.toml --timeout 28800 --stall 30
python -m kvt compare configs/pipelines/arete-q38-bidirectional.toml --phase screen --breakdown
```

Do not choose `nu`, adapter rank, or stopping point using the behavioral set. If rank 16 misses the generic transfer gate,
run rank 32 and full-map refinement as separately named recipes and retain only a held-out generic winner.
