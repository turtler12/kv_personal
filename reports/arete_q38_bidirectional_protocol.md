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

1. Attempt the predeclared stage-1 `nu` sweep over 1, 2, and 4 with token features, then without token features if the
   covariance exceeds host RAM. Record the memory gate and do not select any fallback using the behavioral set.
2. When both full-covariance ridge variants exceed the declared host-memory envelope, use the exact one-to-one identity
   map that is defined only for equal cache slot names, layers, widths, heads, and mapped flags. This prior is stats-free
   and is appropriate here because Qwen3.8-27B and Arete-27B have identical 64-layer cache geometry.
3. Train the canonical rank-16 forward-KL adapter from the identity initialization, preserving the best held-out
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
# The exact identity baseline is included beside its rank-16 KL refinement in both directions.
python -m kvt fit --pair qwen3.8-27b__arete-27b --map identity_s1
python -m kvt fit --pair qwen3.8-27b__arete-27b --map identity_s2_mem1280
python -m kvt fit --pair arete-27b__qwen3.8-27b --map identity_s1
python -m kvt fit --pair arete-27b__qwen3.8-27b --map identity_s2_mem1280
```

On the four-H100 RunPod used on November 19, 2026, both ridge attempts loaded the sibling checkpoints but exceeded
the 2 TiB host-RAM envelope during full-covariance fitting. The token-feature and no-token runs each ended when one rank
received `SIGKILL`. The stats-free identity initializer was therefore chosen from architecture alone, before behavioral
evaluation. It maps each cache slot and layer to the same slot and layer and refuses any geometry mismatch.

The rank-16 stage-2 memory hill climb changed one sequence-budget knob at a time:

| Recipe | Prompt | Continuation | Outcome |
|---|---:|---:|---|
| `identity_s2` | 8,192 | 1,024 | OOM while stacking mapped cache tensors |
| `identity_s2_mem` | 7,168 | 1,024 | OOM before the first optimizer step |
| `identity_s2_mem4k` | 3,072 | 1,024 | Reached mapped-cache casting, then filled about 79.17 GiB per H100 |
| `identity_s2_mem2k` | 1,024 | 1,024 | Measured untrained held-out KL 0.00236, then OOM allocating the full-vocabulary forward-KL rows |
| `identity_s2_mem1280` | 1,024 | 256 | Final continuation-memory fallback, preserving the 1,024-token mapped prompt |

The 2,048-token attempt is especially informative: the identity map already produces a very small held-out KL before
training. The remaining failure was the temporary full-vocabulary loss tensor, not a cache-geometry mismatch. The final
fallback therefore shortens only the supervised continuation and total context, while preserving adapter rank, forward-KL
objective, optimizer, prompt budget, stored-answer source, and generic selection set.

Execute the committed bidirectional pipeline with the identity baseline and rank-16 refinement:

```bash
python -m kvt run configs/pipelines/arete-q38-bidirectional.toml --plan
python -m kvt up configs/pipelines/arete-q38-bidirectional.toml
python -m kvt wait configs/pipelines/arete-q38-bidirectional.toml --timeout 28800 --stall 30
python -m kvt compare configs/pipelines/arete-q38-bidirectional.toml --phase screen --breakdown
```

Do not choose adapter rank or stopping point using the behavioral set. If rank 16 misses the generic transfer gate, run
`identity_s2_r32` and full-map refinement as separately named recipes and retain only a held-out generic winner.
