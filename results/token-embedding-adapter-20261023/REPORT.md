# Token-embedding-conditioned adapter pilot (2026-10-23)

![Pilot summary](token-embedding-pilot.png)

## Question

Does explicitly feeding frozen source token embeddings into the 3B→72B Stage-2 adapter improve transfer quality?

The direct hypothesis is reasonable: token embeddings expose lexical identity without requiring the adapter to recover it from source K/V. The counter-hypothesis is that source K/V already contains that information, making the embedding branch redundant while adding per-token work.

## Controlled change

The existing rank-16 residual is:

```text
(cache_features @ A_cache) @ B
```

The experimental adapter is:

```text
((cache_features @ A_cache) + (source_token_embedding @ A_embed)) @ B
```

`B` is initialized to zero, so both arms begin exactly at the same ridge base. Source model embeddings are frozen. The configurations differ only in `learned.token_embedding_conditioning`; `config-baseline.json` and `config-embedding.json` assert this through their typed run configs.

Both pilot fits used Qwen2.5 3B→72B, ν=8, rank 16, the same 40 train + 10 held-out XL self-study documents, 12,288-token training context, natural continuations capped at 2,048, ten steps, seed 0, and the same cached Stage-1 base.

## Results

### Quality, public benchmark path

| Arm | QuALITY, n=150 | ContractNLI, n=150 | Pooled |
|---|---:|---:|---:|
| Cache-only adapter | 0.4733 | 0.4800 | 0.4767 |
| + source token embeddings | 0.4800 | 0.4800 | 0.4800 |
| Difference | +0.0067 | 0.0000 | **+0.0033** |

The paired pooled difference over 300 benchmark items is **+0.0033**, 95% bootstrap CI **[-0.0100, +0.0167]**, with `P(delta > 0) = 0.5905`. Only five predictions changed: three wins, two losses, and 295 ties. This is a statistical and practical tie.

### Held-out distillation objective

| Arm | Initial KL | Best held-out KL | Peak GPU allocation | Fit wall time |
|---|---:|---:|---:|---:|
| Cache-only adapter | 2.6634 | **0.4516** | 14.3 GiB | 198 s |
| + source token embeddings | 2.6634 | 0.4611 | 14.4 GiB | 188 s |

The embedding arm did not improve the held-out objective. At step 8 the curves were essentially equal, 0.5148 versus 0.5150, but the cache-only arm finished lower.

### Serving cost at 32K, m128+sink1

| Arm | TTFT p50 | Three repetitions | Prefill + map p50 |
|---|---:|---|---:|
| Cache-only adapter | **1,388.5 ms** | 1388.5 / 1390.4 / 1386.6 | 1,021.6 ms |
| + source token embeddings | 2,030.5 ms | 2030.5 / 2028.6 / 2031.3 | 1,661.8 ms |

The direct embedding branch increases measured TTFT by **46.2%**. It also increases trainable parameters from 7.86M to 13.11M (+66.7%) and the saved mapper from 1,353,869,792 to 1,406,355,112 bytes (+3.9%). The current embedding residual uses the unfused mapper path, so some overhead may be recoverable with a fused kernel, but the branch necessarily adds an embedding projection at every mapped position.

## Verdict

**Lily's idea is plausible, but this direct additive implementation is not worth shipping.** It produced no measurable quality improvement, slightly worse held-out KL, and a large TTFT regression. The source K/V features appear to already expose nearly all token-identity information useful to this adapter at the tested rank and budget.

I would not spend a full 37.7 GPU-hour production retrain on this exact formulation. If we revisit embeddings, the better next tests are:

1. Use embeddings as a training-only auxiliary target, then discard the auxiliary head at inference.
2. Gate the embedding branch sparsely or only at selected target layers.
3. Distill an embedding-conditioned teacher into a cache-only student.

Those preserve the possible regularization benefit without paying the current per-token serving tax.

## Scope and limitations

- This is a matched pilot, not a reproduction of the 5,120-document, 1,280-step production fit.
- The n=150 public benchmark comparison is representative and paired, but the resulting adapters are intentionally undertrained relative to the production mapper.
- The measured TTFT overhead includes the current unfused embedding-residual runtime. A fused implementation could reduce, but not eliminate, the extra projection work.
- Long-context quality beyond the existing QuALITY and ContractNLI distributions was not measured.

Raw evidence is in `raw/`. Reproduce the statistics and figure with `python analyze.py`.
