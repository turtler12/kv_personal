# Qwen3-32B → Qwen3-8B source-adapter v3 screen

## Goal

Test whether a Qwen3-32B prefill can produce an enriched, Qwen3-8B-compatible KV cache that makes a frozen Qwen3-8B decoder outperform native Qwen3-8B.

## Frozen comparison

All four adapters used the same disjoint FineWeb-Edu window, mapper, model pins, seed, 36 optimization steps, correction scale 0.3, native-8B anchor 0.05, and two-H100 split. The screen compared:

1. mapped-only MLP, K4/V16;
2. mapper-source-conditioned MLP, K4/V16;
3. mapper-source-conditioned gated MLP, K4/V16;
4. mapper-source-conditioned gated MLP, K4/V64.

The downstream selection proxy contained 24 frozen, paired 4K RULER cases, six cases from each of four retrieval tasks. Its SHA-256 is `67f1d91afe4561445539c160fc27d8afea72c735b43090b30e51a0db11cf2e25`.

## Results

| Arm | Teacher KL ↓ | RULER F1 ↑ | Continuation KL32 ↓ |
|---|---:|---:|---:|
| Native Qwen3-8B | n/a | **98.61%** | 0.000 |
| Ridge only | n/a | 0.00% | 1.483 |
| Prior mapped-only residual | n/a | 0.00% | **1.405** |
| New mapped-only MLP K4/V16 | 0.6243 | 0.00% | 1.474 |
| Source MLP K4/V16 | 0.6220 | 0.00% | 1.469 |
| Source gated K4/V16 | 0.6194 | 0.00% | 1.462 |
| Source gated K4/V64 | **0.5726** | 0.00% | 1.430 |

The K4/V64 source-gated adapter improved teacher KL by 8.29% relative to the same-window mapped-only control, but its paired RULER gap versus native 8B was **-98.61 percentage points**, with a 10,000-resample paired 95% bootstrap interval of **[-100.00, -95.83] points**. Increasing its post-hoc correction scale from 0.3 to 1.0 still scored 0 on the frozen smoke case, while native 8B scored 1.

## Decision

**Stop this adapter family before rank, anchor, warm-up, kill-gate, or untouched-final sweeps.** No candidate met the prerequisite of beating native 8B or even recovering nonzero RULER retrieval. Continuing would spend untouched cases on a family that failed its selection gate.

## Interpretation

The experiment confirms the user's concern that teacher KL is not a sufficient promotion metric. Source conditioning and larger value capacity made the teacher-distribution diagnostic substantially better, but did not restore the prefix information needed for retrieval. The more promising next direction is not a larger residual sweep. It is partial target-layer recomputation, transferring lower-layer cache state and letting the frozen 8B model recompute upper layers before decoding.

## Validity and limitation

- The public RULER runner, real Qwen checkpoints, real mapper, and real injected-cache path were exercised.
- The result rows are paired by case and include native, ridge, direct, no-context, shuffled-cache, and candidate variants.
- The runner reports 100% generation truncation because this path uses fixed-length generation. Native 8B nevertheless placed the correct answer atoms in its responses, while every mapped candidate did not. This prevents treating the run as a formal final acceptance result, but it is sufficient for the frozen selection rule to reject promotion.
- No final RULER, LongBench, or legal set was opened.

## Compute and cost

- Architecture training: 1,394 wall seconds across two H100s, or 0.774 H100 GPU-hours.
- From first training start through the final correction-scale smoke: 1.695 wall hours, an upper bound of 3.389 H100 GPU-hours.
- No provider hourly price was frozen, so a defensible dollar cost is `3.389 × provider H100 hourly rate`.

**One-sentence conclusion:** Source-conditioned gated V64 adaptation improved held-out teacher KL by 8.3%, but scored 0.0% RULER F1 versus native 8B's 98.6% on 24 paired 4K cases, so the architecture was rejected rather than promoted.
