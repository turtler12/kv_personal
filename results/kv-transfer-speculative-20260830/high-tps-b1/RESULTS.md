# B1 results: high-throughput KV-transfer speculative decoding

## Result

The selected two-H100 configuration is a **successful research prototype relative to native Qwen3-32B-FP8**, and it closes most of the decode-throughput gap to Qwen3-8B:

| Method | TTFT | Total latency | End-to-end TPS | Decode-compute TPS | Native-32B continuation NLL |
|---|---:|---:|---:|---:|---:|
| Native Qwen3-8B | 313 ms | 1,539 ms | 41.59 | 52.22 | 0.8008 |
| **Mapped 8B→32B** | **1,457 ms** | **2,249 ms** | **28.46** | **42.42** | **0.7697** |
| Native Qwen3-32B-FP8 | 1,836 ms | 6,129 ms | 10.44 | 14.91 | 0.5400 |

The mapped method achieved:

- **2.73×** native-32B end-to-end throughput;
- **63.3%** lower total latency than native 32B;
- **20.6%** lower TTFT than native 32B;
- **81.2%** of native-8B decode-compute throughput;
- **90.61%** proposal acceptance, 753 of 831 proposed tokens;
- **3.89% lower native-32B continuation NLL than native 8B**, an observed movement toward 32B behavior;
- deterministic output across all three repetitions;
- native-8B-exact output in 9 of 12 runs, corresponding to three of four prompts.

The method is still 46.1% slower end to end than native 8B because cache mapping, exact suffix repair, and first-block verification add initialization latency. It is not native-32B-equivalent decoding: none of the mapped continuations exactly matched native 32B.

### Requirement-to-evidence map

| Requirement | Acceptance check | Observed result |
|---|---|---|
| Faster than native 32B | Real two-H100 benchmark CLI, four 8K prompts × three repetitions | 2.73× end-to-end TPS and 63.3% lower total latency |
| Lower TTFT than native 32B | Same paired prompt matrix | 1,457 ms versus 1,836 ms, 20.6% lower |
| Decode rate close to the small model | Phase-timed post-initialization decode | 42.42 versus 52.22 tokens/s, 81.2% retained |
| High proposal acceptance | Saved verifier state-machine counters | 753/831, or 90.61% |
| Lower native-32B NLL on the selected sample | Independent native-32B scoring of saved free-running outputs | NLL 0.7697 versus 0.8008 on four policy-selected prompts, 3.89% lower; this is a model-relative proxy only |
| Stable behavior | Token comparison across three repetitions per prompt | All arms deterministic, and mapped output matched native 8B on three of four prompts |
| Auditable output | Recomputed summary hashes, figures, and complete real-KV suite | Input hashes matched, all figures regenerated, 558 tests passed |

## Experiment

### Models and hardware

- Source and draft: `Qwen/Qwen3-8B`, pinned revision `b968826d9c46dd6066d109eabc6255188de91218`.
- Approximate verifier: `Qwen/Qwen3-32B-FP8`, pinned revision `aa55da1ecc13d006e8b8e4f54579b1ea8c3db2df`.
- Hardware: two NVIDIA H100 80GB GPUs, one model per GPU.
- Inputs: four fixed WikiText-derived prompts of approximately 8K tokens.
- Outputs: 64 greedily decoded tokens per request.
- Final timing matrix: three measured repetitions per prompt after one warmup.

### Final method

1. Prefill Qwen3-8B on the prompt.
2. Map its prompt KV cache into the Qwen3-32B-FP8 cache geometry with a 50/50 blend of direct depth-aligned transfer and the existing ridge mapper.
3. Recompute the newest 256 prompt tokens with the target to repair the most behaviorally sensitive suffix.
4. Let Qwen3-8B propose blocks of up to 32 tokens.
5. Verify each block in one target forward pass from the mapped target state.
6. Permit a mapped-verifier override only when its confidence margin is at least 100× the draft margin and the selected token is among the draft's top two candidates.
7. Skip avoidable proposal work when the next authoritative token is already known, and commit a bonus token after a fully accepted block.

This is approximate speculative decoding. The transferred 32B cache is the active verifier state, so the output is not guaranteed to equal a native-prefilled 32B model.

## Why throughput improved

The original implementation proposed short blocks and repeatedly paid for 32B verification, rollback, and draft synchronization. Increasing the block width to 32 amortized target verification over many accepted draft tokens. The confidence and draft-rank guards prevented high-confidence but implausible mapped-cache decisions from destabilizing the continuation.

Three prompts accepted both blocks almost completely, with accepted-prefix lengths `[32, 31]`. The difficult fourth prompt used `[7, 31, 24]`. Across the final matrix, 256 committed tokens per repetition required only nine verifier forwards in total across four prompts.

A max-first backoff scheduler was tested after observing the first rejection on prompt four. It was worse: the difficult prompt required seven verifier calls and 3.920 seconds instead of three calls and 2.862 seconds. Constant width 32 was therefore retained.

## Quality evidence

The saved free-running continuations were rescored under the pinned native 32B-FP8 checkpoint:

- Native 8B: NLL 0.8008.
- Mapped 8B→32B: NLL 0.7697.
- Native 32B-FP8: NLL 0.5400.

The first three mapped outputs were identical to native 8B. On the changed fourth continuation, NLL improved from 1.1400 to 1.0155, an observed 10.9% reduction. This accounts for the 3.89% macro improvement. Target NLL is an objective model-relative proxy, not a human preference or downstream-task score, and this four-prompt set was used during policy selection.

A separate 124-case selection-disjoint HellaSwag/PIQA analysis previously found a smaller confidence-gated policy at 80/124 versus 79/124 for native 8B and 84/124 for native 32B. Its confidence interval included zero, so it is supporting evidence rather than a statistically resolved gain.

## Figures

![Latency–throughput frontier](figures/figure_1_latency_throughput.png)

*Figure 1. TTFT versus decode-compute throughput on four 8K prompts and three repetitions.*

![Quality–throughput frontier](figures/figure_2_quality_throughput.png)

*Figure 2. Native-target continuation NLL versus decode-compute throughput. Lower NLL and higher throughput are better.*

![Per-prompt end-to-end speed](figures/figure_3_prompt_speedup.png)

*Figure 3. Per-prompt median end-to-end speed ratios. Values above one indicate that the mapped method is faster.*

## Reproduction and raw evidence

- Final timing rows: [`final-rank2t100-repair256-k32-4prompt-r3.json`](final-rank2t100-repair256-k32-4prompt-r3.json)
- Target-NLL rows: [`rank2t100-target-nll.json`](rank2t100-target-nll.json)
- Exact prompts: [`wikitext-8k-prompts.txt`](wikitext-8k-prompts.txt)
- Hardware, command, warmup, code revision, model, config, and mapper provenance: [`provenance.json`](provenance.json)
- Machine-readable aggregate: [`summary.json`](summary.json)
- Reproducible aggregation and plotting: [`analyze.py`](analyze.py)
- Reproducible continuation scorer: [`score_continuations.py`](score_continuations.py)
- Retained complete CPU acceptance run: [`validation.log`](validation.log)
- Full chronological experiment log: [`PROGRESS.md`](PROGRESS.md)
- Rejected backoff ablation: [`backoff-rank2t100-repair256-k32-4prompt.json`](backoff-rank2t100-repair256-k32-4prompt.json)

Run the CPU analysis and figures with:

```bash
MPLCONFIGDIR=/path/to/writable/cache \
uv run --project research/kv-transfer python \
  results/kv-transfer-speculative-20260830/high-tps-b1/analyze.py
```

## Scope and limitations

- The final timing result covers four long prompts and 12 mapped runs, not production traffic or concurrency.
- The mapped method uses two H100s; each native baseline uses one.
- The selected prompt set was reused while tuning the confidence policy. Repetitions validate timing and determinism, not out-of-distribution generalization.
- The 32B target still has a substantial quality advantage by its own NLL metric.
- The transferred state must not be described as exact native-32B KV. It is an approximate state whose output is separately measured.
- The 517 MiB fitted mapper is hash-pinned and retained on the experiment host, but is not duplicated in this Git results folder; re-execution requires retrieving that artifact.
