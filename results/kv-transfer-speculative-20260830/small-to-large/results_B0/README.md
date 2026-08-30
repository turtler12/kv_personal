# Results B0: Qwen3 8B-to-32B KV transfer with speculative decoding

## Scope

This folder presents three concise views of the strongest and most informative results from the small-to-large KV-transfer campaign. The figures were regenerated from existing JSON artifacts. No model experiment was run while creating this report.

The tested mechanism was:

1. Prefill an 8K-token prompt with pinned Qwen3-8B.
2. Map the 8B prompt KV cache into Qwen3-32B cache geometry.
3. Recompute the newest 256 prompt tokens with Qwen3-32B in the held-out experiment.
4. Let the 8B model propose greedy token blocks.
5. Verify those proposals using the mapped 32B state, without a native full-prompt 32B prefill.

All performance measurements used two NVIDIA H100 80GB GPUs, batch size one, greedy decoding, pinned model revisions, and CUDA-synchronized phase timing. The fundamental comparison generated 16 tokens over three runs on one prompt. The held-out comparison used four non-overlapping 8K-token WikiText prompts, two runs per prompt, and 32 generated tokens.

## Results

### 1. TTFT improved, but throughput remained at 32B speed

![Latency and throughput](figure_1_latency_throughput.svg)

**Figure 1.** Median TTFT and committed TPS on the fundamental 8K-prompt comparison. Native 8B achieved 310.8 ms and 26.9 TPS; native 32B achieved 1188.3 ms and 9.1 TPS; mapped 8B-to-32B achieved 470.9 ms and 8.0 TPS.

The mapped path removed most of the native 32B prefill delay, giving a 2.52x TTFT improvement relative to native 32B. It did not preserve 8B decode throughput because Qwen3-32B still executed verification and the custom runtime added drafting, synchronization, rollback, and cache-management work.

### 2. Wider proposal blocks did not produce an aggregate speedup

![Proposal width speedup](figure_2_width_speedup.svg)

**Figure 2.** TTFT and total-latency speedup relative to native 32B. Every tested width preserved a TTFT advantage, but every total-latency ratio remained below 1.0. Width one was the least-bad total-latency result at 0.851x, which means it was 14.9% slower overall.

Increasing width can amortize a verifier call only when several consecutive proposals agree with the verifier. Here, wider blocks increased rejected work and rollback cost faster than they reduced verifier calls.

### 3. The mapped continuation was less faithful than native 8B

![Continuation fidelity](figure_3_continuation_fidelity.svg)

**Figure 3.** Number of initial greedy continuation tokens matching native 32B on four held-out prompts. Native 8B matched 5-11 initial tokens. The mapped verifier matched only 0-2, and none of its eight complete continuations exactly matched native 32B.

This is a strict continuation-fidelity result, not a semantic task-quality score. A matched downstream benchmark comparing native 8B, mapped 8B-to-32B, and native 32B was not run, so this package makes no downstream quality-improvement claim.

## Main conclusion

The method currently provides a reproducible TTFT gain relative to native 32B, but it is not yet a viable end-to-end serving path. It is slower overall than native 32B, far slower in TPS than native 8B, and does not preserve native-32B continuation fidelity. The evidence does not demonstrate a quality improvement over native 8B.

## Next TPS optimization plan

No experiments in this section have been run. The next phase should optimize the number of useful committed tokens produced per expensive verifier call, rather than cache cosine alone.

### Priority 1: establish the TPS accounting ceiling

Instrument each request with verifier calls, proposed tokens, accepted tokens, accepted-prefix length, rollback tokens, synchronization time, cache-copy time, draft time, and verifier time. Report:

\[
\text{useful tokens per verifier call}
= \frac{\text{committed output tokens}}{\text{32B verifier calls}}.
\]

This separates low acceptance from runtime overhead. It also identifies the maximum possible TPS if acceptance were perfect.

### Priority 2: improve authoritative acceptance

Train or calibrate the draft against the exact native-32B next-token distribution, not against the approximate mapped verifier. The strongest candidates are:

1. a shared-trunk or jointly trained cache-compatible draft whose lower-layer state is exact for the target;
2. a target-KV-conditioned proposal head trained with autoregressive, blockwise target-logit loss;
3. confidence-gated fallback to shorter proposal blocks when the draft and verifier are likely to disagree.

The promotion metric should be native-32B proposal acceptance under free-running generation. Offline cache cosine and teacher-forced agreement are diagnostics only.

### Priority 3: adapt proposal width

Use width 1 or 2 in low-confidence regions and width 4-8 only after a calibrated confidence gate predicts a long accepted prefix. Optimize committed tokens per verifier millisecond, not raw proposal acceptance alone.

### Priority 4: remove custom-runtime overhead

Move proposal verification, longest-prefix acceptance, cache crop, correction replay, and draft synchronization into one serving-engine path. Avoid Python token loops, repeated CUDA synchronization, host transfers, and full-cache reconstruction. Compare against a resource-matched vLLM native-32B baseline.

### Advancement gates

Advance a design only if it satisfies all of the following on a fresh prompt set:

- at least 95% token-weighted and prompt-macro acceptance against native 32B for width four, or an equivalent accepted-prefix distribution at a wider block size;
- at least 2.5 committed tokens per verifier call to enter systems optimization, with a target of at least 3.5 to approach native-8B TPS;
- 100% exact committed output for greedy decoding, or exact rejection sampling for sampled decoding;
- TTFT lower than native 32B;
- total latency and TPS better than native 32B under the same GPU allocation;
- downstream quality measured against both native 8B and native 32B before any quality claim.

## Source artifacts

- `../direct-8k-k1.json`
- `../direct-wikitext-8k-4prompt-repair256-k1.json`
- `../direct-wikitext-8k-4prompt-repair256-k2.json`
- `../direct-wikitext-8k-4prompt-repair256-k4.json`
- `../direct-wikitext-8k-4prompt-repair256-k8.json`

Run `python3 generate_figures.py` from this folder to reproduce all figures.
