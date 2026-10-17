# 1017: one generic map per receiver size (1.7B → 4B / 8B / 14B / 32B), G2n8-sup1k recipe

*2026-10-17, in progress.* Plan: `/home/xqsun/.claude/plans/snug-imagining-nautilus.md`. Live state / resume commands:
`scratchpads/1017_receiver_state.md`.

**Question.** The source is fixed at Qwen3-1.7B. Does the canonical generic recipe (G2n8-sup1k, `rc-8660e1807241`, 1016)
work for other receiver sizes? How much of each 1.7B → M gap does the map recover?

## 0. Protocol (what is held fixed, what changes)
- **Recipe = `sweeps/1017_receiver_sup1k.json`** (byte-identical to rc-8660e1807241). The only change per receiver is
  the pair (`kvt learn --prefill 1.7B --decode M`).
- **Stage 2 data = the receiver's OWN answers** (user decision) to the same 1,380 `generic-selfstudy-v1` prompts
  (sha256 41ee9cde…). Same per-row thinking flags, sampling (thinking T .6 / top-p .95 / top-k 20; non-thinking
  T .7 / .8 / 20) and per-row seeds (`item_seed(0, str(fit index))`). Continuation 1,024 (turn cap 1,019 thinking-on,
  1,015 thinking-off).
  - These answers are generated once (`tools/gen_policy_answers.py`, the fit's own code path), then cached.
  - Cache: `/workspace/lambda_OT/kvt/policy_answers/<M>/cap1024/`, with a manifest from
    `tools/policy_answers_manifest.py`.
  - The 8B reference (G2n8-sup1k) used 8B's cap-4,096 turns cut to 1,024. The other receivers sample at cap 1,024
    directly. Token t of a row is drawn from the row's own stream whatever the budget, so the two are the same
    distribution.
- **Couplings forced by the receiver (declared):**
  - the map's output space (layers × 8 KV heads × 128);
  - the relative-depth bands c(t) = t·27/(L−1), with 8 source layers each;
  - the map size (L × 2 matrices of 8,192 → 1,024).
- **Natives reused:**
  - 1.7B and 8B: the 1013 plot rows.
  - 4B: all five core benches already exist under the identical protocol (`--extra-native 4B` rows of the plot).
  - 32B: QuALITY-off 500, LB2-off 97 and ZebraLogic 100 are reused. ZebraLogic is extended to 200 under the same
    result key.
- **Hardware (declared):**
  - 1.7B / 8B natives and the 1013 rows ran on H100. 4B / 32B rows from earlier pods: the GPU is not recorded in the
    rows (the campaign pods were H100).
  - The 8B sup1k map and its evals ran on H200.
  - Everything new here runs on one 4×H200 pod.
- **ZebraLogic sampler mix (declared):**
  - The 1.7B / 8B rows and the first 100 32B rows come from the former static-batch sampler.
  - The 4B / 14B rows and 32B items 100–199 come from the continuous sampler (`continuous-v1`).
  - Both use the same sampling distribution and settings; the random streams differ.

## 1. Natives (Phase 1)
*(pending)*

## 2. Maps (Phase 2–3)
*(pending)*
