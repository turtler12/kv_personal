# Dense Latent Communication: replication specification

**Status:** implementation-ready where the paper specifies behavior; several
training and serving details are absent and must be chosen.  This is a spec for
one *directed* sender-to-receiver pair.  It does not claim that an adapter will
work for arbitrary chat boundaries or sequential converted-cache chains.

**Primary sources checked 2026-10-08:** [paper, arXiv:2606.13594v2](https://arxiv.org/pdf/2606.13594)
(Sections 2, 4, 5, Appendices C, D, F) and the [official project
page](https://chicychen.github.io/dense-hetero-latent-mas/).  The project page
still says **“Code (coming soon)”**; no official code or checkpoints are
available.  “Specified” below means stated in that paper, not inferred.

## 1. Scope and Qwen3 geometry

The paper trains six independent directed adapters over Qwen3 {4B, 8B, 14B}:
4->8, 4->14, 8->4, 8->14, 14->4, and 14->8 (paper §5).  Each new directed pair
requires a new adapter (paper §6, Limitations).

| Model | depth `L` | KV groups `G` | head dimension `d` | source |
| --- | ---: | ---: | ---: | --- |
| Qwen3-4B | 36 | 8 | 128 | [official config](https://huggingface.co/Qwen/Qwen3-4B/raw/main/config.json) |
| Qwen3-8B | 36 | 8 | 128 | [official config](https://huggingface.co/Qwen/Qwen3-8B/raw/main/config.json) |
| Qwen3-14B | 40 | 8 | 128 | [official config](https://huggingface.co/Qwen/Qwen3-14B/raw/main/config.json) |

Cache layout in the paper is `[B, G, S, d_head]` per layer and per K/V tensor;
query-head fan-out is not cached (Appendix B/C).  Qwen3 uses RoPE theta
1,000,000 in all three official configs.  Read these values from the loaded
checkpoint rather than hard-code the table if extending to another Qwen size.

## 2. Specified adapter

For a sender cache `C_S = {(K_S[l,g], V_S[l,g])}` and receiver depth `L_R`:

1. **Remove sender RoPE from keys only.**  Apply `RemoveRoPE_S` to every
   sender key at its existing cache position.  Values have no rotary operation.
   The paper applies `AddRoPE_R` to transformed keys at receiver memory
   positions after transformation (paper §4.2, equations 10–11).  Its
   reconstruction equation compares `K_hat_R` with native `K_R`; it does not
   explicitly state whether the implementation computes this loss before or
   after re-applying RoPE.  Use final re-rotated `K_hat_R` versus native `K_R`
   to follow the printed equation.

2. **Fixed layer map** (zero-based layers):

   ```text
   a(l) = min(round(l * L_S / L_R), L_S - 1),  l = 0 .. L_R - 1
   ```

   This is monotonic relative-depth routing, not learned (paper equation 12).

3. **Fixed KV-group map:** for receiver group `g`, route sender group
   `pi_l(g) = g mod G_S` at sender layer `a(l)` (paper equation 13).  For
   the Qwen3 4/8/14 pairs this is identity because every model has eight KV
   groups; do not add averaging or a learned router.

4. **One MLP per `(receiver_layer, receiver_KV_group, {K,V})`.**  For a token
   vector `z in R^d_S`, use

   ```text
   T_star[l,g](z) = W2_star[l,g] GELU(W1_star[l,g] z + b1_star[l,g])
                     + b2_star[l,g]
   W1: [16*d_S, d_S]
   W2: [d_R, 16*d_S]
   star in {K, V}
   ```

   The MLP is tokenwise; it is shared across tokens but **not** across K/V,
   layers, or groups, including groups that route from the same sender group
   (paper equation 15).  The expansion is exactly 16 and the activation is
   GELU.

5. **Gate and output:**

   ```text
   K_content_prime[l,g] = gamma[l,g] * T_K[l,g](K_content_S[a(l), pi(g)])
   V_prime[l,g]         = gamma[l,g] * T_V[l,g](V_S[a(l), pi(g)])
   K_hat[l,g]           = AddRoPE_R(K_content_prime[l,g], receiver_positions)
   V_hat[l,g]           = V_prime[l,g]
   ```

   `gamma[l,g]` is one learned scalar, shared by K and V, constrained to
   `[0,1]` (paper equation 14).  The paper does **not** state its
   parameterization or initialization.  It does not describe a residual add:
   this transformed cache replaces the receiver prompt cache in the
   context-unaware regime.

For the paper's Qwen3 triples, `d_S=d_R=128`; each K or V MLP has
`2 * 16 * 128^2 + 16*128 + 128 = 526,464` parameters.  This implies about
303M trainable parameters for a 36-layer receiver and 337M for a 40-layer
receiver, before gate scalars.  This is derived from the specified shapes, not
a paper-reported parameter count.

### RoPE implementation note

**Specified:** strip sender key phase before the MLP and apply the receiver
phase only after the mapped sequence has receiver positions (paper §4.2).  For
two memories, transform both unrotated key caches independently, concatenate
them on the sequence axis, and rotate the combined keys at consecutive
positions.  Values are concatenated unchanged (paper §4.1).

**Missing:** the exact RoPE helper/API, inverse rotation convention, cache
position IDs, and whether a chat-template prefix is part of the communicated
memory.  **Proposed implementation choice:** for one memory, use positions
`0..S-1`; use the exact RoPE implementation from the loaded Qwen model,
applying its inverse with the sender's original `position_ids`, then its
forward with explicit receiver `cache_position`; add a unit test that
`AddRoPE(RemoveRoPE(K_native))` reconstructs native keys to bf16 tolerance.
Do not transpose/interleave rotary pairs manually.

## 3. Training protocol

### Phase I — specified reconstruction

* Freeze both base models; run sender and receiver on the **same** source text
  `X` and capture their caches (paper §4.1).
* Train the directed adapter for **30,000 steps on OpenHermes** (paper §5).
* Minimize the raw cache loss written in paper equation 7:

  ```text
  L_rec = sum_{l,g}( ||K_content_hat[l,g] - K_content_R[l,g]||_2^2
                    + ||V_hat[l,g]         - V_R[l,g]        ||_2^2 )
  ```

  For the same-tokenizer Qwen experiments, positions align by token index.
  The cross-family variant retains positions that end at shared character
  boundaries (Appendix F.2); that complication is unnecessary for Qwen3 to
  Qwen3.

### Phase II — specified generation fine-tune

* Start from the Phase-I checkpoint; train **2,000 optimization steps** over
  GSM8K, MATH-algebra, and ARC-Challenge (paper §5; Appendix C).
* For every sender->receiver direction, generate a target trace with the
  **receiver model itself**, prompted with source question plus ground-truth
  answer and instructed to give a step-by-step solution reaching that answer.
  Store question, gold answer, trace, and trace-mode tag in JSONL.  For ARC,
  relabel the trace ending to canonical `Answer: X` (Appendix C).
* Traces are pair-direction-specific: e.g. 14B->4B uses Qwen3-4B self traces;
  4B->14B uses Qwen3-14B traces.  Gold answers guide trace creation only,
  never inference.
* For each Phase-II example sample receiver mode 50/50:
  * **aware:** receiver also gets source `X`;
  * **unaware:** receiver does not get source question/options/evidence, but
    still gets whatever answer-generation prompt/template is required.
* Optimize teacher-forced trace-token cross entropy (paper equation 9):

  ```text
  L_gen = -sum_t log p_receiver(y_t | y_<t, C_hat_R(X), X_R)
  ```

  The target trace is unchanged by the aware/unaware draw (Appendix C).

### Two-sender multi-memory result is separate

The paper's only multi-memory protocol is not a chained continuation.  Two
identical senders encode static documents before the question; their transformed
unrotated caches are concatenated then receiver-RoPEd.  It retrains Phase II
for the two-memory task rather than using the ordinary mixture.  Its disclosed
configuration is: Phase I source pool 500,000 OpenHermes-2.5 examples,
effective batch 32, LR `1e-3`, 1,000 warmup steps; Phase II 5,000 steps,
effective batch 16, LR `1e-4`, Qwen3-4B gold-guided greedy traces capped at
256 tokens; eval greedy decoding, 512-token cap (Appendix F.1).  These values
are **not explicitly said to be the two-agent six-direction configuration**.

## 4. Evaluation to replicate

Use the final Phase-II checkpoint per pair (paper §5).  Evaluate both modes on
the in-domain GSM8K, MATH-500, ARC-Challenge and held-out MMLU-Redux, MedQA,
OpenBookQA.  MATH-500 and all three held-out benchmarks must not enter Phase-II
trace generation (Appendix C).  The paper samples 17 examples from each of the
six benchmarks (about 102/cell) for *estimated compute*, not accuracy.  Its
FLOPs estimate is `2*N_S*(sender_prefill + sender_decode) +
2*N_R*(receiver_prefill + receiver_decode)` and excludes adapter ops, retained
cache attention, serialization, and transport (Appendix D).  Do not report it
as measured H100 latency.

For a faithful subprompt-routing evaluation, add tests absent from the paper:
arbitrary chat-boundary handoff, varying prefix length/template, converted
cache followed by target generation, and A->B->C conversion.  Keep those
results separate from paper-replication scores.

## 5. Unspecified items and proposed reproducible choices

The following are publication gaps, so exact replication is impossible without
author code or correspondence:

| Required item | What paper says | Proposed choice for a first H100 run |
| --- | --- | --- |
| Optimizer, betas, weight decay, LR, warmup, schedule for the two-agent Phase I/II | Not disclosed.  Only three-agent values above are disclosed. | AdamW, bf16, LR `1e-3` Phase I / `1e-4` Phase II, 1,000 linear warmup steps in Phase I; log as an implementation choice. |
| Batch size, grad accumulation, max source/trace sequence length, packing/truncation | Not disclosed for two-agent run. | Begin with effective batch 32 in Phase I and 16 in Phase II; fixed explicit max lengths and no packing until measured.  Record them in run metadata. |
| Loss reduction / normalization | Equation 7 is a sum of squared norms, with no division by layers, groups, positions, or dimensions. | Mean over all valid K/V elements, then verify scale against a raw-sum ablation; publish both loss definitions. |
| Gate parameterization and initial value | Only `gamma in [0,1]`. | `gamma=sigmoid(alpha)`, initialize `alpha=0` (`gamma=.5`).  This is not paper-specified. |
| MLP init, precision, dropout/regularization, gradient clipping | Not disclosed. | Default PyTorch linear initialization, no dropout, bf16 forward with fp32 master weights; choose clip only after observing gradients. |
| Exact OpenHermes subset/version/template | “OpenHermes” only in main six-pair description. | Pin a dataset revision and persist example IDs/text hashes. |
| Literal guided-trace prompt, decoding parameters, invalid-trace filtering | Describes intent only; exact prompt/temperature/top-p/max tokens/filtering absent. | Save versioned prompt text; use deterministic greedy traces initially and enforce answer-format validation. |
| Chat template / receiver prompt in unaware mode | Paper says `X_R=empty` means no source input, **not** no generation prompt; literal template absent. | Use a fixed receiver answer prefix/template containing no source content; assert no question/options leak into it. |
| Evaluation prompts, extraction/scoring implementation, generation temperature/max tokens | Not fully disclosed for six-pair experiments. | Pin benchmark loaders/prompts and use greedy generation; record max-new-tokens and answer extractor. |
| Hardware, wall-clock, H100 memory/throughput | Not reported. | Treat H100 measurements as new results; include adapter transform and cache transport in latency. |

## 6. Minimal acceptance checks before a full grid

1. Cache shape/position test: native Qwen `K` survives RoPE inverse+forward and output cache has
   `[B, G_R, S, d_R]` at every receiver layer.
2. Identity control: same-model sender/receiver with an explicitly identity adapter retains decoding
   behavior; this validates the cache insertion API before cross-model training.
3. Phase-I sanity: reconstruction loss drops on a fixed OpenHermes holdout and transformed cache is
   finite for every layer/group.
4. Phase-II leakage test: context-unaware receiver input has no source question/options/text except
   through `C_hat_R`; compare to a receiver-only no-question baseline.
5. Report ordinary one-shot benchmark replication separately from the four sequential-routing tests
   listed above.
