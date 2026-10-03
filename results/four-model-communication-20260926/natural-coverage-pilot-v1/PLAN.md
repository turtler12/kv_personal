# Natural-continuation one-pass coverage pilot

## Question and scope

The completed natural-distillation pilot ran four deterministic passes over 128 WikiText TRAIN articles. Its step-512 endpoint remained source-sensitive but failed every prospective relative NLL, relative KL, joint-case, and absolute fidelity gate on its fresh DEV cohort. This experiment asks a narrower prospective question: with the same parent, objective, optimizer, update count, runtime, and target-token budget, does a single pass over 512 distinct TRAIN articles improve natural-continuation transfer relative to both the parent and the failed four-epoch endpoint?

This is a development experiment. It does not revise or relabel the failed natural-distillation result, qualify a route, certify quality, or authorize promotion. A positive result only supports a later fresh heldout study. A negative or invalid result is preserved without tuning on this study's DEV cohort.

The comparison changes both corpus breadth and repetition frequency: the old schedule repeats 128 articles four times, while the new schedule uses 512 articles once. Therefore, any difference is evidence about the complete one-pass coverage schedule, not a causal estimate of article diversity alone.

## Frozen data and schedule

- Freeze 512 article-disjoint WikiText TRAIN cases and 32 fresh article-disjoint WikiText DEV cases before source capture or model execution.
- TRAIN contains 256 approximately-256-token prefixes and 256 approximately-512-token prefixes. DEV contains 16 cases in each bucket.
- The first 128 TRAIN cases and steps are exactly the original natural-distillation pilot's epoch-1 identities and order. Their article hashes, rendered text, source and target token IDs, prefix geometry, and 64-token continuations must match the prior frozen payload.
- The remaining 384 TRAIN cases form three deterministic 128-case blocks. For each original TRAIN case, each later block contributes one new article from the same length bucket, selected outcome-blind and matched prospectively on Phi prefix-token length. All 384 articles are distinct from one another, the original 128, the old exposed DEV cases, the fresh DEV cases, and every prior exposed article identity.
- Each of the 512 TRAIN identities appears exactly once. The complete schedule is fixed before inference as four 128-case blocks, with the original epoch-1 block first and the three matched blocks following in their declared order.
- Fresh DEV uses seed `2026100105`; new TRAIN selection uses seed `2026100104`. The runtime stochastic seed remains exactly `2026100101`, matching the old pilot.
- Every case has exactly 64 scored Phi target tokens. Bind article identity, continuation text, Qwen and Phi render hashes, prefix and continuation token-ID hashes, prefix geometry, and the within-bucket shuffled-source donor before execution.
- Selection and matching are outcome-blind. No case may be replaced after any source, training, or validation outcome exists. DEV is not inspected until the new step-512 endpoint is saved, reloaded, and frozen.

## Source capture

Capture all 544 source prefixes anew: 512 TRAIN and 32 DEV. The original 128 TRAIN captures are deliberately recaptured under this run rather than reused through a second I/O path. Each recaptured original case must still match its prior article, rendered-input, token-ID, and geometry bindings.

Use the frozen FP16 Qwen source-only capture path. For each capture, require one native-prefix source forward with no recipient model loaded, exact input-ID hash, cache length equal to source prefix length, expected `[layers, tokens, width]` geometry, finite content, immutable serialized bytes and SHA-256, and an exact case binding. Qwen must be unloaded and CUDA allocations and reservations must return to zero before Phi is loaded.

## Fixed training execution

- Initialize the mapper from the original step-4608 parent checkpoint, 392,225,205 bytes, SHA-256 `222d0a6d00551bb3e32d612b12a8a146b919e7f7ce93fc3a6911add78d96c137`.
- Train only the mapper and alignment coefficients. Phi stays frozen FP32/eager. Source tensors remain frozen and gradient-free.
- Run exactly 512 optimizer updates, one declared TRAIN case per update, in the frozen one-pass order. There is no early stopping, checkpoint selection, replay, or DEV-driven choice.
- Use the unchanged AdamW configuration: learning rate `1e-5`, epsilon `1e-6`, weight decay `0.01`, `foreach=false`, and one global gradient clip at `1.0` per update. Start with a fresh optimizer and the same runtime seed `2026100101`; do not restore optimizer or RNG state.
- For each update, run one frozen Phi teacher forward on the native prefix plus 64 continuation tokens, one Qwen-to-Phi source mapping, one graph-connected cached Phi suffix forward on the same 64 tokens, and one optimizer step.
- Minimize the unchanged token-normalized objective:

  `CE(mapped, labels) + KL(Phi_native || mapped) + 0.02 * normalized_prefix_cache_MSE`

  CE and KL cover all 64 scored tokens. The native logits and native prefix-cache teacher targets are detached. The mapped cache remains connected to the mapper graph; the recipient input cache must receive a finite positive gradient through every declared K and V tensor.
- Exact totals are 512 teacher forwards, 512 source mappings, 512 mapped suffix forwards, and 512 optimizer steps. Every row must have finite CE, KL, normalized MSE, total loss, positive finite cache-gradient norm, and positive finite pre-clip mapper-gradient norm. Phi and Qwen manifests must remain byte-identical; the endpoint mapper manifest must differ from the parent.
- Save immutable step-0, step-256, and step-512 mapper checkpoints. Step 256 is recovery and audit evidence only. Step 512 is the sole new endpoint and must be saved, reloaded into a fresh mapper instance, and matched against the live endpoint before DEV evaluation.

### Initial-block execution parity

The first 128 steps reproduce the old pilot's first epoch using the same cases, order, parent, objective, optimizer, runtime seed, and target-token inventory. Before continuing to step 129, compare each step's CE, teacher KL, normalized cache MSE, and total loss with the bound prior trace. Each component must agree within absolute tolerance `1e-5`.

This is an execution-validity check rather than a quality gate. A mismatch preserves the partial run and stops before DEV evaluation because it would invalidate the intended controlled comparison. No gradient-cosine audit is required or claimed.

## Frozen DEV evaluation

Only after the new step-512 endpoint is frozen, evaluate three mapper checkpoints on the same 32 fresh DEV cases:

1. the common step-4608 parent;
2. the completed four-epoch natural-distillation endpoint, 392,225,017 bytes, SHA-256 `63b19995cc09555c3fa471c910f4c7bb7332c207f980974d95263e4d8c2b6046`;
3. the new one-pass coverage step-512 endpoint.

For every checkpoint and case, record native full, native cached, mapped correct-source, physical pre-adapter source-zero, within-bucket shuffled-source, and fresh default-mapper arms. Use the same frozen Phi model, source captures, target tokens, scorer, alignment geometry, and control construction for all three checkpoints. Require exact 32-case order, finite metrics, full-vocabulary `KL(P_native || P_arm)`, mapped-minus-native NLL, exact suffix-only cache proofs, physical zero-before-adapter evidence, source-only traces, native full/cached parity, and unchanged source and recipient manifests.

The old four-epoch endpoint is a fixed negative comparator. Its earlier DEV outcomes are not reused in this decision; it is scored anew on the fresh cohort. The parent, old endpoint, and new endpoint are all fixed before these DEV outcomes are read.

## Prospective decision

The one-pass endpoint supports a later fresh heldout experiment only if every execution and evidence check passes and all of the following hold in **each** 16-case length bucket:

1. Relative to the common parent, the new endpoint improves mean mapped-minus-native NLL gap by at least `0.10` nats/token and mean teacher KL by at least `0.10`.
2. Relative to the old four-epoch endpoint, the new endpoint improves mean mapped-minus-native NLL gap by at least `0.10` nats/token and mean teacher KL by at least `0.10`.
3. At least `10/16` cases improve both NLL gap and teacher KL against the parent **and** improve both metrics against the old endpoint. A qualifying case therefore satisfies all four strict pairwise inequalities.
4. The new endpoint's correct-source arm has strictly lower mean NLL and strictly lower mean teacher KL than each of physical source-zero, shuffled-source, and fresh default-mapper controls.
5. At least `10/16` new-endpoint cases beat all three controls on both NLL and teacher KL.
6. Native Phi results remain identical across checkpoint evaluations within the frozen native full/cached parity tolerances.

The original absolute diagnostics remain unchanged and separate: new-endpoint mean mapped-minus-native NLL gap must be at most `0.02`, and mean teacher KL must be at most `0.02`, in each bucket. They are reported whether they pass or fail. Relative success cannot substitute for these absolute diagnostics, and neither outcome certifies quality or qualifies a route.

All parent-versus-new, old-versus-new, joint-case, control, and absolute results are reported. If any conjunct fails, the prospective development decision fails. Do not select a subset, average across buckets, change the comparator, or tune another endpoint on this DEV cohort.

## Resources, lifecycle, and publication

- Use the permanent shared CUDA lock and preserve unrelated protected services. Source capture and recipient execution run sequentially under owned process-group supervision.
- The protocol must bind exact local and remote paths, SHA-256, and byte sizes for the parent, old endpoint, code, data, tokenizer/config closures, model files, captures, checkpoints, review receipts, and output roots before launch.
- Admit the declared 544-capture and three-checkpoint storage budget while retaining the 30 GiB disk reserve. Do not assume a compression ratio. Require at least 50 GiB free GPU memory and 64 GiB available host memory; enforce the established 44 GiB allocator cap, 48 GiB own-process GPU cap, and 64 GiB RSS cap at every declared admission point.
- Keep the source stage timeout at 1,200 seconds, recipient stage timeout at 2,400 seconds, and outer timeout at 3,600 seconds. A timeout or admission failure is a preserved execution failure, not a scientific result.
- Stream one capture per training update and release all case-local tensors and graphs before the next case. Validation may begin only after endpoint reload verification and the endpoint-frozen barrier.
- Publish rows append-only and checkpoints exclusively. Preserve partial artifacts and authoritative failure evidence. Publish terminal `DONE` only after exact count and hash closure, final code/data/model revalidation, checkpoint lineage and reload checks, strict zero allocated and reserved CUDA bytes, child exit zero, owned-process disappearance, and shared-lock release without unlinking or replacing the lock.

The final report must keep `quality_certified`, `promotion_allowed`, and `route_qualified` false regardless of development outcome.
