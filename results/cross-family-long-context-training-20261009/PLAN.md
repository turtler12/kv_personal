# Training-length scaling: Llama 3.1 8B to Qwen 2.5 72B

The user requested new mapper training at 16K, 32K, 48K and larger contexts,
using free GPUs. This is a new experiment, separate from both completed runs in
`../cross-family-scale72-20261003`. Their checkpoints, datasets, reports and
failed attempts remain unchanged.

## Current readiness

User update 11 October: **8 updates at each of all five lengths**, replacing the
64-update plan below wherever it conflicts. Use the first eight of the existing
64 ordered training bases, same across arms, with the same parent/reset/optimizer
recipe. Avoid separate CPU-only jobs; model computation remains on all eight
A100s. CPU launch/input feeding/bookkeeping is unavoidable. Controller-v4 was
stopped at the user's request before GPU launch. Completed capacity-v9 remains
valid; trainer9/direct GPU supervisor-v5 launched once as supervisor115107,
first smoke worker115112, with all nine leases admitted. See newest
CONTINUATION for actual process/receipt state and never resume the 64-update queue.

The user supplied the free eight-A100 host `ubuntu@82.70.210.241` after all
recorded H100s were found leased. Read `A100-PLAN-v1.md` and `CONTINUATION.md`
for current attempts. Public model setup and CPU tests are complete; isolated runtime-v3 fixes the
inherited optional-library/template issues. The preparation-v3 freshness audit
found eight prior-identity overlaps, so that dataset is retained as inadmissible.
A deterministic hash-only exclusion preflight selected 194 disjoint fresh bases.
Preparation-v4 is complete and its original-host full freshness audit passed:
388 fresh identities have zero overlap with the 2,326 historical identities.
The original tiny GPU checks are preserved. A later corrected reference matched
all12 GPU configurations, including strict BF16 gradient/update checks. A tied-logit
subgradient discrepancy in the old reference was independently diagnosed and
corrected without changing the production objective. Canonical qualification-v2
is complete. Full public-model capacity-v2 passed 8K and 16K, then failed at
32K during backward on GPU 1. The supervisor exited and released its leases;
48K and 64K were not attempted. The failed attempt remains immutable while an
attention recomputation repair is validated in a separate source version. Its
eight random-attention GPU checks passed, and independent CPU review passed.
Full-objective GPU qualification passed all12configurations with all24strict
comparisons. The third full-model capacity ladder passed8K,16K,32K, then failed48K during
native Qwen prefill. Supervisor52258/worker52263 exited; controller53524 stopped
without launching training. The user’s source deployment, selected mapper transfer
and all-eight-A100 approval with “start it all” remains valid. The public-only allocator diagnostic passed all four48K native captures but
failed at64K in the Qwen MLP; supervisor55464/worker55469 exited. Fixed1024-token
MLP chunking is being qualified. Its first tiny A100 numerical matrix passed
seven of eight cases but failed strict BF16 elementwise comparisons at2053tokens;
that failed attempt is preserved and does not admit further GPU stages. A new
prospective numerical check disabled BF16 reduced-precision GEMM reductions for
both variants while keeping all cases and thresholds; the same case failed.
Both MLP branches are inadmissible and preserved. The current public native
probe retains original MLP operations and BF16 reductions, rebalancing Qwen
layers to10/12/12/12/12/11/11 across GPUs1–7 to relieve the embedding GPU.
All future arms and native baselines must use that same prospectively fixed
placement. Complete64K capture and five-budget backward/AdamW capacity remain
required. Scientific training remains unstarted pending successful full capacity.
Inspect the latest CONTINUATION.md and documented successor receipts before action.

Only the selected private mapper is authorized to transfer to the A100 host;
see user-start-all-approval-v1.json. Its verified transfer is recorded separately.
No other private checkpoint, case or tensor transfer is authorized. Public-only
capacity checks proceed independently. No occupied job or service is
stopped. The initial H100 resource draft is retained separately.

## Comparison to implement

Use five independent continuations of the same selected mapper: an 8K control,
then 16K, 32K, 48K and 64K training arms. These are total target-token budgets of
8192, 16384, 32768, 49152 and 65536, including the longest of all eight question
suffixes and eight reserved decode positions. Every arm starts from the same
parent with a fresh optimizer; one arm must never initialize from another.
Also evaluate the untouched parent under the new runtime configuration.

Use the same 64 fresh training bases, order, fact placements and four variants
in each arm, with 64 optimizer updates per arm. Each base has eight facts and
eight supervised questions; its variants are original, counterfactual,
record-permuted original and record-permuted counterfactual. Expand the same
bases to each budget after choosing identities and labels. Fail on token
geometry mismatches instead of resampling favorable identities. This first
comparison isolates context length in the existing synthetic recall task;
repeated filler and eight facts do not establish general-language competence
or scaling to many relevant facts.

Use two additional fresh smoke bases, 64 separate development bases and 64
fresh final bases, with zero identity overlap with all prior train/evaluation
registries or each other. Keep new private cases on the A100 host and old private artifacts on their
original host. Before training, send only new identity hashes for a CPU audit
against the complete old exclusion union in place, including the completed
8K–32K extension. Bind its attestation to the prepared private-file hashes. Evaluate the untouched parent and all five trained arms at all
five lengths on shared held-out bases. The prospectively frozen
`EVALUATION-CASE-POLICY-v1.json` uses the original context and original
generator-selected question for each of 64 bases, retaining every established
control and three paired repeats: 28,800 rows per split. The four-context,
eight-question expansion is training supervision, not an implied evaluation
claim for every question. No held-out model outcomes informed this policy. Report this dependence in uncertainty
estimates; do not treat length expansions or timing repeats as independent data.

Train to the fixed final update in each arm. Development diagnoses behavior;
it is not permission to repeatedly tune until a favorable final result appears.
If development leads to a materially revised experiment, preserve this attempt,
version its protocol and reserve a fresh final set. Retain failures and negative
results. No past final set is reused for training or model selection.

This controls optimizer updates and fact diversity, **not training compute**.
Longer arms see more filler tokens and require more attention work. Record actual
source/target tokens, supervised tokens, wall time, peak memory and GPU-hours.
Nominal budget totals are not exact training-token counts.

## Frozen lineage and intended training recipe

Parent on the original host:
`/home/ubuntu/cross-family-scale72-20261003/expanded-facts-v1/train/checkpoints/step-00512.pt`.
Expected SHA256:
`6862f4c1a5b83dfe325a73ba066155d4b8ba02c0af4d4667dcfe47124f03cad2`.
A fresh in-place payload hash and size check matches this parent; see
parent-checkpoint-in-place-verification.json. The user explicitly approved this selected-checkpoint-only transfer with
“start it all”; the destination is selected-parent-v1/step-00512.pt on the A100
host. Verify the immutable transfer receipt and payload before loading.

Keep both base models frozen, the affine mapper frozen and only the rank-64
residual trainable. Preserve the previous answer/EOS cross-entropy plus 0.05
normalized cache MSE plus 0.1 hardest wrong-color hinge, with margin 1,
equal weighting of four contexts and gradient clipping at 1. Use AdamW with
learning rate 3.75e-6, epsilon 1e-6, weight decay 0.001 and foreach disabled.
All arms use identical optimizer settings and fresh optimizer state.

## Position encoding above 32K

The pinned Qwen configuration has a 32768-position limit and no RoPE scaling.
48K and 64K therefore require a disclosed configuration change. Use a derived
runtime configuration with YaRN factor 2, original maximum 32768 and effective
maximum 65536. Keep the model's checkpoint configuration file unchanged.
The source Llama configuration remains unchanged at its existing 131072 limit.

Use the same derived Qwen configuration for every new training/evaluation arm,
the untouched-parent reference and native Qwen. Include fresh short-context
native checks, because static YaRN also changes short-context behavior. Old
no-YaRN measurements are historical context, not paired controls for this run.

The [Qwen model card](https://huggingface.co/Qwen/Qwen2.5-72B-Instruct#processing-long-texts)
documents YaRN factor 4 for 128K. Factor 2 for 64K here is our configuration
choice under the [Transformers RoPE contract](https://huggingface.co/docs/transformers/internal/rope_utils),
not a published claim of validated Qwen quality. `check_yarn_cache.py` tests
RoPE/cache mechanics on a tiny random CPU model; it cannot validate 72B quality
or GPU capacity.

## Memory changes and prerequisite checks

The old 8K trainer peaked near 65 GiB on its primary GPU. Simply increasing its
context argument is insufficient. Remove the dense token-alignment matrix;
capture inverse-RoPE features layer by layer into CPU BF16 storage; map tokens in
layer/chunk units; construct each differentiable receiver cache on its assigned
GPU; and backpropagate one question at a time. Preserve exact normalization and
gradient accumulation across all questions and contexts. Do not use the detached
inference-only folded mapper for training.

`streamed_mapper.py` and `long_context_runtime.py` supply chunked predictions,
CPU checkpoint inputs, layerwise capture, sharded receiver-cache assembly and
the full normalized training objective. CPU parity tests pass. The actual CUDA
parity check must also pass before full-model capacity or scientific training.

Then, under an exclusive campaign/GPU lease, run ascending capacity smoke at
8K/16K/32K/48K/64K with complete backward and optimizer-state allocation. Record
peak memory and elapsed time. A no-grad forward alone is not a capacity check.
Keep any failed attempt. Any capacity-limited subset must be disclosed before
examining held-out quality; do not silently omit a failed length.

## Measurement and delivery

Evaluate native Qwen, dense transfer, sparse transfer and the original
wrong-source, wrong-native, source-zero, target-zero, no-context and split-native
controls. Verify exact token IDs/text and terminal EOS, prefix/suffix positions,
checkpoint/model/source hashes and receiver placement. Quality and timing must
use the same checkpoint and runtime configuration. Use three paired repeats,
counting fresh source prefill and cold metadata through the first answer logit.
Transfer uses eight A100s versus native's seven A100s in identical receiver slots.
Sparse and dense outputs must agree under the frozen equivalence policy.

Report a train-length by evaluation-length quality matrix, matched latency
scaling, training cost and all failures. Independently audit outputs on their executing host, using the original-host
freshness attestation, before retrieving the completed metadata/output allowlist. Deliver complete
raw JSON and validated PNG/PDF figures in this new directory. Export no private
cases or tensor payloads. Do not claim improved scaling until measurements exist.

## Resource and artifact safety

Recheck current process identities, GPU leases, free memory and all campaign
supervisors before launch. Acquire the new A100 campaign lock and all eight standard GPU leases without
replacing lock files; retain them continuously throughout each declared supervisor phase list. Never launch a duplicate or
stop an occupied service/job under the current free-GPUs authorization.
Preserve the entire host `192.222.52.111` and all prior data. New setup/preparation/smoke attempts are explicitly recorded in CONTINUATION.md.
No scientific training has yet been performed for this new experiment.
