# Training-length scaling: Llama 3.1 8B to Qwen 2.5 72B

The user requested new mapper training at 16K, 32K, 48K and larger contexts,
using free GPUs. This is a new experiment, separate from both completed runs in
`../cross-family-scale72-20261003`. Their checkpoints, datasets, reports and
failed attempts remain unchanged.

## Current readiness

**Training has not started. No GPU run is queued.** The live inventory at
2026-10-09 03:01:32 UTC found all 12 H100s on the three recorded H100 machines
occupied and leased. The original host's GPUs 0–2 serve the inference endpoint;
GPU 3 runs another training experiment; GPUs 4–7 serve existing applications.
The campaign lock is held by the endpoint. A separate single GH200 has unexplained
allocated memory and does not provide the validated four-H100 configuration.

Only local CPU preparation helpers and read-only remote inspection have run.
An end-to-end streamed trainer, GPU capacity smoke, paired evaluator and
independent campaign validator still need integration and verification. The
helpers alone do not establish that 64K training fits or improves quality.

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
registries or each other. Keep every factual/counterfactual identity and private
case on the original host. Freeze and hash the complete exclusion union before
generation, including the completed 8K–32K extension. Evaluate all arms at all
five lengths on shared held-out bases. Report this dependence in uncertainty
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
The readiness inspection verified presence and size, not a new full payload hash.
Rehash in place before launch; do not copy the checkpoint to another machine.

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

`streamed_mapper.py` supplies chunked predictions, CPU checkpoint inputs and
normalized cache-loss accumulation. It does not yet supply layerwise model
capture, sharded receiver-cache assembly or the complete CE/hinge training path.
Those need short-context parity tests against the original objective, including
gradients, a complete optimizer step and exact output/cache geometry.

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
Transfer uses four H100s versus native's three H100s in identical receiver slots.
Sparse and dense outputs must agree under the frozen equivalence policy.

Report a train-length by evaluation-length quality matrix, matched latency
scaling, training cost and all failures. Independently audit on the original
host before retrieving the completed metadata/output allowlist. Deliver complete
raw JSON and validated PNG/PDF figures in this new directory. Export no private
cases or tensor payloads. Do not claim improved scaling until measurements exist.

## Resource and artifact safety

Recheck current process identities, GPU leases, free memory and all campaign
supervisors before launch. Acquire the existing lock without replacing it and
retain it continuously throughout the new campaign. Never launch a duplicate or
stop an occupied service/job under the current free-GPUs authorization.
Preserve the entire host `192.222.52.111` and all prior data. No GPU work or remote
mutation has been performed for this new experiment.
