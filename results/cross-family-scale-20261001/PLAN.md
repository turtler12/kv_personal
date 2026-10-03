# Llama 3.1 8B to Qwen3 14B, then independently to Qwen3 32B

Authorized by the user on 2026-10-01, including use of four listed GPU hosts.
Use the free capacity on 192.222.52.111; preserve all existing services and jobs.
No new cloud instances, paid services, or changes to existing services are needed.

## Scientific scope

Reproduce the prior source-only eight-record color-recall technique at larger
model sizes. These are two independent source-to-receiver experiments, never
a chain through the 14B model. A completed run is not automatically a quality
pass, nor evidence of general language transfer. Keep every failed attempt.

Source: cached unquantized NousResearch/Meta-Llama-3.1-8B-Instruct mirror,
revision d10aef7999a2b5ba950ab3974312feeedbfe0b77. Record its repository identity
explicitly; do not claim a cryptographic match to Meta's distribution without
checking it. Receivers: Qwen/Qwen3-14B at
40c069824f4251a91eefaf281ebe4c544efd3e18 and Qwen/Qwen3-32B at
9216db5781bf21249d130ec9da846c4624c16137.

Use the receiver-rendered non-thinking chat text as the identical raw prefix
for both tokenizers, matching the earlier experimental contract. Token IDs need
not match. Align character spans, remove source RoPE, translate the selected
source layer plus source layer zero, then apply target RoPE. At inference the
receiver sees only the question suffix and translated cache. All reference
prefix forwards are restricted to capture and named native/control arms.

## Recipe and split definitions

Fresh rank-64 SiLU residual plus layer-specific affine maps; normalized ridge
initialization with coefficient .01. Train only mapper parameters with AdamW
LR 1e-5, epsilon 1e-6, weight decay .001, gradient clipping 1.0, and answer-plus-EOS
cross entropy + .05 normalized cache MSE. Both base models are frozen.
No explicit target key renormalization. Source and receiver use BF16 on CUDA
initially; finite loss/gradient and cache roundtrip checks are mandatory. A
precision change requires a new recorded attempt, not an undocumented retry.

Use 64 training fact sets, 16 development fact sets and 192 heldout fact sets,
each expanded to nominal Qwen prefix lengths 128, 256, 512 and 1024. The short
bucket changes from 90 because this receiver's non-thinking chat template has
different overhead. Neutral filler changes length, not the number of facts.
Exclude canonical original AND counterfactual fact identities across all
splits, including a distinct warmup set. Seeds are fixed in the run config.
All eight questions per training prefix are supervised sequentially with
token-normalized gradient accumulation. There are 512 optimizer updates,
two complete shuffled epochs over the 256 training prefixes. Evaluate all
development questions at ridge/step 0 and steps 128, 256, 384, 512. Select by
mapped exact-answer-plus-EOS accuracy, then lower first-token NLL, then earliest
checkpoint. Never select a checkpoint on heldout outcomes.

Before full execution run a separate small runtime pilot. Pilot data seeds
are separate from the full campaign and are never reported as final quality.
The 32B job follows completion of the 14B job with valid runtime evidence;
both quality successes and failures are reported without changing thresholds.

## Measurements and gates

For fresh heldout cases run native, split-native, mapped, wrong-source,
wrong-native, source-zero, target-zero, and no-context. Source-zero physically
zeros input features before the mapper; target-zero zeros its output.
Require valid token geometry, finite logits and suffix-only receiver traces.
Native/split-native generated token IDs and termination must agree exactly.
Per bucket, descriptive quality gates are native accuracy >=95%, mapped
no more than five percentage points below native, wrong-source counterfactual
accuracy >=90%, and each zero/no-context accuracy <=40%. These small synthetic
tests do not certify population noninferiority.

Report measured cold-prefix pipeline latency with both models resident:
tokenization/alignment, source prefill, inverse RoPE/pooling/device movement,
mapper and target-cache construction, receiver suffix forward, first-logit
total, and subsequent decoding. Instrumented stage runs and boundary-only
end-to-end timing are separate. Native and mapped timing use the same cases,
precision, receiver placement and repetition schedule; warmups are excluded.
Existing GPU jobs mean these are shared-host measurements, not isolated
production performance. Never combine quality and timings from different
checkpoints or omit source compute from the full-prefill comparison.

## Artifacts and execution

Each unique attempt stores config/source hashes, model/config identities,
immutable split JSON, capture shards, ridge/best/final checkpoints, update
logs, development selection, raw heldout rows and stage/total timing results.
Write DONE only after valid completion; preserve FAILED evidence otherwise.
Recheck GPU/disk capacity before loading; never terminate unrelated processes.
Use targeted CPU tests, a real-GPU pilot and independent code/result review.

## Prompt-format revision before full-data evaluation

The campaign-v1 native warmup exposed one punctuation-only raw-token
difference (`blue` versus `blue.`) between whole and split prefill. The full
attempt stopped before captures/training or heldout access. Campaign-v2 uses
"Use the supplied box records. Answer with exactly one lowercase color word.
Do not add punctuation or explanation." All arms and both model pairs use
this same instruction. Existing gates and heldout selection remain unchanged.
