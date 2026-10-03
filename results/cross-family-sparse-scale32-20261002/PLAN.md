# Sparse cross-family transfer scaling to Qwen3-32B

Authorized by the user's request to use the GPUs and try cross-model KV transfer
on the next larger models. Start with the already trained Llama3.1-8B → Qwen3-32B
pair. Keep the existing training recipe fixed for this size comparison; carry
forward BF16 folded mapping and exact sparse token alignment. New architecture
or loss ablations are separate experiments, not silently combined with scaling.
A further model pair remains subject to the user's pending preference and actual
available GPU capacity. No additional cloud instances or service termination.

## Fixed experiment

Pinned source: NousResearch/Meta-Llama-3.1-8B-Instruct mirror revision
 d10aef7999a2b5ba950ab3974312feeedbfe0b77 (not cryptographically verified vs Meta).
Pinned target: Qwen/Qwen3-32B revision
 9216db5781bf21249d130ec9da846c4624c16137.
Original selected mapper: step512, SHA256
 b54d4d31709c269c5e4c6b2c03ff05a6acbf4cadf50b3c7bbb84311dcaf65174,
remote cross-family-scale-20261001/campaign-32b-recovery-v1/32b-full-expandable-l6/best.pt.
Do not retrain or select on evaluation outcomes. Prior unoptimized 32B quality
was 705/768 synthetic recall, below the original quality acceptance gate.

Compare native Qwen32, optimized BF16 dense alignment, and the same BF16
configuration with exact sparse alignment. Lengths 1024/2048/4096/8192.
64 fresh fact sets reused across four lengths, three balanced timing repetitions
per case. Exclude original and swapped identities from both historical model
pair splits and all previous speed/sparse final cases. Freeze data and hashes
before any GPU outcome. Two original-development bases per length, expanded
across eight questions, for numerical/memory preflight and behavioral parity.
Six existing controls: split_native, wrong_source, wrong_native, source_zero,
target_zero, no_context. Keep original scientific gates; a negative result is
valid. No new variant or checkpoint selection.

Every measured invocation includes fresh source prefill and cold metadata.
Same fixed checkpoint/configuration for quality and first-logit timing. Record
actual prefix/question lengths, exact generated tokens/EOS, memory, paired total
latency and independent instrumented stage breakdown. Quality counted once per
case, not per timing repetition. Report context-length curves and paired savings
with uncertainty. Do not combine unpaired 14B/32B timings into a speedup claim.
Task is synthetic eight-record recall. Lengths above1K are extrapolation; no
claim of general-language capability or new training-data coverage.

## Placement and resources

Original H100 host ubuntu@192.222.52.111 only. Existing private checkpoint stays
on this host. Source and mapper on GPU0. Qwen embeddings and first six layers on
GPU0; remaining58 layers/norm/lm_head on GPU1, matching original32B. Both native
and transferred paths use the identical receiver placement. Models BF16/SDPA;
no CPU/disk weight offload or quantization. Allocator expandable_segments:True.

Preserve Ultravox68068 and all unrelated experiments including active source
capture430923. Acquire both existing H100 experiment locks and retain them in
child. Wait for no unrelated GPU compute PID and sufficient capacity; never
kill other jobs or unlink locks. Before admission require GPU0>=39GiB and
GPU1>=60GiB free, reflecting prior tight32B fit. Record memory on8K development
preflight; runtime failure stops and preserves evidence. Do not reduce lengths
or change placement/precision after viewing final outcomes. Any reversible
runtime repair requires new immutable source/output and unchanged final data.

## Completion

Validate code on CPU, frozen protocol/model/placement identities, actual remote
imports, then queue one supervised attempt. Independently review before GPU
launch. Retrieve JSON/JSONL only, audit source/input/checkpoint hashes, complete
paired coverage, raw outputs/EOS and gates. Recompute accuracy and latency from
raw rows. Deliver concise results with research-style quality/time plots. Long
runs use the existing paused follow-up reactivated for this scope, quiet while
unchanged; pause after handled experiments and delivered results.
