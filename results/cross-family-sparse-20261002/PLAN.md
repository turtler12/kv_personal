# Sparse alignment at long contexts

User authorized GPU experimentation on 2026-10-02. Test the missing combination:
BF16 folded mapper + sparse token alignment. This is a fixed two-variant
comparison, not a new model training or variant-selection campaign.

Compare native Qwen3-14B, existing optimized BF16 dense translation, and the
identical translation configuration using existing sparse interval edges.
Both translated paths use the frozen step256 Llama3.1-8B→Qwen3-14B mapper.
Lengths:1024/2048/4096/8192 target prefix tokens. Sparse must preserve the same
character-overlap weights; no approximate token dropping or length truncation.

Use original H100 host192.222.52.111 only; source+mapperGPU0, receiverGPU1.
Keep Ultravox68068 and every unrelated process intact. Same shared h100.lock
as prior experiments; require no compute PIDs except68068 and free≥26/34GiB
before launch. Never transfer the private checkpoint to another host.

Freeze64new factsets at4lengths (256caseIDs), excluding original train/dev/test/
warmup AND all earlier optimization final original/swapped identities. Fixed
seed20261002270. CPU preparation finishes and hash freezes before GPU tests.
Use original development identities for preflight at all4lengths, including
8K memory/finite/numerical checks. No tuning on final scores. This is synthetic
recall; lengths>1K remain extrapolation from the unchanged checkpoint.

Resident dense/sparse wrappers; no timed mapper load or fold. Every invocation
pays fresh source prefill and cold metadata. Rotate native/dense/sparse within
each case across3repetitions, and stream raw rows. Same configuration and weights
supply quality and timing. Count quality once percase; repetitions aren't new
samples. Record exact outputs/EOS, actual token lengths and checkpoint/config.
Six existing sparse controls:split_native,wrong_source,wrong_native,source_zero,
target_zero,no_context. Reuse original gates; report sound negative outcomes.

Report per-length quality, complete first-logit latency median/p95, paired
savings vsdense andnative, and case-cluster uncertainty. Keep instrumented
stage timings separate from whole-request timing. Dense/sparse first-logit
and eventual-generation differences must be reported, not hidden by accuracy.
Native is the same resident BF16/SDPA receiver. Any speedwin is bounded to this
backend/hardware and synthetic task, not a deployment/general-language claim.

Preserve failed attempts and immutable source/outputversions. If runtime fails,
repair only the demonstrated reversibleissue in a newversion. Finish independent
raw-row/hash validation and deliver concise results before pausing follow-up.
