# OPT-03 plan: exact incremental text streaming

Status: `REJECTED_BELOW_THRESHOLD`
Date: 2026-10-21
Branch: `optimization/qwen3-1p7b-to-8b`
Candidate commit: `7fd68a14`
Rollback commit: `d1a05bef`
Production baseline: OPT-00 eager runtime with the exact Lily mapper
Final evidence: `RESULT.md`

## Final decision

The candidate passed every exactness and API safety gate but missed the preregistered performance thresholds. Real H200 `text_sse` CPU fell by 24.06% at 512 output tokens and 34.75% at 1,024, below the required 50%, while 128-token p50 wall regressed by 3.11%, above the allowed 1%. The implementation was reverted and production remained on OPT-00. See `RESULT.md` for the complete evidence and rollback verification.

## Goal

Replace the quadratic full-prefix tokenizer decode in `StreamDecoder.push` with a bounded incremental path for the pinned Qwen3 ByteLevel tokenizer, while preserving byte-identical final text, the exact ordered SSE delta sequence, stop behavior, usage, cancellation, and every public API contract.

## Frozen identity

- Source: `Qwen/Qwen3-1.7B` at `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`
- Target: `Qwen/Qwen3-8B` at `b968826d9c46dd6066d109eabc6255188de91218`
- Mapper semantic digest: `b77057a5a59c88db85b6858d0fd77fdea9fcf667b292248e63742399beaa215a`
- Tokenizer digest: `8f69e7e0b56b8bc284018da04d3536a7b76ed917acca2a72daebb7ff8d11a931`
- Chat-template digest: `a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8`
- Tokenizer decoder: fast-tokenizer `ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False)`
- `clean_up_tokenization_spaces`: false
- Precision: BF16
- Hardware: one NVIDIA H200

A frozen-identity mismatch blocks GPU promotion data.

## Baseline evidence

The OPT-00 profiled 128-token request measured:

- total CPU p50: about 3,313.17 ms
- target decode-forward CUDA p50: about 2,984.28 ms
- `text_sse` CPU p50: about 82.44 ms across 129 decode/flush samples

The existing `StreamDecoder.push` appends one ID, runs `tokenizer.decode` over every generated ID, strips one trailing replacement character when present, and emits the suffix after the prior decoded length. This makes tokenizer work grow quadratically with output length.

A pinned-tokenizer H200 feasibility probe compared that reference algorithm with a bounded ByteLevel suffix decoder across 1,406 cases containing ordinary text, multilingual text, emoji, a literal replacement character, special IDs, and random vocabulary-token sequences. It observed:

- zero delta-sequence or final-text mismatches
- maximum pending suffix: two tokens
- p50 decoder CPU at 128 tokens: 3.045 ms reference versus 0.239 ms incremental, 12.76x faster
- p50 decoder CPU at 512 tokens: 36.929 ms versus 0.936 ms, 39.45x faster
- p50 decoder CPU at 1,024 tokens: 140.859 ms versus 1.945 ms, 72.42x faster

Evidence: `raw/opt03-decoder-probe.json` and `raw/opt03_decoder_probe.py`.

This proves tokenizer-level feasibility only. It does not prove byte-identical real-service SSE output or a material end-to-end win.

## Hypothesis

Qwen3's ByteLevel decoder is byte-concatenative, so only a bounded trailing token suffix needs to be retained while a UTF-8 sequence is incomplete. Decoding that suffix instead of the full generated ID list should preserve the current stable-delta algorithm and make text assembly linear in output length.

## Smallest controlled change

1. Keep the current `StreamDecoder` interface and `decoded` result.
2. Always retain generated IDs so the reference decoder remains available.
3. Enable the incremental path only when all pinned invariants are present:
   - fast tokenizer backend exists
   - decoder class is ByteLevel
   - cleanup-tokenization-spaces is false
   - token-to-string conversion and special-ID metadata are available
4. Track a short list of pending ByteLevel token strings plus the number of stable characters already emitted from that suffix.
5. Skip tokenizer special IDs exactly as `decode(..., skip_special_tokens=True)` does.
6. Decode only the pending suffix on each push, hold one trailing `U+FFFD` exactly as the current implementation does, and clear the suffix when it becomes stable.
7. Use one full reference decode in `finish` or on any unexpected backend condition. Do not change previously emitted chunks.
8. Preserve the unchanged reference full-prefix path for unsupported tokenizer backends and unit-test doubles.

No model, mapper, cache, token selection, stop ID, request schema, SSE schema, cancellation, or GPU execution changes belong in this card.

## Immediate rejection conditions

- Any push delta, flush delta, concatenated text, final text, event digest, finish reason, usage, model, or fingerprint differs from baseline.
- Any special token becomes visible when the baseline skips it.
- Any Unicode, emoji, partial-byte, literal replacement-character, or mixed-script case differs.
- Cancellation or client-disconnect cleanup regresses.
- Frozen service identity changes.
- The candidate adds more than 1% p50 overhead to short 128-token service decode wall or TTFT.
- The candidate does not materially reduce tokenizer/text assembly CPU at 512 and 1,024 output tokens.

## Required local checks

- Existing fake-tokenizer behavior remains unchanged through the reference fallback.
- ByteLevel incremental and full-prefix reference decoders produce identical per-push deltas and finish deltas for deterministic adversarial fixtures.
- Cover ordinary ASCII, leading spaces, newlines, multilingual scripts, emoji, byte fragments, literal `U+FFFD`, special IDs between byte fragments, empty deltas, and final flush.
- Fallback on unsupported decoder, missing token string, conversion exception, or decode exception remains exact.
- Existing serve, metrics, and SSE benchmark tests pass.
- `kvt.serve` remains Torch-free at import time.
- Python compilation and `git diff --check` pass.

## Required H200 checks

1. Stage the exact candidate source and rerun focused tests in the pinned runtime.
2. Rerun the tokenizer differential probe with the exact pinned tokenizer.
3. Compare baseline and candidate real services for deterministic JSON and SSE requests, preserving the ordered event digest, event count, final text, finish reason, usage, model, and fingerprint.
4. Include output caps 1, 8, 128, 512, and 1,024 where the model produces the requested length, plus prompts producing multilingual text, emoji, code, and repeated byte-sensitive content.
5. Exercise missing/bad/valid auth through the public path, malformed JSON, missing messages, wrong model, over-limit output, wrong method, four concurrent requests, and forced disconnect cleanup.
6. With phase profiling enabled only for diagnostics, compare `text_sse` CPU totals and sample counts for matched token traces.
7. With profiling disabled for the primary latency decision, use warm cache-busted baseline/candidate rotations on the same H200.
8. Confirm the production service remains on OPT-00 until all gates pass.

## Decision rule

- **PROMOTE** only if every exactness and API gate passes, p50 tokenizer/text assembly CPU is at least 50% lower at 512 and 1,024 tokens, and 128-token total service p50 and TTFT do not regress by more than 1%.
- **REJECTED_BELOW_THRESHOLD** if exactness passes but real-service savings are absent or too small.
- **REJECTED_SEMANTIC_MISMATCH** on any delta, final text, Unicode, special-token, API, cancellation, or cleanup mismatch.

All raw samples, scripts, service identity, comparison code, and the final keep/reject conclusion must be committed under this directory.
