# Ultravox 70B to 8B audio KV-transfer campaign

Campaign: `ultravox-v05-70b-to-8b-audio-20260830`

This directory stores immutable raw observations from the campaign protocol in
`configs/kv-transfer/ultravox-70b-to-8b-audio-protocol.json`. Results remain
provisional until a transferred-cache arm beats native 8B on untouched audio
quality and retains at least 95% of native 8B decode-only throughput.

## Completed observations

- A real pinned Ultravox 8B audio smoke run completed on an H100. It generated
  `It seems like you're asking for a` from the one-second silence smoke input.
- Source and target token vocabularies have the same SHA-256 digest, special
  token IDs match, and the first real VoiceBench sample expands to identical
  161-position input IDs and identical audio tensor geometry.
- Native 8B scored 5/8, or 62.5%, on the initial pinned VoiceBench OpenBookQA
  development slice. The individual transcripts, outputs, and timings are in
  `raw/native-8b-openbookqa-dev.json`.
- The first exact 8B cache reinjection run produced the same answer and EOS
  token as native (`[32, 128009]`). Its harness incorrectly continued decoding
  after EOS and therefore marked the full token list as unequal. The corrected
  EOS-aware control is queued for rerun and this raw artifact is retained rather
  than rewritten.

## Important interpretation rules

- The baseline's aggregate generation timing includes audio prefill and first
  token work. It is not the preregistered decode-only TPS measurement.
- Identical cache geometry and tokenizer positions establish compatibility only.
  They do not establish useful 70B to 8B cache mapping.
- The runtime uses pinned public BF16 mirrors because the available credential
  cannot download Meta's gated files. Provenance is recorded in the raw model
  manifests, but cryptographic identity to the gated originals is not claimed.
- Mapper KL, MSE, or local cache reconstruction cannot promote an arm. Only
  downstream held-out audio quality plus target-only decode TPS can do so.
