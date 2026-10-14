# Improvement round 1 — measured results complete; final code upload pending

Qwen3-4B → Ministral-3-14B; checkpoint unchanged. Selected 256-token tail replay on 64 development questions, then evaluated it on 128 different confirmation questions.

Completed v002: macro F1 **53.5865 → 58.6341**, native **63.1642**. Gain +5.0476 points, paired 95% CI [1.3657, 9.1263]. Existing-cache latency improves **125.414 → 117.642 ms** at 4K, **325.372 → 284.011 ms** at 16K, **599.634 → 505.426 ms** at 32K. Primary quality uses SDPA; timing uses FA2. All 3 zero-repair exact-cache/logit and native reconstruction controls passed. Native quality parity remains unestablished.

Raw answers and medians independently audited. 81 current local tests, Ruff and compilation passed. Frozen protocol, case identities, source/checkpoint hashes, successful job receipt, and graph are retained. See `RESULTS.md` and `metrics.json`.

Attention-backend confirmation completed on the same 128 cases under FA2, using already deployed unchanged src-v002; this is not a new selection round. Macro F1 **53.5499 → 57.0218**, native **63.1259**. Gain +3.4719, paired 95% CI **[-0.4883, 7.6552]**: a promising point estimate, not an established macro win. Host ubuntu@68.209.73.165, root /home/ubuntu/kv-transfer-iteration-20261011, job jobs/confirmation-fa2-existing-v002, results runs/confirmation-fa2-existing-v002. Exit code 0; both GPU locks released and both GPUs idle (0 MiB, 0%). No unrelated jobs changed. There are no remaining running experiments from this round.

The local v004 tokenizer acceleration and native ID-only timing correction are tested but not deployed. Automatic approval review rejected sending the eight-file source archive plus specification to that host and requires explicit user approval for the transfer. Approval is pending. No rejected code was uploaded or run. spec-v004.json and source-v004-manifest.json identify the prepared candidate.

Prior v001 failed before loading models because the bundle omitted a helper; v002 fixed the bundle and completed with exit code 0. Data preparation produced complete hash-verified artifacts before an interpreter-shutdown streaming-worker error; independent data verification is saved under data-v002/independent-verification.json.
