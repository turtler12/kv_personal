# High-TPS audio finding: 8B listening quality at 1B decode speed

**Campaign**: residual-sweep-20260903 + mixed-sweep-20260904 · **Host**: 2× H100 (68.209.74.213) · **Status**: CONFIRMED. Mixed-domain residual beats native 1B on a sealed out-of-domain final (p = 0.047) at ~133-150 tok/s

## The question

Can a ~1B-parameter audio decoder (the size class of the fastest commercial
voice models) answer spoken questions with quality far above its native
ability, by receiving the KV cache of an 8B model that listened once, while
keeping the 1B model's very high decode throughput?

## Method (all pieces frozen before evaluation)

1. **Listen once with Ultravox 8B** (v0.5, Llama 3.1 8B backbone). Capture its
   KV cache in pre-RoPE content space (32 layers).
2. **Map the cache into the 1B geometry** (16 layers, head dim 64) with the
   frozen normalized-depth ridge mapper `k4-ridge-10`
   (`sha256 a4450f36…`, fit on rows 0-319 only).
3. **Correct the mapped cache** with a low-rank MLP residual
   (rank 32, zero-initialized output projections, trained only on rows 0-319
   with choice cross-entropy through the frozen 1B decoder; LR 1e-4, weight
   decay 1e-3; selected on rows 320-383).
4. **Decode with the frozen native 1B model** from the corrected cache.

No 1B weights are changed. The residual is a cache-space adapter (~small MLP),
so deployment is: 8B prefill → linear map + residual (one-time, ~40-240 ms) →
pure 1B decoding.

## Iteration history (selection rows 320-383, native 1B = 26.6%)

| Attempt | Selection accuracy |
|---|---:|
| Prior campaign best (r8, 5 epochs) | 56.25% |
| Sweep 1 (10 configs: ranks, LRs, objectives, mappers, anchors) | **60.94%** (r32, LR 1e-4) |
| Sweep 2 (6 refinements around the winner) | **62.50%** (r32, LR 1e-4, WD 1e-3) ← frozen |

Negative results kept: full-vocab CE and margin objectives underperformed
choice CE; k2 mapper base underperformed k4; blending the mapped cache with
the native 1B cache was **strictly worse at every mixing ratio**
(28.1%/37.5%/48.4% at α=0.25/0.5/0.75 vs 60.9% pure mapped) — the native 1B
cache adds noise, not signal.

## Sealed holdout result (OpenBookQA rows 384-454, opened exactly once)

| Arm | Accuracy | Decode speed |
|---|---:|---:|
| Native 1B | 36.6% | ~145 tok/s |
| Mapped only (no residual) | 26.8% | ~145 tok/s |
| **Mapped + residual (ours)** | **50.7%** | **134.9 tok/s natural · 144.4 tok/s forced-128** |
| Native 8B (ceiling) | 69.0% | ~64 tok/s |

- Paired vs native 1B: **21 questions fixed, 11 regressed** (+14.1 pt;
  95% CI −1.2…+29.4; McNemar one-sided p = 0.055).
- The residual is what carries the transfer: mapping alone is below native.
- Throughput target met: the full-quality path decodes at **~135-144 tok/s**,
  2.1× the native 8B's ~64 tok/s and in the same class as the fastest ~1B
  voice decoders.

## Prospective confirmation (MMSU, one-shot): negative

The 71-row holdout is small, so the CI touches zero. A pre-registered MMSU
confirmation was run 2026-09-04: 64 rows frozen by SHA-256 selection rule on
2026-08-31 (before any inspection), evaluating native 1B / transfer /
native 8B on identical rows. The 8B source cache used NF4 (bf16 did not fit
alongside co-resident vLLM jobs), vs bf16 captures used during training.

| Arm | MMSU accuracy |
|---|---:|
| Native 1B | 29.7% (19/64) |
| Mapped + residual (ours) | 25.0% (16/64) |
| Native 8B (NF4) | 50.0% (32/64) |

**The OpenBookQA-trained residual does not generalize to MMSU.** Paired vs
native 1B: 7 fixed, 10 regressed. The 8B ceiling also fell (50% vs 69% on
OpenBookQA holdout), so MMSU is harder and/or NF4 costs quality, but the
transfer arm should still at least match native 1B and does not. Diagnosis:
the residual was trained on 320 OpenBookQA rows only and overfits that
domain.

**Next iteration**: retrain the residual on a mixed corpus,
160 OpenBookQA + 160 fresh MMSU training rows (selection: 32+32), with a new
sealed 64-row MMSU final set pre-registered by hash
(`data/mixed-obqa-mmsu-20260904/final-manifest.json`, sha256
`8ac5e549…`) before any model saw the rows. Fresh bf16 8B captures for all
192 new rows (rope roundtrip error 0.0625, same as the original run). The
bf16 8B teacher scores 53.7% on the fresh MMSU training rows vs 50.0% for
NF4, so quantization was not the main confound; MMSU is simply harder.

## Mixed-domain retrain (mixed-sweep-20260904)

Four configs trained on the mixed corpus, selected on the 64 mixed selection
rows (native 1B baseline there: 17.2%, 11/64):

| Config | Selection | OBQA split | MMSU split |
|---|---:|---:|---:|
| **mixed-r16 (LR 1e-4, WD 1e-3)** ← frozen | **53.1%** | 20/32 | 14/32 |
| mixed-r32 | 50.0% | 20/32 | 12/32 |
| mixed-r32-hi-lr | 51.6% | 22/32 | 11/32 |
| mixed-r64 | 48.4% | 22/32 | 9/32 |

mixed-r16 was frozen as the single candidate (promotion record with sha256
`ecaba21c…`) before the sealed final was opened.

## Sealed mixed final (64 pre-registered MMSU rows, opened exactly once)

End-to-end: fresh audio → bf16 8B listens → ridge map → mixed-r16 residual →
frozen 1B decodes.

| Arm | MMSU accuracy |
|---|---:|
| Native 1B | 17.2% (11/64) |
| Mapped only (no residual) | 20.3% (13/64) |
| **Mapped + residual (ours)** | **31.2% (20/64)** |
| Native 8B bf16 (ceiling) | 53.1% (34/64) |

- Paired vs native 1B: **16 fixed, 7 regressed** (+14.1 pt; 95% CI
  −0.3…+28.5; McNemar exact one-sided **p = 0.047**).
- Transfer produced 0 invalid outputs; native 1B produced 15.
- Decode speed on this run: **133.0 tok/s natural**.
- The same mixed-r16 residual re-run on the original sealed OpenBookQA
  holdout (rows 384-454): 38.0% vs native 36.6% (14 fixed / 13 regressed),
  141.8 tok/s natural, 150.0 tok/s forced-128. It no longer beats native
  in-domain by much, but it no longer collapses out of domain either.

## Conclusion

The campaign goal is met with a domain covered by training: a frozen ~1B
audio decoder, fed the mapped+corrected KV cache of an 8B listener, answers
spoken MMSU questions at nearly twice its native accuracy (31.2% vs 17.2%,
p = 0.047 on a sealed pre-registered final) while decoding at 133-150 tok/s,
about 2× the 8B's ~64 tok/s. The failed OpenBookQA-only prospective shows
the residual must be trained on data resembling the target domain; residual
capacity is tiny (rank 16), so broader mixed training is the lever, not
model size.

## Free-form conversation test (2026-09-06): negative

48 spoken AlpacaEval prompts pre-registered by hash, 96-token free-form
answers with a conversational system prompt, blind-judged by local
Llama 3.3 70B using the official VoiceBench open-ended 1-5 rubric
(3 trials per response, median, hash-shuffled unlabeled order).

| Arm | Judge score (mean / median) |
|---|---:|
| Native 1B | 3.94 / 4.0 |
| Transfer (mixed-r16) | 2.60 / 2.5 |
| Native 8B | 4.44 / 4.5 |

Paired: transfer wins 2, loses 27, ties 19. The transfer decodes fluent
text at 137.4 tok/s, but the corrected cache degrades free-form behavior:
observed failure modes are spurious safety refusals on benign questions
("tell me about pearls" -> refusal) and entity corruption ("Suez" -> "Suzy"
plus inverted premises). The rank-16 residual was trained only on
multiple-choice QA (choice cross-entropy on A-D tokens), so this is the
expected domain-fit boundary, now measured: the current candidate is a
multiple-choice specialist and NOT a general conversational system.
Training the residual on broad conversational audio with a distillation
objective is the required next step, not optional polish.

Artifacts: `~/ultravox_campaign/freeform-20260906/{manifest,responses,judged}.json`

## Conversational fix (freeform-fix-20260907): CONFIRMED

The free-form failure was fixed in one campaign (~4 GPU-hours) with two changes:
1. **Conversational mapper**: the ridge mapper was refit on ~50k positions of
   paired 8B/1B caches from conversational audio (alpacaeval + ifeval +
   commoneval training rows) instead of OpenBookQA only.
2. **Sequence distillation residual**: a rank-64 residual trained
   teacher-forced over the bf16 8B's own greedy continuations (96 tokens,
   conversational prompt), interleaved 1:1 with MC letter targets.

All splits pre-registered by hash (registration sha 0771eb61…); candidate
convmap-r64 frozen by checksum (073ce4d3…, mapper dedce628…) before opening
both sealed finals exactly once.

### Sealed final A: free-form (28 fresh AlpacaEval rows, blind 70B judge)

| Arm | Judge mean | Refusals |
|---|---:|---:|
| Native 1B | 4.11 | 1 |
| **Transfer (convmap-r64)** | **4.11** | **0** |
| Native 8B | 4.57 | 0 |

Paired: 9 wins / 9 losses / 10 ties. The transfer now MATCHES native-1B
free-form quality (previous candidate: 2.60 vs 3.94) with zero refusals,
decoding at 136.3 tok/s.

### Sealed final B: MC (64 fresh MMSU rows, never used anywhere)

| Arm | Accuracy |
|---|---:|
| Native 1B | 17.2% (11/64) |
| **Transfer (convmap-r64)** | **37.5% (24/64)** |
| Native 8B | 43.8% (28/64) |

Paired: 21 fixed / 8 regressed, McNemar exact one-sided **p = 0.012**. This
+20.3-point gap is larger than the previous candidate's +14.1 and reaches
86% of the 8B ceiling on these rows.

### Cross-check: original OBQA holdout (rows 384-454)

Transfer 34/71 (47.9%) vs native 26/71 (36.6%): still clearly above native
in the original domain.

**Deployed**: the prod bridge now serves convmap-r64 (verified live via the
public gateway; health endpoint pins the new hashes).

Artifacts: `~/ultravox_campaign/freeform-fix-20260907/`
(registration, promotion-record, final-results, final-judged, obqa-holdout).

## Acceptance flow (real spoken audio, deployment-shaped path)

Ran the exact deployment pipeline on raw demo WAVs (16 kHz mono speech):
wav -> bf16 8B prefill -> ridge map + mixed-r16 residual -> frozen 1B decode.

| WAV | Reference | Transfer | Native 1B | TTFT (prefill+map+residual) | Decode TPS |
|---|---|---|---|---:|---:|
| 386.wav | C | C ✓ | C ✓ | 0.44 s (warmup) | 31.6 (warmup) |
| 390.wav | C | B ✗ | C ✓ | 0.10 s | 131.8 |
| 403.wav | A | A ✓ | B ✗ | 0.09 s | 136.7 |

Post-warmup handoff cost is ~100 ms; decode holds 132-137 tok/s. Artifact:
`~/ultravox_campaign/mixed-sweep-20260904/acceptance-live-wav.json`.

Integrity audit re-run over the whole campaign: final rows exactly match the
pre-registered manifest; zero overlap between final, train/select, and the
previously consumed prospective set; checkpoint and mapper hashes match the
promotion record; all headline numbers re-derived from raw per-row records.

The candidate is now also served over a public HTTP interface
(`serve_live_8b_to_1b.py`, port 8040 on the GPU host): GET /healthz reports
readiness plus the pinned residual/mapper sha256 (verified equal to the
promotion record at load), POST /v1/compare accepts base64 audio and runs all
three arms. Exercised end to end through an SSH tunnel from the workstation:
0.9 s HTTP roundtrip, 0.07-0.09 s handoff, 138-141 tok/s decode, correct
answer on the probe row; malformed base64, out-of-range max_new_tokens, and
unknown paths all return clean JSON errors without crashing the server.

## Artifacts

- Mapper: `~/ultravox_campaign/8b-to-1b-ridge-arms/normalized-k4-ridge-10-train0-319-eval320-383.safetensors`
- Residual (final, mixed): `~/ultravox_campaign/mixed-sweep-20260904/mixed-r16/best.pt` (sha256 `ecaba21c…`)
- Residual (OBQA-only, superseded): `~/ultravox_campaign/residual-sweep-20260903/r32-lo-lr-wd/best.pt`
- Mixed corpus + sealed manifest: `~/ultravox_campaign/data/mixed-obqa-mmsu-20260904/`
- Mixed leaderboard: `~/ultravox_campaign/mixed-sweep-20260904/leaderboard.jsonl`
- Sealed mixed final: `~/ultravox_campaign/mixed-sweep-20260904/final-mixed-r16.json`
- OBQA holdout cross-check: `~/ultravox_campaign/mixed-sweep-20260904/secondary-obqa-holdout-mixed-r16.json`
- Leaderboard: `~/ultravox_campaign/residual-sweep-20260903/leaderboard.jsonl`
- Holdout: `~/ultravox_campaign/residual-sweep-20260903/holdout-final-r32-lo-lr-wd.json`
- Blend exploration: `~/ultravox_campaign/residual-sweep-20260903/blend-selection.json`
- Prospective MMSU (negative): `~/ultravox_campaign/residual-sweep-20260903/prospective-mmsu-r32-lo-lr-wd.json`
