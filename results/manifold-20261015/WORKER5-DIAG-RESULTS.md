# Worker 5 (micro-diagnostic) — why f=1.0 anchor recompute saturates at .833, not .880

Date 2026-10-15. Host hannah (4×H100, `KVT_SHARD="q25-72B=cuda:0,1,2"`, driver cuda:3),
branch `manifold-1015` (code base `fec4e53c` + this worker's tools/tests). Protocol identical
to W1/W1b: quality_d50q10, letters, n=150, ctx split, prefill q25-7B → decode q25-72B,
ν4 mapper rc-6bd2e414ba68, seed 0. (Note: `WORKER5-RESULTS.md` was already used by the 14B
anchor-sweep worker; this is a separate micro-diagnostic file.)

**Finding to explain (W1b):** at f=1.0 (B natively recomputes ALL context tokens except ~1)
the arm scores .833, but B fully native scores .880. Two hypotheses: (a) the residual is the
~1 mapped token at position 0, (b) the bridged decode CODE PATH itself (positions, dtype,
masks) is mechanically wrong.

## Verdict: residual = MAPPED-CONTENT (the single mapped token at position 0). Code path exonerated.

## Arm 1 — native-token0 (f=1.0 + sink=1): **.880**, exactly B native

`--native-window-frac 1.0 --native-sink 1`: A keeps exactly ctx[0:1]; B recomputes ctx[1:]
natively; the sink splice then replaces position 0 with B's OWN native KV of that token.
The prefix cache is therefore 100% natively computed by B but still flows through the full
bridged-prefix machinery (same tuple format, same `decode_boundary` positions/cache_position
bookkeeping, same `run_on_prefix` decode, same splice/concat code).

| arm | QuALITY acc | retention_ctx |
|---|---|---|
| f=1.0 (W1b, 1 mapped token at pos 0) | .833 | .926 |
| **f=1.0 + sink1 (this work)** | **.880 [.827, .933]** | **1.000** |
| B native | .880 [.827, .933] | — |

Reaching .880 exactly (CI identical to B→B) means the entire 4.7-pt residual was the one
mapped token at position 0 — the attention-sink position. There is no code-path bug.
Raw: `raw/anchor-q25-7B-q25-72B-quality_d50q10-f1-sink1.json`.

## Supporting check — bridged decode path is numerically equivalent to a native forward

`tools/bridged_path_equiv.py`: for 5 QuALITY docs (L 4.5k–7.5k), B-native-full-prompt logits
vs B-decode-on-own-native-prefix-cache logits (`native_prefix_cache` + `run_on_prefix`, the
exact mechanical path of the f=1.0 arm minus mapped content): max|Δlogit| 0.28–0.50 — ordinary
bf16 chunked-prefill noise at logit RMS ~O(10) — with top-1 and per-choice NLL argmin agreeing
on 5/5. Raw: `raw/bridged-path-equiv-72b.json`.

## Why position 0 is pathological for the mapper (step 3)

`tools/pos0_kv_stats.py` on 15 QuALITY docs (every doc's first token, mapped via the ν4
artifact vs B's native KV of the same token; post-RoPE = pre-RoPE at position 0). Raw per-layer
stats: `raw/pos0-kv-stats.json`, analysis `raw/pos0-kv-analysis.json`:

- **Keys:** median rms_ratio (mapped/native) **1.44**, median cosine **0.54**; worst layers
  (2, 6–8, 12, 39–42) have rms_ratio 3–4.6× with cosine ≈ 0 (layer 8: 4.6×, cos −0.01).
- **Values:** median rms_ratio **3.24**, median cosine **0.36**; early layers are extreme
  (layer 2: 41×, layer 5: 36×, both with negative cosine).

So at position 0 the mapped KV is not merely imprecise — it is a near-orthogonal vector with
several-fold too much energy in exactly the layers where attention sinks live. Consistent with
attention-sink corruption: B's queries attend heavily to position 0 at every step, and an
oversized, wrong-direction sink key/value perturbs every decoded token's attention balance.

**Direct-bridge control (step 3's A/B):** impossible for this pair — q25-7B has 4 KV heads vs
q25-72B's 8 (`direct_compatible: false` in the raw JSON), so an unmapped nearest-layer copy
of position 0 cannot be formed; the mapped-vs-native stats above stand in as the mechanism
evidence.

## Bonus — does fixing position 0 help at practical windows? Barely.

sink1 + m=1024: **.760** vs .753 for m=1024 alone (+0.7 pts, well inside noise). At practical
windows the residual is dominated by the thousands of remaining mapped tokens, not position 0
alone; the sink-token pathology only becomes the whole story when everything else is native.
(Also consistent with W1's sink16 arm being a wash at m=0.) Raw:
`raw/anchor-q25-7B-q25-72B-quality_d50q10-m1024-sink1.json`.

## Implications

1. The anchor-recompute ceiling of .833 is NOT a ceiling of the bridged-decode machinery:
   with a native sink token it reaches native exactly. Any arm that recomputes a native tail
   should also splice a native sink-0 token (1 token of B prefill, ~free) — necessary for the
   full-recompute limit, though worth re-checking at m≈2048–4096 (sink1+m4096 would be the
   one-point follow-up; expected between .833 and .880).
2. For training-time arms (Worker 2): the mapper is catastrophically wrong at position 0
   (values up to 40× native norm, cosine ≤ 0). Position-0/sink positions deserve special
   handling in training (weighting, or simply always splicing B's native sink, which is exact
   and costs one token of B prefill).

## Artifacts

- raw: `raw/anchor-q25-7B-q25-72B-quality_d50q10-f1-sink1.json`,
  `raw/anchor-q25-7B-q25-72B-quality_d50q10-m1024-sink1.json`,
  `raw/bridged-path-equiv-72b.json`, `raw/pos0-kv-stats.json`, `raw/pos0-kv-analysis.json`
- code: `tools/bridged_path_equiv.py`, `tools/pos0_kv_stats.py`
- tests: `tests/kvt/test_manifold_arms.py::TestSplitCtxWindow::test_frac_one_with_sink_one_leaves_exactly_position_zero_bridged`
  (17/17 pass). New arms reuse existing gated machinery only (`--native-window-frac` +
  `--native-sink`, `splice_native_sink`, `run_on_prefix`); no new eval mechanism was added.
- GPU budget: ~25 min wall (arm1 ~7 min, pos0 stats ~4 min, equiv ~1 min, bonus ~13 min incl. cache reuse).
