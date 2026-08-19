# Qwen3-4B sibling controls audit: Instruct-2507 -> Thinking-2507

**Audit date:** 2026-08-19 UTC
**Scope:** read-only inventory of all prior runs in this repository for the ordered pair
`Qwen/Qwen3-4B-Instruct-2507` (source) -> `Qwen/Qwen3-4B-Thinking-2507` (target),
plus the bidirectional sibling campaign that includes the reverse direction.
No experimental claims are changed by this document; it consolidates existing
retained evidence with paths and hashes.

---

## 1. Exact model revisions

Pinned identically in every protocol, run manifest, and compatibility manifest:

| Role | Model | Revision |
|---|---|---|
| Source | `Qwen/Qwen3-4B-Instruct-2507` | `cdbee75f17c01a7cc42f958dc650907174af0554` |
| Target | `Qwen/Qwen3-4B-Thinking-2507` | `768f209d9ea81521153ed38c47d515654e938aea` |

Evidence:

- `results/kv-transfer/qwen3-4b-sibling-20260815T053200Z/artifacts/instruct-to-thinking/run_manifest.json`
- `results/kv-transfer/qwen3-4b-sibling-20260815T053200Z/artifacts/thinking-to-instruct/run_manifest.json`
- `results/kv-transfer/qwen3-4b-residual-feature-ablation-20260816T232710Z/repro/protocol.json`
- `configs/kv-transfer/qwen3-4b-instruct-thinking-sibling-protocol.json` and the
  per-direction YAMLs `configs/kv-transfer/qwen3-4b-instruct-2507-to-thinking-2507.yaml`,
  `configs/kv-transfer/qwen3-4b-thinking-2507-to-instruct-2507.yaml`

Pinned dataset revisions (from the run manifest): FineWeb-Edu sample-10BT
`87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`, WikiText-103-raw-v1
`b08601e04326c79dfdd32d625aee71d232d685c3`, HellaSwag
`218ec52e09a7e7462a5400043bb9a69a41d06b76`, PIQA
`467437b6dc793b01c07946dd3e800b9bd3199993`. Seed `20260815`,
dtype bfloat16, sdpa attention, `local_files_only: true`.

## 2. Tokenizer and architecture compatibility

From `results/kv-transfer/qwen3-4b-sibling-20260815T053200Z/artifacts/instruct-to-thinking/compatibility_manifest.json`
(mirrored for the reverse direction):

- **Byte-identical tokenizer artifacts** between the two checkpoints:
  - `tokenizer.json` SHA-256 `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4`
  - `vocab.json` SHA-256 `ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910`
  - `merges.txt` SHA-256 `599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3`
  - special tokens SHA-256 `94f02d4e8b7a6569bef78a7ff2c3b40744a0fd54e603a9c5a5bdba4d05256a10`
  - probe token IDs identical for plain and chat probes
- **Chat templates differ**: Instruct `c87c39da4214fe8fee1f49f4b54bdb5ae1e1cd5aed22a356f3ffedb59964a715`
  versus Thinking `be61f0076d80bf486ec046a97f140876fbdce1b632e9846389d084c2179d25fe`.
  The runs used `allow_chat_template_mismatch_for_raw_tokens: true`, which is a
  waiver valid only for already-rendered identical token IDs. A serving system
  must preserve canonical history tokens across a handoff.
- **Identical architecture**: `Qwen3ForCausalLM`, 36 hidden layers, hidden size
  2,560, 32 attention heads, 8 KV heads, head_dim 128, RoPE theta 5,000,000,
  no rope scaling, 262,144 max positions, cache shape `[1, 8, seq, 128]`.
  `config.json` SHA-256 is identical for both checkpoints
  (`5beea1a4a34c62782bfb2f911c606741a3bab8f92d80a118fa053c28af12e8ba`).

Model weight shards differ as expected (Instruct shard 1
`75311d91bb08cf0b88…`, Thinking shard 1 `98178c1cddbca8ad76…`; full per-file
SHA-256 lists in the compatibility manifests).

Environment: torch 2.9.1+cu128, transformers 4.57.3, Python 3.12.13,
Linux H100 host.

## 3. Run inventory

All directories under `results/kv-transfer/` unless noted. Direction is
Instruct -> Thinking unless stated.

### 3.1 `qwen3-4b-sibling-20260815T053200Z` (bidirectional campaign)

- **Method:** frozen sibling protocol, ridge mappers k in {1, 2, 4, 8},
  per-layer per-KV-head, lambda 1.0, standardize, float64 solve; 500 train /
  100 calibration / 100 eval prompts; 2 H100s, one arm per GPU.
- **Mapper selection (validation-only):** rule "lowest prefix NLL, then highest
  attention cosine, then mapping time" over 100 held-out selection prompts.
  Selected k=8 in both directions (I->T selection NLL 2.6797 for k=8 vs 2.7124
  for k=1). Evidence: `artifacts/instruct-to-thinking/stages/fit.json`,
  `artifacts/instruct-to-thinking/fit/selection_details.json`,
  `fit/selection.json`, `fit/layer_diagnostics-k{1,2,4,8}.json`.
- **Result (RESULTS.md):** strict trajectory **NO-GO in both directions**.
  - I->T: direct KL32 0.06701 (SE 0.00574), mapped k=8 KL32 0.04375 (SE 0.00330),
    34.7% gap recovery, fails the 80% rule. Mapping helps.
  - T->I: direct KL32 0.04999 (SE 0.00516), mapped k=8 KL32 0.08494 (SE 0.00930).
    Mapping worsens KL32 by paired +0.03495 (SE 0.00674) and should be bypassed.
  - Exact source layer ranked first 36/36 in both directions; exact-layer mean
    combined R^2 ~0.910; K and V nearly equally predictable in this sibling regime.
  - Reinjection controls clean (top-1 0.99 / 0.98, KL ~0.0004-0.0005).
  - Judged-quality track is a separate axis and direction-dependent; it is not
    a substitute for the strict gate.
- **Ridge mapper hashes (I->T)** from `stages/fit.json`:
  - k=1 `bdcd02ec273cb0ca9ba1a41ef3f7dda3ad3737483f3aa23bb15d73669d5660df`
  - k=2 `8d285350baa35d3bdde976c534776fe9ce9ffc4da529813095fce81fa255d570`
  - k=4 `bae8c74cf59d050b1c3c9e1f8a2d7f9781d4cea567d0089a3f680b293f11ece1`
  - k=8 `d30d77e86b3f98891a12847c230d5f59f9486794427ec97c19bf6c1061fe8eb7`
    (4,870,425,792 bytes, `mapper-k8.safetensors`)
- Frozen protocol: `configs/kv-transfer/qwen3-4b-instruct-thinking-sibling-protocol.json`.
  Summary: `summary.json`. Independent recheck: `INDEPENDENT_RECHECK.md`.

### 3.2 `qwen3-4b-sibling-20260815T053200Z/quadratic-residual-instruct-to-thinking-20260815T235615Z`

- **Method:** factorized quadratic residual on **direct** transfer; selected
  rank 2, LR 1e-3.
- **Result (REPORT.md):** **NO-GO.** 33.3% gap recovery versus ridge 33.2% on
  27 held-out WikiText chunks at offset 100 (amended from 28 because only 27
  complete chunks existed). Paired quadratic-minus-ridge -0.000068, 95% t CI
  [-0.007645, 0.007509].
- Baseline mapper pinned by SHA-256 `d30d77e8…` in `repro/protocol.json` and
  `repro/frozen-inputs.sha256`.

### 3.3 `qwen3-4b-instruct-to-thinking-prompt-memory-20260815T232500Z` (40-case functional)

- **Method:** 40 cases, five per each of eight capabilities; prefix cached;
  greedy decoding, 512-token maximum. Arms: Thinking native prefill, mapped
  (retained k=8 mapper `d30d77e8…`), direct reuse, no-context probe.
- **Functional truncation/scoring issue (see section 6):** the strict scorer is
  miscalibrated for this Thinking checkpoint.
- **Valid exploratory signal (post-hoc answer evidence):** native 99.4% mean /
  39/40 complete; mapped 91.9% / 36/40; direct 91.9% / 36/40; no-context 5.6% /
  2/40 (the measured false-positive floor). About 92% of native memory above the
  floor is retained by both mapped and direct.
- Evidence: `RESULTS.md`, `INDEPENDENT_RECHECK.md`, `functional-results.jsonl`,
  `SHA256SUMS`.

### 3.4 `qwen3-4b-rollout-residual-20260815T233400Z` (residual around direct)

- **Method:** per-layer per-KV-head low-rank linear residual initialized at
  identity, trained through 32-step oracle-forced target rollouts; 32 FineWeb
  train / 4 validation samples; final eval on the frozen 28 WikiText chunks
  (offset 0). Code commit `e1323d8`; deployed module SHA-256
  `78620c42457ca6f0656983f0911bdb45769db14dab8e63b8d49e29238a9c091f`.
- **Result (RESULTS.md):** **NO-GO.** Selected rank 8, LR 1e-3, step 40.
  Final KL32 0.04408 ± 0.00324 versus static ridge 0.04287 ± 0.00361 (ridge won
  20/28). Paired residual-minus-ridge +0.00121 ± 0.00388, 95% interval includes
  zero. 34.0% gap recovery.
- All sweep checkpoints (steps 10-80, ranks 2 and 8) retained locally under
  `rank{2,8}-lr{3e-4,1e-3}/checkpoint-step-000NN.pt`, covered by `SHA256SUMS`.

### 3.5 `qwen3-4b-ridge-rollout-residual-20260816T000745Z` (residual around ridge)

- **Method:** same rollout objective, but the residual is trained on top of the
  frozen k=8 ridge output. Code commit `359ff91`. Mapper SHA-256 `d30d77e8…`.
- **Result (RESULTS.md):** **GO for replication**, not promotion. Selected
  rank 8, LR 3e-4 annealed to 1e-4, step 80. Final KL32 **0.03813 ± 0.00289**
  versus ridge 0.04287 ± 0.00361; paired -0.00474 ± 0.00114, 95% interval
  [-0.00696, -0.00251]; won 24/28. Total gap recovery 42.9%, below the 80% gate.
  Residual improvement correlates with ridge error (Pearson r = 0.72).
- **Selected checkpoint retained locally and hash-verified in this audit:**
  `rank8-lr3e-4/checkpoint-step-00080.pt`, SHA-256
  `76b13ca0ea521393a685a511a1c7d5c21b59c6268222092c2e607535e85bd128`
  (recomputed on 2026-08-19; matches `SHA256SUMS` line 36).

### 3.6 `qwen3-4b-ridge-nn-prompt-memory-20260816T014500Z` (ridge + NN functional)

- **Method:** the 40-case benchmark rerun with the ridge + selected rank-8
  step-80 residual arm added. Code commit `b439765`. Residual checkpoint SHA-256
  `76b13ca0…`; mapper SHA-256 `d30d77e8…`. The 160 baseline rows are
  byte-equivalent to the previously verified run (modulo three added
  provenance fields); only the 40 `ridge_nn` rows were newly generated.
- **Result (RESULTS.md):** weak positive on answer evidence (96.2% vs 91.9%
  mean; 37/40 vs 36/40 complete) with a paired 95% interval that includes zero
  ([-2.83, +11.58] points, only five changed cases). No behavioral-fidelity
  gain: first-token agreement identical (25/40), continuation agreement
  6.31% vs 6.39%. **Not a promotion result.**

### 3.7 `qwen3-4b-ridge-rollout-residual-posthoc-latency-20260816T015833Z` (post-hoc H100 latency)

- **Method:** corrected integration boundary (mapped N-1 cache plus one boundary
  token versus full N-token target prefill), real checkpoints and mapper,
  isolated H100 GPU 1.
- **Result (README.md):** at 8,192 tokens, ridge + residual integrated transfer
  p50 256.692 ms versus fresh target prefill 237.002 ms, speedup 0.923x.
  Fails the <= 250 ms p50 gate and the >= 2x speedup gates; passes p95 <= 400 ms.
  At 1,024 tokens transfer is 4.13x prefill latency; that figure must not be
  generalized to long prefixes. The earlier preliminary numbers
  (97.225 / 114.178 / 27.780 ms) are **superseded** by the corrected
  100.305 / 117.311 / 28.404 ms.
- Provenance: `PROVENANCE.json` (remote source and input hashes), `SHA256SUMS`,
  exact drivers `benchmark.py` / `benchmark-8k.py`, `public-verdict.json`.
- Hardware is a declared deviation: product gates target L40S; this ran on H100.

### 3.8 `qwen3-4b-ridge-quadratic-residual-20260816T020630Z` (quadratic around ridge)

- **Method:** frozen protocol
  `configs/kv-transfer/qwen3-4b-instruct-to-thinking-ridge-quadratic-residual-protocol.json`;
  z_hat = W(x) + Q(W(x)) with factorized quadratic Q, C initialized at zero.
  Preregistered pilot selection chose rank 2, LR 1e-3 (step-40 validation KL32
  0.027466); final training 200 steps on 64 FineWeb-Edu samples; single
  evaluation on 28 fresh WikiText chunks 29-56, disjoint from windows 1-28 and
  100-127. Immutable code commit `080fb1174cb109d87ec5e4848e6be7d1627d7746`.
- **Result (RESULTS.md):** quadratic KL32 **0.035304 ± 0.002837** versus ridge
  0.039577 ± 0.002739 and direct 0.068887 ± 0.002743. Paired -0.004272,
  95% t CI [-0.006518, -0.002027], p = 0.000569, 21 wins / 1 tie / 6 regressions,
  10.80% relative reduction. **GO** on the statistical and practical preregistered
  rules, **NO-GO** on strict promotion (48.75% total gap recovery versus the 80%
  gate, which would require KL32 <= 0.013777 on this window).
- Integrity: full remote `SHA256SUMS` passed; 50 retrieved non-checkpoint files
  verified with 0 mismatches; all data-overlap checks 0. Large `.pt` checkpoints
  intentionally remain on the H100 host.

### 3.9 `qwen3-4b-residual-feature-ablation-20260816T232710Z` (NN input ablation)

- **Method:** frozen protocol
  `configs/kv-transfer/qwen3-4b-residual-feature-ablation-protocol.json` plus
  Amendment 001
  (`configs/kv-transfer/qwen3-4b-residual-feature-ablation-protocol-amendment-001.json`).
  Six arms of a rank-8 (plus a rank-5 parameter control) linear residual on top
  of the frozen k=8 ridge mapper, differing only in NN input: `ridge-r8`,
  `source-r8`, `source-minus-ridge-r8`, `source-ridge-r8`,
  `source-ridge-r5-param-control`, and the explicitly non-deployable
  `oracle-residual-r8` (input z_target - z_ridge, requires target prefill).
- **Holdout hygiene:** the preregistered offset 128 failed preflight because the
  pinned WikiText validation split ends at chunk 127 (262,210 tokens). Amendment
  001 was frozen before any final metric: fresh chunks 57-96, with 57-76 as the
  selection half and 77-96 as untouched confirmation, disjoint from burned
  windows 1-28, 29-56, and 101-127. The per-chunk token SHA-256 freshness ledger
  is `configs/kv-transfer/qwen3-4b-instruct-thinking-freshness.json`.
- **Result (RESULTS.md, INTERPRETATION.md, analysis.json):** selection-half
  winner `ridge-r8`; on confirmation, ridge-input NN reached **0.036115 ±
  0.003089 KL32** versus static ridge 0.040796 ± 0.003298, paired change
  -0.004681 with 95% CI [-0.006163, -0.003200], an 11.5% relative reduction.
  No alternate deployable input beat it: `z_source` and both concatenations are
  statistical ties (concat costs 50% more parameters at rank 8), and
  `z_source - z_ridge` is significantly worse. The oracle arm is worse on
  confirmation and nondeployable. **Recommendation: `ridge-r8`.**
- Hash manifests: `SHA256SUMS.compact` (local evidence) and
  `SHA256SUMS.remote-full` (verified before compact retrieval). Arm training
  checkpoints remain on the H100 host; local `arms/` holds metrics and manifests.

## 4. Reusable versus invalid artifacts

**Reusable, retained locally and hash-covered:**

- Selected rank-8 step-80 ridge-residual checkpoint
  `results/kv-transfer/qwen3-4b-ridge-rollout-residual-20260816T000745Z/rank8-lr3e-4/checkpoint-step-00080.pt`,
  SHA-256 `76b13ca0ea521393a685a511a1c7d5c21b59c6268222092c2e607535e85bd128`,
  recomputed and matched during this audit.
- All rollout-residual sweep checkpoints (steps 10-80) in
  `qwen3-4b-rollout-residual-20260815T233400Z/` and
  `qwen3-4b-ridge-rollout-residual-20260816T000745Z/`.
- Per-run raw rows, manifests, protocols, analysis code, figures, and
  `SHA256SUMS` / `PROVENANCE.json` files in every run directory listed above.
- Post-hoc answer-evidence functional rows (`functional-results.jsonl` in both
  prompt-memory runs), validated by the public
  `functional_benchmark validate` / `evaluate` interfaces.
- The freshness ledger and all frozen protocols/amendments under
  `configs/kv-transfer/`.

**Reusable but remote-only (retrieve or re-derive before reuse):**

- Ridge mappers `mapper-k{1,2,4,8}.safetensors` at
  `/home/ubuntu/kv-runs/sibling-20260815T053200Z/instruct-to-thinking/fit/`
  on the H100 host (k=8 is 4.87 GB, SHA-256 `d30d77e8…`; all four hashes in
  section 3.1). Only hashes and diagnostics are in this repo.
- Quadratic-residual and feature-ablation training checkpoints (intentionally
  excluded from the compact repository artifacts; hashes recorded remotely).

**Invalid or superseded, do not reuse as evidence:**

- All strict-pass functional numbers from the 40-case benchmark, including the
  original 10% strict-pass headline (see section 6).
- The preliminary post-hoc latency figures (superseded by the corrected
  boundary measurements in `…posthoc-latency-20260816T015833Z/README.md`).
- Any symmetric "map all sibling caches" policy: T->I mapping measurably hurts.
- The judged-quality preferences as a stand-in for trajectory fidelity: the
  sibling RESULTS.md explicitly separates these axes.
- The `oracle-residual-r8` ablation arm for deployment (target prefill required).

## 5. Optimal candidate and rationale

**Recommended deployable candidate for Instruct -> Thinking:**
frozen k=8 static ridge mapper (`d30d77e8…`) plus the rank-8 linear rollout
residual that takes the ridge output as its input (`ridge-r8`), i.e.
z_hat = z_ridge + B(A(z_ridge)).

Rationale, all preregistered and confirmation-tested:

1. The feature ablation confirmed `ridge-r8` on an untouched 20-chunk
   confirmation half: 0.036115 KL32, 11.5% below static ridge, paired CI
   entirely below zero. No deployable alternative input did better.
2. The concrete retained instantiation of this architecture (step-80 checkpoint
   `76b13ca0…` on mapper `d30d77e8…`) reached 0.03813 KL32 on the frozen
   28-chunk window, winning 24/28 pairs against ridge.
3. The quadratic-on-ridge result (0.035304 on chunks 29-56) shows further
   nonlinear headroom, but it is a different window and was not selected by the
   ablation's confirmation procedure; treat it as an incremental adapter lead,
   not the retained candidate.

Constraints that stand regardless of candidate:

- **Strict promotion remains NO-GO** everywhere: best measured total gap
  recovery is 48.8% (quadratic) / 42.9% (ridge + NN) against the 80% gate.
- **Ordered-pair policy required:** for Thinking -> Instruct, direct reuse beats
  the static map and mapping should be disabled.
- **Latency fails product gates** at 8K on H100 (0.92x speedup, p50 256.7 ms),
  and the hardware deviates from the L40S gate target.
- For any retained-initialization use of the plain ridge mapper, k=2 is the
  economical starting point (within one SE of k=8 on forced KL32 for I->T).

## 6. The 40-case functional truncation/scoring issue

The 40-case benchmark (`benchmarks/kv_transfer_functional_v1/`) scores a strict
final-answer form under greedy decoding with a 512-token maximum. For this
Thinking checkpoint that gate is miscalibrated:

- **Native Thinking itself truncated 35/40 cases** (mapped 34/40, direct 32/40)
  and passed only 4/40 strict. All three cached paths scored an identical 10.0%
  strict pass rate [4.0%, 23.1%].
- The strict zeros in seven of eight capability groups therefore measure whether
  generation reached the requested output form within 512 tokens, not whether
  the cache retained the prompt. Example: in `exact_recall_01` native Thinking
  reproduces the correct `X7Q-19v-K2` code inside its reasoning trace but hits
  the 512-token limit before emitting the required final form
  (`…prompt-memory-20260815T232500Z/INDEPENDENT_RECHECK.md`).
- The transparent post-hoc **answer-evidence** rescoring (search the full
  reasoning trace for the expected answer; concept cases keep their coverage
  scorer) is the valid exploratory signal, with a measured 5% no-context
  complete-evidence false-positive floor that the retention calculation
  subtracts. It is an upper-bound recall proxy and explicitly post-hoc.
- Consequence for later runs: the ridge + NN 3/40 versus ridge 4/40 strict
  difference reflects truncation behavior, not memory, and must not be used as
  a quality comparison. Any future functional comparison on this pair needs a
  raised token budget or a prospectively frozen thinking-aware scorer.

## 7. Cross-references

- Campaign narrative: `docs/kv-transfer-sibling-h100-live-results.md`
- Aggregate figure and assumptions: `results/best-results-summary-20260817/`
  (quality from the untouched feature-ablation confirmation set; timing is
  post-hoc for the same ridge + rank-8 residual architecture, not the
  feature-ablation checkpoint itself)
- Acceptance gates: `docs/mapped-cache-acceptance-protocol.md`
