# Specdec sweep: Qwen3.8-27B verifier -> Qwen3.5-0.8B draft with big->small KV/state transfer

**Status: EXECUTED 2026-10-25/26 with user go-ahead. Outcome: hypothesis falsified
(mapped drafts below native-draft acceptance, significant in all 12 cells). Results:
`results/specdec-qwen27b-drafts-20261025/RESULTS.md`. Plan-vs-execution deviations are
listed in section 8 below.**

Date: 2026-10-25. Owner: medha. Repo: `kv_cache` (branch TBD, fork from `main`).

## 0. One-paragraph summary

Mirror of the running Ultravox 70B->8B specdec campaign, on the Qwen3.5/3.8 hybrid text
stack: the **verifier is Qwen3.8-27B**, the **draft is Qwen3.5-0.8B** (secondary: 2B), and
the experimental arm initializes the draft's *entire hybrid state* (full-attention K/V +
DeltaNet conv + recurrent) from the verifier's prefill cache through a trained 27B->0.8B
mapper, so the draft's proposals agree with the verifier more often than the draft's own
native prefill. Verification keeps committed tokens exactly at 27B quality; the win
condition is **acceptance rate above the native-0.8B draft**, which converts to decode TPS
and total-latency wins. The adapter is trained on a wide mixed-domain corpus (not one
benchmark) because single-domain distillation was the proven failure mode in the Ultravox
run (MMSU 62.9% -> 53.3%). Deliverables: TPS, TTFT, and quality on a frozen multi-domain
benchmark suite, per (draft size x k x mapper arm x context length).

## 1. Why this pair, and what is different from prior work in this repo

### 1.1 Relation to existing campaigns

- `results/specdec-mapped-draft-20261025/` (Ultravox 70B->8B, currently occupying
  hannah + nipun): same question, different stack. Its phase-2 lesson list is the
  starting spec for our trainer: frozen stage-1 + low-rank residual, forward KL on
  verifier logits, **mixed-domain data**, held-out early stopping, beat-the-native gate.
- `scratchpads/1019_qwen35_9b_to_qwen38_27b_plan.md` + `kvt/qwen35*.py` (lily-lineage
  code): the typed hybrid cache (`Qwen35RowCache`-style), structured mapper
  (`qwen35-hybrid-v1` slots), loader, and fit/refine/stage-2 machinery already exist for
  the Qwen3.5 family. We **reuse all of it**, reversing direction (big->small) and adding
  the spec-decode driver.
- Lily's GLM `RowCache` pattern (per `kvt/glm5.py` reference in the 1019 plan): typed
  per-slot mapping, chunked prefill, streamed stage-1 moments, rank-16 stage-2 KL
  residual, receiver frozen. Same recipe, new endpoints.

### 1.2 Why big->small transfer can beat the native draft

In small->big transfer the mapper must *hallucinate* information the small model never
computed. Here the direction is compressive: the 27B prefill state is a superset of what
the 0.8B could compute on its own. The structural prize is 27B-specific context detail
(long-range retrieval, disambiguation) injected into a draft that is otherwise too weak
to represent it, raising token-level agreement with the verifier beyond the draft's
native ceiling. The Ultravox result says a plain ridge map is NOT enough (acceptance
-3 to -8 pts vs native); the bet of this campaign is that the fixes listed in that
result's "what it would take to win" section, applied on a cleaner same-family pair
(one pinned tokenizer convention, same hybrid architecture, same head_dim/rope), flip
the sign.

### 1.3 Geometry (from pinned HF configs)

Both are `qwen3_5_text` hybrids: 3 Gated DeltaNet layers then 1 full-attention layer,
head_dim 256, partial rotary 0.25 (first 64 of 256 dims), rope_theta 1e7, conv kernel 4,
vocab 248,320, context 262,144. **Tokenizer caution (verified 2026-10-25 via HF tree
SHAs):** Qwen3.5-0.8B/2B/9B share one `tokenizer.json` (`a73a8467...`), but
Qwen3.8-27B's differs (`9328ce9c...`), exactly as in the 9B->27B campaign. Follow the
same convention as `kvt/qwen35_loader.py::load_tokenizer`: the **verifier (27B)
tokenizer is used for every arm** (it mints the committed tokens), and stage-0 gates
assert token-ID equality on every corpus, prompt, and chat-template path before any fit.
Text backbone only (vision out of scope).

| property | Qwen3.8-27B (verifier/source) | Qwen3.5-0.8B (draft/receiver) | Qwen3.5-2B (secondary draft) |
|---|---:|---:|---:|
| layers | 64 (48 linear + 16 full) | 24 (18 linear + 6 full) | 24 (18 linear + 6 full) |
| hidden | 5,120 | 1,024 | 2,048 |
| full-attn Q heads | 24 | 8 | 8 |
| full-attn KV heads | 4 | 2 | 2 |
| full-attn head dim | 256 | 256 | 256 |
| DeltaNet key heads x dim | 16 x 128 | 16 x 128 | 16 x 128 |
| DeltaNet value heads x dim | 48 x 128 | **16 x 128** | **16 x 128** |
| mamba_ssm_dtype | float32 | float32 | float32 |

Mapper consequences (all expressible in the existing `qwen35-hybrid-v1` slot schema):

- `attn_key`/`attn_value`: 16 -> 6 full-attn layers, proportional relative depth,
  KV heads 4 -> 2 at equal head_dim. Content-space mapping: strip rotary 64 dims with
  the source's own position embeddings, map, re-apply receiver rotary (identical theta
  and partial factor, so this is the easy direction).
- `linear_conv_q`/`linear_conv_k`: identical 16x128 geometry, 48 -> 18 layer selection,
  same-phase within each 3-layer DeltaNet group, preserve all 4 lag positions.
- `linear_conv_v` and `linear_recurrent`: 48 -> 16 value-head **compression** (reverse of
  the fitted 32->48 expansion in the 9B->27B campaign); head-and-layer mixer shared over
  the 128x128 recurrent cells, nu source layers per target layer.
- 0.8B and 2B have identical state geometry except hidden size, so one capture of the
  27B side serves both drafts, and fits differ only in the target-side statistics.

### 1.4 Draft-ladder selection (why 0.8B + 2B, not 4B/9B; why not a smaller verifier)

Verifier stays 27B: it is the only big dense model in the Qwen3.8 ladder, the paired
9B->27B transfer experiment uses it (comparability), and a smaller verifier shrinks the
verifier/draft cost gap that speculation monetizes.

Draft ladder, decode cost ratio c = draft/verifier (memory-bound estimate):

| draft | c | expected native acceptance | mapped-cache headroom | map geometry |
|---|---:|---|---|---|
| 0.8B | ~0.03 | lowest | largest | KV 4->2, V-heads 48->16 |
| 2B | ~0.08 | mid | large | same state geometry as 0.8B |
| 4B | ~0.15 | high | moderate | cleanest: KV 4->4 identity, V 48->32 (reverse of the validated 32->48) |
| 9B | ~0.33 | highest | smallest | existing captures, but c caps speedup (cf. Ultravox 8B/70B c~0.11 -> only 1.28x) |

Speedup ~ E[accepted]/(k*c + 1), and the mapped cache's marginal value concentrates where
native acceptance is low. So **0.8B is the primary research vehicle** (max headroom for a
sign flip) and **2B is co-primary** (likely best absolute TPS; nearly free since it shares
the 0.8B fit's 27B-side capture). **4B is a conditional probe**, triggered only if 2B's
mapped acceptance stays below ~85%, where its KV-head-identity geometry could win the
frontier. **9B is excluded** as a draft: cost ratio too high for a speculation win.

**MTP baseline (new, important):** every Qwen3.5/3.8 checkpoint here ships
`mtp_num_hidden_layers: 1`, and the 27B repo contains the weights (15 `mtp.*` tensors
in `model.safetensors.index.json`, verified 2026-10-25). The 27B's own MTP head is the
production self-speculation baseline, needing no second model or mapper. Add arm
**N-MTP** (27B + own MTP head, standard self-spec loop) to the baseline set; if
mapped-draft cannot beat N-MTP on total latency, the practical conclusion must say so
even if it beats the two-model native draft. Caveat: `kvt/qwen35_loader.py` currently
loads `Qwen3_5ForCausalLM` without the MTP block (grep confirms no mtp path), so N-MTP
needs a small loader extension (load `mtp.*` tensors, 1-layer draft forward). If that
extension misses the schedule, N-MTP degrades to a pre-registered follow-up and the
report must state the baseline gap explicitly.

## 2. The speculative-decoding loop (what is actually new code)

Driver shape follows `~/ultravox_campaign/specdec/driver.py` (committed copy:
`results/specdec-mapped-draft-20261025/driver.py`), ported to the qwen35 loader:

- Verifier 27B BF16 on its own GPU(s); draft BF16 on a separate GPU. Greedy, k-token
  proposals, standard accept/reject with verifier forward over the k proposed tokens;
  committed tokens are always native-27B decisions (exact 27B quality by construction).
- Arms per lane:
  - **V**: native 27B, no speculation (quality/latency baseline).
  - **N-MTP**: 27B self-speculation with its own MTP head (production baseline, no draft model).
  - **N**: conventional spec decode, draft does its own prefill (the bar to beat).
  - **M**: spec decode, draft state built from the 27B prefill cache via the mapper
    (stage-1 only = diagnostic; stage-2 distilled = primary).
  - **M-tail(m=256)**: mapped state at `L-256` + draft-native replay of the last 256
    prompt tokens (cheap at 0.8B scale; pre-registered deployment arm).

### 2.1 Hybrid-state rollback (the one hard correctness problem)

DeltaNet recurrent state is not token-separable: `Cache.crop` cannot rewind a rejected
proposal, and the 1019 plan explicitly bans rollback-by-crop. The spec loop therefore
checkpoints the draft's recurrent + conv state at every **committed** boundary and
restores the snapshot on rejection before re-proposing. Cost is tiny at 0.8B scale
(18 layers x 16x128x128 fp32 recurrent ~ 18 MiB + conv ~ 1 MiB per snapshot, double
buffered). Full-attention K/V rows ARE croppable and use normal truncation. The verifier
side needs the same checkpointing for its own DeltaNet layers when it advances by k
accepted tokens then rejects the tail. **Gate A includes a bitwise test: spec loop with
forced 0% and forced 100% acceptance must reproduce native greedy outputs of draft and
verifier respectively.**

Position handling: mapped K rows are re-rotated at receiver positions; draft proposal
positions continue from the committed length, as in the existing qwen35 continue path.

## 3. Mapper training plan (large-variety data, per request)

### Stage 0: gates before any fit (reuse existing qwen35 smokes)

1. Pinned loads: add `qwen35-0.8B` (and `qwen35-2B`) to `kvt/registry.py` with 40-hex
   revisions, **and** add matching entries to
   `kvt/qwen35_loader.py::EXPECTED_GEOMETRIES`, which is fail-closed per
   `(model_id, revision)` (verified: unknown checkpoints raise "no registered Qwen3.5
   hybrid geometry"). Entries from the fetched configs: 0.8B = layers 24, hidden 1024,
   attn heads 8, kv heads 2, linear value heads 16; 2B = same except hidden 2048.
   `validate_geometry` also asserts the 3+1 `layer_types` pattern and partial-rotary 64,
   both of which the fetched configs satisfy. Loader already pins the 27B tokenizer
   (`TOKENIZER_MODEL_ID = "Qwen/Qwen3.8-27B"`) and requires transformers >= 5.8.
2. Tokenizer: pin the **27B verifier tokenizer** for all arms (small models' own
   tokenizer.json is byte-different, verified); assert token-ID equality across all
   three models on every corpus + benchmark path, including chat wrappers and stop IDs.
3. Typed-cache round trip, chunked-vs-oneshot prefill, identity bridge, immutable
   parent-cache reuse, rollback-snapshot exactness (section 2.1) on real weights.
4. Stop/EOS handling: 27B `generation_config.json` declares `eos_token_id =
   [248046, 248044]` and sampling defaults (`do_sample: true`, top-k 20, top-p 0.95);
   the 0.8B repo has **no** `generation_config.json` (both verified 2026-10-25). The
   spec loop must set greedy + explicit eos IDs itself and never rely on checkpoint
   defaults; assert identical stop-ID sets across verifier and draft.

Verified parameter counts (HF safetensors metadata): 27B = 27.78B params = 51.7 GiB
BF16 (the ~54 GB figure stands), 0.8B = 0.87B = 1.6 GiB, 2B = 2.27B = 4.2 GiB; packed
27B+2B = 56 GiB, leaving 24 GiB headroom on an 80 GiB H100, confirming section 4.3's
packing claim.

### Stage 1: ridge state fit (27B -> 0.8B), streamed moments

- Corpus: canonical `domain:generic-mix` (code, meetings, web, puzzles, chat), 200 train
  + 32 heldout docs, max len 32,768, pinned manifests, zero benchmark contamination.
- Capture 27B and 0.8B states in parallel over the same documents; attention rows at
  stride 16 in content space; DeltaNet conv/recurrent snapshots every 512 committed
  tokens; FP64 streamed moments; uncentered ridge.
- Sweep (stage-1 grid, cheap, one GPU-pair each):
  `nu in {2, 4}` x `lambda in {0.01, 1, 10}` for attention slots; recurrent/conv mixer
  `nu in {2, 4}` same-phase. Select on heldout boundary-logit KL + 32-token teacher
  agreement (greedy 27B continuation), never on benchmarks.

### Stage 2: distilled residual, trained for verifier agreement on MIXED domains

This is where the Ultravox run failed and where the budget goes.

- Frozen stage-1 base + **rank-16 zero-init low-rank residual** per slot family
  (~<2M params at this scale; step 0 = stage 1 is always an eligible checkpoint).
- Loss: forward KL of the draft's next-token distribution against **27B teacher top-64
  logits** along 27B greedy continuations (32-64 steps/sample), the direct proxy for
  acceptance.
- Data (the "large variety" requirement, ~3,000 training prompts, frozen manifests):
  - generic-selfstudy prompts (chat/instruct), ~1,000;
  - code continuation (The Stack-derived slice already in generic-mix), ~500;
  - math word problems (GSM8K-train style, NOT MATH-500), ~400;
  - long-document QA prompts built from fineweb-edu windows at 4k/16k/32k, ~600;
  - meeting/summarization prompts (QMSum-train only, test meetings excluded), ~250;
  - multiple-choice reasoning (ARC/LogiQA2 **train** splits), ~250.
  - Held out: 100 prompts stratified over all six families; early stop on heldout KL
    every 5 steps, patience 4, hard cap 640 steps, AdamW 3e-4, eff. batch 8, seed 0.
- Pre-registered stage-2 ablation arms (one knob each, as in distill-v2):
  r16-mix (primary), r32-mix, r16 single-domain control (chat-only, expected to lose
  out-of-domain), r16 hard-CE loss control, mlp-bottleneck-64 capacity probe,
  **r16-rollout**: 25% of steps use draft-sampled prefixes (rollout-aware, keeps the
  draft aligned after its own mistakes - escalation #2 from the Ultravox postmortem).
- Selection: mean accepted-prefix length vs teacher tokens on the heldout 100
  (acceptance proxy), never benchmark accuracy.

### Promotion gate (go/no-go before the full sweep)

On 20 heldout prompts, real spec loop, k=4: **mapped-draft mean acceptance > native-draft
acceptance**. If it fails after the ablation arms, ship the honest negative with the
domain/loss controls, as in the Ultravox report, and skip the full grid (run the reduced
reporting grid in section 4.4 instead).

## 4. The sweep

### 4.1 Axes

| axis | values | notes |
|---|---|---|
| draft | 0.8B (research primary), 2B (deployment co-primary), 4B (conditional, see 1.4) | 0.8B and 2B share one 27B-side capture |
| mapper arm | V, N-MTP, N, M-stage1, M-distilled, M-tail256 | section 2 |
| k (proposal length) | 2, 4, 8 | match Ultravox grid for comparability |
| prompt context | ~1k (short QA), 8k, 16k, 32k | long contexts are where mapped prefill also buys TTFT |
| decoding | greedy (primary); temp 0.6/top-p 0.95 verification (secondary, 1 lane) | |

Not swept (frozen): max_new_tokens 256 for QA lanes / 1,024 for generation lanes,
BF16 everywhere (no NF4: the Ultravox postmortem attributed exactness noise to NF4
batch-shape numerics), batch 1, seed 0, 1 warmup per lane.

### 4.2 Benchmarks and metrics

Quality is pinned to the verifier under greedy verification, so quality rows mostly
demonstrate parity; the sampled-verification lane and any early-exit variants make
quality a real column. Frozen suite (names = existing repo benchmarks):

| group | benchmark, rows | why |
|---|---|---|
| short QA | ARC-Challenge 500 (generative letter), LogiQA2 screen | acceptance in-domain-adjacent (both exist as kvt benchmarks; OBQA is NOT in kvt/benchmarks and is not used here) |
| math | MATH-500 (500) | long structured generations stress acceptance |
| code | BigCodeBench 200-item screen (frozen scorer) | generation + pass@1 quality |
| long-context QA | QuALITY d50q10 (500) and LongBench2_28k (97) at 8k-32k | TTFT story + acceptance on long prompts |
| summarization | QMSum 100-item canonical | out-of-domain acceptance probe |

Per lane and arm, report (same schema as `ultravox-70b-8b-specdec-benchmark/v1`, new
`qwen27b-specdec-benchmark/v1`):

- **TPS**: median + p90 decode TPS, end-to-end tokens/total-seconds;
- **TTFT**: median + p90 (verifier prefill + draft state build + first verification);
  plus the standalone split-GPU TTFT harness at 1k/8k/16k/32k on needle2s, 10 warmups
  x 30 reps, to isolate the prefill-vs-map cost;
- **acceptance**: mean + median acceptance rate, mean accepted-prefix length;
- **quality**: benchmark score with 95% bootstrap CI (paired by item across arms),
  exact-match-vs-native-27B token rate, loop/out-of-budget/unparseable counts;
- overheads: mapper apply ms, rollback-snapshot ms, peak GPU memory;
- provenance: mapper SHA-256, manifest digests, git SHA, per-item JSON.

### 4.3 Lane layout on the free half of the fleet

The Ultravox campaign nominally occupies hannah (4x H100) + nipun (4x H100). This
campaign uses the other half and must not preempt those two nodes:

| host | GPUs | role |
|---|---:|---|
| deepseek_host 209.20.157.40 | 8x H100 | stage-0 smokes; stage-1 capture + 6-arm grid; stage-2 training (6 arms, 1 GPU-pair each); then benchmark farm |
| megha 192.222.52.111 | 2x H100 | tokenizer/rollback exactness tests; TTFT harness; short-QA lanes |
| lily 68.209.74.213 | 2x H100 | teacher top-64 logit generation; then QMSum + sampled-verification lane |

27B BF16 is ~54 GB. Two packing modes:

- **paired mode** (canonical TTFT + decode numbers): verifier on one H100, draft on a
  second; matches the Ultravox protocol and the split-GPU TTFT harness.
- **packed mode** (throughput for screens/training data): 27B (54 GB) + 0.8B (~2 GB) or
  2B (~4 GB) fit on ONE 80 GB H100 with ~20 GB headroom for 8k-context caches. Packed
  lanes are used for teacher generation, acceptance screens, and short-context
  benchmarks; every reported TTFT/TPS table row comes from paired mode only, and the
  mode is recorded per lane.

Packed mode turns deepseek_host into up to 8 screen lanes or 4 paired benchmark lanes;
12 GPUs total = 6 paired lanes, or up to 12 packed lanes at short context.

### 4.3.1 Parallelization plan

Dependency DAG (letters referenced in the lane tables below):

```mermaid
graph LR
  A["A: registry pins + downloads (all hosts)"] --> B["B: stage-0 gates: tokenizer, cache round-trip, rollback bitwise"]
  A --> C["C: 27B-side capture, generic-mix 200+32 docs"]
  A --> D["D: 0.8B/2B-side capture, same docs"]
  A --> T["T: 27B teacher greedy + top-64 logits, ~3k prompts"]
  C --> E["E: stage-1 grid, 6 arms x 2 drafts"]
  D --> E
  B --> F
  E --> F["F: stage-2 residual arms, 6 x 2 drafts"]
  T --> F
  F --> G["G: promotion gate, 20 heldout, k=4"]
  B --> H["H: baseline lanes V, N, N-MTP (mapper-independent)"]
  G --> I["I: full benchmark grid, M arms"]
  H --> I
  I --> J["J: aggregate report + plots"]
```

Key parallelism facts exploited:

1. **Baselines never wait for the mapper.** V, N, and N-MTP lanes (and the split-GPU
   TTFT harness) depend only on stage 0, so they run during stage-1/2 training. By the
   promotion gate, every baseline number is already banked, and gate failure still
   yields a complete N-vs-V-vs-N-MTP report.
2. **One 27B capture feeds both drafts.** C is done once; D is two cheap small-model
   passes; E/F fan out per draft from the same immutable capture manifests.
3. **Teacher generation (T) is independent of capture (C/D)** and starts immediately
   after pins on lily, packed mode, both GPUs.
4. **Benchmarks shard by (benchmark x k x draft), not by item ranges**, so lanes are
   embarrassingly parallel; long-context documents stay whole within a lane for cache
   reuse.

Per-phase lane map (ds = deepseek_host GPUs 0-7, mg = megha 0-1, ly = lily 0-1):

**Phase 1 (T+0:00-1:30), 12/12 GPUs busy**

| lane | GPUs | work |
|---|---|---|
| B gates | mg0-1 | tokenizer identity, typed-cache round trip, rollback bitwise test (0.8B first, then 2B) |
| C capture | ds0-3 | 27B prefill capture, generic-mix docs sharded 4 ways, snapshots every 512 tokens |
| D capture | ds4-5 | 0.8B + 2B captures, same doc shards |
| T teachers | ly0-1, ds6-7 | packed 27B lanes, teacher greedy + top-64 logits over ~3k mixed prompts |

**Phase 2 (T+1:30-2:30), stage-1 grid**

| lane | GPUs | work |
|---|---|---|
| E fits | ds0-5 | 6 stage-1 arms (nu x lambda) x 2 drafts = 12 fits, CPU/GPU moments; ~2 fits per GPU, sequential |
| H baselines | mg0-1 (paired) | split-GPU TTFT harness 1k/8k/16k/32k; then V + N short-QA lanes |
| T finish | ly0-1, ds6-7 | teacher completion + manifest freeze |

**Phase 3 (T+2:30-4:30), stage-2 arms**

| lane | GPUs | work |
|---|---|---|
| F train | ds0-5 | 6 residual arms x 0.8B on ds0-5 (packed, 1 GPU each); 2B arms queue behind them |
| H baselines | mg0-1, ly0-1 | N and N-MTP lanes over the full benchmark suite, k=2/4/8 (paired on mg, packed screens on ly) |
| G prep | ds6-7 | heldout acceptance-proxy evaluator, runs each arm's checkpoints as they land |

**Phase 4 (T+4:30-5:00), promotion gate**: ds6-7 run the 20-prompt real-spec-loop gate
for the best 0.8B and 2B arms; everything else continues benchmarks.

**Phase 5 (T+5:00-7:30), full grid.** Remaining cells = M-stage1/M-distilled/M-tail256
x k x draft x benchmark. 6 paired lanes (ds as 4 pairs + mg + ly), sharded by benchmark
group; packed lanes for 1k-context screens if queues back up. Priority order: winner
draft first, ARC -> MATH-500 -> QuALITY -> LongBench2 -> BigCodeBench -> QMSum, so the
headline table completes earliest.

**Phase 6 (T+7:30-8:00)**: aggregation on the Mac/CPU, no GPU dependency.

If hannah/nipun are confirmed free (both read 0% util at the 2026-10-25 17:26 PDT
check), they become 4 extra paired lanes in phase 5 and the 2B stage-2 queue moves
there in phase 3, cutting ~1.5 h. This is opportunistic: coordinate with the Ultravox
campaign owner first, never preempt.

Failure-isolation rules: every lane writes `RUN_ROOT/runs/<lane>.json` with argv, env,
manifest + mapper digests (same contract as `tools/qwen_campaign_overnight.py`);
lanes are idempotent and resumable per item; a dead node's lanes re-queue onto
deepseek_host; `--keep-going` semantics at the aggregate step with explicit pending
markers.

### 4.4 Schedule (target ~8 h wall clock; phases = section 4.3.1)

1. **T+0:00-1:30** phase 1: pins + downloads, stage-0 gates (megha), 27B/draft captures + teacher generation in parallel (deepseek_host, lily).
2. **T+1:30-2:30** phase 2: stage-1 grid (12 fits), TTFT harness + first baseline lanes.
3. **T+2:30-4:30** phase 3: stage-2 residual arms; baselines (N, N-MTP, V) complete across the suite meanwhile.
4. **T+4:30-5:00** phase 4: promotion gate (go/no-go per draft).
5. **T+5:00-7:30** phase 5: mapped-arm benchmark grid (baselines already banked).
   Reduced grid on gate failure: k=4 only, ARC + MATH-500 + QuALITY-8k, all arms, for the negative report.
6. **T+7:30-8:00** phase 6: aggregate report: tables + acceptance/TPS/TTFT plots, commit to
   `results/specdec-qwen27b-to-0p8b-<date>/`.

## 5. Success criteria

1. **Primary**: M-distilled mean acceptance > N (native draft) on >= 4 of 5 benchmark
   groups at the best k, including at least one long-context group.
2. **Secondary**: M-distilled median total latency < N at its best k, and
   M best-arm >= 1.3x decode TPS vs native 27B.
3. **Floor**: every spec arm's quality statistically ties native 27B under greedy
   verification (parity check, not a result), and total latency < native 27B.
4. **TTFT bonus** (reported, not gating): at 16k-32k contexts, M arms shave draft
   prefill out of the critical path vs N (the draft reuses the verifier's prefill
   instead of doing its own).
5. Out-of-domain: QMSum acceptance gain within 3 pts of in-domain gain (no v1-style
   domain collapse).

## 6. Risks

- **Ultravox precedent is negative**: ridge-mapped drafts lost acceptance everywhere.
  Mitigations are the entire stage-2 design; the honest-negative path is pre-registered.
- **Capacity ceiling**: a 0.8B head may be unable to express 27B context detail even
  with perfect state; the mlp arm and the 2B draft probe this. If 0.8B saturates low,
  the 2B draft becomes primary.
- **Rollback bugs** silently corrupt DeltaNet state and show up as acceptance noise,
  not crashes; hence the forced-acceptance bitwise gate before anything else.
- **48->16 value-head compression** may be the binding information bottleneck;
  stage-1 diagnostics report per-slot heldout NRMSE so an unmappable slot is excluded
  (attention-only M is a pre-registered fallback arm).
- 0.8B/2B are multimodal checkpoints; text-only loader must validate geometry exactly
  as `kvt/qwen35_loader.py` does for 9B/27B.
- geesefs `/workspace` stalls (see lily branch claim-retry fix): keep per-lane artifacts
  on local NVMe, sync once at lane end.

## 7. Pre-launch checklist (historical; campaign executed with user go 2026-10-25)

- [x] `qwen35-0.8B` (+ `qwen35-2B`) pinned in registry (commit 13fc3274). Revisions fetched
      2026-10-25 from the HF API (verify = main at pin time):
      `Qwen/Qwen3.5-0.8B @ 2fc06364715b967f1860aea9cf38778875588b17`,
      `Qwen/Qwen3.5-2B @ 15852e8c16360a2fea060d615a32b45270f8a8fc`
- [x] confirm fleet occupancy at launch time (re-verified at go: user supplied console screenshot; qwen 3.5 2->9 box excluded). Checked 2026-10-25 17:26 PDT: deepseek_host
      (8x), megha (2x), lily (2x) all reachable and 0% util / 0 MiB. hannah + nipun also
      showed 0% util at check time (the Ultravox campaign lanes were between runs or
      finished) - re-confirm with the user before touching them
- [x] environment readiness (checked 2026-10-25 17:36 PDT; vllm-venv used in execution):
  - deepseek_host: repo at `~/kv_cache` but origin is a LOCAL BUNDLE
    (`~/medha72b.bundle`) on the 72B-sweep line (head `00fa7cd7`, dirty tree) - this
    campaign must sync the current branch by new bundle/push and must not clobber that
    work; venvs: `~/kv-venv` tf 4.57.3 (too old for qwen35 loader), `~/vllm-venv` tf
    5.17.0 + torch (meets the >= 5.8 requirement, reuse or clone it)
  - HF caches: 27B + 9B already present on deepseek_host, megha, and lily;
    **0.8B/2B are cached nowhere** and must be downloaded in phase 1 (~6 GB total/host)
  - disk: 23T free (deepseek_host), 5.2T (lily), 4.9T (megha) - ample
  - hannah also carries kv-venv/vllm-venv with the same versions (fallback host)
- [x] corpus pinned: generic-mix FineWeb (stage 1) + generic-selfstudy sha-pinned jsonl (stage 2); teacher = on-the-fly 27B logits (section 8, deviation 4)
- [x] N-MTP formally deferred (section 8, deviation 2; RESULTS.md records the baseline gap)
- [x] stage-0 gates green: CPU suites pass
      locally on python3.11 (`test_qwen35{,_map,_loader,_fit,_continue,_refine,_stage2_objective}`:
      92 passed, 1 skipped), so the mapper/cache/fit surface is healthy before any
      direction-reversal changes
- [x] user go-ahead given 2026-10-25 18:06 PDT ("okay go for it, you can use all the gpus that remain")

## 8. Plan-vs-execution deviations (recorded post-campaign, 2026-10-26)

What ran matched the plan's core protocol (pins, gates, stage-1 ridge, stage-2
verifier-KL residual with early stopping, V/N/M arms, per-sample exactness,
TPS/TTFT/quality/acceptance outputs, paired bootstrap). Deviations:

1. **Scale cuts for wall-clock**: stage-1 used 96 docs (plan: 200+32) and stage-2 used
   the 230-row receiver-policy corpus (plan: ~3,000 mixed prompts with explicit code/
   math/long-doc shards). The acceptance gap to native (-5 to -9 pts) is far larger
   than plausible data-scaling gains given stage-2 moved acceptance only +1-2 pts while
   halving its own objective; the conclusion is robust to this cut, but a full-corpus
   rerun is the cheapest follow-up if anyone disputes it.
2. **Arms dropped**: N-MTP (loader extension deferred, as pre-registered), M-tail256,
   sampled-verification lane, and the long-context (8k-32k) benchmark groups. The TTFT
   story at long context is therefore measured only indirectly (draft-setup 10 ms vs
   66 ms prefill at ~100-token prompts).
3. **Benchmarks**: quality groups (MATH-500, BigCodeBench, QuALITY, LongBench2, QMSum)
   were not run because greedy verification pins quality to the verifier; lanes used
   ARC/HellaSwag/LogiQA2/PIQA where acceptance, the live variable, is measured.
4. **Teacher logits**: no separate top-64 store; stage-2 computes full-vocab KL
   against the 27B on the fly (TeacherMemo), a strictly stronger signal.
5. **Infra**: lily host lost to a fabricmanager failure (needs reboot); hannah/nipun
   were free and took baseline lanes; the Ultravox campaign reappeared mid-run on
   deepseek GPUs and was never preempted. 4B draft and hannah-expansion arms unused.
6. **Cost-ratio assumption falsified**: measured batch-1 decode cost ratio ~0.75
   (not ~0.03); section 1.4's TPS math only holds for batched/compiled serving.
