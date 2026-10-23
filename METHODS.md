# METHODS.md — the three KV-transfer methods exactly as implemented

> **Current state (lily-merge 2026-10-23).** The canonical generic map is KVLingo with token-identity features:
> `sup1k_tok` for GQA sources (Qwen3; Mistral: `sup1k_nu16_tok`), the explicit non-token `sup1k_s2` (Qwen3.5 sources)
> and `sup1k` (GLM / MLA sources) until a GPU smoke of their token-feature twins; specification and decision log:
> `docs/CANONICAL_RECIPE.md`. Every pair's stage-1 pool and stage-2 prompt set are its own, named in its `[data]`
> table and counted with its own tokenizer (docs/DATA.md, docs/MIGRATION.md). The legacy sections below (FineWeb
> selection, the 1013 sweep, file:line references into the pre-cleanup toolkit) are history.

What the code in `kvt/` does **right now** (checkout `lily` at `a8d7c88a`, 2026-10-14) for **ridge**, **HeteroFold** and
**KVLingo** (`ridge_distill`), how the 1013 sweep's **generic** (FineWeb) and **task-specific** maps instantiate them,
how a fitted map is applied at inference, and the matched **A + LoRA (task)** comparison arm. Every rule and number
below was read from the code or from the run-config JSONs / stored fit records; `file:line` points at it. Where a
document (CLAUDE.md, `instructions/*.md`, reports, in-code docstrings) says something different, the code wins and the
difference is listed in §8.

Realised values (selected k, selected / stop steps, KL curves, items used) were read from the 1.7B→8B fit records on the
pod (`$KVT_MAPPER_ROOT/1.7B-to-8B/selection-*.json`, `selection-*.config.json`, the `artifact_json` metadata in each
mapper's safetensors header, `$KVT_ROOT/reason_mappers/*.lora.json`) on 2026-10-14. Wall times are the ones in the
training cards of `reports/1013_sweep.md` (update 2, `374e6fe3`), because the config records do not store wall time.
The generic fits ran at git `c26918ca`, the task fits at `bb912a65`, and the LoRA fits at `595b9804` / `c2bce5b0`.
All of them ran on `cuda:0` (NVIDIA H200) in bf16. The later method-code commits listed in §9 (`2ec14c39`, `56bf19ae`)
change only memory use and crash-resume, not the computation.

Notation: **A** = prefill (source) model, **B** = decode (target) model. P1 = Qwen3-1.7B → Qwen3-8B. §10 covers the
non-Qwen GLM-4.7-Flash → GLM-5.3 pair (1018, MLA + DSA receiver).

| model | registry pin | decoder layers | KV heads × head_dim | query heads | hidden |
|---|---|---|---|---|---|
| A = `1.7B` | `Qwen/Qwen3-1.7B` @ `70d244cc…` (`kvt/registry.py:31-34`) | 28 | 8 × 128 | 16 | 2048 |
| B = `8B` | `Qwen/Qwen3-8B` @ `b968826d…` (`kvt/registry.py:39-42`) | 36 | 8 × 128 | 32 | 4096 |

---------------------------------------------------------------------------------------------------------------------
## 1. Shared machinery

### 1.1 Map format and the RoPE-free ("content") key space
* A map is a `TransferMapArtifact`: for every B layer `t` (36 of them) a `TargetLayerMap` with one fixed tuple of A
  source layers `S_t`, shared by K and V, and 8 `LinearHeadMap`s for K plus 8 for V (`kvt/mapper.py:69-116`). Each head
  map applies `y_h = (x − x_mean) @ W_h + y_mean_h` (`kvt/mapper.py:35-66`). Here `x` = the concatenation, over
  `s ∈ S_t` in the stored order, of A's layer-`s` cache flattened over **all 8 KV heads**, head-major (`(head, dim)`),
  so `dim x = |S_t| · 1024` (`kvt/mapper.py:1296-1319`, `1335-1339`). `W_h` is `[|S_t|·1024, 128]`, and all 8 head maps
  share `x_mean` (one joint solve, sliced per head: `kvt/mapper.py:961-1004`, `737-755`). K and V use different
  weights but the same `S_t`.
* **Keys are mapped in content space.** Qwen3 caches `RoPE(k_norm(k_proj(h)))`. Every capture and every mapping
  strips A's RoPE with A's own rotary tables (`QwenRotaryAdapter.strip_keys`, `kvt/modeling.py:93-132`), so the
  features are `k_norm(k_proj(h))` (up to bf16 rounding). The mapped keys are content-space B keys, and **B's RoPE is
  re-applied at their absolute positions** (`kvt/mapper.py:244-268`). Values carry no RoPE and are mapped as they are.
* Fits capture both models with `capture_content_cache` (`kvt/calibration.py:331-385`). Each document is one bf16
  forward with `use_cache=True` and `logits_to_keep=1`. The keys are RoPE-stripped in fp32 and stored in bf16. Only
  every `stride`-th position is kept (`[:, :, ::stride]`, positions 0, s, 2s, …; `kvt/calibration.py:376-381`). The
  base-document captures go through a shared capture store (`kvt/capstore.py`, `/dev/shm/kvt-cap`). It is exact, the
  stored tensors *are* `capture_content_cache`'s output (`kvt/capstore.py:1-23`), and the A and B captures are taken
  from identical tokens (`kvt/learn.py:73-87`).
* `key_renorm` (re-imposing B's `k_norm` invariant on mapped keys) defaults to off everywhere (`kvt/distill.py:109`,
  `kvt/arm.py:90`). No 1013 map uses it.

### 1.2 Stage-1 sufficient statistics (all three stage-1 fits on a GPU)
On an accelerator fit device (`--fit-device cuda:0`, as in all 1013 fits), every stage-1 closed form reads its data
from **streamed float64 sufficient statistics** (`KVT_STAGE1_MOMENTS` defaults to on: `kvt/learn.py:56-70`;
scheme tag `suffstats-fp64-v1`, `kvt/suffstats.py:35`, recorded as `stage1_stats` in every 1013 record):
* There is one `MomentAccumulator` per kind (K, V). It holds, in fp64 on the GPU, the full source Gram over all
  28·1024 source features, the cross moments with all 36·1024 target features, the per-target-layer target blocks,
  the feature sums and N (`kvt/suffstats.py:53-130`).
* The rows are streamed in chunks of 4,096 (`KVT_SUFFSTATS_CHUNK_ROWS`, `kvt/learn.py:107-108`). Accumulation is
  around a fixed shift (the first chunk's mean), which avoids cancellation (`kvt/suffstats.py:120-130`).
* Any fit's design block is read off by index (`blocks(S_t, t, center=…)`: centered, or raw second moments for the
  uncentered KVLingo base; `kvt/suffstats.py:149-172`).
* These fits equal the full-tensor fits to float tolerance, not bitwise (`kvt/suffstats.py:21-26`). The full-tensor path
  (CPU fit device, or `KVT_STAGE1_MOMENTS=off`) builds an fp32 design (`kvt/mapper.py:1164-1191`).

### 1.3 FineWeb document selection (generic maps)
* Corpus pin: `HuggingFaceFW/fineweb-edu`, config `sample-10BT`, split `train`, rev `87f09149…`, `id_key="id"`
  (`kvt/registry.py:57-64`).
* **Selection key** per row = `sha256(namespace \0 dataset \0 split \0 row_index \0 id \0 sha256(text.strip()))`, with
  namespace `qwen3-kv-transfer-v1` (`kvt/data.py:87-101`). Candidates are sorted by this key (`kvt/data.py:175`); the
  persistent token-count cache gives the same order (`kvt/tokcache.py:495-527`).
* **Eligibility / truncation** (`select_calibration_tokens`, `kvt/calibration.py:97-208`):
  * eligibility length `elig = max(context_len, draw_len)` (`:125`);
  * oversample = 8 at ≤ 1k tokens, else `8·(elig//1024)²` candidates per requested doc, capped by `scan_limit` (`:126-131`);
  * candidates are tokenised without special tokens, docs shorter than `elig` are dropped, and the survivors are
    **truncated** to `context_len` (`:195`; `kvt/data.py:225-255`);
  * the first `n_train` eligible docs in key order are the training docs and the next `n_select` the selection docs (`:208`).
* **Extra pool** `rows250k-2250k` (FineWeb rows [250k, 2.25M), past the rows [200k, 250k) that the legacy synthetic
  needle evals reserved as haystacks: that reservation is dropped for every new pin, 2026-10-23;
  `kvt/fineweb_long.py:36-38`, `kvt/registry.py:70`). When the primary window `[0, scan_limit)` has fewer than
  `n_train + n_select` eligible docs, the whole window is ranked first. The pool's eligible docs are then appended in
  the same key order, skipping any whose content hash equals a primary-window row (`kvt/calibration.py:188-194`,
  `211-243`). No dedupe, no chat wrap.
* **Learned-stage docs** (`disjoint_docs`, `kvt/calibration.py:252-306`):
  * `overlap="exclude"` (the default) drops any doc whose first 256 tokens equal a base doc's;
  * **`overlap="allow"` (1013 generic) does no exclusion**: it takes the first `n_train + n_heldout` docs of the corpus
    in key order at the stage-2 length (eligibility `max(length, draw_length)`), whether or not they are base docs,
    and never computes the base selection (`:265-280`);
  * with `heldout_first=True` (used by both learned stages) the **first `n_heldout` docs are held out and the next
    `n_train` train** (`:278-279`). The FineWeb extra pool stays attached but is read only if the primary window runs
    short (it does not at 1,024 tokens).

### 1.4 Task corpora, task items and traces (task-specific maps)
* **Task data file** `$HF_HOME/kvt-raw/taskdata/<bench>-v1.json` (`kvt/taskdata.py:308-310`). Its sha256 is the corpus
  pin's revision, so it enters `calib_key` (`kvt/task_corpus.py:33-39`). It is built as follows (`kvt/taskdata.py:262-299`):
  * documents that collide with an eval document (whitespace-free lower-cased full-text key or 2,000-char prefix key,
    `:94-98`) are dropped;
  * documents whose prefill span is over 32,768 tokens are dropped (never truncated);
  * there is one item per (document, question);
  * **val** = documents taken in a seed-0 shuffle of the sorted ids, added while the val item count is below
    `min(100, max(4, round(0.1·items)))` without passing 100 (`:235-253`). For LongHealth val = the 2 val patients;
  * **train items** = a `random.Random(0)` shuffle of the id-sorted list, capped at the first 1,280 (`:256-259`,
    `:349-359`). Val items are in seeded order.
* **Stage-1 task documents** (`corpus="task:<bench>"`, `kvt/task_corpus.py:50-85`) are the train split's documents
  (all of them, not only those of the capped items). The text is the prefill span `"<|im_start|>user\n" +
  context.strip() + "\n\n"` (`kvt/taskdata.py:78-83`), at natural length (refused if > 32,768, never cut), in `doc_id`
  order, taken while the running total stays ≤ `token_cap`. The **val** documents are the k-selection / held-out NRMSE
  docs. Counts must equal the config's `n_train` / `n_select` (`:81-84`).
* **Traces**: B's native thinking-on generations for the `<bench>_task_train/_val` items. The trace file must be
  unique at seed 0, `max_new = trace_tokens + 64 = 1088`, native full (`kvt/task_stage2.py:42`, `67-89`).
* **`TraceItem`** (`kvt/task_stage2.py:45-63`, `92-137`): `ids = build_ids(item)` (prefix | question + `<|im_end|>\n<|im_start|>assistant\n`)
  `+ trace[:1024]` (the trace re-tokenised). `split` = prefix length (the mapped span), `q_len` = question + header
  tokens, `t_len` = kept trace tokens. **`rows = [q_len−1, q_len−1+t_len)`** are the continuation logit rows that
  predict the kept trace tokens. Looped traces are dropped (counted). A missing trace is an error.

### 1.5 Early stopping (one rule for everything)
`PatienceTracker(patience, min_delta)` (`kvt/early_stop.py:43-70`). A check is a new best iff
`kl < best·(1 − min_delta)`, and NaN never is. Otherwise `bad += 1`, and the run is exhausted once `bad ≥ patience`. The
best check's state is kept. Step 0 (the untrained stage-1 map, or A itself for the LoRA arm) is always the first check.
1013 uses patience 4 and min_delta 0 everywhere.

---------------------------------------------------------------------------------------------------------------------
## 2. ridge

### 2.1 The map
* **Source layers**: `S_t` = the top-k source layers by **layer score**, sorted by descending score with ties to the
  lower index (`kvt/layer_selection.py:341-355`). The same `S_t` is used for K and V.
* **Layer score** of the pair (s, t): **same-head** ridge probes (A head h → B head h, 128 → 128, λ = 1e-6:
  `kvt/learn.py:34`) for K and for V. `R² = 1 − SSE/SST` per output dim, averaged over dims and the 8 heads, gives
  `mean_r2 = (R²_K + R²_V)/2`. The probes are fitted and scored **in-sample on the training rows**
  (`kvt/layer_selection.py:186-254`). The moment form is `kvt/layer_selection.py:257-310`: fp32 Cholesky solve, then
  SSE / SST from the fp64 moments. SST is always formed in ≥ fp32, scorer tag `r2-float-sst-v2`
  (`kvt/layer_selection.py:74-94`).
* **Solve** per (t, kind): a centered affine ridge `(Xcᵀ Xc + λ I) W = Xcᵀ Yc` with **λ = 0.01 added to the
  unnormalised Gram** (a sum over all N rows, no 1/N), no standardisation (`std0` in every file name).
  * `x_mean`, `y_mean` = the feature means;
  * the fp64 moments are cast to **fp32** and solved with Cholesky (`cholesky_ex`), falling back to `linalg.solve`;
  * if the fp32 result is non-finite, the system is re-solved in fp64 and cast back (`kvt/ridge.py:97-103`, `200-272`;
    `kvt/mapper.py:758-821`);
  * `RunConfig` refuses any λ ≠ 0.01 (`kvt/runconfig.py:259-260`).
* **Shapes** per target layer and kind: `W [k·1024, 1024]` (8 × `[k·1024, 128]` head slices), `x_mean [k·1024]`,
  `y_mean [1024]`.
* No learned stage: `RunConfig` refuses one (`kvt/runconfig.py:263-264`).

### 2.2 Stage 1 = the whole fit (`_learn_ridge_from_moments`, `kvt/learn.py:319-397`)
1. Select the base + selection docs (§1.3 or §1.4).
2. Capture both models on the base docs at the capture stride (shared store).
3. Accumulate the fp64 K and V moments, score the layer matrix and **fit every candidate k ∈ {1, 2, 4}**, with no early
   stopping (`kvt/learn.py:360-375`).
4. Compute the held-out NRMSE per selection doc. This is a **diagnostic only**: `sqrt(Σ(pred−ref)² / Σref²)` over K
   and V, in content space, without RoPE (`kvt/select_k.py:53-106`).
5. Choose k by the canonical rule.

**Canonical k rule** (`kvt/select_k.py:176-330`), per selection doc of length L:
1. Take A's stride-1 content cache of the whole doc and slice it to `[0, L−2)` (`:272-274`).
2. Map it with every candidate, applying B's RoPE at positions `0…L−3` (`:277-279`).
3. B decodes token `L−2` at position `L−2` on that cache (`decode_boundary`). The score is the cross-entropy of token
   `L−1` (`:284-286`).
4. Secondary: per decoder layer, the cosine between B's last-position attention output (the `o_proj` input) on the
   mapped cache and B's native forward over `tokens[:-1]`, averaged over layers (`:269-271`, `292-294`).
5. Tertiary: the CUDA-synced wall time of the mapping.
6. Average over docs, then pick `min(NLL, −cosine, ms, k)` (`:320-321`). A candidate with a non-finite NLL is invalid.

The decision is written to `selection-….json` and reused while the candidate set (k values and digests), rule and dtype
are unchanged (`:213-226`). It is never selected on eval benchmarks.

---------------------------------------------------------------------------------------------------------------------
## 3. HeteroFold

### 3.1 Stage 1: Recolor (moment matching) on a fixed neighbourhood
* **Source layers** (`layer_alignment_neighborhood`, `kvt/mapper.py:611-626`): `π(t) = round(t·(28−1)/(36−1))`,
  0-indexed. The neighbourhood is `{π−4, π, π+4}`, clipped to `[0, 27]`, de-duplicated and sorted. That gives 3 layers
  for every target layer except t = 0 → `{0, 4}` and t = 35 → `{23, 27}` (the clip collapses them; confirmed in the
  stored map). There is no k sweep: the selection JSON stores the sentinel `selected_k = 0` (`kvt/learn.py:633`, `721-727`).
* **Solve** per (t, kind) (`fit_heterofold_map_from_moments`, `kvt/mapper.py:824-885`; `kvt/moment_match.py:103-138`):
  * Read the centered moments of the neighbourhood design; take **population** covariances (÷N) `Σx [p,p]`,
    `Σy [1024,1024]`, `Σxy [p,1024]`, with `p = |S_t|·1024`, and cast them to **fp32**.
  * `M = Σx^{-1/2} Σxy Σy^{-1/2}`; thin SVD `M = U S Vᵀ`; `R = U Vᵀ`; **`A = Σx^{-1/2} R Σy^{1/2}`**.
  * The map is `y = (x − μx) A + μy`, which matches B's layer mean and covariance (all 8 heads jointly).
  * Matrix powers use `eigh` with eigenvalues floored at `jitter·(mean diag + jitter)`, jitter = 1e-6
    (`kvt/moment_match.py:36-47`, `122-123`). The stored `ridge_lambda` field holds this jitter.
  * The solve requires `p ≥ 1024` (`kvt/mapper.py:859-860`).
* Same base docs, stride and captures as ridge. The Recolor base is cached in `_base_cache` under the exact tokens,
  settings and GPU (`kvt/learn.py:689-711`). It is scored by the held-out NRMSE on the selection docs (diagnostic,
  `kvt/learn.py:766`).

### 3.2 Stage 2: rank-16 attention-output calibration, corpus version (`calibrate_artifact`, `kvt/attn_calib.py:566-941`)
* **What is trained**: per target layer and per role (K, V), a low-rank correction on the Recolor **output**, in content
  space and before RoPE: `ŷ = y0 + (y0 B) G`, with `B ∈ R^{1024×16}` initialised `N(0, 0.02²)` and `G ∈ R^{16×1024}`
  initialised to **0**, so training starts exactly at Recolor (`kvt/attn_calib.py:760-782`). The B matrices are drawn
  in layer order, K then V, after seeding (`kvt/learn.py:167-176`). After training the correction is **folded**:
  `coef ← coef (I + BG)`, `y_mean ← y_mean (I + BG)` (`:119-127`, `363-380`). The result is a plain map, and
  calibration adds 36 × 2 × 2 × 1024 × 16 = 2,359,296 trainable parameters.
* **Data per document** (length 1024 in 1013):
  * A prefills the **whole** doc, its keys are RoPE-stripped, and the Recolor base maps them → `y0` for all 1024
    positions (`:696-718`).
  * B's native forward over the doc gives, at the **last `tail_window = 64` positions** (960…1023), the queries
    `q_proj → q_norm → RoPE` (`:257-319`).
  * The same forward gives B's native cached K\* (post `k_norm` + RoPE) and V\* over all positions, and the native
    attention output O\* (after `o_proj`) at the tail.
* **Loss** per doc and layer (`calibration_loss`, `:187-223`; GQA: the 8 KV heads are repeated ×4 to 32 query heads;
  scale 1/√128; causal mask `key_pos ≤ q_pos`, `:142-156`). The mapped keys are `RoPE(y0k + (y0k B_k) G_k)` and the
  mapped values `y0v + (y0v B_v) G_v`:
  * `KL(P* ‖ P̂)`, averaged over heads × tail positions;
  * `+ mean_{h,t} ‖(P̂ − P*)_h V*_h W_{O,h}ᵀ‖² / d_model`, with d_model = 4096 and native values (`:170-184`);
  * `+ ‖P̂.detach() V̂ W_Oᵀ − O*‖²_F / max(‖O*‖²_F, 1e-6)` (value role; P̂ has its gradient stopped).
  * The weights are `key_kl_weight = key_out_weight = 1`; the value term carries no weight. K-side parameters get
    gradient only from the first two terms, V-side parameters only from the third.
* **Optimisation**:
  * layer by layer, each layer independent: one `AdamW(lr=3e-4, weight_decay=1e-4)` (torch default betas / eps) over
    `(B_k, G_k, B_v, G_v)` (`:785`);
  * **batch 1** (one document per optimizer step), the train docs in order, `epochs × n_train` per-layer steps;
  * grad-norm clip 1.0 over the four tensors jointly;
  * linear lr warmup `lr·min(1, (n+1)/warm)` with `warm = max(1, int(warmup_frac·n_train·epochs))`, then constant
    (`:846-851`).
* **Early stopping** (`stopping="early_stop"`):
  * Every layer **still trains the full budget**. `(B, G)` is snapshotted at per-layer step 0, every `es_eval_every`
    steps and at the last step (`:834-866`).
  * After all layers are trained, the whole map with every layer at the same step `s` is scored in order
    `s = 0, 40, 80, …` (`_early_stop_select`, `:422-491`).
  * The score is the **end-to-end held-out continuation KL**, per held-out doc (`e2e_heldout_kl`, `:397-419`):
    1. A prefills `doc[:L−cont]`;
    2. `kvt.arm.bridge_cache` maps the cache (the evaluation path: bf16, B's RoPE re-applied);
    3. B decodes `doc[L−cont:]` on it (`decode_boundary`);
    4. take the full-vocab `KL(teacher ‖ student)` averaged over the `cont = 128` positions (`kvt/distill.py:215-227`).
       The teacher is B over the whole doc with `logits_to_keep=128`, from the shared teacher store
       (`kvt/teachercache.py:1-9`).
  * The mean over the held-out docs is fed to `PatienceTracker`. Scoring stops when patience runs out, and the best
    step's map is returned. The selection equals what online stopping would pick, but **no training compute is saved**.
* **Saved**: the folded map overwrites the slot's mapper file, and the selection JSON gets `calibrated: true`
  (`kvt/learn.py:794-837`). Metadata `calib_es_best_step`, `calib_es_stop_step` (= the **last check scored**),
  `calib_es_budget_steps`, `calib_es_curve` (`kvt/attn_calib.py:913-926`).

### 3.3 Stage 2, task version: on B's traces (`calibrate_traces`, `kvt/task_stage2.py:425-532`)
* The items are the train / val `TraceItem`s (§1.4), and `load_trace_items` checks the counts against the config
  (`expect=cal_train / cal_heldout`).
* **Query positions** = the absolute positions of the kept trace tokens, `[split+q_len, split+q_len+t_len)`
  (`TraceItem.q_positions`).
* **Keys / values** = the mapped document prefix (positions `[0, split)`, Recolor output + the trainable correction,
  RoPE re-applied) **concatenated with B's native K/V of question + trace** (positions `[split, end)`)
  (`kvt/task_stage2.py:360-378`).
* **Teacher** = B's native attention over the whole item: queries, K\*, V\* and O\* at the trace positions
  (`_native_capture_at`, `:225-270`). The loss is the same `calibration_loss`, and the prefix is captured once per
  document (`:291-311`).
* **Training**: per-layer step = one item view. Items are cycled in their seeded order, `item = step mod n_used`, for
  `item_views` steps. Batch 1, the same optimizer / init / clip, warmup `max(1, int(warmup_frac·item_views))`
  (`:336-399`).
* **Early stopping**: snapshots at 0, every `es_eval_every` views and at the cap. The whole map at each snapshot is
  scored in order by **`TraceKL`**, and **step 0 is the Recolor base itself** (`:489-513`).
* **`TraceKL`** (`kvt/task_stage2.py:141-207`), per val item:
  1. A prefills `ids[:split]`;
  2. `bridge_cache` maps the cache (the evaluation path);
  3. B decodes `ids[split:]`;
  4. take the full-vocab `KL(B native ‖ student)` averaged over `rows`. The teacher is B over the whole item,
     memoised up to `KVT_TRACE_TEACHER_GB` = 64.

  The value is the mean over all val items.

---------------------------------------------------------------------------------------------------------------------
## 4. KVLingo (`ridge_distill`)

### 4.1 Stage 1: relative-depth ridge base
* **Source layers** (`relative_depth_scores`, `kvt/layer_selection.py:313-338`): `c(t) = t·(28−1)/(36−1)`.
  `S_t` = the **ν = 2** source layers nearest `c(t)`, ordered by distance with ties to the lower index. No activations
  and no k selection are involved, and the selection JSON's `selected_k` = ν (`kvt/learn.py:509-515`).
* **Solve** (`center_ridge=False`, the KVLingo paper's no-bias form: `kvt/distill.py:262-331`; `kvt/mapper.py:758-780`):
  * `x_mean = y_mean = 0`;
  * `W` solves `(Σ x xᵀ + λ I) W = Σ x yᵀ` on the **raw** (uncentered) unnormalised second moments, λ = 0.01, fp32
    solve with the fp64 fallback;
  * shapes per target layer and kind: `W [2048, 1024]`.
* **Variance-calibrated K option** (`stage1.k_gain = "variance"`, `ReldepthRidgeConfig.k_gain`, default `"none"` =
  the solve above bitwise, key-neutral; `kvt/methods/reldepth_ridge.py` `k_gains`): after each `k` solve, per (target
  layer, kv head) the mapped K columns are scaled by `g = sqrt(Σyy / (Σyy − SSE))` (in-sample, from the moments:
  `ridge.insample_sse_columns`, summed over the head's columns), clipped to [1, 4]; V never. Undoes the regression's
  shrinkage of the key scale (`Σŷ² ≈ R² Σy²`). Uncentered maps only; gains in the stage-1 record (`k_gain.gains`).
* The source corpus is FineWeb, an eval-matched corpus or a task corpus; anything else is refused
  (`kvt/learn.py:430-434`). The base is cached in `_base_cache` (`:468-487`). The held-out NRMSE on the selection docs is
  a diagnostic only (`:563`).
* **Token-identity features (opt-in, 2026-10-23, `stage1.token_features = "embed_t_tm1"`; `kvt/maps/tokfeat.py`):**
  every target (slot, layer) design becomes `[band KV features | E_src[id_t] | E_src[id_{t-1}]]` (the source's input
  embedding rows, zero previous token at position 0; one shared block of the feature groups, map input
  `(0, "tok")`), solved by the same ridge. Every application (stage-1 held-out pass, stage 2, eval prefixes) looks
  the rows up from the token ids: no receiver forward on the context. Off by default and key-neutral. CANONICAL for
  GQA sources since 2026-10-23 (`sup1k_tok`). Source adapters: `gqa`, `qwen3_5` (the block joins every feature group:
  k, v and the DeltaNet h; replicated under head sharding) and `mla_dsa` (`ModelAdapter.token_features`; the latter two
  CPU-exactness-tested, GPU smoke pending); any other source adapter is refused at plan time.
  `stage1.token_features = "embed_win"` (round 5): a causal window instead, `[E_t | E_{t-1} | mean E_{t-2..t-5} |
  mean E_{t-6..t-13} | mean E_{t-14..t-29}]` (5 x 2048 for Qwen3-1.7B; means over the lags inside the sequence, zeros
  when none, resets at sequence / packed / left-pad starts like the previous token), map input `(0, "tokwin")`.

### 4.2 Stage 2: rank-16 adapter distilled by final-logit forward KL, corpus version (`distill_artifact`, `kvt/distill.py:710-955`)
* **What is trained** (`init_trainable`, `kvt/distill.py:425-457`): per target layer and kind, `W = W0 + A B`, with
  `W0` frozen, `A ∈ R^{2048×16}` initialised `N(0, 0.02²)` and `B ∈ R^{16×1024}` initialised **0**. The scale is 1
  (`distill_alpha=None`) and the means stay frozen at 0 (`train_means=False`). That is 36 × 2 × 16 × (2048 + 1024)
  = **3,538,944** parameters, and all 72 adapters train **jointly**, because the loss runs through B's full forward.
* **Non-linear option** (`adapter="mlp"`, DistillStage/DistillConfig field, default `"linear"`, hashed only when set;
  slug `adapter:mlp`): the residual is `gelu(x U + b1) V` (exact erf GELU) instead of `x A B`, hidden width = `rank`,
  `U ~ N(0, 0.02²)` (the same draw as `A`), `b1 = 0`, `V = 0` → training starts exactly at the ridge base. It cannot be
  folded into `W`, so the artifact keeps `W0` in the head maps and carries `U, b1, V` per layer and kind
  (`kvt.mapper.MlpResidual`, `TargetLayerMap.key_mlp / value_mlp`; safetensors `layer.<t>.<kind>.mlp.{up,bias,down}`);
  `map_source_cache_to_target_cache` (every eval / reason / timing / select_k path) adds it, in the cache dtype. The
  fit logs the pre-activation `z = x U + b1` on the held-out docs (std, fraction |z| > 1; metadata
  `distill_mlp_z_init` / `distill_mlp_z_best`) — |z| ≪ 1 means GELU ≈ z/2, i.e. the residual is effectively linear.
  First-step lr matching vs linear adapters: `tools/adapter_step_scale.py`.
* **Full-map option** (`adapter="full"`, same field, hashed only when set; slug `rank<r> adapter:full`, rank and
  `init_std` unused): no adapter -- a trainable fp32 copy of the whole base `W` of every target layer and kind,
  initialised exactly at `W0` (the `distill_rank = 0` path, `DistillConfig.trainable_rank`; bitwise equal to it on CPU,
  `tests/kvt/test_full_adapter.py`); `x_mean` / `y_mean` as the base (0 for the uncentered base; frozen unless
  `train_means`). Same loss, data, schedule, clip and early stopping; the artifact is the trained `W` (folded linear
  maps, metadata `distill_adapter=full`, `distill_rank=0`, `distill_trainable_params`). ν = 8 at 1.7B→8B: 72 × 8·1024 ×
  1024 = 603,979,776 params (2.25 GiB fp32; + grads 2.25 + AdamW 4.5 GiB; + one 2.25 GiB best snapshot; each resume
  checkpoint writes params + AdamW + best ≈ 9 GiB). No alpha / rank scaling anywhere (`distill_alpha` refused).
* **Per document** (`DocObjective.loss`, `kvt/distill.py:644-707`):
  1. Split the doc into prefix and continuation: `split = L − continuation` (`kvt/calibration.py:309-328`).
  2. A prefills `doc[:split]` with no grad. The keys are RoPE-stripped, and K/V are kept in bf16 (`:624-642`).
  3. The map is applied in **fp32** on the train device: `x W0 + (x A) B`. Keys get B's RoPE at positions
     `0…split−1` and are cast to bf16 (`:583-612`). Each layer's map is recomputed in backward.
  4. **Student**: B runs `doc[split:L]` at positions `split…L−1` on the mapped prefix (a fixed `prefix_cache`; decoder
     layers recomputed in backward, `:479-528`) → logits for the `continuation` rows.
  5. **Teacher**: B over the **whole doc** with `logits_to_keep=continuation`, computed exactly on the fly and memoised
     up to `KVT_TEACHER_MEMO_GB` = 24 (`:671-693`).
  6. **Loss** = the full-vocab forward `KL(teacher ‖ student)` from fp32 log-softmax, averaged over the continuation
     positions (`full_forward_kl`, `:215-227`). `loss_kl = 1`, and the per-layer terms are 0.
* **Copy-weighted KL option** (`stage2.loss.terms.kl.copy_weight` / `copy_ngram`, `KLTerm`, defaults 0 / 2 = the
  unweighted mean bitwise, key-neutral; `kvt/train/loss_terms.py` `copy_rows`): supervised row j (predicting
  `cont[j+1]`) is a copy row when the `copy_ngram` tokens ending at `cont[j+1]` (in `prefix + cont`) occur contiguously
  in the mapped prefix; weight `1 + copy_weight` there, 1 elsewhere, and the example's KL is the weighted row mean.
  The held-out early-stop KL uses the same weights (declared coupling). Flags from token ids on the host, once per
  example (`PairObjective.copy_flags`); no forward added, teacher memo unchanged.
* **Optimisation** (`:893-919`):
  * `eff_batch = 8` docs per step by gradient accumulation (each doc's loss ÷ 8), doc index
    `di = (step·8 + j) mod n_train`;
  * `AdamW(lr=3e-4, weight_decay=0)` with torch default betas / eps, global grad-norm clip 1.0;
  * lr `_cosine_lr` (`:334-343`): `lr·(step+1)/warmup` for `step < warmup = max(1, int(warmup_frac·steps))`, then
    **constant** (`lr_schedule="constant"`; early stopping refuses `"cosine"`, `:129-132`).
* **Early stopping** (`:819-919`):
  * The held-out KL is computed at step 0 (= the base), after every `eval_every` optimizer steps and at the cap.
  * It is the mean over the held-out docs of the same per-doc KL, computed by `DocObjective.loss(pure_kl=True)` under
    no-grad: the **training-objective path**, with the map applied in fp32. The held-out teachers come from the
    shared teacher store.
  * The values feed `PatienceTracker`, which stops when exhausted and returns the best snapshot.
  * Metadata `distill_es_best_step` / `distill_es_stop_step` count optimizer steps done, and `distill_es_curve` keys
    each check by its optimizer step. The legacy `distill_best_step` field is that number − 1.

### 4.3 Stage 2, task version: on B's traces (`distill_traces`, `kvt/reason_distill.py:134-241`)
* The items are the train / val `TraceItem`s, and the counts must equal `distill_docs / heldout_docs` (`:161-164`).
* **Prefix / continuation per item**: A prefills `ids[:split]` (the chat header + document + blank line), which is
  mapped. The continuation is question + `<|im_end|>\n<|im_start|>assistant\n` + the first ≤ 1024 trace tokens, run
  natively by B.
* **Loss** (`TraceObjective`, `:89-105`): the same `DocObjective` with `cont_len = len(ids) − split`. The KL is
  **averaged over `rows` only** (a 0/1 weight mask, so the question and header rows are excluded) and divided by 8 per
  item, so each step's loss is the mean of the per-item means. The teacher is B over the whole item.
* **Item order**: `di = (step·8 + j) mod n_used`, the seeded order with repeats when `n_used·passes < 1280`.
  Optimizer, schedule and clip are as in §4.2.
* **Early stopping**: check 0 = the stage-1 base, then every `eval_every` steps and at the cap, by **`TraceKL`** (the
  evaluation path, §3.3, the same function as HeteroFold's). The best state is folded (`fold_lora`, `:108-131`).

---------------------------------------------------------------------------------------------------------------------
## 5. The 1013 sweep: generic vs task-specific instantiation (P1 = 1.7B→8B)

Configs: `sweeps/1013_generic_{ridge,heterofold,kvlingo}.json`, `sweeps/1013_task_<key>_{ridge,heterofold,kvlingo}.json`
(generated by `kvt/task_configs.py:25-44`, `81-104`). They are executed by `kvt learn --run-config` → `rc.stage_configs()`
(`kvt/runconfig.py:393-429`).

### 5.1 Common fields (every 1013 map)

| field | value | source |
|---|---|---|
| `ridge_lambda` | 0.01 | configs; `kvt/runconfig.py:259` |
| `k_candidates` | (1, 2, 4), used by ridge only | configs |
| `seed` | ridge: `None` (closed form); HeteroFold / KVLingo: **0** (`random`, `numpy`, `torch`, `cuda` seeded in `learn()`) | configs; `kvt/learn.py:167-176` |
| KVLingo base | `kv_nu = 2`, `kv_center_ridge = False` | configs |
| learned rank / lr / clip / init_std | 16 / 3e-4 / 1.0 / 0.02 | configs |
| weight decay | HeteroFold 1e-4, KVLingo 0.0 | configs |
| stopping | `early_stop`, patience 4, min_delta 0.0 | configs |
| warmup | `warmup_frac = 0.05`, then constant | configs |
| HeteroFold losses | `key_kl_weight = key_out_weight = 1`, `value_eps = 1e-6`, `epochs = 1` | configs |
| KVLingo losses | `loss_kl = 1`, attn / hidden losses 0, `teacher_topk = None` (exact), `train_means = False`, `eff_batch = 8`, `steps = 160`, `eval_every = 5` | configs |
| stage-1 fit | `cuda:0` (H200), `suffstats-fp64-v1`, ridge scorer `r2-float-sst-v2` | stored `config.json` records |

### 5.2 Generic maps (FineWeb), one per method

| | ridge | HeteroFold | KVLingo |
|---|---|---|---|
| slug | `ridge · fineweb n200+32 L32768 s16 scan160000 pool:rows250k-2250k · lambda0.01 k1,2,4` | `heterofold · fineweb n200+32 L32768 s16 scan160000 pool:rows250k-2250k · calib n1280+100 L1024 ep1 rank16 tail64 warmup0.05 docs:overlap-base · stop:early(p4,every40,cont128) · seed0` | `kvlingo · fineweb n200+32 L32768 s16 scan160000 pool:rows250k-2250k · base nu2 uncentered · distill n1280+100 L1024 steps160 (1.0 passes/doc) rank16 cont128 loss:kl1 lr:constant docs:overlap-base · stop:early(p4,every5) · seed0` |
| run hash / calib_key | `rc-9e9550b4a812` / `4f03fe95736a` | `rc-aba17df13c7f` / `5e8d74c4509b` | `rc-a11b3dc31fd7` / `6d7310934058` |
| **stage-1 corpus / window** | FineWeb-Edu; primary rows [0, 160,000) ranked in full (oversample `8·32² = 8192` per doc > scan limit), then pool rows [250k, 2.25M) | same | same |
| eligibility / truncation | docs reaching ≥ 32,768 tokens, truncated to 32,768 | same | same |
| stage-1 train docs / selection docs | 200 / 32: the first 232 eligible in key order, primary-window docs first (a code comment says the primary window holds 64 such docs, `kvt/calibration.py:479-481`), then pool docs | same docs | same docs |
| capture stride / rows | 16 / 200 × ⌈32768/16⌉ = **409,600** per model | same (shared capture) | same |
| selection docs used for | canonical k rule (§2.2) + NRMSE diagnostic | NRMSE diagnostic only | NRMSE diagnostic only |
| **stage-2 docs** | — | FineWeb docs ≥ 1,024 tokens, truncated to 1,024, key order, **no exclusion of base docs** (`doc_overlap="allow"`): first **100 held out**, next **1,280 train** | the **identical** 100 + 1,280 lists (same `disjoint_docs` call: HeteroFold uses the base corpus, KVLingo passes FINEWEB; `kvt/attn_calib.py:630-632`, `kvt/distill.py:762-765`) |
| stage-2 per-doc geometry | — | queries = B's native queries at positions 960–1023 (tail 64); mapped K/V over all 1,024 positions | A prefills tokens 0–895; KL over B's 128 continuation rows (positions 896–1023) |
| budget | — | `epochs=1`: 1,280 per-layer steps, batch 1 (each layer sees each train doc once) | 160 steps × 8 = 1,280 doc-views = each train doc exactly once |
| warmup | — | 64 per-layer steps (`int(0.05·1280)`) | 8 steps (`int(0.05·160)`) = 64 docs |
| checks | — | per-layer step 0, 40, …, 1280 (= every 40 docs), scored after training | step 0, 5, …, 160 (= every 40 docs), online |
| metric | — | e2e held-out KL on the 100 held-out docs, A prefills 896, B continues 128, through `bridge_cache` | same KL on the same docs, through `DocObjective` (fp32 map) |
| **realised: k / base** | **k = 4**. Mean selection NLL k1 3.9916 / k2 2.8807 / k4 2.7063; attention cos .5641 / .6746 / .7623; held-out NRMSE .4373 / .4093 / .3903 | Recolor held-out NRMSE .4549 | ν = 2 (fixed) |
| **realised: selected / stop** | — | best per-layer step **120** (120 docs); last check scored **280**; all layers trained 1,280 steps | best step **160** (1,280 docs) = the cap; not stopped early |
| **realised: KL step 0 → selected** | — | 0.2828 → **0.1792** | 0.3601 → **0.1281** |
| wall (report card) | 11 min | 24 min | 14 min |

Selected ridge source layers (k = 4) for target layers 0 / 18 / 35: `[0,1,2,5]` / `[13,12,14,16]` / `[24,23,25,22]`.
HeteroFold: `[0,4]` / `[10,14,18]` / `[23,27]`. KVLingo: `[0,1]` / `[14,13]` / `[27,26]` (stored maps).

### 5.3 Task-specific maps: what differs from §5.2 (`kvt/task_configs.py:81-104`)
* **Stage 1**:
  * corpus `task:<key>` (§1.4), the train documents at natural length (`context_len = 32768` is the per-doc maximum,
    never truncated);
  * **stride 1**, so rows = all train prefill tokens;
  * `token_cap = 6,553,600` (= 200 × 32,768), which no task reaches;
  * `scan_limit = 0`, no pool;
  * `n_select` = the val documents (the ridge k rule runs on them, at their natural length L).
* **Stage 2** = B's traces (`data="traces"`, `trace_tokens = 1024`):
  * KVLingo: `n_train / n_heldout` = train / val **items**, 160 steps × 8 = 1,280 item-views, checks every 5 steps
    (40 views), warmup 8 steps.
  * HeteroFold: `item_views = 1280` per layer, batch 1, `es_eval_every = 40` views, `es_continuation = 1024`,
    warmup 64 views.
  * `doc_overlap` is left at `"exclude"` (no effect: trace stages do not draw documents). `tail_window = 64` and
    `context_len` are carried over but unused by the trace stages.
* Traces: 8B, seed 0, `max_new 1088`, items in the thinking-on eval format.

**Per task: data (configs + task files on the pod)**

| key (eval bench) | stage-1 train docs + val docs | stage-1 rows (train prefill tokens, stride 1) / val tokens | max doc tokens | stage-2 train / val items (config) | items used (looped dropped) | passes per item at the cap | mean trace tokens train / val |
|---|---|---|---|---|---|---|---|
| zebralogic (`zebralogic`) | 465 + 52 | 149,888 / 15,390 | 767 | 465 / 52 | 465 / 52 | 2.753 | 977.6 / 990.7 |
| quality (`quality_d50q10_think`) | 209 + 6 | 1,198,505 / 33,460 | 8,448 | 1,280 / 99 (of 3,606 train items) | 1,280 / 99 | 1.000 | 672.6 / 609.9 |
| contractnli (`contractnli_d50q10_think`) | 478 + 5 | 1,033,524 / 8,852 | 11,537 | 1,280 / 85 (of 8,126) | 1,280 / 85 | 1.000 | 514.9 / 503.3 |
| longhealth (`longhealth_test_think`) | 8 + 2 (patients) | 92,134 / 22,917 | 13,227 | 160 / 40 | 160 / 40 | 8.000 | 647.8 / 596.0 |
| bamboo (`bamboo_paperqa_16k_think`) | 22 + 3 | 65,566 / 10,315 | 3,783 | 67 / 7 | 67 / 7 | 19.104 | 450.3 / 439.9 |
| longbench2 (`longbench2_28k_think`) | 15 + 4 | 451,843 / 117,511 | 31,759 | 15 / 4 | **13** / 4 (2 looped) | **98.462** (config slug: 85.33) | 824.8 / 888.0 |

**Per task: run hashes and calib keys** (`rc-<run_hash>` / store `calib_key`)

| key | ridge | HeteroFold | KVLingo |
|---|---|---|---|
| zebralogic | `rc-63e2e2eb156b` / `423f6744d671` | `rc-b16fd2a259ca` / `b3f97916c74e` | `rc-d20f4e599ee7` / `86cd76c66b9a` |
| quality | `rc-7ecd2efbd4df` / `8d0e2f7c38b6` | `rc-1a5c31389d37` / `5c244f24ab26` | `rc-15cdc8b30cb2` / `8cb8af393938` |
| contractnli | `rc-30dcce8f7afa` / `9036a10181a4` | `rc-dcda5b9066ec` / `2d4f8f1c9f71` | `rc-6c99947b58e6` / `e24ba290bafe` |
| longhealth | `rc-395c0314105e` / `e1cac655065a` | `rc-e2d3dba04801` / `b535dc78b846` | `rc-6a531035888f` / `a84e66dc4a17` |
| bamboo | `rc-c5389a57593d` / `7edaa19b3ecc` | `rc-559663c46e98` / `ad45cf3adead` | `rc-743302a6dd78` / `f1c6e303d08d` |
| longbench2 | `rc-9da9e523fd0e` / `f03512a844ca` | `rc-9223571d468d` / `d8c2ef0345d0` | `rc-2b7995768d0c` / `aaf875e280eb` |

The slugs follow one pattern per method (key = zebralogic shown; the others differ only in counts):
* ridge: `ridge · task:zebralogic n465+52val natural<=L32768 s1 cap6553600tok · lambda0.01 k1,2,4`
* HeteroFold: `heterofold · task:zebralogic n465+52val natural<=L32768 s1 cap6553600tok · calib traces n465+52val T1024 views1280 rank16 warmup0.05 · stop:early(p4,every40,val-trace-kl1024) · seed0`
* KVLingo: `kvlingo · task:zebralogic n465+52val natural<=L32768 s1 cap6553600tok · base nu2 uncentered · distill traces n465+52val T1024 steps160x8 (2.75 passes/item) rank16 loss:kl1 lr:constant · stop:early(p4,every5,val-trace-kl) · seed0`

**Per task: realised values** (stored records; walls from the report cards; all `cuda:0` H200, git `bb912a65`)

| key | ridge: k (val NLL k1 / k2 / k4) | ridge wall | HeteroFold: best / last check (views); val trace KL 0 → best | HF wall | KVLingo: best / stop (steps; views); val trace KL 0 → best | KVL wall |
|---|---|---|---|---|---|---|
| zebralogic | **4** (2.7144 / 2.3943 / 2.2581) | 11 min | 600 / 760; 0.0308 → 0.0237 | 27 min | 130 / 150 (1,040 / 1,200); 0.0477 → 0.0177 | 14 min |
| quality | **4** (9.0076 / 6.1384 / 4.9057) | 7 min | 760 / 920; 1.2234 → 0.3524 | 1.3 h | 160 / 160 (cap); 0.9401 → 0.2328 | 43 min |
| contractnli | **2** (5.0233 / 4.5802 / 4.6540) | 6 min | 840 / 1,000; 0.3757 → 0.1377 | 50 min | 155 / 160 (1,240 / 1,280); 0.4365 → 0.0884 | 23 min |
| longhealth | **2** (2.5738 / 2.2650 / 2.3520) | 3 min | 920 / 1,080; 3.7616 → 0.2851 | 40 min | 80 / 100 (640 / 800); 0.6382 → 0.1423 | 28 min |
| bamboo | **4** (2.5421 / 2.2416 / 2.1788) | 7 min | 520 / 680; 0.5849 → 0.2571 | 11 min | 40 / 60 (320 / 480); 0.7234 → 0.1883 | 4 min |
| longbench2 | **4** (4.9832 / 3.9860 / 3.4725) | 9 min | 520 / 680; 6.9694 → 0.4631 | 1.3 h | 150 / 160 (1,200 / 1,280); 0.8334 → 0.3514 | 1.3 h |

Notes on the realised values:
* HeteroFold "last check" = `calib_es_stop_step`. Every layer trained all 1,280 views regardless (§3.2).
* No 1013 map selected step 0, so none is "stage 1 only".
* Ridge task NLLs are on 2–52 val docs at natural length, so they are not comparable across tasks.

---------------------------------------------------------------------------------------------------------------------
## 6. Inference: how a fitted map is used in an eval
* **Bridging** (`bridge_cache`, `kvt/arm.py:81-128`):
  1. A's legacy cache of the prefix `[0, L)` is moved to B's device.
  2. For each target layer, the source keys are RoPE-stripped with A's rotary tables, and the features are built
     from `S_t` (all 8 heads).
  3. `(x − x_mean) W + y_mean` is applied per head in the **cache dtype (bf16)**; the weights are cast to the feature
     dtype (`kvt/mapper.py:1194-1229`). `KVT_MAP_FP32=1` is a diagnostic that applies the map in fp32.
  4. B's RoPE is applied to the mapped keys at positions `0…L−1`, and the result is cast to the cache dtype.
  5. `KVT_MAP_FUSED=1` (opt-in, default off; `kvt/map_fused.py`) computes the same function for LINEAR maps with the
     weights stacked once per (artifact, device, dtype): source features stripped/gathered once, one GEMM per kind over
     all target layers (chunked over tokens), vectorised RoPE. Same casts, centring and bias adds as steps 2–4; only
     the GEMM accumulation order differs (bf16 output-rounding noise). MLP-residual maps and maps whose heads have
     different `x_mean` fall back to the per-head path. `kvt.reason` keys fused runs as their own result set
     (`map_fused` setting); `evaluate_benchmark` / timing use it through `bridge_cache` / `map_cache` unkeyed.

  The bridged cache depends only on the prefix tokens, so it is computed **once per document** and reused for every
  question on that document (`kvt/arm.py:175-198`).
* **B continues** with `decode_boundary`: the tail tokens sit at positions `L, L+1, …` right after the mapped prefix
  (`kvt/decode.py:48-76`; `run_on_prefix`, `kvt/arm.py:201-218`).
* **Thinking-on arms** (`kvt/reason.py`):
  * The prompt is the Qwen3 chat template for one user turn, tokenised in two pieces: `[<|im_start|>user\n + context.strip() + \n\n]`
    and `[question + <|im_end|>\n<|im_start|>assistant\n]` (`kvt/reason.py:48-49`, `138-146`).
  * Arm `A->B@<cfg>`: A prefills piece 1, which is bridged; B runs piece 2 on the bridged cache and **generates the
    whole thinking trace and answer** (`kvt/reason.py:655-675`).
  * Sampling: temperature 0.6, top-p 0.95, top-k 20, per-item RNG (`item_seed`), continuous batching, `max_new` 4096.
    Out-of-budget items are retried at `min(8192, 32768 − prompt tokens)` (`kvt/reason.py:50`, `175`, `405`, `500`).
  * Natives: `B`, `A`, `Bq` (question only).
  * `A@lora:<name>`: the LoRA is merged into A's weights and **A generates alone** (`kvt/reason.py:571-596`, §7).
* **Thinking-off arms** (`kvt/evaluate_benchmark.py`, `--transfer-split ctx`): A prefills the context ids, the bridged
  cache is built once per document, B decodes the question / option tail on it, and the answer is scored by letter or
  option logits (`_transfer_split_result`, `kvt/evaluate_benchmark.py:308-358`). There is no generation.
* An evaluation **never fits** a learned-stage map. It looks the map up by `calib_key` / method, and results are keyed
  by mapper digest (CLAUDE.md §5).

---------------------------------------------------------------------------------------------------------------------
## 7. The A + LoRA (task) comparison arm (`kvt/reason_sft.py` task mode, `fit_task`, `:198-405`)
The arm is matched **field by field to the KVLingo task map**. Every hyperparameter is read from
`sweeps/1013_task_<key>_kvlingo.json` through `rc.stage_configs()`; only `--rank` is chosen, and `--steps`, `--lr`,
`--alpha`, etc. are refused (`task_settings`, `:153-195`).

| field | KVLingo task map | A + LoRA (task) |
|---|---|---|
| train / val items | `load_trace_items(key, "train"/"val", tok, "8B", 1024, expect=n_train/n_heldout)` | **identical call and lists** (`:243-244`) |
| item order | `di = (step·8 + j) mod n_used`, seeded order, no reshuffle | identical (`:330`) |
| student | B over A's mapped prefix + native continuation | **A + LoRA over the whole item** (document + question + trace), `logits_to_keep = t_len + 1` minus the last row = the `rows` (`:278-287`) |
| teacher | B native over the whole item | identical; **trace rows only** (`teacher_rows`), memoised in host RAM under `KVT_TEACHER_MEMO_GB` (`:258-274`) |
| loss | per item: mean full-vocab `KL(B ‖ student)` over `rows`, ÷ 8 | identical (`:333`) |
| budget / batch | 160 steps × 8 = 1,280 item-views | identical |
| optimiser | AdamW lr 3e-4, wd 0, clip 1.0; warmup 8 steps then constant | identical (`_cosine_lr`, `:324-337`) |
| early stopping | `PatienceTracker(4, 0)`, check at step 0, every 5 steps and at the cap; metric = mean val-item trace KL | identical rule; student = A + **unmerged** LoRA in `eval()` with no grad; **step 0 = A itself** (LoRA B = 0) (`:289-349`) |
| seed | 0 | the config's seed, 0 (`:189`, `220`) |
| trainable params | rank-16 map adapter: **3,538,944** | LoRA on **q, k, v, o, gate, up, down × 28 layers of A** (`TARGETS`, `:41`): rank r adds r·38,912 per layer, so **r3 = 3,268,608** (parameter-matched), **r32 = 34,865,152** (9.85×) |
| LoRA form | — | `y = W x + (α/r)·(x A) B` computed in fp32 then cast; `A ~ N(0, 0.02²)`, `B = 0`, **α = rank (scale 1)** (`:48-64`) |

* **Kernels and memory**:
  * Both A and B run attention through `kvt_causal_sdpa`: SDPA with `is_causal=True`, native GQA, no materialised
    mask, so the **flash** kernel is used (`KVT_LORA_SDPA`, default `flash`; `:98-129`, `227-229`).
  * A uses non-reentrant gradient checkpointing per decoder layer, sized per item: the first
    `floor(KVT_LORA_ACT_GB·1e9 / (152,000 · tokens))` layers (default budget 60 GB) keep their activations and the rest
    are recomputed (`:87-95`, `232-240`, `332`).
* **Saved**:
  * `<name>.lora.safetensors` holds the best `(A, B)` per module. If step 0 wins, no file is written and the JSON says
    `"selected_step_0": "A"`.
  * `<name>.lora.json` records the args (with rank and α), `es_best_step` / `es_stop_step` (0 = A), the curve,
    `n_params`, items used, passes, `task_digest`, the trace files and their sha256, and the LoRA sha256 (`:356-400`).
  * Existing names are **never overwritten** (`refuse_overwrite`, `:144-150`).
* **Evaluation**: `kvt.reason --arms A@lora:<name>` merges `W += (α/r)(A B)ᵀ` into A (`merge_lora`, `:67-79`), and
  A generates alone with the same prompts and sampling as the other arms (§6).

**Realised (the `.lora.json` records present on the pod on 2026-10-14; all H200; KL = mean val-item trace KL)**

| arm | params | items used | best / stop step (item-views selected) | stopped early | KL step 0 (= A) → best | wall | git |
|---|---|---|---|---|---|---|---|
| `lora_r3_task_zebralogic` | 3,268,608 | 465 / 52 | 160 / 160 (1,280) | no | 0.2808 → 0.1188 | 8.0 min | `595b9804` |
| `lora_r3_task_bamboo` | 3,268,608 | 67 / 7 | 30 / 50 (240) | yes | 0.7826 → 0.3275 | 1.8 min | `c2bce5b0` |
| `lora_r3_task_contractnli` | 3,268,608 | 1,280 / 85 | 160 / 160 (1,280) | no | 0.8097 → 0.2696 | 11.6 min | `595b9804` |
| `lora_r32_task_zebralogic` | 34,865,152 | 465 / 52 | 90 / 110 (720) | yes | 0.2808 → 0.1161 | 5.8 min | `595b9804` |
| `lora_r32_task_bamboo` | 34,865,152 | 67 / 7 | 15 / 35 (120) | yes | 0.7826 → 0.3427 | 1.6 min | `595b9804` |

* Records not yet present: r3 quality / longhealth / longbench2, and r32 quality / contractnli / longhealth / longbench2.
* Step-0 KL here is `KL(B ‖ A)`. KVLingo's step 0 is `KL(B ‖ B on the stage-1-mapped cache)`, so the two curves start
  from different references.

---------------------------------------------------------------------------------------------------------------------
## 8. Where the documents and the code disagree (the code is what ran)
1. **"Learned-stage docs are disjoint from the base docs by identity"**: CLAUDE.md §4, the `AttnCalibConfig` comment
   (`kvt/attn_calib.py:51-53`) and the `distill_artifact` comment (`kvt/distill.py:755-757`) all say this. The 1013
   generic configs set `doc_overlap="allow"`, which excludes nothing (`kvt/calibration.py:272-280`). The task stage 2
   draws no documents (it uses items). *(fixed in `4dc2c7e3`)*
2. **"End-to-end held-out continuation KL" for both stages** (CLAUDE.md §3, `kvt/early_stop.py:1-13`): this is the
   same quantity computed by **two code paths**. HeteroFold scores through `bridge_cache`, the evaluation path with
   the map applied in bf16 (`kvt/attn_calib.py:397-419`). Generic KVLingo scores through its training objective
   `DocObjective.loss(pure_kl=True)`, with the map applied in fp32 (`kvt/distill.py:583-612`, `819-827`). The docs,
   positions and teacher are identical; only the map precision differs. In task mode both methods use `TraceKL` (the
   evaluation path). *(fixed in `4dc2c7e3`)*
3. **"HeteroFold and KVLingo do not use selection docs"** (`instructions/1013_sweep.md` §3.1): they still select the
   32 docs, compute the held-out NRMSE on them as a diagnostic (`kvt/learn.py:563`, `766`) and hash them into the
   base-cache key (`kvt/learn.py:471`, `696`). This has no effect on the map.
4. **Task sizes in `instructions/1013_sweep.md` §3.2**:
   * bamboo "~17 passes" vs config 67 train items = **19.10** passes per item;
   * longbench2 "~19 items, ~67 passes" vs config 15 train + 4 val = 85.33 passes, and **13 used** (2 looped traces
     dropped) = **98.46** passes realised. `1013_sweep_lora.md` has the correct 13 / ≈98.
5. **`reports/1013_sweep.md` training cards**: *(fixed in the report tool, `4dc2c7e3`: it recounts task stage-1 rows and labels HeteroFold's stop as the last scored check; re-render the report)*
   * Task maps show stage-1 rows "0", because `BaseFit.samples` returns 0 for a task corpus
     (`kvt/runconfig.py:67-68`). The real rows are the train prefill tokens at stride 1 (§5.3: 149,888 … 1,198,505).
   * HeteroFold's "stage-2 seen (stop)" (e.g. 280) is the last *scored* check (`calib_es_stop_step = max(curve)`,
     `kvt/attn_calib.py:920`). Every layer actually trained all 1,280 per-layer steps (`calib_es_budget_steps`).
6. **Stale in-code docstrings**: *(fixed in `4dc2c7e3`)*
   * `kvt/learn.py:153-156` says HeteroFold's k is chosen by the canonical rule; it is a fixed neighbourhood with
     sentinel k = 0 (`:177-184`, `633`).
   * `kvt/distill.py:5-13` says stage 1 is the selected-k ridge map with a cosine schedule. KVLingo's base is the
     relative-depth **uncentered** ν = 2 ridge, and 1013 uses a constant schedule.
   * `kvt/distill.py:736-737` says teacher logits are precomputed as top-k. The default (and 1013) is the exact
     full-vocab teacher on the fly (`teacher_topk=None`).
7. **CLAUDE.md §4 HeteroFold `--fit-device cuda`** "streams the Recolor statistics" (the old per-target-layer streamed
   pass). With `KVT_STAGE1_MOMENTS` on (the default), Recolor is read off **one** fp64 accumulation of all moments
   (`kvt/learn.py:748-767`). The two agree to float tolerance; the stored maps carry
   `recolor_moments: streamed-float64` either way. *(fixed in `4dc2c7e3`)*
8. **λ scale**: the docs say "centered ridge (λ=0.01)". The code adds 0.01 to the **unnormalised** Gram (a sum over
   409,600 rows for generic, ~65k–1.2M rows for task), so the effective shrinkage is tiny. The layer-scoring probes use
   **λ = 1e-6** (`kvt/learn.py:34`), not 0.01. *(fixed in `4dc2c7e3`)*
9. **CLAUDE.md §3 field lists** omit `BaseFit.token_cap`, `CalibStage.doc_overlap / warmup_frac / data / trace_tokens /
   item_views` and `DistillStage.doc_overlap / data / trace_tokens` (`kvt/runconfig.py:61`, `115-122`, `173-177`).
   These enter the hash only when they differ from their defaults (`kvt/runconfig.py:214-234`). *(fixed in `4dc2c7e3`)*
10. **LoRA arm vs KVLingo task (`instructions/1013_sweep_lora.md` "teacher … identical")**: the math is identical, but
    two implementation details differ.
    * The LoRA fit runs **both A and B with flash causal SDPA** (`kvt/reason_sft.py:227-229`), while the KVLingo task fit
      uses `load_model`'s default attention, so the teacher logits differ at the bf16 kernel level.
    * The KVLingo task fit's in-run teacher memo stores all continuation rows (question + header + trace,
      `kvt/distill.py:686-691`), while the LoRA arm stores only the trace rows. This affects memory, not values.
    * The zebralogic LoRA records show a 128.6 GiB train memo, so `KVT_TEACHER_MEMO_GB` was set above its default of 24
      for that job.
11. **Metadata naming**: `distill_best_step` (legacy) = the best optimizer step − 1, while `distill_es_best_step` /
    `calib_es_best_step` count steps (or views) done (`kvt/reason_distill.py:231`, `kvt/distill.py:939`, `948`). Use
    the `*_es_*` fields.

---------------------------------------------------------------------------------------------------------------------
## 9. What changed recently (git log, author dates −0400)
| date | commit | change |
|---|---|---|
| 10-13 | `13130d80` | trajectory snapshots for the learned stages (`snapshot=` hooks; no effect on fits) |
| 10-14 01:50 | `a306a5fd` | **early stopping** by end-to-end held-out continuation KL for KVLingo and HeteroFold (`kvt/early_stop.py`, `stopping`, `es_*`, `lr_schedule`) |
| 10-14 02:23 | `dcefe75f` | **stage 1 from streamed fp64 sufficient statistics** (ridge scoring + fits, KVLingo base, Recolor); shared capture store; per-doc select_k + held-out NRMSE; **float SST in the ridge scorer** (declared scheme change, `r2-float-sst-v2`) |
| 10-14 02:38 | `fdf76d47` | shared held-out teacher logits (HeteroFold + KVLingo); calibration tensors moved to the GPU once per layer; explicit host budget |
| 10-14 02:44 | `c23fae8c` | `ridge_from_moments`: fp64 re-solve when the fp32 solve is non-finite |
| 10-14 03:14 | `24f9c649` | **`doc_overlap="allow"`**, **HeteroFold `warmup_frac`** (linear warmup then constant), the generic 1013 run configs |
| 10-14 03:38 | `12dff6ef` | **task-specific maps**: `task:<bench>` stage-1 corpus (natural length, stride 1, token cap, val docs for k), HeteroFold trace calibration, KVLingo trace distillation, early stopping on the val trace KL |
| 10-14 11:56 | `2ec14c39` | HeteroFold: release the capture-phase models before the early-stop reload (memory only) |
| 10-14 13:13 | `56bf19ae` | **crash-resume** for long fits (`kvt/resume.py`) + robust no-mmap / retrying reads on geesefs |
| 10-14 15:15 | `910181b9` | `reason_sft --task`: the A + LoRA (task) arm matched to the KVLingo task map |
| 10-14 15:20 | `f167840c` | **one generation path** in `kvt.reason`: continuous batching (ring StaticCache), per-item RNG, per-document prefix reuse, first pass + retry in one process |
| 10-14 15:45 / 15:50 | `93e750f0`, `df2c8465` | `reason_sft` task mode: flash causal SDPA without a materialised mask; per-layer gradient checkpointing sized by `KVT_LORA_ACT_GB` |
| 10-14 15:57 | `595b9804` | `kvt.reason`: never more generation slots than items (the result key keeps the batch) |

---------------------------------------------------------------------------------------------------------------------
## 10. GLM-4.7-Flash → GLM-5.3 (1018, MLA + DSA receiver)

One generic KVLingo map for the pair `glm4.7-flash` (A) → `glm5.3` (B), with the **same recipe as the 1017 Qwen receiver
ladder** (G2n8-sup1k, `sweeps/1017_receiver_sup1k.json` = `rc-8660e1807241`, 1.7B → 4B / 8B / 14B / 32B). The run
config is `sweeps/1018_glm5_sup1k.json` = **`rc-0d2800dd76de`** (calib_key `d3ded72a5b6b`). It is the 1017 config with
exactly one field changed, `base.context_len` 32,768 → **31,488** (forced, see 10.4), made with `kvt.sweeps.vary`
(`83953ffa`). The code is `kvt/glm5_map.py` (stage 1, stage 2, apply), `kvt/glm5.py` (loader, `RowCache`, chunked
prefill, decode), `kvt/fp8_grad.py` (FP8 input gradients) and the dispatch in `kvt/learn.py:468-475`,
`kvt/arm.py:59-73`, `190-193`, `216-221`, `kvt/reason.py:399-404`, `840-862`. Line numbers are at `83953ffa` (lily,
2026-10-18).

**Status: nothing in this section has run on a GPU with the real weights yet** (CPU tests on tiny random
models only; the GPU smoke `tools/glm5_smoke.py` exists, and no result is recorded in the repo). Every "realised"
value (NRMSE, KL curve, stop step, policy statistics) is still to come.

| model | registry pin | arch | decoder layers | cached state per layer |
|---|---|---|---|---|
| A = `glm4.7-flash` | `zai-org/GLM-4.7-Flash` @ `7dd20894…` (`kvt/registry.py:83`) | `glm4_moe_lite`, 31B MoE (~3B active), bf16 | 47 | MLA: latent 512 + rope key 64 |
| B = `glm5.3` | `zai-org/GLM-5.3` @ `ba32f8c1…` (`kvt/registry.py:87`) | `glm_moe_dsa`, 753B MoE (~40B active), FP8 e4m3 128×128 blocks | 78 | MLA: latent 512 + rope key 64; + DSA indexer key 128 on the 21 "full" indexer layers |

The two models share one tokenizer (GLM-5.3 pin; Flash's `tokenizer.json` is byte-identical, vocab 154,880;
`kvt/glm5.py:35`). Both need transformers ≥ 5.15, and `kvt/glm5.py` is imported lazily. B runs over
`KVT_RECEIVER_GPUS` (GPUs 1–7, layer-balanced). A, the map and the stage-1 moments sit on `cuda:0`.

### 10.1 What is mapped (`kvt/glm5_map.py:1-28`, `130-158`, `331-372`)
There are no per-head K/V. Both models cache the **compressed MLA state**, and the map writes **the whole of B's
cache**, slot by slot. A target layer t has the weights `"<t>.key"`, `"<t>.value"` and (index layers only)
`"<t>.index"`, with `y = x @ W`, no bias. The index slot can take an optional bias.

| slot | B dims | input features x (band `S_t`, ν = 8) | W shape | RoPE |
|---|---|---|---|---|
| `key` = the shared rope key | 64 | A's RoPE-free rope keys of the band, concatenated: 8·64 = 512 | [512, 64] | A's RoPE stripped with A's own cos/sin (θ 1e6); B's RoPE (θ 8e6) re-applied at absolute positions. The models' interleaved RoPE writes the rotated pairs de-interleaved, so the half-split strip / apply of `kvt.modeling.QwenRotaryAdapter` inverts it exactly (`:5-9`, `124-151`, `361-362`) |
| `value` = the latent `kv_a_layernorm(c_kv)` | 512 | A's latents of the band: 8·512 = 4,096 | [4096, 512] | none |
| `index` = B's DSA indexer key (21 layers) | 128 | `[keys | latents]` of the band: 8·576 = 4,608 | [4608, 128] (+ optional bias [128]) | partial: the first 64 dims are rotated (stripped from B's native capture, re-applied on mapping), the other 64 pass through (`:149`, `366-369`) |

This mirrors the Qwen maps (K from the band's K, V from the band's V, §4.1). The index slot is the only new kind.
* **Layer bands 47 → 78** (`solve_base`, `kvt/glm5_map.py:247-260`): `relative_depth_scores(47, 78)` and
  `select_top_k_source_layers(k=ν=8)`, the same two functions as the Qwen path (`kvt/layer_selection.py:313-355`).
  `c(t) = t·46/77`, and `S_t` = the 8 source layers nearest `c(t)`, ordered by distance with ties to the lower index.
  For example t = 0 and 1 → {0…7}, t = 38 → {19…26}, t = 39 → {20…27}, t = 76 and 77 → {39…46}. One band per target
  layer is shared by all three slots.
* **Size**: the stage-1 map has 78·(512·64 + 4096·512) + 21·4608·128 = **178,520,064** weights (fp32 on disk,
  `:90-102`). The rank-16 stage-2 correction trains 78·16·(512+64 + 4096+512) = **6,469,632** parameters.
* **Apply at inference** (`bridged_prefix_cache`, `:375-384` ← `kvt/arm.py:216-221`): A prefills the context piece
  (chunked), `cache_features` strips its RoPE (fp32), `map_cache` applies the three slots **in fp32** and casts the
  result to B's dtype on each layer's device. The result is a `RowCache` (latent, rope key, indexer key). B continues
  on it through `kvt.glm5.generate` (`kvt/reason.py:399-404`).

### 10.2 Stage 1: relative-depth uncentered ridge from fp64 moments (`kvt/glm5_map.py:162-327`, `651-681`)
1. **Docs**: `select_calibration_tokens(spec, tok)` (the shared selector, §1.3) with A's tokenizer on
   `domain:generic-mix`. That gives the same 232 docs (200 train + 32 held-out) in the same key order as the Qwen
   ladder. GLM sequences open with `[gMASK]<sop>` (`kvt/calibration.py:196-201`, `kvt.chat.seq_prefix_ids`): every doc
   = `[gMASK]<sop>` + 31,486 content tokens = 31,488 tokens. `chat_wrap` is refused for this family.
2. **Capture** (`capture_moments`, `:298-327`): A and B each prefill every doc **chunked** (`kvt.glm5.prefill`,
   `KVT_PREFILL_CHUNK` = 1024 queries at a time, `kvt/glm5.py:106-107`). Positions `[::16]` of every slot are kept
   (positions 0, 16, …; position 0 = `[gMASK]`): 200 × ⌈31,488/16⌉ = **393,600** rows (Qwen 1017: 409,600). Keys and
   indexer keys are RoPE-stripped in fp32 and kept in fp32.
3. **Moments** (`Moments`, `:162-220`): raw float64 `G = XᵀX` over all 47·576 = 27,072 source features, `C = XᵀY`
   against all 78·576 + 21·128 = 47,616 target features, plus `Σy²`, `Σy`, `Σx` and n. That is ≈ 16 GB per
   accumulator on the fit device, one for the train docs and one for the held-out docs. There is no shift.
4. **Solve** (`solve_base`, `:236-295`): per (t, slot), `W = (G_II + λI)⁻¹ C_IJ` on the **raw, unnormalised** moments
   (uncentered: no means, no bias). λ = 0.01, solved in fp64 with `torch.linalg.solve`.
5. **Index intercept** (declared, `:241-244`, `253-254`, `276`): B's indexer key is a LayerNorm *with bias* of a linear
   map, so it carries a constant that a no-bias map cannot express. The rule `index_intercept="select"` (the default;
   `learn` does not override it) fits the index slot both without and with a per-layer constant column (`_augmented`,
   `:223-233`; λ also lands on the constant). It keeps the variant with the lower **pooled held-out index NRMSE** on the
   32 selection docs, and one choice holds for all 21 layers. The key / latent slots are always no-bias.
6. **Held-out NRMSE** (`:269-294`): `sqrt(SSE / SST)` per slot and pooled, on the held-out moments at the capture
   stride 16, with SST **centered** (`Σy² − (Σy)²/n`). It is a diagnostic for key / latent and the selection metric
   for the index intercept.
7. The base is cached at `<pair>/_base_cache/glm5-base-nu8-l0.01-s16-<sha16 of the token ids>.safetensors`
   (`:654-656`, `664-680`).

### 10.3 Stage 2: rank-16 distilled forward KL on B's own policy turns (`kvt/glm5_map.py:388-604`, `684-693`)
* **Data** (`stage2_docs`, `:476-500`): `kvt.reasoning_corpus.distill_docs` (the Qwen function) on
  `generic-selfstudy`. With a non-Qwen tokenizer it re-wraps each stored Qwen3 prompt in the GLM5 High markup
  (`selfstudy_prompt_ids`, `kvt/reasoning_corpus.py:148-173`): `[gMASK]<sop><|system|>Reasoning Effort: High<|user|>`
  + the same content (`kvt/chat.py:184-204`). The row split is the same as Qwen's: **held-out = corpus rows 0–99,
  train = rows 100–1,379**. A doc = prompt + the thinking-on tail `<|assistant|><think>` (2 tokens) + the policy turn,
  and the supervised span `cont` = tail + turn ≤ 1,024 (the turn is capped at 1,022).
* **Policy turns** (`KVT_GLM5_POLICY`, `read_policy`, `:446-473`): one JSON file built by `tools/or_native.py policy` +
  `policy-package` (`tools/or_native.py:1-36`, `344-520`). It holds GLM-5.3's own answers to the 1,380 prompts through
  **OpenRouter**:
  * model `z-ai/glm-5.3`, FP8 provider endpoints pinned per row with no fallbacks (default `z-ai/fp8`; the manifest
    records `row_provider`, and the other endpoints used are fp8 ones such as sail-research / novita / siliconflow /
    baidu);
  * **all rows thinking-on**, `reasoning.effort = "high"` (reasoning is mandatory on the API);
  * sampling = `kvt.reason.SAMPLING` (temperature 0.6, top-p 0.95, top-k 20), seed `item_seed(0, str(row id))`,
    `max_tokens` = 1,022 (re-asked with more budget when a cut reply re-tokenises shorter than the cap);
  * turn ids = reasoning + `</think>` + answer, then `<|user|>` if the reply finished, cut at 1,022.

  The fit checks `decode == "glm5.3"`, chat family `glm5_high`, all 1,380 rows present, no empty turn and no stop id
  before the end. It truncates longer turns to the cap and writes the file's sha256 and length statistics into the map
  metadata (`:691-693`).
* **Teacher** (`teacher_logits`, `:416-425`): B native, i.e. a chunked prefill of `doc[:split]` and then one forward of
  `doc[split:]` on that cache. **Student** (`doc_kl`, `:428-443`): A prefills `doc[:split]` (chunked), `map_cache`
  writes B's whole cache (the key and latent maps with the adapters in fp32, the indexer keys from the frozen stage-1
  map), and B runs `doc[split:]` at positions `split…` on a non-storing `frozen_cache` (`:388-401`, the analogue of
  `kvt.distill.prefix_cache`), with decoder layers recomputed in backward (`kvt.distill.recompute_layers_in_backward`).
* **Loss**: `kvt.distill.full_forward_kl` (`kvt/distill.py:407-420`): the exact full-vocab forward KL(teacher ‖ student)
  from fp32 log-softmax (temperature 1), averaged over the `cont` rows (tail + turn), with no weights.
* **FP8 backward** (`kvt/fp8_grad.py`; `distill`, `:503-509`): inside `fp8_input_grads(target)` (around **every**
  stage-2 pass: step-0 check, teacher memo, training), the FP8 linear kernel keeps its forward. Its backward is
  `grad_in = grad_out @ dequant(W)` (blockwise `weight_scale_inv`, fp32) and gives no weight gradients. The experts run
  the `"eager"` implementation (the grouped kernels have no hook).
* **Trainable** (`:520-534`): B and A frozen. For every target layer and slot ∈ {key, value}, `W = W0 + A B` with
  `A ~ N(0, 0.02²)` [in, 16] and `B = 0` [16, out]. The draws are in layer order, key then value, from the torch RNG
  that `kvt learn` seeds with `rc.seed = 0` (`kvt/learn.py:199-208`). The **index slot is not trained** (it only feeds
  the non-differentiable top-k selection).
* **Optimisation** (`:534`, `565-581`): `AdamW(lr=3e-4, weight_decay=0)` with torch default betas / eps. `eff_batch = 8`
  docs per step by gradient accumulation (loss ÷ 8), global grad-norm clip 1.0, and lr = `kvt.distill._cosine_lr`
  (linear warmup over `int(0.05·640) = 32` steps, then constant). **Doc order: a `random.Random(0)` shuffle of the
  train docs, re-shuffled each pass** (Qwen: sequential, see 10.5).
* **Early stopping** (`:549-594`): the held-out KL (mean of `doc_kl` over the 100 held-out docs, the training-objective
  path with the map in fp32) at step 0 (the stage-1 map is a candidate), every 5 steps and at the cap of 640. A new best
  needs `kl < best − es_min_delta` (0). Training stops after 4 checks without a new best, and the best snapshot is
  folded (`W ← W0 + A B`, `:595-603`).
* **Teacher memo** (`:536-547`): bf16 on the host, up to `KVT_TEACHER_MEMO_GB` (default **64** here; Qwen 24). The
  held-out docs come first. The memo saves forward passes and does not change any value (assuming B's logits are bf16;
  not yet verified).
* **Store** (`calib_key`, `:608-613`; `:694-711`): slot `mapper-k8-l0.01-s16-std0-<calib_key>-glm5_high-ridge_distill`.
  The chat family is part of the key because the effort line is in every stage-2 and eval prompt.

### 10.4 Parameter table (the run config field by field; Qwen = the 1017 ladder `rc-8660e1807241`)
| field | value | GLM consumer (file:line) | vs Qwen ladder |
|---|---|---|---|
| `method` | `ridge_distill` | `kvt/learn.py:217-225` → `:468-475` → `glm5_map.learn` | same |
| `base.corpus` | `domain:generic-mix` | `runconfig.calibration_spec` → `select_calibration_tokens` (`glm5_map.py:653`) | same |
| `base.n_train` / `n_select` | 200 / 32 | same call; train → stage-1 moments, select → held-out moments (`:669-672`) | same docs. The 32 also choose the index intercept (forced) |
| `base.context_len` | **31,488** | same call; `[gMASK]<sop>` + 31,486 (`kvt/calibration.py:196-201`) | **forced**: GLM tokens ≈ 0.98× Qwen3, and only 186 of 240 docs reach 32,768. 31,488 keeps the same 232 docs in the same order |
| `base.stride` | 16 | `capture_moments(stride=…)` (`:669-672`) | same (393,600 rows vs 409,600) |
| `base.draw_len` / `scan_limit` / `extra_pool` / `reseed` / `dedupe` / `chat_wrap` | 0 / 160,000 / "" / 0 / false / false | the shared selector | same |
| `kv_nu` | 8 | `DistillConfig.nu` → `solve_base(nu)` (`:634`, `673`) | same rule; 47 → 78 layers |
| `kv_center_ridge` | false | refused if true (`:632-633`) | same |
| `ridge_lambda` | 0.01 | `solve_base(lam)` | same (raw Gram from fp64 moments, fp32 `kvt.ridge._solve_spd`: Cholesky, direct-solve fallback, as Qwen) |
| `k_candidates` | [1, 2, 4] | unused (ridge only) | same (unused in Qwen ridge_distill too) |
| `seed` | 0 | `kvt/learn.py:199-208` (torch / numpy / random); adapter init | same |
| `learned.data` | `reasoning:generic-selfstudy` | `stage2_docs` → `distill_docs` (`:486-489`) | same rows; GLM5 markup (forced) |
| `learned.n_train` / `n_heldout` | 1,280 / 100 | `distill_docs` (`:486`) | same split (held-out = rows 0–99) |
| `learned.context_len` | 9,216 | `distill_docs(max_len=…)` | same. Re-tokenised prompts over 8,192 are kept, not dropped (`kvt/reasoning_corpus.py:148-173`) |
| `learned.continuation` | 1,024 | tail + turn cap (`:492-494`) | same |
| `learned.continuation_mode` | `natural` | `distill_docs(mode=…)` | same |
| `learned.continuation_source` | `policy` | **not read**: always the policy file | GLM policy = OpenRouter file, all thinking-on (forced). Qwen: B samples in-run, per-row thinking flags |
| `learned.draw_len` / `min_response` / chat layout | 0 / 0 / `prompt` | `distill_docs` | same |
| `learned.doc_overlap` | `allow` | not read | not read by the Qwen chat path either |
| `learned.rank` / `init_std` | 16 / 0.02 | `:523`, `530-531` | same |
| `learned.steps` | 640 (cap) | `:565` | same |
| `learned.eff_batch` | 8 | `_distill` loop | same accumulation and order: doc `((step-1)·8 + j) mod 1280` (`kvt/distill.py:1673`) |
| `learned.lr` / `lr_schedule` / `warmup_frac` | 3e-4 / constant / 0.05 | `:534`, `567` (`kvt.distill._cosine_lr`) | same |
| `learned.weight_decay` / `grad_clip` | 0 / 1.0 | `:534`, `580` | same |
| `learned.stopping` / `eval_every` / `es_patience` | early_stop / 5 / 4 | `_distill` | same: `kvt.early_stop.PatienceTracker` (step 0 = the stage-1 map, snapshot on a new best, stop when exhausted) |
| `learned.es_min_delta` | 0 (default) | `PatienceTracker` | same |
| `learned.loss_kl` / `loss_attn_out` / `loss_attn_map` / `loss_hidden` / `loss_every` | 1 / 0 / 0 / 0 / 1 | KL only, weight 1 | same; any other value is refused (`glm5_map.check_config`) |
| `learned.teacher_topk` / `train_means` / `max_train_docs` | null / false / null | refused unless default / refused unless default / read | same |

### 10.5 Known differences from the Qwen ladder recipe
**(a) Forced by the architecture, the tokenizer or the serving setup (declared):**
1. Slots: an MLA latent (512) and a rope key (64) instead of per-head K/V; each model's own RoPE θ and convention.
2. The DSA indexer key slot: fitted in stage 1 only, not trained in stage 2 (top-k is non-differentiable). Its
   per-layer intercept is chosen by held-out index NRMSE. The student's sparse selection uses these frozen mapped keys.
3. FP8 receiver: input gradients only (dequantised-weight backward) and eager experts on every stage-2 pass.
4. Chunked prefill (1,024 queries per chunk) for every prefill: stage-1 captures, teacher prefix, student source, eval.
   It is exact in math; the numeric parity is measured by `tools/glm5_smoke.py` (`ec106b3a`), with no result recorded
   yet.
5. `[gMASK]<sop>` opens every sequence (stage-1 docs, stage-2 prompts, eval prompts), and `base.context_len` is 31,488
   (tokenizer-forced, the same 232 docs).
6. Stage-2 prompts are the same rows in the GLM5 High markup. Prompts over the 8,192 cap after re-tokenising are kept.
7. Policy turns: GLM-5.3 via OpenRouter on FP8 provider endpoints, **all thinking-on at effort High** (the API has no
   off mode). Qwen: B's own HF samples in-run, with the corpus's per-row thinking on/off flags.
8. Store key = calib_key + `-glm5_high` (the effort line is in every prompt).

**(b) Incidental -- made identical to the Qwen path (2026-10-18):**
1. **Training doc order**: same: doc `((step-1)·eff_batch + j) mod n_train` in row order (`kvt/distill.py:1673`).
2. **Early-stop rule**: same: `kvt.early_stop.PatienceTracker(es_patience, es_min_delta)` (step-0 update = the stage-1
   map, snapshot on a new best, stop when exhausted).
3. **Eval-path map precision**: same: the eval bridge applies the map in the cache dtype (bf16; fp32 only with
   `KVT_MAP_FP32=1`, which `kvt.reason` now records instead of refusing); training and held-out checks in fp32.
4. **Feature rounding**: same: RoPE-stripped keys rounded to bf16 (`.to(bf16).float()`) in stage 1, stage 2 and eval.
5. **Stage-1 solve**: same: fp64 moments, fp32 `kvt.ridge._solve_spd` (Cholesky, direct-solve fallback).
6. **Held-out NRMSE**: same: `sqrt(Σ(pred−ref)²/Σref²)` on the 32 held-out docs at stride 1, pooled over slots; the
   index-intercept choice uses it.
7. **Config guard**: same behaviour as reading every field: `glm5_map.check_config` refuses any learned-stage field this
   path does not implement at a non-default value (`continuation_source` must be policy, `continuation_mode` natural,
   `loss_*` KL-only, `teacher_topk` / `train_means` / `adapter` / `teacher` / `prefix_mix` / … at their defaults).
8. **Teacher memo / base cache**: same: memo in the model's dtype up to `KVT_TEACHER_MEMO_GB` (default 24); the base
   cache keyed by `kvt.basecache.base_key("glm5_base", …)` (doc digest, revisions, dtype, device type, GPU, torch,
   ν, chat family). Still no crash-resume / `KVT_DISTILL_STOP_FILE` (optional).

**(c) Store bookkeeping bug -- fixed:** the manifest row, the selection file, the CLI's run-config record and collision
guard and `kvt.reason`'s lookup all use one slot key, `kvt.store.slot_key` (= calib_key + `-glm5_high` for this pair).

### 10.6 Data and evaluation protocol
* **Benches** (all thinking-on, effort High): ZebraLogic (200; `--max-new 8192 --retry-oob-from 4096`),
  `quality_d50q10_think` (500), DevEval `deveval_think` (500; `--max-new 4096 --retry-oob-from 1024`, scorer v2-clean).
* **Split** (`kvt/reason.py:190-220`): piece 1 = GLM5 High head + context + blank line, which A prefills and the map
  bridges (once per document). Piece 2 = question + `<|assistant|><think>`, run by B, which generates the trace and the
  answer (`kvt.glm5.generate`: left-padded continuous batching, eager decode, `kvt.reason.SAMPLING`, per-item seeds).
* **Natives via OpenRouter** (`tools/or_native.py native`, user decision 2026-10-18): GLM-5.3 = `z-ai/glm-5.3` @
  `z-ai/fp8` and GLM-4.7-Flash = `z-ai/glm-4.7-flash` @ `venice/fp8` (the only endpoint up; the effort field has no
  effect there). Both are pinned with no fallbacks. They use the same sampling and per-item seeds and
  `reasoning.effort = "high"`, and the provider applies the chat template (Flash: its own template, the `glm4_flash`
  native format). The settings record `api` = {service, model, provider, reasoning}. **Declared deviation**: the
  natives run on the provider's kernels while the mapped arm runs in HF. A HF-vs-API parity check on ~20 ZebraLogic
  rows is planned (not done).
* Mapped arm: `python -m kvt.reason --bench <b> --prefill glm4.7-flash --decode glm5.3 --cfg rc-0d2800dd76de`.
  Fit: `KVT_RECEIVER_GPUS=1,…,7 KVT_GLM5_POLICY=<turns.json> python -m kvt learn --prefill glm4.7-flash
  --decode glm5.3 --run-config sweeps/1018_glm5_sup1k.json --device cuda:0`.
