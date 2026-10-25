Pipeline-speed report: policy answers → stage 1 → stage 2 → evals → scoring/plot, for the Qwen ladder, Ministral→Mistral and GLM-4.7-Flash→GLM-5.3. Everything below was read-only from `/home/xiaoqingsun004/kv_cache` (branch lily) plus `git show` of `snapshot/glm5-1018-20261019`.

**Headline findings**
1. **Batching does nothing for the canonical Qwen recipe.** `DocObjective.loss_many` (`kvt/distill.py:1103-1112`) falls back to one doc at a time whenever the docs differ in length or supervised length. Every sup1k doc does, so `KVT_DISTILL_BATCH` / `KVT_DISTILL_EVAL_BATCH` have no effect. GLM's `doc_kl_many` (`kvt/glm5_map.py:526-557`) pads instead (prefix padded on the left, span on the right, 2-D mask) and is the version to unify on.
2. **Stage 2 is two separate loops.** `kvt/distill.py:distill_artifact` (Qwen, ERNIE, Mistral) and `kvt/glm5_map.py:_distill` (GLM) repeat the teacher memo, held-out check, early stop, resume and stop-file logic. GLM also has its own stage-1 capture (`capture_moments`), its own policy format (`KVT_GLM5_POLICY`) and its own `learn()` (`:914-1036`).
3. **Policy answers have two formats and two paths.** Local answers go through `KVT_POLICY_STORE` (per-thinking-group JSON keyed by a hash); OpenRouter answers become one row-id JSON. Nothing guarantees the same checkpoint across backends; see §3.
4. **Several exact speed knobs exist but are off by default:** `KVT_HELDOUT_SRC_CACHE_GB=0`, `KVT_TEACHER_MEMO_GPU_GB=0`, `KVT_DISTILL_RECOMPUTE=1`, `KVT_POLICY_COMPILE` unset, `KVT_POLICY_SLOTS` heuristic.
5. **"First 100, then finish" already works through per-item resumability.** `--examples 100`, then `--examples 500`. The trap: native result keys include the batch size.

---

## 1. Per-stage knobs and recorded wall-clock

### 1a. Policy answers (the receiver's own answers to 1,380 generic-selfstudy prompts, cap 1,024)

**Local path.** `tools/gen_policy_answers.py:125-181` → `kvt.distill.mixed_thinking_turns` (`kvt/distill.py:1972`) → `policy_continuations` (`:2065-2153`) → `kvt.reason.generate`, the continuous-batching ring StaticCache.

Knobs:
- **`KVT_POLICY_SLOTS`** (`:2106`): default `max(4, min(64, 65536 // longest prefix))`. The longest prompt in a thinking group sets the slot count for the whole group: 8k+ prompts give about 7 slots. This was hit live ("gives 6 slots for the long-prompt group", `scratchpads/1018_nonqwen_state.md:42`) and overridden by hand (ERNIE 48, Mistral 24).
- **`KVT_POLICY_COMPILE=1`** (`:2137`): CUDA-graph decode. Default is eager, unlike kvt.reason evals, which compile by default.
- **Grouping:** one store file per thinking group (`mixed_thinking_requests`, `:2003-2031`), so groups run one after another. Within a group, rows are sorted by length (`:2125`).
- **Sampling:** per-row seeded streams `item_seed(0, str(i))`, so tokens do not depend on slots or batch.

The file is written atomically, but only once the whole group finishes (`:2146-2152`). A crash mid-group loses that whole group: resumability is per file, not per row.

`tools/gen_policy_answers.py` imports `fit_inputs` from another tool, `tools/truncate_policy_store.py` (`:127`), which is odd coupling. `tools/policy_answers_manifest.py` copies the store files into the shared cache and writes `manifest.json`.

Recorded:

| pair | policy-answer timing |
|---|---|
| ERNIE-21B | ~0.8 s/step at 64 slots, MoE eager, about 3 h (`1018_nonqwen_state.md:27`) |
| Qwen 4B/14B/32B | not recorded locally (`generation_wall_s` is in `gen-<M>.json` on `/workspace`). 32B gen + fit fit inside ~2 h (`1017_receiver_state.md:33-38`) |
| Mistral-128B | slots 24, time unrecorded |

**OpenRouter path (GLM only).** `tools/or_native.py policy` (`:401-460`), then `policy-package` (`:463-525`).
- `ThreadPoolExecutor(--workers 24)`, row claims through O_EXCL files so several processes (one per provider) can share a raw directory.
- Per-row resumable (one JSON per row).
- Rate limiting: an fcntl spacing file per model, `LIMITED_RPM=18`, applied to the endpoints in `LIMITED_ENDPOINTS` (`:80-82`).
- Real run (`snapshot …/or_glm53_par.sh`): z-ai/fp8 with 16 workers plus sail-research/fp8 with 48 workers on the same raw dir, natives running at the same time. Wall-clock not recorded locally.

### 1b. Stage 1

**Qwen / ERNIE / Mistral.** `kvt/learn.py:_train_captures` (`:73-83`) goes through `kvt/capstore.py`.
- Captures are stored in **`/dev/shm/kvt-cap`** (`KVT_CAPTURE_STORE`; RAM, so lost on pod restart; this conflicts with "durable data lives on /workspace").
- Moments are streamed in `KVT_SUFFSTATS_CHUNK_ROWS=4096` (`:137`). `KVT_STAGE1_MOMENTS=on`.
- Shared base fits: `_base_cache`.
- `python -m kvt.capstore warm --model M --run-config J` warms one model as a separate queue job.

Recorded: ERNIE captures 0.3B 86 s, 21B 519 s (`1018_nonqwen_state.md:28`). Real 200×32k base about 15 min on an H200 (`reports/1017_big_to_small.md:452`). 32B fit 1 h 54 min including the 32B capture (`reports/1017_receiver_size.md:113`).

**GLM.** `kvt/glm5_map.py:capture_moments` (`:330-379`).
- One doc per forward. `KVT_PREFILL_CHUNK` (`kvt/glm5.py:118`, default 1024; the fit used 2048: 55.8 vs 58.6 s/doc, 4096 runs out of memory).
- Resume checkpoint every `KVT_GLM5_MOMENTS_EVERY=20` docs. Moments are nu-free and reused across nu (`stage1_states`, `:856-911`). `KVT_GLM5_MOMENTS_IMPORT` is an escape hatch.
- Recorded: 55.8 s/doc × 200 ≈ 3.1 h, plus a stride-1 held-out NRMSE pass over 32 docs. `tools/glm5_capture_bench.py` also measures two docs per forward; that result is not recorded.

### 1c. Stage 2

**Qwen / ERNIE / Mistral** (`kvt/distill.py:1565-1917`).

| knob | default | where |
|---|---|---|
| `KVT_DISTILL_BATCH` / `_EVAL_BATCH` | 1 | `:1532-1539`; no effect on varying-length docs (finding 1) |
| `KVT_TEACHER_MEMO_GB` | 24 (host) | `:892` |
| `KVT_TEACHER_MEMO_GPU_GB` | 0 | `:905` |
| `KVT_HELDOUT_SRC_CACHE_GB` | 0 | `:907`; exact, caches the held-out source prefills |
| `KVT_DISTILL_RECOMPUTE` | 1 | `:911` |
| `KVT_DISTILL_STOP_FILE` | — | `:1831`; wall-clock stop |
| `memo_ids` | — | `:1502`; memoises only revisited docs |
| teacher store `KVT_TEACHER_STORE` | `/dev/shm/kvt-teacher` | `kvt/teachercache.py`; held-out teachers; set `off` in 1017/1018 |

Fixed in the recipe: eff_batch 8, eval_every 5, 100 held-out docs, early stop with patience 4.

All Qwen, ERNIE and Mistral fits ran with the defaults (no pod script sets these knobs).

Recorded s/step on one H200 unless noted:

| fit | s/step | stop | source |
|---|---|---|---|
| 4B | 10.7 | step 80 | `reports/1017_receiver_size.md:108-113` |
| 14B | 14.4 | step 195 | same |
| 32B | 27.8 | step 165; peak 93 GiB | same |
| ERNIE | 27 | step 385 | `reports/1018_nonqwen_generic.md:72` |
| Mistral-128B (3×H200) | 55.8 | wall-clocked at step 215 | `reports/1018_nonqwen_generic.md:138,160` |
| Mistral-128B (2×B200) | 52 | early stop at step 140 | `reports/1018_nonqwen_generic.md:284-286` |

Smoke runs: 4B 15.5 s/step, 32B 20 s/step.

**Structural cost.** Every 5 steps the loop runs 100 held-out student passes, each with a source prefill + map + receiver pass (no grad), against 40 training docs. Held-out checks are therefore a large share of stage-2 time. `KVT_HELDOUT_SRC_CACHE_GB` would remove the repeated source prefills exactly, but it is off by default.

Early stops land at steps 80-200, i.e. 640-1,600 docs. Training docs are seen about once, so memoising training teachers to host RAM is mostly copy overhead.

**GLM** (`kvt/glm5_map.py:677-816`, inside `fp8_input_grads` with eager experts).
- `KVT_GLM5_TRAIN_BATCH` / `KVT_GLM5_HELDOUT_BATCH` (`:716-717`), default 1. Padded batching here is real, but the source prefill inside `doc_kl_many` is still one doc at a time (`:539-542`).
- Memo: `KVT_TEACHER_MEMO_GB=420` in the fit, every teacher memoised (about 317 MB per doc: 1,024 positions × 154,880 vocab × bf16).
- The fit script set neither batch knob, so it ran at batch 1 (`fit_glm5.ready.sh`).
- Recorded: the whole fit took 21:44 → 11:56 UTC (≈14.2 h, one attempt). Stage 2 stopped early at step 290; subtracting stage 1 gives about 10.5 h / 290 ≈ **130 s/step** (inferred, not logged locally).

### 1d. Evals

**`kvt.reason`** (generation benches).
- `--batch` = number of slots. `auto_batch` (`kvt/reason.py:585-601`) is a static per-model table (`MODEL_BYTES`, `KV_BYTES_PER_TOKEN`, `MODEL_GPUS`, `:548-566`, capped at 32).
- The StaticCache ring is sized by `pad_all`, the longest prompt in the **whole** bench, plus max_new (`:878`, `:989`). One long item shrinks the batch for every item.
- CUDA graphs for Qwen. Eager for MoE, for multi-device models (Mistral-128B: about 70 ms/step at 8 slots, ZebraLogic native about 1.2 h per 200 items) and for GLM (`kvt.glm5.generate`: left-padded, rebuilds the cache whenever a row ends, absorbed-MLA decode via `KVT_GLM5_ABSORB`).
- Each job's prefill blocks every slot while it runs (`start()` inside `generate`). The per-document prefix cache is shared across that document's questions (`_by_document`).
- No data parallelism across GPUs: one process per GPU. `--items-from` exists (`:1067`), but two processes writing one result file is unsafe.
- Mistral needed hand-set batch 8/10 because `auto_batch` assumed an even layer split and ran out of memory.

**`kvt evaluate-benchmark`** (letters / option-text QA).
- Batch 1 per question; one prefill per document.
- `--gpus all` launches one worker per GPU over disjoint shards (`kvt/cli.py:235-260`), so data parallelism exists here.
- Cache flushes are throttled by `KVT_FLUSH_EVERY_S=60`.

### 1e. Timing/latency tools (prefill speedup, not pipeline speed)
Three overlapping tools:
- `kvt/timing.py`: the canonical split-GPU TTFT protocol, using `kvt/latency.py`.
- `evaluate-benchmark --with-timing`: an in-process latency store.
- `tools/receiver_maptime.py`: fused map apply vs receiver prefill.

GLM has no equivalent hooked in. Candidates to merge into one `bench` command: `tools/glm5_{capture,decode,stage2}_bench.py`, `tools/stage2_smoke_receiver.py`, `tools/stage2_smoke.py`.

## 2. Bottlenecks and concrete speedups

**Stage 2 (largest win, no recipe change)**
1. **Unify on padded batching.** Port GLM's `doc_kl_many` approach into the universal stage-2 loop and also batch the source prefill. Sort the 8 docs of a step by length and pack; for held-out checks, use fixed length buckets. This is exact up to float noise; GLM's batched-vs-unbatched test exists (`tests/kvt/test_glm5_map.py`).
2. **Turn on the exact caches by default:** `KVT_HELDOUT_SRC_CACHE_GB` and `KVT_TEACHER_MEMO_GPU_GB`, sized from free GPU/host memory. Cache held-out teachers only, unless steps × eff_batch > n_train. Use `KVT_DISTILL_RECOMPUTE=0` when memory allows (4B peaked at 18.7 GiB on an H200).
3. **Persist held-out teachers** to `/workspace` keyed by (receiver pin, doc digest, cont). They are reused across every fit and nu for a pair; today they sit in `/dev/shm` or a per-run memo. For GLM that saves 100 teacher passes per fit; the fit-to-fit saving for training teachers is large too (437 GB at GLM scale, a durability question).
4. Held-out cost is otherwise set by the recipe (eval_every 5, 100 docs). Changing it changes early stopping, so it needs a user decision.
5. Small receivers (4B/8B/14B) fit on one GPU, so a multi-GPU pod should run **one fit per GPU** (as 1017 did). DDP across GPUs for a single fit is only worth it for 32B+.

**Stage 1**
6. GLM: two docs per forward if the capture bench says so (all docs are exactly 31,488 tokens, so no padding), and keep chunk 2048.
7. Qwen: captures go to `/dev/shm` and are lost on restart. Persist them, or persist the fp64 moments, which are small and nu-free like GLM's, to `/workspace`, keyed by base key.
8. Overlap: policy answers (receiver only) and stage-1 captures (both models) are independent and can run on separate GPUs, or on the API.

**Policy answers / natives**
9. Replace the slot heuristic with length bucketing (slots per bucket from a memory budget), and default `KVT_POLICY_COMPILE=1` for dense models.
10. **vLLM** (none in the repo today; only transformers 4.57.3 and a second tf5 venv for GLM) for natives and policy answers. Paged attention removes the `pad_all` / longest-prompt sizing problem. Caveats: it breaks the "per-item seeded uniform stream" property (vLLM seeds per request, not with our `_uniforms`). Kernel differences are already accepted as a deviation for the OpenRouter natives. This would need a third venv.
11. Make policy generation resumable per row (incremental append) instead of per file.

**Evals**
12. `kvt.reason`: size the ring per pass from the todo items' longest prompt, not the whole bench. The key's `batch` is the trap (§4).
13. Safe item sharding across GPUs (`--shard i/n` writing separate files, merged on read) for small receivers.
14. Prefill the next job's prefix asynchronously so slots don't sit idle.
15. Pre-compile CUDA graphs once per (model, slots, cache_len) and share them across arms in one process; `models_cache` already exists.
16. Run natives early (they don't depend on the map), the screen pass for every eval before any full pass, and autoscorers on CPU while the GPUs generate (as 1017/1018 did by hand).

## 3. Local vs OpenRouter generation and checkpoint identity

**Today**
- **Local natives:** `kvt.reason` with arms B/A. Files are `reason/<bench>/native/<model>/<full|qonly>-<hash>.jsonl`, keyed by settings, model and **batch**.
- **API natives:** `or_native.py native` (`:301-337`) writes the same path, with key = native settings + `api: {service, model, provider, reasoning}` and no batch (`arm_keys`, `:219-232`). Rows are built by `make_row` with the same outcome rules; the retry protocol is mirrored.
- **Who wins when both exist:** `tools/reason_ci.py:discover` (`:275-305`) takes the file with the **most rows**. Local vs API is chosen implicitly, which should be explicit.
- **Policy answers:** local goes to `KVT_POLICY_STORE` hash-named files read by `distill.py`. The API goes to raw/*.json → `glm5.3_cap1024.json` read only by `glm5_map.py`. To unify:
  - one row-id-keyed format with a manifest (model_id, revision, backend, provider, quantization, sampling, seed rule, chat family, thinking flags per row);
  - one reader used by every pair.
- **What the API path does differently:**
  - Token ids are **re-tokenised from text** (`turn_ids`, `:370-382`), not the model's own ids.
  - The provider applies the chat template; the local path uses kvt.chat markup.
  - Seeds are sent (`item_seed % 2^31`) but most providers ignore them, so answers are not reproducible.
  - GLM forced all rows thinking-on.
  - `MODELS` in `or_native.py:71-74` holds only GLM entries, with hardcoded `CORPUS="generic-selfstudy"`, `N_ROWS=1380`, `CONT_LEN=1024` (`:341`, `:367`).

**Guaranteeing the same model/checkpoint**
- Local: the registry pins `model_id@revision` (`kvt/registry.py:164 resolve`).
- OpenRouter has no revision pin. The best available:
  - pin the provider endpoint tag with `allow_fallbacks: False` (done);
  - require the endpoint's `quantization` to match the local dtype: bf16 for Qwen/Mistral, fp8 for GLM-5.3 (whose HF checkpoint is itself FP8). Check it through the `/models/{id}/endpoints` probe (`cmd_probe`) and record it;
  - record the served dated slug (`resp["model"]`, e.g. `z-ai/glm-5.3-20260816`) and refuse mixed slugs inside one result set;
  - verify the provider's tokenizer/template by comparing `prompt_tokens` with the local count (already recorded per row);
  - run a **parity gate** before bulk use: teacher-forced logprobs or a greedy-prefix match on ~20 items, local vs API (planned for GLM, `METHODS.md:799`, never done).

**What a unified `generate(backend=local|openrouter)` needs**
- **Inputs:** model registry name; prompts as token ids, plus user-content text for the API, asserted to re-encode to the same ids (as `policy_inputs` does); per-row sampling, seed, budget and stop ids; thinking flag / reasoning effort.
- **Outputs:** token ids, text, finish reason, usage, and a provenance block.
- **Backend-specific parts:** concurrency (slots vs workers), rate limits (`LIMITED_ENDPOINTS` is hardcoded), retry/backoff (`ask`), cost accounting, key handling (`/root/.openrouter_key`).
- **Shared parts:** per-row resumable append-only storage; the same row schema for natives and policy answers; the result key includes `backend` + provider + quantization so local and API rows never mix silently; a rule for which backend the plots read.

## 4. "First 100 items, then finish" as one flag

**Already supported**
- `kvt.reason`, `or_native native` and `evaluate-benchmark` take `--examples N`. Results are per item and append-only; the result key excludes `examples`, so a later larger N adds only the missing items. `--retry-oob-from` retries only out-of-budget items within the first N.
- `auto_batch` is computed from the bench's full item set, so an auto-batch native key is identical for n=100 and n=500.
- Scoring/plots take `--examples N` / `--bench-n BENCH=N` and score the common prefix (`tools/plot_1013_p1.py:741-753`, `tools/receiver_sweep_table.py:25-27,234`). `reason_ci` defaults to the largest common prefix of at least 100.

**Traps**
- The native key includes `batch`. An explicit `--batch` that differs between the screen and full runs forks the result file; 1017 had to pass "--batch 17/18/11 = the existing result keys". Remove `batch` from the key: the continuous sampler doesn't depend on it, per the docstring at `kvt/reason.py:532-533`.
- d50q10 benches: first 100 items = 10 documents, so the doc-clustered CIs are weak.
- Screen sizes differ across studies: the GLM run used 200 for every eval and scored natives on the first 200 of 500.

**Proposal**
- An eval-suite config listing per bench: `screen_n`, `full_n`, budgets, retry_from.
- One flag on the runner: `--phase screen|full` (or `--n screen`). The chain enqueues the screen pass for every (eval × arm) before any full pass.
- Scoring/plots auto-pick the common prefix and mark the screen state in the figure.

## OPEN QUESTIONS / AMBIGUITIES FOR THE USER
1. **Natives source:** for pairs where both exist, should plots use local HF natives or OpenRouter natives? Today `discover` silently takes the file with more rows. Should the API be allowed for natives of Qwen/Mistral too, or only when a model won't fit?
2. **Policy answers via API:** are re-tokenised API text turns acceptable stage-2 data for every pair, given non-reproducible seeds and provider templates? Or is the API only a fallback for receivers too big to host?
3. **Thinking flags:** GLM used all rows thinking-on (forced). Should the unified recipe keep per-row thinking flags where the model supports them (Qwen), or move every pair to one rule?
4. **OpenRouter quantization rule:** require bf16 endpoints for bf16 local checkpoints (often unavailable, or fp8 only), or accept any recorded quantization plus a parity gate? What parity threshold blocks a run?
5. **vLLM:** OK to add a vLLM venv for natives and policy answers? That gives up the exact per-item uniform-stream sampler (tokens stop matching HF numerically) and adds a third environment next to tf4.57 / tf5.
6. **Held-out check cost:** eval_every 5 with 100 held-out docs is part of the recipe (it drives early stop). May it change, e.g. fewer held-out docs or eval_every 10, or is only exact speedup allowed?
7. **Defaults for the exact speed knobs:** should held-out source cache, GPU teacher memo, no recompute and padded batching become always-on, auto-sized from memory? (They change GPU numerics only at float level.)
8. **Durable caches:** persist stage-1 captures, or only fp64 moments (small, nu-free)? Persist teacher logits (about 0.3 GB per doc per receiver) to `/workspace`, or treat them as recomputable?
9. **Native result key:** drop `batch` (and `gpus`) from native keys? Existing files would need a one-time rename/migration; the user said no backwards compatibility is needed.
10. **Screen size:** what is the canonical screen N per bench (100 everywhere, or 200 as in the GLM run), and should natives also run screen-first?
11. **Docs vs code:** METHODS §10 disagrees with the code in three places:
    - GLM doc order: "random shuffle" at `:708` vs "Qwen order" at `:769` and the code (`glm5_map.py:767`);
    - teacher memo default: "64" at `:714` vs 24 in code;
    - "still no crash-resume" at `:783` vs `_save_stage2` existing.
    Fix the docs to match the code?
12. **Dead code:** `kvt/glm.py` (GLM-4-9B → GLM-4.7-355B, `scratchpads/1018_glm_plan.md`) looks abandoned and the ERNIE pair is a proof of concept. Delete both, or keep them as model types in the unified code?