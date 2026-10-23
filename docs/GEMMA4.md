# Gemma-4-E2B -> Gemma-4-31B: first runs on a pod

Code: `kvt/models/gemma4.py` (adapter, kinds `gemma4` and `gemma4_kv`), `kvt/models/gemma4_decode.py` (paged decode),
configs `configs/models/gemma-4-{e2b,31b}.toml`, `configs/pairs/gemma-4-e2b__gemma-4-31b.toml`,
`configs/pipelines/gemma4.toml`. Tracker: `docs/RUN_TRACKER.md` (Gemma section).

## What the pair maps

* Receiver slots (31B): `k_sw` / `v_sw` on the 50 sliding layers (16 x 256; RoPE-free key, value), `k_g` on the 10
  full layers (4 x 512, RoPE-free key). The full-layer value is DERIVED from `k_g` (`attention_k_eq_v`:
  `v_norm(k_g / k_norm.weight)`), never mapped. `from_slots` keeps only the last W - 1 = 1023 positions of the
  sliding layers; full layers keep every position.
* Source features (E2B, adapter `gemma4_kv`, user decision 2026-10-22: KV only, no hidden states): `k_src` / `v_src`
  = the RoPE-free key / value of the 15 KV-owning layers (0-14; layers 15-34 reuse their K/V). The 12 sliding layers
  (1 x 256) are zero-padded to the full layers' 512, so all 15 layers form ONE feature group and stage-1 `nu` counts
  own-KV layers: `reldepth_bands` reads the nu own-KV layers nearest t * 14 / 59 (nu <= 15).
* Logits are soft-capped (`30 * tanh(lm_head(h) / 30)`) inside `lm_head`, so stage 2's teacher-from-hidden path
  sees the capped logits.

## Run first (in this order)

All from the repo root on the pod, venv active, `export HF_HUB_CACHE=/dev/shm/hf-hub HF_DATASETS_OFFLINE=1`.

1. CPU tests (on a 1-GPU host hide the GPU so the gloo TP ranks stay on the CPU):

   ```bash
   CUDA_VISIBLE_DEVICES= python -m pytest -q tests/models_gemma4 tests/tp/test_gemma4_tp.py \
       tests/models/test_chat_gemma4.py tests/models/test_registry.py tests/models/test_chat.py tests/config
   ```

2. GPU smoke, the slot round trip of each model (own cache -> `to_slots` -> `from_slots` -> decode 32 tokens):

   ```bash
   python -m kvt smoke --model gemma-4-31b --length 4096
   python -m kvt smoke --model gemma-4-e2b --length 4096
   ```

   Expect `greedy_agree` 1.0 and `kl` of about 2e-3 to 5e-3. The printed `"pass": false` is expected: `KL_PASS` is
   1e-3, and Gemma's attention scaling of 1.0 makes the bf16 key rounding of the RoPE strip / re-apply show up as
   about 3e-3. At fp32 the same round trip gives KL 7e-8 (E2B) and 8e-8 (31B), so the plumbing is exact.

3. Stage-1 pool (once; needs `data/generic-mix-units-v1` on hot disk, about 45 s of CPU):

   ```bash
   python -m kvt.data.pool build generic-mix-v1-gemma4 --cache-dir /dev/shm/hf-hub
   ```

   Then push it to durable like the other pool pins (docs/DATA.md).

4. Stage-2 answers (PAID, OpenRouter Crusoe bf16, about 1,380 rows, roughly $1-2; needs the user's OK; or set the
   pair's `answers` backend to `"hf"` to generate them locally):

   ```bash
   python -m kvt run configs/pipelines/gemma4.toml --only answers
   ```

5. Stage-1 nu knee sweep:

   ```bash
   python -m kvt fit --pair gemma-4-e2b__gemma-4-31b --map sup1k --stage1-only --nu 2,4,8,15
   ```

   Pick nu at the held-out-loss knee, then point the pipeline's `maps` / `arms` at that nu's recipe (`sup1k` = nu 8
   is the placeholder; add a recipe in configs/recipes.toml for another nu).

6. The pipeline (stage 2 -> screen6 at n = 100 -> `final_plots/gemma-4-e2b_gemma-4-31b.png`):

   ```bash
   python -m kvt run configs/pipelines/gemma4.toml --plan --gpus 2x180   # check first
   python -m kvt run configs/pipelines/gemma4.toml
   ```

## GPU count

`kvt run --plan` refuses the pair's train steps (stats, fit) on ONE 180 GB GPU: weights 70.7 GB plus a planned
working set of 89 GB at 32768 tokens, over the 135 GB usable. It plans on 2 x 180 GB (the fit and stats steps take 2
GPUs; evals and natives take 1). `kvt fit --stage1-only` goes through the same planner, so the sweep also wants 2 GPUs.
On a 1-GPU pod the sweep only runs by calling `kvt.fit.nu_sweep(..., devices=("cuda:0",))` directly; that is how the
smoke in the next section was run.

## Executed so far (2026-10-22, 1 x B200, review pass)

* CPU: `tests/models_gemma4` (both files), `tests/tp/test_gemma4_tp.py`, and tests/models, models_gqa, models_qwen35,
  rope_audit, data, gen, stage1, stage2, config, engine, evals, guards all pass. The 3 failures left are also on
  plain lily (`test_no_hidden_constants`: kvt/stats/moments.py PRODUCT_BLOCK_BYTES; two mistral3 tokenizer tests).
* GPU: the round-trip smokes above (bf16 and fp32). A stage-1 nu sweep smoke (recipe `smoke`: 4 + 2 docs x 2048
  tokens, nu 2, 4, 8, 15): capture, moments, solves and the held-out boundary-NLL pass all ran through the mapped
  cache. The numbers are meaningless with 4 docs: held-out NLL 17.7 / 16.4 / 14.2 / 12.7, NRMSE 2.85 / 1.56 / 0.96 /
  0.88.
* The decode and TP agents' runs: paged decode against HF on the B200; real-31B TP2 vs TP1 on the CPU.

## Never executed

* The real `sup1k` stage 1 (32k-token docs), stage 2, any mapped-arm eval, the screen6 evals, the plot.
* The answers step (OpenRouter, paid; the provider and effort settings are unprobed).
* Multi-GPU runs: layer split over 2 GPUs, NCCL tensor parallelism, multi-GPU paged decode.
* The h-feature routes (kind `gemma4` as a source). They are kept in the adapter but are not used by this pair.

## Native chat head arm (`map:<recipe>+nativehead`, 2026-10-23)

A mapped arm variant: the 31B's cache rows of the prompt's constant chat head (`<bos><|turn>user\n` = 4 ids with
thinking off; the 11-id system `<|think|>` head with thinking on) come from the 31B's own prefill of exactly those
ids (`kvt.maps.bridge.native_head_slots`, computed once per receiver and head), every other row from the map. The
swap runs on the mapped slots before `from_slots`, so a prefix longer than 1023 tokens gets the native head rows in
the 10 full layers only (the sliding tail starts past the head). The head is matched against the prompt's own ids
(longest common prefix; a context starting with `\n` merges with the head's last `\n`, so only 3 rows are swapped).
Keyed as `native_head: true` in the arm fields only when set (plain map arms keep their result keys). Pipeline:
`configs/pipelines/gemma4-nativehead.toml` (DevEval n = 200, plain vs native-head arm of `sup1k_nu15`, no new fit).
Tests: `tests/models_gemma4/test_native_head.py`.

## Iteration: chat-framed stage-1 docs (branch gemma4-frame, 2026-10-23)

Recipe `sup1k_nu15_frame` (one knob vs `sup1k_nu15`): `stage1.docs.frame = "user_turn"`. Every stage-1 train and select
doc becomes the 31B's thinking-off user-turn head `<bos><|turn>user\n` + the same pool text, still exactly 32768
tokens (the head counts toward the length, so the text is cut shorter by the head). The same docs are selected, and
source and receiver read identical ids. `kvt.data.corpora.check_frame` refuses the frame when the pair's tokenizer
fingerprints differ or the two thinking-off heads tokenize differently. The field is hashed only when it is set, so
every existing docs sha, stats_key and run_key is unchanged. Stage 2 is unchanged. Pipeline:
`configs/pipelines/gemma4-frame.toml` (DevEval + LongBench v2 at n = 200 against `sup1k_nu15`). It needs its own
stage-1 moments, because the docs sha differs.
