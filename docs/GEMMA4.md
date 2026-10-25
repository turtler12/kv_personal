# Gemma-4-E2B -> Gemma-4-31B

Code: `kvt/models/gemma4.py` (adapter, kinds `gemma4` and `gemma4_kv`), `kvt/models/gemma4_decode.py` (paged decode),
configs `configs/models/gemma-4-{e2b,e4b,31b}.toml`, `configs/pairs/gemma-4-{e2b,e4b}__gemma-4-31b.toml`,
`configs/pipelines/gemma4.toml`. Results of the pre-canonical iteration: `docs/RUN_TRACKER.md` (Gemma section).
Merged into `lily-merge` on 2026-10-23 (docs/MIGRATION.md "Gemma merge").

## What the pair maps

* Receiver slots (31B): `k_sw` / `v_sw` on the 50 sliding layers (16 x 256; RoPE-free key, value), `k_g` on the 10
  full layers (4 x 512, RoPE-free key). The full-layer value is DERIVED from `k_g` (`attention_k_eq_v`:
  `v_norm(k_g / k_norm.weight)`), never mapped. `from_slots` keeps only the last W - 1 = 1023 positions of the
  sliding layers; full layers keep every position.
* Source features (E2B, adapter `gemma4_kv`, user decision 2026-10-22: KV only, no hidden states): `k_src` / `v_src`
  = the RoPE-free key / value of the 15 KV-owning layers (0-14; layers 15-34 reuse their K/V). The 12 sliding layers
  (1 x 256) are zero-padded to the full layers' 512, so all 15 layers form ONE feature group and stage-1 `nu` counts
  own-KV layers: `reldepth_bands` reads the nu own-KV layers nearest t * 14 / 59 (nu <= 15). The E4B has 24.
* Logits are soft-capped (`30 * tanh(lm_head(h) / 30)`) inside `lm_head`, so stage 2's teacher-from-hidden path
  sees the capped logits.
* Token features (`stage1.token_features`, D38): `gemma4_kv` sources use the RAW input-embedding table (no sqrt(hidden)
  scale, no per-layer input embeddings); the block joins every feature group. CPU-exactness-tested
  (`tests/models_gemma4/test_gemma4_tokfeat.py`), GPU smoke pending; recipe `sup1k_nu15_p128_tok`.
* Type bands (`stage1.band = "type_abs_depth"`, D39): per receiver attention type, the nu source layers of that type
  nearest the absolute depth; own-KV layers give `[K | V]` (`src_kv_sw` / `src_kv_g`), KV-shared layers their h
  (`src_h_sw` / `src_h_g`; `Gemma4KvAdapter.enable_type_bands`, which also drops the unread padded `k_src` / `v_src`
  from the capture); a nu sweep takes nu up to the source's layer count ("all" = 35: each type reads min(nu, its
  count)). Recipes `s1_tad_*` / `sup1k_tad_nu<N>_p128[_tok]`,
  pipeline `configs/pipelines/archive/gemma4-tad.toml` (E4B -> 31B; its SIZING note).

## The canonical setup

* Recipe `sup1k_nu15_p128` (configs/recipes.toml): kvlingo, nu 15 (every E2B own-KV layer), early-stop patience 128
  (= the 640-step cap). It is the best pre-canonical map, measured on the LEGACY pins, the old eval code and with the
  head mapped in stage 2; the user refits it on the v2 pins.
* Data (`[data]` of both pairs): `generic-mix-v2-gemma4` (stage 1; chat units in the 31B's own template) and
  `generic-selfstudy-v2-gemma4` (stage 2; v1's length rule in the 31B's tokenizer and chat head, the pool's documents
  excluded by identity). Pins, shas and commands: docs/MIGRATION.md (Pins table).
* Evals: screen8 at n = 100 (fair-evals), thinking off except zebralogic@on.
* Arm `map:sup1k_nu15_p128+nativehead`: the 31B's cache rows of the prompt's constant chat head (`<bos><|turn>user\n`
  = 4 ids with thinking off; the 11-id system `<|think|>` head with thinking on) come from the 31B's own prefill of
  exactly those ids (`kvt.maps.bridge.native_head_slots`, computed once per receiver and head), every other row from
  the map. Every prompt must open with the whole head (`kvt.maps.bridge.head_rows` refuses one that does not); a
  model without a head (no `seq_prefix`, raw choice prompts) maps everything. Keyed as `native_head: true` in the arm
  fields only when set. Eval-only: stage 2 still maps the head (D27 in stage 2 is not implemented yet).

## Run order (pod, repo root, `source scripts/env.sh`)

1. Stage-2 answers (PAID, OpenRouter Crusoe bf16, 1,380 rows, roughly $1-2; needs the user's OK; or set the pair's
   `answers` backend to `"hf"` to generate them locally): `python -m kvt run configs/pipelines/gemma4.toml --only
   answers`.
2. The pipeline (stats, fit, screen8, `final_plots/gemma-4-e2b_gemma-4-31b.png`): `python -m kvt run
   configs/pipelines/gemma4.toml --plan` first, then without `--plan`. The train steps (stats, fit) need 2 x 180 GB
   (or 2 x H200); evals and natives take 1.

## Smoke checks

`python -m kvt smoke --model gemma-4-31b --length 4096` (and `gemma-4-e2b`): the slot round trip (own cache ->
`to_slots` -> `from_slots` -> decode 32 tokens). Expect `greedy_agree` 1.0 and `kl` about 2e-3 to 5e-3 (bf16 key
rounding of the RoPE strip / re-apply under Gemma's attention scaling 1.0; at fp32 KL ~1e-7).

## Legacy iteration records (2026-10-22/23; not merged)

The h / KV+h feature sources (`gemma-4-e2b-h`, `gemma-4-e2b-kvh`, kind `gemma4_kvh`), chat-framed stage-1 docs
(`stage1.docs.frame`, DevEval .360 vs .395), the rank / lr / ctx contrasts, the E4B recipes and the DevEval task map
stay on branch `gemma4` (head 9a69fbb6); their results are in docs/RUN_TRACKER.md.
