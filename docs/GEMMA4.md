# Gemma-4 pairs (E2B / E4B -> 31B)

Code: `kvt/models/gemma4.py` (adapter kinds `gemma4` and `gemma4_kv`), `kvt/models/gemma4_decode.py` (paged decode).
Configs: `configs/models/gemma-4-{e2b,e4b,31b}.toml`, `configs/pairs/gemma-4-{e2b,e4b}__gemma-4-31b.toml`, pipelines
`configs/pipelines/gemma4.toml` (E2B), `gemma4-e4b-tok.toml` (E4B), `gemma4-natives.toml` (natives only).
Pre-canonical iteration results: `reports/docs_history/RUN_TRACKER.md` (Gemma section).

## What the pair maps
* Receiver slots (31B): `k_sw` / `v_sw` on the 50 sliding layers (16 x 256; RoPE-free key, value), `k_g` on the 10
  full layers (4 x 512, RoPE-free key). The full-layer value is DERIVED from `k_g` (`attention_k_eq_v`:
  `v_norm(k_g / k_norm.weight)`), never mapped. `from_slots` keeps only the last W - 1 = 1023 positions of the
  sliding layers; full layers keep every position.
* Source features (adapter `gemma4_kv`, KV only): `k_src` / `v_src` = the RoPE-free key / value of the KV-owning
  layers (E2B: 15, layers 0-14; E4B: 24); the KV-shared layers reuse them. Sliding layers are zero-padded to the full
  layers' width so all own-KV layers form ONE feature group; stage-1 `nu` counts own-KV layers (E2B nu <= 15).
* Type bands (`stage1.band = "type_abs_depth"`, E4B): per receiver attention type, the nu source layers of that type
  nearest the absolute depth; own-KV layers give `[K | V]` (`src_kv_sw` / `src_kv_g`), KV-shared layers their h
  (`src_h_sw` / `src_h_g`; `Gemma4KvAdapter.enable_type_bands`).
* Token features: the RAW input-embedding table (no sqrt(hidden) scale, no per-layer input embeddings); the block
  joins every feature group (`tests/models_gemma4/test_gemma4_tokfeat.py`).
* Logits are soft-capped (`30 * tanh(lm_head(h) / 30)`) inside `lm_head`, so stage 2's teacher sees the capped logits.

## Canonical setup
| pair | recipe | stage 1 |
|---|---|---|
| E2B -> 31B | `sup1k_nu15_tok` (default early stop, patience 4) | nu 15 = every own-KV layer |
| E4B -> 31B | `sup1k_tad_nu4_p128_tok` (trained; its best step is the one patience 4 keeps) | type bands, nu 4 (user pick from the `s1_tad_tok_nu{2,4,8}` sweep) |

* Data (`[data]` of both pairs, one pin pair for E2B and E4B: same tokenizer and receiver): `generic-mix-v4-gemma4`
  (stage 1, chats in the 31B's template) and `generic-selfstudy-v4-gemma4` (stage 2).
* Evals: `screen9` at n = 100, thinking off except `zebralogic@on`; arms source native, map, receiver native,
  receiver q-only.
* Backends `"auto"`: the 31B's answers and generate-eval natives on OpenRouter (Crusoe bf16, paid: `allow_paid`);
  the sources and every choice eval local on HF.
* E4B -> 31B fp64 moments are large: `gemma4-e4b-tok.toml` sets `[speed] moments_device = "cpu"` (sums on the host).

## Run
```
python -m kvt run configs/pipelines/gemma4.toml --plan     # layouts and paid steps
scripts/pod.sh <pod> up configs/pipelines/gemma4.toml      # or gemma4-e4b-tok.toml
```
The train steps (stats, fit) need the 31B + source + map + working set (2 GPUs of 141-180 GB); evals and natives take
1 (`--plan` shows the layouts).

## Smoke checks
`python -m kvt smoke --model gemma-4-31b --length 4096` (and `gemma-4-e2b`): the slot round trip (own cache ->
`to_slots` -> `from_slots` -> decode 32 tokens). Expect `greedy_agree` 1.0 and `kl` about 2e-3 to 5e-3 (bf16 key
rounding of the RoPE strip / re-apply under Gemma's attention scaling 1.0; at fp32 KL ~1e-7).
