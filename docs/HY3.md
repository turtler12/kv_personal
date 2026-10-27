# Hunyuan-1.8B -> Hy3

Code: `kvt/models/gqa.py` (families `hy_v3`, `hunyuan_v1_dense`), `kvt/dist/moe.py` + `kvt/dist/shard.py` (Hy3 expert
parallel), `kvt/dist/mla.py:load_sharded` (streamed per-rank load, Hy3 key renames), `kvt/models/chat.py` (`hy3`,
`hy1`). Configs: `configs/models/{hy-1.8b,hy3}.toml`, `configs/pairs/hy-1.8b__hy3.toml`, pipeline
`configs/pipelines/hy3-tok.toml`. Decisions D54-D60 (`docs/CANONICAL_RECIPE.md`).

## What the pair maps
* Hy3 (`tencent/Hy3`, 590 GB bf16 as loaded): 80 GQA layers, 8 KV heads x 128, q / k RMSNorm before RoPE (theta
  11.16M); MoE 192 experts top-8 + 1 shared (layer 0 dense); the MTP layer is not loaded. Slots `k` (RoPE-free) / `v`.
* Hunyuan-1.8B-Instruct: 32 GQA layers, 4 KV heads x 128, q / k RMSNorm AFTER RoPE (fixed NTK alpha 1000, rope type
  `ntk_alpha`), tied embeddings. Its slot `k` divides the norm weight out before stripping RoPE (D60).
* One tokenizer (fingerprint `b4a6d2646b757990`): the 1.8B reads Hy3's ids (same BPE; Hy3 renamed 28 specials at the
  same ids). Mapped arms and both data pins are in Hy3's template; the 1.8B's natives in its own (`hy1`).
* Thinking: Hy3 toggles (`reasoning_effort` no_think = off, high = on); the 1.8B toggles (`enable_thinking`).

## Canonical setup
* Recipe `sup1k_tok` (token features; nu 8 = the preset's until the sweep below picks one).
* Data: `generic-mix-v4-hy3` (stage 1) and `generic-selfstudy-v4-hy3` (stage 2), the v4 build rule in Hy3's tokenizer
  and template (`docs/DATA.md`).
* Evals: `screen9chat` at n = 100, thinking off except `zebralogic@on`; arms source native, map, receiver native,
  receiver q-only.
* Backends `"auto"`: Hy3's answers and generate-eval natives on OpenRouter (GMICloud bf16, paid); the 1.8B and every
  choice eval local on HF.
* GPUs (`--plan`): TP 4 on 4x B300 (149 GB of Hy3 per rank), TP 8 on 8x H200 / 8x B200; the 1.8B replicated.

## Run (pod, CPU steps first)
```
# 1. data pins (CPU, minutes), then push them and commit the generated prompts config
python -m kvt.data.pool build generic-mix-v4-hy3 --rule generic-mix-v4 --cache-dir $HF_HUB_CACHE
python -m kvt.data.selfstudy_build build --model hy3 --context-len 9216 --answers-cap 1024 --length-rule v1 \
  --pool-pin generic-mix-v4-hy3 --out-pin generic-selfstudy-v2-hy3 --config-out configs/prompts/generic-selfstudy-v2-hy3.toml
python -m kvt.data.selfstudy_build add-multichat --model hy3 --base generic-selfstudy-v2-hy3 \
  --pool-pin generic-mix-v4-hy3 --context-len 32768 --answers-cap 1024 --out-pin generic-selfstudy-v4-hy3 \
  --config-out configs/prompts/generic-selfstudy-v4-hy3.toml
# 2. weights local (a TP launch never downloads)
python -m kvt weights --model hy3 && python -m kvt weights --model hy-1.8b
# 3. stage-1 nu sweep: one moments pass, every nu scored on the select docs (held-out boundary NLL + NRMSE)
python -m kvt fit --pair hy-1.8b__hy3 --map sup1k_tok --nu 2,4,8,16,32
# 4. the user picks nu; nu != 8: a sup1k_nu<N>_tok recipe in configs/recipes.toml, named in hy3-tok.toml
# 5. stage 2 + evals + plot (lead VM)
scripts/pod.sh <pod> up configs/pipelines/hy3-tok.toml
```
