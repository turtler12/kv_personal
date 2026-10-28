# Hunyuan-1.8B -> Hy3

Code: `kvt/models/gqa.py` (families `hy_v3`, `hunyuan_v1_dense`), `kvt/dist/moe.py` + `kvt/dist/shard.py` (Hy3 expert
parallel), `kvt/dist/mla.py:load_sharded` (streamed per-rank load, Hy3 key renames), `kvt/models/chat.py` (`hy3`,
`hy1`). Configs: `configs/models/{hy-1.8b,hy3}.toml`, `configs/pairs/hy-1.8b__hy3.toml`, pipeline
`configs/pipelines/hy3-tok.toml`. Decisions D69-D75 (`docs/CANONICAL_RECIPE.md`).

## What the pair maps
* Hy3 (`tencent/Hy3`, 590 GB bf16 as loaded): 80 GQA layers, 8 KV heads x 128, q / k RMSNorm before RoPE (theta
  11.16M); MoE 192 experts top-8 + 1 shared (layer 0 dense); the MTP layer is not loaded. Slots `k` (RoPE-free) / `v`.
* Hunyuan-1.8B-Instruct: 32 GQA layers, 4 KV heads x 128, q / k RMSNorm AFTER RoPE (fixed NTK alpha 1000, rope type
  `ntk_alpha`), tied embeddings. Its slot `k` divides the norm weight out before stripping RoPE (D75; a RoPE pair with a
  weight ~0 is 0: it keeps no position-free content). With the norm after RoPE its features depend on absolute position: the source always prefills from
  position 0 (every kvt path does). It embeds Hy3's eos as its own (D77).
* One tokenizer (fingerprint `b4a6d2646b757990`): the 1.8B reads Hy3's ids (same BPE; Hy3 renamed 28 specials at the
  same ids). Mapped arms and both data pins are in Hy3's template; the 1.8B's natives in its own (`hy1`).
* Thinking: Hy3 toggles (`reasoning_effort` no_think = off, high = on); the 1.8B toggles (`enable_thinking`).

## Canonical setup
* Recipe `sup1k_nu10_tok` (token features; nu 10 = ~30% of the 1.8B's layers, D76). The sweep below is read before
  stage 2 (receiver baselines, paired SE, rule pick).
* Data: `generic-mix-v4-hy3` (stage 1) and `generic-selfstudy-v4-hy3` (stage 2), the v4 build rule in Hy3's tokenizer
  and template (`docs/DATA.md`).
* Evals: `screen9chat` at n = 100, thinking off except `zebralogic@on`; arms source native, map, receiver native,
  receiver q-only.
* Backends `"auto"`: Hy3's answers and generate-eval natives on OpenRouter (GMICloud bf16, paid); the 1.8B and every
  choice eval local on HF.
* GPUs (`--plan`): TP 4 on 4x B300 (149 GB of Hy3 per rank), TP 8 on 8x H200 / 8x B200; the 1.8B replicated.

## Run
Before any GPU: data pins (`generic-mix-v4-hy3`, `generic-selfstudy-v{2,4}-hy3`) and Hy3's stage-2 answers are on
durable (OpenRouter; endpoint refusals within 0.5% are recorded, D78). The env artifact of this `uv.lock` (incl. the
B300 ptxas extra) restores a pod's venv in one read.
```
# lead VM: register the pod (~/.config/kvt/pods), copy ~/.openrouter_key and the HF token to it
# pod: shallow-clone branch hy3 to /root/kvc (agent forwarding), then the venv without a runner
KVT_DELTANET=0 bash /root/kvc/scripts/pod_setup.sh configs/pipelines/hy3-natives.toml --no-update --no-run
# pod: the whole run as one chain (1.8B weights, natives runner, Hy3 weights, nu sweep, hy3-tok runner)
cd /root/kvc && nohup bash scratchpads/hy3/drive.sh > /dev/null 2>&1 &
```
The nu sweep table (`$KVT_HOT/stats/hy-1.8b__hy3/<stats key>/nu-sweep-*/table.md`) is read while stage 2 runs at
nu 10; a different nu pick is a refit. GPU smoke script (2x H200, layer-truncated Hy3): `scratchpads/hy3/gpu_hy3.py`.
