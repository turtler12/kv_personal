# kvt_vllm: GPU gates and decode rounds

kvt (phase A) and vLLM (phase B) cannot share the GPUs: every gate and every eval round alternates a kvt process
(source + GLM-5.3 in HF: builds caches, scores) and a vLLM process (GLM-5.3 TP4: decodes). Exchange directories
live on `/dev/shm` (a 186k-token document is ~17 GB; stage one eval at a time, `--max-gb` per export round).

Variables (fill in on the pod):

```
KVT=/root/kvt/_hot/venv/bin/python            # kvt venv (phase A, CPU-only steps too)
VLLM=/root/venv-vllm/bin/python               # vLLM 0.32.0 venv (phase B)
CODE=<checkout of branch vllmdecode>          # run every command from here (cd $CODE)
MODEL=<local GLM-5.3 snapshot dir>            # .../models--zai-org--GLM-5.3/snapshots/ba32f8c19c8738e2c57c71798c601d477a7bf844
PIPE=configs/pipelines/<glm pipeline>.toml
STEP=<a mapped GLM-5.3 eval step key>         # kvt run $PIPE --plan lists the keys
G=/dev/shm/kvt_vllm/gates
```

kvt processes need the usual kvt env of that checkout (`KVT_HOT`, `KVT_DURABLE`, `HF_HUB_CACHE`, `KVT_FP8_KERNEL_DIR`
as for `kvt step`); vLLM processes need `CUDA_HOME` with nvcc >= 12.9 (DeepGEMM JIT).

## Gates

CPU first (vLLM venv, no GPU): `CUDA_VISIBLE_DEVICES= $VLLM kvt_vllm/gates/connector_check.py` drives the connector on
the installed vLLM's base class (scheduler -> metadata -> worker fill -> read back -> dump) on a tiny fake cache.

Pick 3-5 item ids of `$STEP` (one with a prompt >= 128k tokens): `ITEMS=itA,itB,itC`.

```
# A1 (kvt): mapped cache + GLM-5.3's own HF prefill of the same prefix, request lines -> $G/{map,native}
$KVT kvt_vllm/gates/prep.py export --pipeline $PIPE --step $STEP --items $ITEMS --dir $G
# B (vLLM): gate (a) layout dumps, 256 forced tokens sampled on the injected mapped cache, teacher-forced log-probs of
#   vllm_native / vllm_inj_native / vllm_inj_map  -> $G/{gate_a.json,forced.json,vllm_*.pt}
$VLLM kvt_vllm/gates/vllm_gates.py all --dir $G --model $MODEL --tp 4
# A2 (kvt): PaddedEngine.next_logprobs on the same forced tokens, mapped and native caches -> $G/kvt_{map,native}.pt
$KVT kvt_vllm/gates/prep.py logprobs --pipeline $PIPE --step $STEP --items $ITEMS --dir $G
# C (either venv): gates (a)-(d) -> $G/gates.json
$VLLM kvt_vllm/gates/vllm_gates.py compare --dir $G
```

What each gate reads (thresholds are the plan's; `compare` prints values next to its verdicts):

* (a) `gate_a.json`, first 8192 positions per item: vLLM's own prefill cache vs GLM-5.3's HF cache, latent / k_pe NRMSE
  <= 1e-2, indexer (vLLM fp8 dequantised vs HF bf16) <= 3e-2; the HF cache injected and read back: MLA bit-exact,
  indexer <= 3e-2 (fp8 ue8m0).
* (b) `vllm_inj_native` vs `vllm_native`: top-1 agreement >= 97%, mean |dlogprob| of the forced tokens no worse than
  the kvt-HF vs vLLM native gap (`b_base_*`).
* (c) `vllm_inj_map` vs kvt's mapped arm: coarse KL (vLLM top-20 + rest bucket, a lower bound of the full KL; same
  estimator on both) comparable to the native gap `c_kl_vllm_native_vs_kvt_native`.
* (d) every connector record has local + injected == n_ctx (`gate_connector.jsonl`; `decode.py` also asserts it).

Single steps: `vllm_gates.py layout|sample|force` run one part (`force` needs `forced.json`).

## Decode rounds of one eval step

```
D=/dev/shm/kvt_vllm/<eval>-<arm>
$KVT -m kvt.gen.vllm_slots export --pipeline $PIPE --step $STEP --dir $D --max-gb 250   # -> {"exported": n, ...}
$VLLM kvt_vllm/decode.py --dir $D --model $MODEL --tp 4                                  # -> $D/results.jsonl
$KVT -m kvt.gen.vllm_slots ingest --pipeline $PIPE --step $STEP --dir $D                 # rows -> the step's result file
rm -rf $D/kv        # after ingest: caches of decoded rows are not needed again
```

Repeat until `export` prints `"exported": 0` (round 2 carries the budget retries; a round past `--max-gb` defers the
remaining documents). Ingest is CPU-only and idempotent; `decode.py` resumes from `results.jsonl`.

## Source prefill on vLLM (`source_gate.py`)

A mapped arm with `source_backend = "vllm:<server>"` takes its source KV rows from a vLLM capture instead of the HF
prefill. The gate compares both on real mapped prefixes of eval steps and needs no receiver weights (its config, the
fitted map and the receiver's stored head rows only). On a 2-GPU host (H200 x 2), kvt checkout = `$CODE`, lily:

```
cd $CODE
KVT=/root/kvt/_hot/venv/bin/python
PIPE=configs/pipelines/glm-tok.toml
/root/kvt/_hot/venv/bin/kvt run $PIPE --plan | grep sup1k_tok   # the mapped step keys, e.g.
S=eval-glm4.7-flash__glm5.3/map:sup1k_tok             #   $S/mrcr@on/screen, $S/ruler@on/screen, $S/quality_chat@on/screen
# 1. the GLM-4.7-Flash capture server (configs/vllm.toml "glm4.7-flash-h200": GPU 1, TP 1, prefix caching off)
scripts/vllm_serve.sh start glm4.7-flash-h200
scripts/vllm_serve.sh status glm4.7-flash-h200   # served.json: revision, tokenizer, connector digest
# 2. the head rows of GLM-5.3 (the gate names the exact file if it is missing): computed once with the real weights
#    (python -m kvt.gen.vllm heads --model glm5.3 on the B300 pod), copied to the same path under $KVT_HOT/heads/glm5.3/
# 3. the gate: the HF source on cuda:0 (CUDA_VISIBLE_DEVICES=0), two documents per step spread over 1k..128k tokens
CUDA_VISIBLE_DEVICES=0 $KVT kvt_vllm/gates/source_gate.py --pipeline $PIPE --server glm4.7-flash-h200 \
  --step $S/mrcr@on/screen --step $S/ruler@on/screen --step $S/quality_chat@on/screen --per-step 2 --max-tokens 131072 \
  --out /dev/shm/kvt_vllm/gates/source
```

The kvt process needs the usual env of `kvt step` (`KVT_HOT`, `KVT_DURABLE`, `HF_HUB_CACHE`) and the fitted map on hot
(`kvt restore --pipeline $PIPE`). Per document it prints (a) the map inputs the map reads, per layer and slot: NRMSE and
row cosine of the vLLM capture vs the HF capture at prefill chunk 2048, next to HF's own noise: per layer the larger
of HF at chunk 1024 and HF with its input embeddings re-rounded once in bf16 (seeded, 2^-8 relative; chunking alone
leaves layers 0-2 almost bit-equal while any second kernel, e.g. vLLM's fused q_a/kv_a GEMM, differs by one bf16
rounding from layer 0); (b) the mapped receiver rows (layout-only GLM-5.3 + head store + the map) from each capture,
per layer NRMSE against the same two HF variants; then a verdict: every layer within `--ratio` (2) x HF's noise. `source_gate.json` in `--out` holds every number. (c) With a receiver server up on the same host
(`--receiver-server glm5.3-b300`), each mapped prefix (HF, HF chunk variant, vLLM) is injected into it and the
first-token top-k logprobs are compared (`--topk 20`): vLLM vs HF next to both HF variants vs HF.

### Adding a source model

Give its `kvt_vllm.arch` cache plugin a `capture(kv_caches, slots)` returning the kvt source adapter's slots before the
RoPE strip (slot -> per layer [n, width] on CPU, HF dim order) and a `captured` tuple naming them, and list the
model's HF `model_type` in the plugin's `model_types` (GLM-4.7-Flash: `mla` in `kvt_vllm/mla_dsa.py`; a GQA plugin
returns `k` with its rope dims in HF order and `v`). Add a TP 1 `configs/vllm.toml` server for it, then run
`source_gate.py` on a mapped step of a pair with that source. Maps reading a slot vLLM does not keep (hidden states,
pre-RoPE keys, fp8 indexer keys) are refused by `VllmSource.check_map` before anything is built.

## Qwen3.5 / 3.8 receivers (`qwen3_5` plugin, `kvt_vllm/gdn.py`)

The server (`qwen3.8-27b-h200`: GPU 1, TP 1, text-only, prefix caching off so every request owns one DeltaNet state
block, S float32) gets each mapped prefix as attention k / v rows plus every DeltaNet layer's conv state (last
kernel - 1 pre-conv columns) and S, as kvt's receiver holds them after the prefix (`Qwen35Adapter.cache_rows`). The
weightless receiver of a mapped step reads only the DeltaNet fold weights (conv1d, A_log, dt_bias) and folds on the
step's GPU, so its rows equal the full receiver's on that GPU.

```
cd $CODE        # this checkout on the pod
KVT=/root/kvt/_hot/venv/bin/python; VLLM=/root/venv-vllm/bin/python; G=/dev/shm/kvt_vllm/q38-gates
# 0 (vLLM venv, CPU): vLLM's own state shapes / views / bind_kv_cache vs the plugin, connector fill + dump at fill
CUDA_VISIBLE_DEVICES= $VLLM kvt_vllm/gates/gdn_check.py                      # -> "gdn check OK"
# A (kvt venv, GPU 0, real weights in $HF_HUB_CACHE; before the server): head rows + kvt's native prefix rows of 4
#   repo-doc chat prompts (3000 doc tokens, last 8 prompt tokens left to vLLM); layout-only == full receiver rows
CUDA_VISIBLE_DEVICES=0 $KVT kvt_vllm/gates/gdn_prep.py --model qwen3.8-27b --dir $G
# B (the server on GPU 1)
scripts/vllm_serve.sh start qwen3.8-27b-h200; scripts/vllm_serve.sh status qwen3.8-27b-h200
$KVT kvt_vllm/gates/gdn_server.py --dir $G --port 8105 --model qwen3.8-27b --tokens 128   # -> $G/gate.json
scripts/vllm_serve.sh stop qwen3.8-27b-h200
```

Pass: every record `layout_equal` and `injected_exact` true (the states the GDN kernels read are kvt's, bit for bit),
`counter_delta` = n_ctx. Reported, no threshold set yet: greedy agreement of the injected prompt with vLLM's own
prefill (`identical_prefix` of 128, `mean_abs_dlogprob`) and `vllm_vs_kvt_*` (vLLM's own prefill state vs kvt's HF
state per slot: the cross-engine noise the injected arm inherits). Then a mapped arm on `vllm:qwen3.8-27b-h200` at
n=100 next to the same arm on `hf`.
