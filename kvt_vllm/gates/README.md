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

DeepSeek-V4-Flash (`deepseek-v4-flash-b300`, GPU 0): run the HF source on another GPU (`CUDA_VISIBLE_DEVICES=1`, same
command with `--server deepseek-v4-flash-b300` and the `dsv4-tok` steps). Its cache keeps only the sliding / state tails
and the block rows, so (a) compares those positions (`VllmSource.kept`); `csa_index`, which vLLM stores as fp8, gets its
own FLAGGED table (a') whose floor is the larger of HF's noise and the fp8 round trip of the HF rows.

## Training rows on vLLM (`train_gate.py`, DeepSeek-V4)

Stage-1 rows and the stage-2 teacher can come from a vLLM server: `VllmSource.capture_stride(ids, positions)` (the
sliding rows read in each prefill step at the stride positions, every closed block at the end; no compressor states,
which vLLM never holds per token) and `VllmTeacher(server, spec).hidden(ids, start)` (the final hidden states, the
output head's input, saved by the connector's runner hook; no prompt logprobs). The gate compares both with HF on 2-4
stage-1 docs / stage-2 examples of a map recipe: per slot and layer the stride-row NRMSE vs HF's noise (chunk 1024 vs
2048; embeddings re-rounded once), `csa_index` (fp8 on vLLM) FLAGGED against max(noise, fp8 round trip); per example
the mean per-token KL(HF teacher || vLLM teacher) through the HF output head vs the KL of the two HF noise variants.
Each within `--ratio` (2) or the gate exits 1; `train_gate.json` in `--out` holds every number. Same env as
`source_gate.py`.

```
cd $CODE; source scripts/env.sh; KVT=/root/kvt/_hot/venv/bin/python; G=/dev/shm/kvt_vllm/gates/train
ARGS="--pair deepseek-v4-flash__deepseek-v4-pro --map sup1k_tad_tok --docs 2 --examples 2 --max-tokens 32768"
# Flash (stats source rows): its server on GPU 0, HF Flash on GPU 1, one process
scripts/vllm_serve.sh start deepseek-v4-flash-b300
CUDA_VISIBLE_DEVICES=1 $KVT kvt_vllm/gates/train_gate.py $ARGS --model source --server deepseek-v4-flash-b300 \
  --devices cuda:0 --out $G/flash
scripts/vllm_serve.sh stop deepseek-v4-flash-b300
# Pro (stats targets + teacher): the TP 4 server owns all 4 GPUs, so HF Pro runs first and stores its side
$KVT kvt_vllm/gates/train_gate.py $ARGS --model receiver --server deepseek-v4-pro-b300 --phase hf \
  --devices cuda:0,cuda:1,cuda:2,cuda:3 --out $G/pro                       # -> $G/pro/hf.pt
scripts/vllm_serve.sh start deepseek-v4-pro-b300
CUDA_VISIBLE_DEVICES= $KVT kvt_vllm/gates/train_gate.py $ARGS --model receiver --server deepseek-v4-pro-b300 \
  --phase vllm --out $G/pro                       # KL on the CPU (output head read from the checkpoint)
```

Without stage-2 answers on hot, `--examples-from docs` takes each doc's last `--cont` (512) tokens as the
continuation. A Pro server started before this connector code must be restarted (`served.json` connector digest).

### Adding a source model

Give its `kvt_vllm.arch` cache plugin a `capture(kv_caches, slots)` returning the kvt source adapter's slots before the
RoPE strip (slot -> per layer [n, width] on CPU, HF dim order) and a `captured` tuple naming them, and list the
model's HF `model_type` in the plugin's `model_types` (GLM-4.7-Flash: `mla` in `kvt_vllm/mla_dsa.py`; a GQA plugin
returns `k` with its rope dims in HF order and `v`). A cache that keeps only some rows (DeepSeek-V4: `dsv4`) captures
them as the adapter's `cache_rows`, and the adapter turns them into slots (`slots_from_rows`, `kept_columns`). Add a TP 1 `configs/vllm.toml` server for it, then run
`source_gate.py` on a mapped step of a pair with that source. Maps reading a slot vLLM does not keep (hidden states,
pre-RoPE keys, fp8 indexer keys) are refused by `VllmSource.check_map` before anything is built.

## Gemma-4-31B receiver on vLLM (`gemma4` plugin)

Mapped arms whose receiver is `gemma-4-31b` decode on server `gemma-4-31b-h200` (`configs/vllm.toml`: GPU 1, TP 1,
port 8102). The plugin (`kvt_vllm/gemma4.py`) writes the 10 full layers' rows for every prefix position and the 50
sliding layers' last W - 1 = 1023 (vLLM's sliding group holds null blocks before the window). The gate needs one free
H200 for kvt's HF prefill (phase A) and then the server's GPU; nothing else may hold them.

```
cd $CODE                                     # a checkout of the branch under test (pod.sh deploy or git checkout)
KVT=/root/kvt/_hot/venv/bin/python; VLLM=/root/venv-vllm/bin/python
source scripts/env.sh                        # KVT_HOT, HF_HUB_CACHE, ... as for `kvt step`
G=/dev/shm/kvt_vllm/g31-gates
# 0. CPU (no GPU): the connector + gemma4 plugin on vLLM's base class (two cache groups, null blocks, dump)
CUDA_VISIBLE_DEVICES= $VLLM kvt_vllm/gates/connector_check.py                  # -> "connector check OK"
# 1. weights (61 GB into /dev/shm/hf-hub) once per pod
/root/kvt/_hot/venv/bin/kvt weights --model gemma-4-31b
# 2. phase A (kvt, real weights, GPU 0): head rows for mapped arms + kvt's native cache rows of 4 doc prompts
CUDA_VISIBLE_DEVICES=0 $KVT kvt_vllm/gates/gemma4_prep.py --model gemma-4-31b --dir $G
# 3. the server (GPU 1; ~5-10 min to /health); its log names the attention backend and the KV cache groups
scripts/vllm_serve.sh start gemma-4-31b-h200
grep -E "KvtInjectConnector|Gemma4 model has heterogeneous|attention backend|block_size" \
  /dev/shm/kvt_vllm/gemma-4-31b-h200/server.log | head -20
# 4. phase B: native vs injected greedy decode, zeroed-row controls, read-back -> $G/gate.json
$KVT kvt_vllm/gates/gemma4_server.py --dir $G --port 8102 --model gemma-4-31b
scripts/vllm_serve.sh stop gemma-4-31b-h200    # when done
```

Per prompt `gemma4_server.py` prints one line; `pass` = all of:
* `counter_delta == n_ctx`: `external_prefix_cache_hits_total` grew by the whole injected prefix;
* `injected_readback.bit_equal`: the injected request's rows dumped after its step equal kvt's file bit for bit (every
  full-layer position, every sliding-layer tail position, both cache groups);
* `zero_full_agree < identical_prefix` and `zero_sliding_agree < identical_prefix`: injecting the same file with the
  full (resp. sliding) layers zeroed changes the greedy decode earlier, so both groups are read from the injection.

Reported next to it (judge, don't gate): `identical_prefix` / `identical` / `*_dlogprob` of the injected decode vs
vLLM's own native decode of the same prompt (kvt's HF rows differ from vLLM's by kernel rounding), and `vllm_vs_kvt`
(per layer type, worst relative error of vLLM's own prefill rows vs kvt's HF rows; first H200 run: 0.12-0.21, while
the greedy decodes agree with mean |dlogprob| ~0.01).
A mapped arm then runs with `mapped = "vllm:gemma-4-31b-h200"` on its job (the heads stored in step 2 serve it).
