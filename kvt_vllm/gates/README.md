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
