# Manual 32K shared-memory candidate

On December 8 the full trained FP32 adapter, Mini TP4 and Small TP8 ran together on the eight H100s on `deepseek_host`. The three frozen 32,768-token real-text prompts took **9.31, 9.55 and 8.66 seconds** from the donor request to the first Small token. The mapper stage took **4.47, 4.68 and 4.47 seconds**, including state assembly, GPU operations and copies into the host buffer. For every prompt, all eight receiver ranks loaded 32,767 translated tokens and Small processed the final input token. All translated tensors matched the staged reference bit for bit.

Native Small previously delivered a median first token in **0.87 seconds** on the same input set on the other eight-H100 node. Placement and engine configuration differed. The measured 32K shared-memory path is substantially slower. A separate two-host test measures native and mapped requests inside the same receiver deployment.

## Placement and memory

- Small used all eight GPUs. Mini shared GPUs 0–3. The mapper shared GPU 4 with Small and held 21,541,945,344 bytes of fitted FP32 weights.
- Both engines used a 32,769-position limit, 1,024-token prefill chunks and a 6 GiB cache allocation per rank. An earlier startup with 8,192-token chunks and a 3.5 GiB per-rank Small cache failed before inference. The runtime estimated 12.32 GiB per rank for that configuration.
- Each request used a 2,812,337,152-byte shared host arena. Model startup, mapper loading, arena allocation and the reference comparison occurred outside the timed interval. A separate nonpublic warmup was excluded from the three reported trials.
- The runner and raw per-request times are under `/home/ubuntu/inkling-mini-day1/live32k/audit/` on the secondary host. The timing receipts distinguish the full request interval from the mapper stage.

## Transfer and numerical contract

`inkling_live_connector.py` inherits the existing pinned native connector's page
ownership, all-group completion and suffix scheduling. It writes retained native
pages directly to shared BF16 views and restores those views with the existing
native worker scatter. One exclusive writer per role/rank publishes an immutable
generation receipt. Incomplete, stale and differently tokenized arenas fail.
The receipt digest describes control metadata only; it is not a tensor checksum.

`LiveMapper` verifies the existing checkpoint's hashes and provenance at load,
then performs the same FP32 feature concatenation/matmul and BF16 rounding as
`inkling_map.translate`, in the same row batches. No new/custom GPU kernel, TF32
override, split-BF16 approximation, checkpoint conversion or weight quantization
is introduced. Native model kernels are unchanged. D2H/H2D copies, finite checks,
metadata JSON publication and loopback control remain synchronous and timed.
No per-request tensor serialization or tensor hashing occurs inside that path.

`--verify-reference` repeats only the map calculation after the request clock,
using the same captured states and existing staged translator. It checks every
translated tensor bitwise, makes no further model request and separately reports
the audit duration. This must pass on the one nonpublic sanity case before using
mapped diagnostic slots. It establishes state equivalence, not task quality.

At 32K, the 288 dense projections require about **8.29 trillion floating-point operations**. For each map, count two operations per multiply-add, using the fitted input and output widths. Global K/V retain 32,767 rows, local K/V retain 1,023 and convolution maps retain three. The fixed-prompt native measurements left a 165 ms difference between Small TP8 and Mini TP4 on separate nodes. Fitting just the map arithmetic into that illustrative margin would require about **50 trillion operations per second**, before capture, copies or receiver work. Profile these stages separately when evaluating lower-rank or GPU-resident implementations.

A [GPU-only replay](../scripts/inkling_projection_probe.py) isolated those multiplications on the captured nonpublic 32K prompt. With input features and weights already on one H100, projecting all retained rows of each map in one operation took a summed **175 ms in FP32**, **31.5 ms with high-precision-mode TensorFloat-32 allowed**, and **17.5 ms in BF16**. Each number sums the median of five warm runs per map. Relative L2 errors against the stored BF16 outputs were 0.000088, 0.000990 and 0.003076 respectively. Changing the FP32 tiling itself changes some rounded outputs. The measured live mapper spent 4.47–4.68 s assembling features, copying between host and GPU, projecting in 512-row batches and writing rank outputs. Moving inputs and outputs directly between GPU buffers is therefore worth testing before compressing the adapter. The lower-precision replay has no answer-quality measurement.

## Concrete commands, after manual lease and integrated pin

These commands use the measured secondary-host placement and commit. Supply the existing
verified checkpoint and a 32,768-token JSON integer list in a fresh audit directory. All three
containers must use the same image, code, mount paths and audit directory. The
caller must hold `/home/ubuntu/inkling-mini-day1/postqa-gpu.lock` for their full lifetime.

Image digest:
`sha256:05721c25041d22cfdd62be17e7691569eb2b0b246f06699ff7f04e186a10ae34`.
The commands below refer to the already staged image by its immutable ID.

```bash
# Only after lease handoff; no --restart policy. Create these empty paths once.
mkdir -p /dev/shm/inkling-live32k /home/ubuntu/inkling-mini-day1/live32k/audit

sudo docker run -d --name inkling-live32k-small --gpus all --ipc=host --network=host \
  -e CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 -e PYTHONPATH=/code \
  -v /home/ubuntu/inkling-mini-day1/code/930dd6429:/code:ro \
  -v /home/ubuntu/inkling-mini-day1/models:/models:ro \
  -v /home/ubuntu/inkling-mini-day1/live32k:/work \
  --entrypoint python3 \
  sha256:05721c25041d22cfdd62be17e7691569eb2b0b246f06699ff7f04e186a10ae34 \
  -m kvt_vllm.inkling_live_smoke serve --role small --model /models/Small \
  --revision 885d78bfca61a7e9a498e33cfa7ad35850533b8c --tp 8 --port 18682 \
  --kv-bytes 6442450944 --memory-utilization .70 \
  --arena-root /dev/shm/inkling-live32k --audit /work/audit

# Readiness and actual cache/placement must be verified before this next command.
sudo docker run -d --name inkling-live32k-mini --gpus all --ipc=host --network=host \
  -e CUDA_VISIBLE_DEVICES=0,1,2,3 -e PYTHONPATH=/code \
  -v /home/ubuntu/inkling-mini-day1/code/930dd6429:/code:ro \
  -v /home/ubuntu/inkling-mini-day1/models:/models:ro \
  -v /home/ubuntu/inkling-mini-day1/live32k:/work \
  --entrypoint python3 \
  sha256:05721c25041d22cfdd62be17e7691569eb2b0b246f06699ff7f04e186a10ae34 \
  -m kvt_vllm.inkling_live_smoke serve --role mini --model /models/Mini \
  --revision fcd43a4241eb71e9f56f5f4d4bb125438cc613d9 --tp 4 --port 18681 \
  --kv-bytes 6442450944 --memory-utilization .16 \
  --arena-root /dev/shm/inkling-live32k --audit /work/audit

# Run only after both ready files show the intended physical GPUs and budgets.
# /work/nonpublic-32k-ids.json must already be the approved sanity input.
sudo docker run --name inkling-live32k-mapper --gpus all --ipc=host --network=host \
  -e CUDA_VISIBLE_DEVICES=4 -e PYTHONPATH=/code \
  -v /home/ubuntu/inkling-mini-day1/code/930dd6429:/code:ro \
  -v /home/ubuntu/inkling-mini-day1/ridge-archive-20261207/checkpoint:/ridge:ro \
  -v /home/ubuntu/inkling-mini-day1/live32k:/work \
  --entrypoint python3 \
  sha256:05721c25041d22cfdd62be17e7691569eb2b0b246f06699ff7f04e186a10ae34 \
  -m kvt_vllm.inkling_live_smoke run --mini-port 18681 --small-port 18682 \
  --checkpoint /ridge --device cuda:0 --batch-rows 512 \
  --input-ids /work/nonpublic-32k-ids.json --kind nonpublic-sanity --verify-reference \
  --arena-root /dev/shm/inkling-live32k --audit /work/audit
```

The run command durably reserves an attempt before model execution. Failed
attempts consume the cap. The same audit directory permits one nonpublic sanity
case and at most three mapped diagnostics; the parent must also enforce its
global remaining diagnostic budget. No diagnostic input is selected by this
module and nothing automatically follows a failed case.

## CPU checks

```bash
/private/tmp/inkling-state-bridge-venv/bin/python -m pytest \
  tests/inkling/test_vllm_live.py tests/inkling/test_vllm_prefix_tokens.py -q
ruff check kvt_vllm/inkling_live*.py tests/inkling/test_vllm_live.py
```

Tests fit actual tiny ridge fixtures, compare all six retained states and restore
them into native CPU page layouts, exercise distinct TP worlds and retained
length boundaries, attach mmap from a separate interpreter, reject stale/partial
and nonfinite inputs, and verify chunked suffix restoration occurs once. They
do not emulate or certify packed model CUDA kernels or a real co-resident launch.
