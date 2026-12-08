# Manual 32K shared-memory candidate

Status: CPU implementation and fitted-fixture verification only. No GPU placement,
real-model tensor equivalence, or speedup has been established for this candidate.
This does not replace, restart, or queue the baseline or overnight services.

## Placement and memory

Use the primary eight H100s only after the current owner explicitly releases its
lease and the shared `postqa-gpu.lock` is held by this experiment's owner. Start
Small first, then Mini, then the mapper. Stop only these candidate containers
before releasing the lease. There is no retry loop or background waiter.

- Small: TP8, GPUs 0–7, native packed weights, BF16 caches, explicit 3.5 GiB cache
  per rank in the first allocation trial, max model length 32769, eager execution. Small rejected the original 8,192-token chunk configuration at startup: it required 12.32 GiB per rank. The revised trial uses 1,024-token chunks and 6 GiB per rank for each model.
- Mini: TP4, GPUs 0–3, native packed weights, BF16 caches, explicit 2 GiB cache
  per rank, otherwise the same context/chunk policy.
- Mapper: physical GPU 4 (`CUDA_VISIBLE_DEVICES=4`, process device `cuda:0`).
  All unchanged FP32 fitted matrices, approximately 20.0625 GiB from map shapes.
  Measure actual `resident_bytes` after loading the completed checkpoint.
- Shared host storage: approximately 2.619 GiB per one-use 32767-token arena,
  including donor states, paired embeddings and all eight target ranks. Reserve
  real tmpfs capacity before the clock; leave arenas intact through validation.

Preserved native logs measured Small consumed weights/nontorch 46.44 GiB/rank
and transient reservation 2.8 GiB; Mini TP4 measured 4.62 and 3.63 GiB/rank.
Using those conservatively with the explicit budgets gives about 62.99 GiB on
GPUs 0–3 and 72.80 GiB on mapper GPU 4 before additional mapper/capture scratch.
These are estimates, not a demonstrated co-resident peak. The shared target
outputs are CPU views, so the mapper does not allocate a whole 1.176 GiB output
on its GPU. Profiling, distributed initialization and allocator behavior may
still invalidate the estimates. Runtime startup must succeed at the exact
capacity; never silently shorten the request or reduce checkpoint precision.

Evidence paths on primary:
`/home/ubuntu/inkling-day1/logs/small-server.final.log`.
Mini source on secondary:
`/home/ubuntu/inkling-mini-day1/logs/inkling-donor-diagnostic-20261207/tp4.server.log`.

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

The old fixed-sample Small-minus-Mini TP4 prefill margin at 32K was only 165 ms,
on separate hosts. Shared-memory copies and unchanged FP32 maps may exceed it.
Use the single client elapsed clock; do not sum phase timings or claim speedup
against a different resident placement. This candidate does not issue additional
native Small controls automatically.

## Concrete commands, after manual lease and integrated pin

These commands are a recipe, not an armed launcher. Replace `PIN` with the parent
integrated commit containing the four new modules; use the existing verified
checkpoint path and an approved exact 32768-token JSON integer list. All three
containers must use the same image, code, mount paths and audit directory. The
caller must hold `/home/ubuntu/inkling-day1/postqa-gpu.lock` for their full lifetime.

Image digest:
`sha256:05721c25041d22cfdd62be17e7691569eb2b0b246f06699ff7f04e186a10ae34`.
The commands below refer to the already staged image by its immutable ID.

```bash
# Only after lease handoff; no --restart policy. Create these empty paths once.
mkdir -p /dev/shm/inkling-live32k /home/ubuntu/inkling-day1/live32k/audit

sudo docker run -d --name inkling-live32k-small --gpus all --ipc=host --network=host \
  -e CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 -e PYTHONPATH=/code \
  -v /home/ubuntu/inkling-day1/code/PIN:/code:ro \
  -v /home/ubuntu/inkling-day1/models:/models:ro \
  -v /home/ubuntu/inkling-day1/live32k:/work \
  --entrypoint python3 \
  sha256:05721c25041d22cfdd62be17e7691569eb2b0b246f06699ff7f04e186a10ae34 \
  -m kvt_vllm.inkling_live_smoke serve --role small --model /models/Small \
  --revision 885d78bfca61a7e9a498e33cfa7ad35850533b8c --tp 8 --port 18682 \
  --kv-bytes 3758096384 --memory-utilization .70 \
  --arena-root /dev/shm/inkling-live32k --audit /work/audit

# Readiness and actual cache/placement must be verified before this next command.
sudo docker run -d --name inkling-live32k-mini --gpus all --ipc=host --network=host \
  -e CUDA_VISIBLE_DEVICES=0,1,2,3 -e PYTHONPATH=/code \
  -v /home/ubuntu/inkling-day1/code/PIN:/code:ro \
  -v /home/ubuntu/inkling-day1/models:/models:ro \
  -v /home/ubuntu/inkling-day1/live32k:/work \
  --entrypoint python3 \
  sha256:05721c25041d22cfdd62be17e7691569eb2b0b246f06699ff7f04e186a10ae34 \
  -m kvt_vllm.inkling_live_smoke serve --role mini --model /models/Mini \
  --revision fcd43a4241eb71e9f56f5f4d4bb125438cc613d9 --tp 4 --port 18681 \
  --kv-bytes 2147483648 --memory-utilization .16 \
  --arena-root /dev/shm/inkling-live32k --audit /work/audit

# Run only after both ready files show the intended physical GPUs and budgets.
# /work/nonpublic-32k-ids.json must already be the approved sanity input.
sudo docker run --name inkling-live32k-mapper --gpus all --ipc=host --network=host \
  -e CUDA_VISIBLE_DEVICES=4 -e PYTHONPATH=/code \
  -v /home/ubuntu/inkling-day1/code/PIN:/code:ro \
  -v /home/ubuntu/inkling-day1/logs/inkling-day1-train-20261207T2140Z/ridge:/ridge:ro \
  -v /home/ubuntu/inkling-day1/live32k:/work \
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
