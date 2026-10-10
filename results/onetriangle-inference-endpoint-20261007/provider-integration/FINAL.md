# OneTriangle Docker prefill integration — October 8, 2026

**The GPU reference integration is implemented and tested. Baseten-managed
deployment remains blocked on its external-KV receiver contract and account
enablement. No Baseten endpoint has been deployed.**

We used the already trained **Qwen3-8B → V4 mapper → Qwen3-32B** pair. The prefill
container loads only the 8B model and mapper. A separate vLLM 0.31.0 decoder
imports the mapped cache and generates the answer. The faster path now transfers
the cache through CUDA IPC on one GPU host, with a small private manifest and
explicit release acknowledgement. The original filesystem path remains available.

## Delivered files and images

- [Saved execution plan](../../../docs/onetriangle-overnight-delivery-plan.md).
- [Docker build/run instructions](../../../demos/onetriangle-transfer/provider/README.md).
- [Machine-readable provider handoff](provider-handoff.json), including model,
  checkpoint and runtime identities plus the missing provider requirements.
- [Raw performance summary](evidence-ipc/ipc-container-v3/evidence/summary.json),
  [quality outputs](evidence-ipc/ipc-container-v3/evidence/quality.json),
  [timing outputs](evidence-ipc/ipc-container-v3/evidence/latency.json), and
  [corruption/replay tests](evidence-ipc/ipc-container-v3/evidence/failure.json).
- [Source and evidence bundle](onetriangle-provider-delivery-20261008.tar.gz).
  Weights, mapper checkpoint, cache tensors and credentials are excluded.

The following images were built and exercised on `ubuntu@209.20.157.40`.
They are available on that GPU host; they have not been published to a registry.
The existing model cache is `/dev/shm/onetriangle-qwen-cache`; the trained mapper
is `/home/ubuntu/onetriangle-qwen-generalization-20261004/weights/best.pt`.
Mount those assets as shown in the runbook; they are not baked into the images.

- `onetriangle-prefill:ipc-20261008` —
  `sha256:298355c0f02a8329d3c02a216bd64e8cd32e4bfeb0fe6507b579e9bb3f9be482`.
- `onetriangle-decoder:ipc-20261008` —
  `sha256:90fc824225a250357a67ed6af4ab0f1111a2e0857efc6f4ce8dd35c7a0025cdd`.

Each model ran on its own H100 80GB. Both containers need driver access to the
two reserved peer GPUs, a shared IPC namespace, the same operator UID and a
private exchange directory. Each process selects its own GPU by UUID. This is
a same-host, TP-1 integration; it is not a cross-machine provider transport.

## Verified behavior

- **208/208 HTTP quality and timing requests succeeded.**
- The fixed 32-case synthetic QA smoke produced **32/32 exact mapped answers**;
  the same decoder's native control produced 31/32. This is a narrow integration
  test, not a claim of general quality superiority.
- At the longer contexts, both modes answered all 36 full-answer trials correctly.
  These are four documents × three lengths × three repetitions, not 36 independent
  documents. Separate one-token trials measured complete one-token HTTP latency.
- Decoder logs verify 64-layer cache imports. Only the partial context block,
  question and assistant suffix are recomputed by the target. The prefill service
  reports that it loaded no target language-model weights on every mapped trial.
- Deliberately nonfinite cache data and reuse of a consumed IPC handle failed
  their requests; decoder health and subsequent native requests remained good.
- Completed requests left the exchange empty. Unacknowledged GPU allocations
  are retained rather than freed on a timeout; two unresolved readers stop new
  work. Recovery and decoder-first shutdown are documented in the runbook.
- **38 local tests passed**, with seven vLLM-specific skips; **all seven passed
  separately in the pinned decoder environment**. Lint, formatting and Python
  compilation passed. Runtime/build source hashes match the tested snapshot.

- A separate [boundary check](evidence-ipc/ipc-boundary-v1/evidence/boundary.json)
  passed at **16,243 context tokens** in both modes, with the correct answer.
  A request beyond the 16,384-token total budget returned HTTP 400, and service
  health remained ready. These additional trials are correctness checks, not
  included in the latency comparisons below.
- The original endpoint was restored on GPUs 0–2 and returned `rev-7197.744`.
  Its localhost tunnel at `http://127.0.0.1:8780/health` is ready again. Temporary
  split-service containers were stopped, GPU 3 is free, and unrelated GPUs 4–7
  were preserved. See [restoration evidence](evidence-ipc/restored-ipc-final.json).

## Measured latency

These are medians of the **complete HTTP request**, including source prefill,
mapping, transfer and generation. Both arms use the same BF16 target model,
vLLM eager mode, one request at a time, and a 32-token output cap. Each long-context
condition has 12 trials per mode: four documents with neutral padding, repeated
three times. Every recorded trial is retained.

- About **4K context** (actual 3,958–4,006 tokens): **729 ms native → 574 ms mapped**,
  **1.27× faster**.
- About **8K context** (actual 7,849–7,897 tokens): **1,193 ms → 804 ms**,
  **1.48× faster**.
- About **14.7K context** (actual 14,658–14,707 tokens): **2,127 ms → 1,248 ms**,
  **1.70× faster**, approximately 41% lower latency.
- The original short QA set was roughly tied: **358 ms native versus 357 ms mapped**.
- The separate one-token HTTP tests improved by **1.51×, 1.74× and 1.90×** at those
  context lengths. They are not streamed time-to-first-token measurements.

The previous filesystem reference measured about 2,083 ms mapped versus 356 ms
native on the short QA suite. CUDA IPC removes most of that handoff overhead.
Failed development attempts and their fixes are retained in the evidence bundle.

**A lower inference bill has not been demonstrated.** This test reserved two
H100s for the mapped pipeline; a native-only service can use one. For example,
two reserved GPUs over 1.25 seconds are about 2.50 reserved GPU-seconds, versus
one over 2.13 seconds. Production savings require throughput/concurrency tests,
appropriate prefill hardware or shared capacity, and the provider's actual
billing arrangement. These results also do not compare against a tuned Baseten
managed engine.

## Using it and the remaining provider step

The customer calls the prefill API at `/v1/chat/completions` with `model`, a
document in `context`, one user question in `messages`, and `mode: "onetriangle"`.
The API performs prefill, passes an internal cache handle to the decoder, and
returns the answer. Cache handles and model weights stay inside the deployment.
`mode: "normal"` runs the native control. A working request is supplied in
`../example-request.json`; the runbook includes the curl command and image launches.

The split reference uses port 8781 for its API and 8791 for its private decoder.
These are temporary validation services, not a published customer HTTPS endpoint.
The existing port-8780 endpoint uses the earlier combined runtime; it should not
be used to reproduce the new split-container timing numbers.

For the requested version 2, Baseten must accept the mapped cache into its managed
decoder and agree on the receiver API, transport, model/layout identity, lifetime
and account enablement. **Issue #37274 was sent and acknowledged.** The latest
support state could not be read because the browser tool returns
`unsupported Codex auth method: apikey`. This is a tool failure, not a provider
rejection. No paid deployment or Enterprise purchase was made.

We can provide the tested prefill image and receiver implementation now. The
provider-specific adaptation and live HTTPS validation remain outstanding until
that contract is available. Hosting our own decoder container at Baseten would
leave us responsible for that runtime and would be a different deployment scope.

A report-only delivery is scheduled for **8:00 AM Pacific on October 8**.
