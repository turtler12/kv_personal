# Provider decoder integration — current result 2026-10-08

The current verified result is in [FINAL.md](FINAL.md). The new CUDA IPC path
passed 32/32 mapped answers, 208/208 quality/timing requests, GPU failure/replay
checks, and a separate 16,243-context-token boundary check. Full-answer median
latency at about 14.7K context was 1,248 ms mapped versus 2,127 ms native (1.70×).
Short prompts were roughly tied. Two H100s were reserved; no cost reduction or
Baseten-managed deployment is claimed. The original endpoint and localhost tunnel
are restored; temporary test containers are stopped and GPU 3 is free.

Baseten Issue #37274 still needs a supported receiver/transport contract and
account enablement. The browser tool's authentication failure prevented a newer
support check. The report-only morning delivery is scheduled for October 8 at
08:00 Pacific. The following record preserves the earlier filesystem baseline.

## Filesystem reference result — 2026-10-07

The portable version-2 reference is implemented and GPU-tested: a source-only
prefill container exports mapped KV, and a separate stock vLLM 0.31.0 engine
imports it through our custom connector and generates the answer.

**Baseten-native deployment remains blocked on provider access and a supported
external-KV import contract.** The user has created an account and authorized the
support inquiry, which is acknowledged as **Issue #37274**. No image has been
published or provider deployment performed. Running our own vLLM service on
Baseten would still make us responsible for that decoder runtime.

## Delivered

- Qwen3-8B prefill plus the existing V4 Qwen3-32B mapper. The prefill worker loads
  target configuration and RoPE, but no Qwen3-32B language-model weights.
- A vLLM scheduler/worker connector that imports full 16-token cache blocks into
  allocated decoder pages, checks model/revision/layout identity, and reports
  failed imports through vLLM's request-failure mechanism.
- A coordinating chat API, private safetensors exchange, two Docker recipes,
  automated tests, and reproducible GPU/API validation scripts.
- Runbook: `demos/onetriangle-transfer/provider/README.md`.
- Provider request draft: `docs/onetriangle-baseten-integration-brief.md`.

## Verification

- Local focused tests: **26 passed**; six vLLM-specific tests skip locally and
  **all six passed separately in the pinned vLLM environment**. Ruff checks and
  formatting passed. See `local-tests.txt`, `local-lint.txt`, and
  `evidence/connector-tests-v2.log`.
- Both Docker images built and ran on separate H100 80GB GPUs. Source used GPU 0;
  decoder used GPU 3 with tensor parallel size 1. TP 2 head partitioning has unit
  coverage; TP 4/8 is implemented but unverified. No multi-GPU decoder was
  GPU-tested. Full image IDs are in
  `evidence/container-images.json`; images remain on the GPU host and are not
  published to a registry.
- **64/64 HTTP requests succeeded** on 32 fixed synthetic operational-QA cases
  from eight test documents. Mapped answers: **32/32 exact matches**. Native vLLM
  control: **31/32**. This small integration smoke does not establish general
  quality superiority or general-chat support. Raw outputs are in
  `evidence/service-quality-v1.json`.
- Decoder logs record actual 64-layer imports and scheduler accounting. Across
  the 32 mapped requests, 53,312 prefix tokens were imported and 1,998 remaining
  prompt tokens were computed by the decoder. The decoder handles the question,
  assistant suffix, and any partial context block. See
  `evidence/decoder-container-v2/job.log` and `evidence/summary.json`.
- A separate host-runtime probe corrupted a private copy of a cache: the request
  failed with HTTP 500, decoder health stayed 200, and the next native request
  returned the correct answer. See `evidence/failure-isolation-v1.json`.

## Performance boundary

The transport currently serializes mapped caches to a shared filesystem, verifies
them, and copies them into decoder GPU memory. End-to-end median HTTP time in
this probe was **2,082.65 ms mapped versus 356.42 ms native**. These are the observed
probe timings, including cold requests and short outputs, not a production load
benchmark. The mapped path is slower with this transport.

This implementation proves cache import correctness. It does not yet deliver an
inference speedup, throughput gain, or infrastructure cost reduction. The next
performance step depends on the provider's supported GPU transfer interface,
followed by end-to-end latency, quality, memory, and concurrency validation.

## Operational state

The two temporary integration containers were stopped after validation; GPU 3
was verified free. The source container required Docker's timeout kill after the
test; its exit 137 records that operator stop, not a failed inference request.
Production shutdown/draining remains future work.

The original endpoint on port **8780** was restored on its original GPUs 0–2.
Its health endpoint reports ready, the existing example returned `rev-7197.744`,
and the local tunnel at `http://127.0.0.1:8780/health` was verified. The temporary
split-service API on 8781 is **not running**. Unrelated GPU 4–7 jobs were preserved.
See `evidence/original-endpoint-restored.json`.

## Account and provider handoff

Update at 2026-10-08 00:59 UTC: read-only inspection confirms the Onetriangle
account has no deployments or payment method. Its Dedicated Inference credit
is $0, and the dashboard requires a payment method for dedicated deployments;
the separate $5 Model API credit does not establish dedicated compute access.
No plan-tier label or external-KV import entitlement was visible on inspected
pages. No provider integration contact is confirmed. The initial GPU validation
above predates account creation; no Baseten deployment has been performed.
For Baseten's managed decoder, its public docs put disaggregated serving behind
Enterprise access and limited availability. A supported third-party mapped-KV
receiver must be confirmed before buying a plan for this purpose.

- Signup: https://app.baseten.co/signup
- Pricing: https://www.baseten.co/pricing/
- Managed-disaggregation access: https://docs.baseten.co/engines/bis-llm/advanced-features
- Custom container contract: https://docs.baseten.co/development/model/custom-server

The prepared brief asks for the exact runtime/connector API, KV layout and
precision, token/position contract, transfer channel, request lifecycle, and
deployment/authentication mechanism. Until those are available, a Baseten-native
integration cannot be completed or represented as live.

The initial support message is saved in
`docs/onetriangle-baseten-support-message.md`. The user explicitly authorized
sending it and carrying out the integration. It was sent through the Onetriangle
workspace support chat; delivery and **Issue #37274** were verified at
2026-10-08 01:36 UTC. Baseten Bot acknowledged the inquiry and said a human would
respond during PST support hours. No technical reply has arrived yet.

Provider-specific implementation is waiting on the supported receiver/transport
contract and account enablement. Follow-through steps are saved in
`docs/onetriangle-provider-integration-plan.md`. No Enterprise purchase or paid
deployment budget has been approved, and no paid GPUs were launched in Baseten.
