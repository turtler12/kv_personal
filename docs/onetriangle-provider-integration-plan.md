# OneTriangle provider decoder integration

Requested 2026-10-07: supply only the mapped-prefill component and connect it to
a provider-operated decoder, using the already validated Qwen3-8B → Qwen3-32B V4
mapper. The provider supplies GPU infrastructure in either deployment model.

## Provider boundary

Baseten's documented BIS disaggregation is provider-managed. Its public docs do
not specify a third-party prefill attachment or mapped-KV import contract.
Account access and the provider's receiver interface are required before a real
Baseten-native integration can be completed. A custom Docker deployment alone
does not satisfy that requirement. No Baseten deployment is currently claimed.

Sources checked 2026-10-07:

- https://docs.baseten.co/engines/bis-llm/advanced-features
- https://docs.baseten.co/engines/bis-llm/bis-llm-config
- https://docs.baseten.co/development/model/custom-server
- https://docs.vllm.ai/en/v0.31.0/features/disagg_prefill/
- vLLM source commit `db9527a46873454610df6dbedf79a36d6bf1a7f6`.

## Independently buildable reference integration

1. Extract a source-only prefill worker: load 8B weights, mapper, and target
   configuration/RoPE only. Do not load 32B language-model weights in this worker.
2. Preserve the V4 separate context/query tokenization and pinned identities.
3. Publish request-scoped BF16 mapped caches through an atomic, validated
   safetensors exchange. Shared storage is a correctness reference transport;
   it is not an optimized cross-machine production transport.
4. Implement the actual pinned vLLM V1 connector lifecycle: validate the prefix,
   advertise only full cache blocks, import into allocated decoder pages, then
   let vLLM process the context tail and query and generate normally.
5. Keep mapped and native prefix-cache namespaces isolated. For the initial
   reference, disable vLLM prefix caching and use one request at a time. Reject
   unsupported models, cache quantization, layouts, and parallelism settings.
6. Add a request coordinator and container recipes suitable for an operator who
   controls a vLLM decoder. This is not a Baseten BIS enablement mechanism.

## Verification

- Unit tests: geometry, identity, token-prefix binding, path validation,
  malformed/incomplete cache rejection, partial-block accounting and paged
  writes with shuffled noncontiguous allocated blocks.
- GPU: verify the source-only worker loads no target weights; compare mapped
  outputs with the existing HF reference; verify actual vLLM external-cache hits
  and imported layer/token counts. Report decoder-computed tail tokens honestly.
- Run a native vLLM control and task-specific quality probes. Record transfer
  time separately; do not reuse in-process speed claims for this transport.
- Preserve the running endpoint and unrelated GPU jobs where possible. Use an
  isolated decoder environment and existing model/checkpoint artifacts.

## Completion boundary

A verified vLLM reference connector is useful preparation, not evidence of
Baseten-native integration. Final status must separately state local code tests,
real GPU/decoder tests, container-build tests, and provider deployment status.

## Execution status

The reference implementation and both containers were tested on two H100 80GB
GPUs. On October 8, the optional CUDA IPC path passed 32/32 mapped QA cases,
208/208 quality/timing HTTP requests, cache failure/replay isolation, and a separate
16,243-context-token boundary check. Actual 64-layer imports were verified in
vLLM logs. Median full-answer latency improved from 2,127 ms native to 1,248 ms
mapped at about 14.7K context (1.70×); short prompts were roughly tied. This does
not establish cost savings. The original endpoint and local tunnel were restored.

Detailed results and remaining provider dependency:
`results/onetriangle-inference-endpoint-20261007/provider-integration/FINAL.md`.
The user has created an account, and read-only inspection of the Onetriangle
workspace is complete. Dedicated Inference requires a payment method; there
are no current deployments. Managed-disaggregation entitlement and a supported
external-KV import contract remain unverified. Account findings and the technical
integration request are saved in
`docs/onetriangle-baseten-integration-brief.md`.

The user authorized contacting Baseten and carrying out the integration. The
initial support message was sent and acknowledged as **Issue #37274**, verified
2026-10-08 01:36 UTC. A human response is pending during PST support hours.

## Continue from Baseten's technical response

1. Resolve whether their managed decoder accepts externally generated,
   approximate KV state. Obtain the exact runtime version, receiver API, cache
   layout/sharding, model revision and precision, and supported private transfer
   mechanism. Confirm account enablement. A generic custom-container deployment
   or a disaggregation flag alone does not answer this question.
2. Adapt the existing source-only worker and receiver connector to that contract.
   Preserve model/checkpoint identities, token/position checks, partial-block
   accounting, and request-isolated failures. Replace the filesystem reference
   transport with the provider-supported transport.
3. Prepare the final deployment configuration, image/artifact locations, resource
   allocation and expected pilot cost. Complete local validation before any
   credential, paid-plan, or deployment approval that is actually required.
   No paid deployment budget or Enterprise purchase has yet been approved.
4. Run a bounded end-to-end pilot on the provider's GPUs. Verify real imports,
   mapped/native quality, failure recovery, cancellation and cache lifecycle,
   and latency including source prefill, mapping, transport, and generation.
   Confirm a measured performance benefit before describing it as optimized.
5. Verify the provider-hosted HTTPS endpoint and give the customer its exact
   request/authentication contract and a working example for their stack.

If Baseten declines external KV import, record that constraint and choose a
provider with a supported receiver interface with the user. Do not silently
replace the requested managed-decoder integration with a self-operated decoder.
