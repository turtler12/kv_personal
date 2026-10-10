# Baseten custom mapped-prefill integration brief

The concise initial inquiry has been sent to Baseten as **Issue #37274**. The
detailed technical brief below is prepared for the engineering follow-up; it
has not been sent in full. It describes the missing provider-side contract,
not a claim that BIS already supports it.

## Account route

Read-only account inspection completed at 2026-10-08 00:59 UTC in the
**Onetriangle** workspace. No models or chains are deployed. The credits panel
shows no Dedicated Inference credit and requires adding a payment method for
dedicated deployments. It separately shows $5 of Model API credit. No payment
method is configured. No plan-tier label or external-KV import entitlement was
visible in the inspected overview, billing, general-settings, or deployment
pages; the account should not be described as verified Enterprise-enabled.

Custom-container hosting runs our own services. It does not by itself grant
access to a managed BIS decoder's internal caches. No billing, API-key, secret,
deployment, or access settings were changed during this inspection.

For the requested managed-decoder integration, use the Enterprise inquiry route.
Baseten documents disaggregated serving as an Enterprise advanced feature with
limited availability, enabled through support. Ask for confirmation of a supported
external mapped-KV import contract before purchasing a plan for this purpose.
Neither Pro nor Enterprise should be assumed to include that private interface.
No provider engineering integration contact or external-KV import contract has
been confirmed yet.

The user explicitly authorized sending the inquiry and carrying out the
integration. It was sent through the workspace support chat and acknowledged as
Issue #37274. Baseten Bot says a human will respond during PST support hours.
No technical answer was observed at the last successful check; on October 8,
browser-tool authentication errors prevented checking for newer replies. The exact sent
message and delivery status are saved in
`docs/onetriangle-baseten-support-message.md`.

## Technical request

We have a source-only Qwen3-8B prefill service that emits estimated Qwen3-32B KV
state using our existing trained mapper. We have verified an import connector
against vLLM 0.31.0, including native/mapped HTTP requests and request-isolated
cache corruption failure. The filesystem reference is retained. A newer same-host
CUDA IPC path has also been container-tested: 32/32 mapped QA answers, 208/208
quality/timing requests, nonfinite/replay isolation and near-limit inference.
At about 14.7K context, full-answer median latency was 1,248 ms mapped versus
2,127 ms native (1.70×) on two H100s; short prompts were roughly tied. These serial,
eager-mode reference measurements do not establish provider performance or savings.

Desired managed deployment: our prefill worker runs on provider infrastructure;
the provider's decoder imports our mapped prefix and retains responsibility for
generation, scheduling and scaling. Our worker loads no 32B model weights.

Required provider answers:

1. Can this account enable managed disaggregation and custom external KV import?
2. Can the BIS vLLM backend load a customer `KVConnectorBase_V1` module, or is
   there a different supported receiver API/ABI? Which exact runtime version?
3. What cache layout, precision, token/position identity and TP/sharding metadata
   must the producer supply? Can the receiver accept our approximate mapped KV?
4. Which private transport is supported between our prefill container and decode
   workers, and how are receiver buffers, requests, cancellation and completion
   coordinated? We need transfer overhead included in acceptance measurements.
5. How should the source image, mapper artifact and model snapshots be deployed
   within the account, and what endpoint/authentication contract is returned?

Reference target: `Qwen/Qwen3-32B` revision
`9216db5781bf21249d130ec9da846c4624c16137`, BF16, 64 full-attention layers,
8 KV heads, head dimension 128, default full-head RoPE theta 1,000,000.
The V4 mapper SHA is recorded in `demos/onetriangle-transfer/provider/cache_exchange.py`.
The reference imports complete 16-token blocks and leaves the partial context
tail and question/assistant suffix for the decoder.

Quality scope remains the trained synthetic operational-QA protocol. A provider
rollout requires representative customer quality tests, concurrency/memory
validation, and latency/cost comparisons including cache transport. No general
chat quality, throughput improvement or infrastructure cost reduction is claimed.

Public docs checked 2026-10-07:

- https://docs.baseten.co/engines/bis-llm/advanced-features
- https://docs.baseten.co/engines/bis-llm/bis-llm-config
- https://docs.baseten.co/development/model/custom-server
- https://www.baseten.co/pricing/
