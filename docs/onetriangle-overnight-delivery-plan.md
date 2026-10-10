# OneTriangle overnight inference delivery

Requested: finish the Docker-based prefill integration for an already successful
model pair and provide final output tomorrow morning. Delivery target is
**2026-10-08 08:00 America/Los_Angeles (15:00 UTC)**, assuming the user's local
morning. Continue implementation now; do not wait for the morning to start work.

Execution update, October 8: the optional CUDA IPC integration, two-container GPU
validation, evidence packaging and original endpoint restoration are complete.
The Baseten-managed deployment branch is blocked on its supported receiver
contract and account enablement. Final results are in
`results/onetriangle-inference-endpoint-20261007/provider-integration/FINAL.md`.

## Scope and existing evidence

Use the frozen Qwen3-8B → Qwen3-32B V4 mapper already pinned in
`demos/onetriangle-transfer/provider/cache_exchange.py`. Do not retrain or switch
models to manufacture a result. The reference uses a source-only prefill service
and a separate vLLM 0.31.0 decoder. Both containers ran successfully, with 32/32
synthetic mapped answers correct and 64/64 native/mapped HTTP requests successful.
This is task-specific synthetic evidence, not general-chat quality certification.

The current shared-filesystem handoff is slower than native inference: recorded
median full-request time is 2,082.65 ms mapped versus 356.42 ms native. Main work
is to remove handoff overhead, validate complete request latency, and package a
reproducible result. Baseten-native deployment is a separate required branch:
support Issue #37274 must provide a supported external-KV receiver contract and
account enablement. Do not substitute our own decoder for their managed decoder
without making the distinction explicit.

## Implementation sequence

1. Recover state and reserve resources safely. Read existing evidence and current
   GPU supervisors/leases. Verify the port-8780 endpoint and preserve unrelated
   work. GPUs 4–7 on the shared host are outside this task's allocation.
2. Profile the existing export/import boundary. Identify serialization, checksum,
   finite-value validation, host copies, and page-write costs separately. Keep
   native and mapped model revisions, precision, output budget and decoder
   placement identical in comparative measurements.
3. Implement an optional faster handoff using supported, testable primitives.
   First validate its small-tensor transfer/lifetime behavior independently, then
   connect real model caches. Prefer direct GPU transfer where available; retain
   the tested filesystem path as a correctness control. State same-host and
   trust/transport constraints clearly. Do not weaken token/model binding or
   request-isolated failure handling for speed.
4. Run targeted tests and actual GPU/container probes. Preserve failed attempts.
   Check source-only model loading, all target layers, token positions, partial
   blocks, native controls, request cleanup, failures, and repeated requests.
5. Measure the frozen synthetic test set plus relevant long-context latency
   probes without tuning on held-out answers. Report the exact hardware, sample
   size, first/cold behavior, latency distribution and additional source GPU cost.
   Require at least 95% exact match on the existing 32-case integration smoke,
   and measured full-request improvement before claiming a speedup. If it fails,
   preserve and report the failure rather than lowering the gate.
6. Check Baseten Issue #37274 when browser access works. Act on a supported
   receiver contract using the existing implementation. Prepare concrete image,
   resource, authentication and cost configuration before any required paid or
   credential approval. There is no approved paid Baseten budget or Enterprise
   purchase. If support cannot enable the interface in time, label this branch
   blocked and deliver the useful independently verified artifacts.
7. Package the exact source, Docker recipes, image identities, benchmark outputs,
   tests, launch/stop instructions and request example. Restore the original
   endpoint if testing stopped it. Write a self-contained `FINAL.md` with
   implemented/verified/deployed status and precise remaining dependencies.

## Acceptance and delivery

- Runnable, versioned prefill and decoder-reference containers for the pinned pair.
- No target LM weights loaded by the source-only prefill worker.
- Cache imports and skipped target-prefix work verified in actual decoder logs.
- Relevant regression tests and real GPU/API tests pass, or explicit failures
  remain visible in the final report.
- Performance statements include the entire request path and both allocations;
  no transport-only timing is labeled customer cost saving.
- A Baseten endpoint is called deployed only after a real provider deployment,
  working HTTPS request, and verification of its supported cache receiver.
- Existing endpoint is restored and unrelated jobs remain intact.
- Final report and reproducible bundle are available by the morning deadline.
  External provider or tool blockers are reported honestly if completion is not
  possible; readiness artifacts are not presented as a live provider endpoint.

## Overnight execution and known tool limits

The active task can continue authorized code and GPU work. A request to create a
recurring overnight continuation was rejected by automatic approval review
because unattended scheduled execution needs explicit permission. It has not
been created. Ask for that precise permission without blocking independent work.
A report-only morning delivery is a separate, lower-risk scheduling action.

The browser tool currently returns `unsupported Codex auth method: apikey` before
opening Baseten. This is a tool limitation, not evidence that the account lost
access or that support declined the integration. Do not bypass browser controls
or read private browser credential stores.

The resumed environment requests reopening nine saved subagents, but exposes no
`resume_agent` tool. Continue in the primary task without spawning replacements
solely because reopening is unavailable. Saved IDs:
`01a11859-6510-7ac2-a063-da82886fe235`,
`01a11854-9196-7952-98a3-f9bda56fe9cb`,
`01a1138d-fe81-7ec3-85d3-bd1b0d891868`,
`01a11807-e694-77a3-bee4-2493ccdd9a71`,
`01a11854-b010-73a1-bb13-5046df2c07cf`,
`01a11808-a2e1-7d43-845a-bcdf2b2e9940`,
`01a11845-328c-7d41-9989-56ce82bc05da`,
`01a11808-70a0-73f1-94dd-72822f27bf75`,
`01a11808-5b86-7942-b37a-b77077d70620`.
