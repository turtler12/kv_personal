# Overnight delivery state — October 8, 2026

Read `FINAL.md` for the self-contained result. The GPU reference engineering,
validation, evidence capture and endpoint restoration are complete. The
Baseten-managed decoder deployment is still externally blocked; do not describe
it as live or complete.

## Verified result

- Pair: pinned Qwen3-8B → existing V4 mapper → pinned BF16 Qwen3-32B.
- Same-host CUDA IPC plus existing filesystem control, real vLLM 0.31.0 connector.
- 32/32 mapped exact answers; 208/208 quality/timing HTTP requests succeeded.
- Full-answer medians at actual approximately 4K / 8K / 14.7K contexts:
  native 729 / 1193 / 2127 ms; mapped 574 / 804 / 1248 ms.
- Short prompts roughly tied; no throughput or infrastructure-cost reduction
  established. Both modes use eager decoding; mapped uses two reserved H100s.
- Near-limit native/mapped correctness passed at 16,243 context tokens. An
  over-budget request returned 400. Actual nonfinite and replay failures were
  isolated; subsequent native requests and health checks passed.
- 38 local tests passed, seven decoder-specific skips. All seven separately
  passed in the real decoder environment. Lint/format/compilation passed.
- Local/runtime source hashes and runtime files inside both images match.
- All final successful-request cache entries were removed. Failed-development
  evidence is retained; no cache tensors or weights are in the delivery bundle.

## Final operational state

Remote: `ubuntu@209.20.157.40`, workspace
`/home/ubuntu/onetriangle-inference-endpoint-20261007`.
Original port-8780 endpoint restored under
`runs/server-provider-ipc-final-restore-v1`; verify its `launched.json` before any
future process action. It returned `rev-7197.744`; health is ready.
Local `127.0.0.1:8780` SSH tunnel was recreated and verified.
Temporary IPC containers are stopped. GPU 3 is free. Original GPUs 0–2 are in
use by the restored endpoint. Unrelated GPUs 4–7 were preserved.
No campaign or diagnostic is still running for this task.

Final images on the GPU host (not registry-published):
- `onetriangle-prefill:ipc-20261008`, ID in `provider-handoff.json`.
- `onetriangle-decoder:ipc-20261008`, ID in `provider-handoff.json`.

Raw remote receipts: `runs/provider-integration/ipc-container-v3` and
`ipc-boundary-v1`. Local copies are under `evidence-ipc/`.
Earlier failed attempts v1/v2 remain for audit. They found and fixed the
66-byte PyTorch memory-handle wrapper and container peer-device visibility.
Use the campaign lock `/home/ubuntu/cross-family-scale72-20261003/h100-campaign.lock`
and existing per-GPU leases for any further authorized GPU work. Do not overlap
unrelated jobs or assume a GPU is free based on this historical record.

## Provider dependency and morning delivery

Baseten Issue #37274 was sent and acknowledged. Last successful account check
found no deployments or payment method; no external-KV interface or entitlement
is confirmed. No paid budget or Enterprise purchase is approved. The browser
currently fails with `unsupported Codex auth method: apikey`; no newer support
response was observed. This is not evidence of a provider rejection.

Continue provider-specific work when its supported receiver/transport contract
and account access are available. The exact engineering questions are in
`docs/onetriangle-baseten-integration-brief.md`. Do not substitute our decoder
container for their managed engine without acknowledging the different scope.

Report-only morning automation `deliver-onetriangle-morning-result` is active
for 08:00 Pacific October 8 on this task. It reads and reports saved results only.
The optional overnight execution worker was rejected by automatic approval
review pending explicit unattended-execution approval; no execution worker was
created. The permission question remains unanswered. All delivered engineering
work was completed in the active authorized session.
