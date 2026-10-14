# Qwen source 64K diagnostic — uploaded, tested and queued

## Source64 finished and audited — 2026-10-14 00:20 UTC

The user-approved upload and run on lily (ubuntu@68.209.73.165) are COMPLETE.
Do not request that approval again or relaunch this completed diagnostic.
Attempt: source64-v001-lily-cachepath-20261014T001718Z. Supervisor67982 exited;
physical H100 GPU0 was released and both lily GPUs were idle at final collection.
Original waiting queue3730785 was cancelled without GPU children; all unrelated
jobs and the original shared lock were preserved. The source bundle is unchanged.

Measured source-only development outcomes, twelve cases per budget:
- Native32K:10/12 exact (83.3%); lookup3/4, composition4/4, templated prose3/4.
- YaRN64K:3/12 exact (25.0%); lookup1/4, composition0/4, templated prose2/4.
- All24 scored without errors/invalid rows, finite first logits and EOS termination.
- Actual full prompts:32,640–32,678 and65,419–65,453 tokens respectively; first
  forward lengths match the frozen prompts exactly. All input/config hashes verified.
- BF16/SDPA, one H100;0trainable of8,190,735,360 parameters, evaluation mode.
- Native default RoPE versus explicit YaRNfactor2/original32768; theta1,000,000
  preserved. Peak allocated23.0325GiB/30.8003GiB, reserved23.6191GiB/31.9570GiB.
- Median per-case elapsed2.341s/6.161s includes generation and cleanup, excludes
  loading/input preparation. These are not TTFT or handoff latency measurements.

Evidence: source64-v001-lily-verified-results.json and
source64-lily-snapshot-20261014T001959127966Z.json retain the audited metrics,
raw rows, source/config manifests, frozen-input audits and process evidence.
An independent verifier agreed. All27remoteCPUtests passed before launch; local
operational helpers passed Ruff/compile/diff checks. The initial lily attempt
source64-v001-lily-20261014T001500Z failed before model load because its /dev/shm
alias disappeared. Preserve it; the successful retry only configures the same
public revision through its durable existing cache path, with exact worker receipts.

Interpretation:65K execution fits readily on one H100, but this small synthetic
DEV set shows weak64K answer quality. Do not claim reliable64K performance or
attribute the whole difference to YaRN: cases differ between budgets. This did
not evaluate Ministral, a mapper, reconstruction, transfer controls, real natural
documents, cold-source-inclusive handoff or warm-handoff latency. No final data used.
The full16K/32Kcampaign remains unverified; all fixed gates stay unchanged.

Next continuation: reuse these results; do not duplicate any source64 launch.
Continue primary16K/32Kdevelopment and native/task-contract diagnostics under
existing approvals and resource reservations. Treat64K as characterized for
source execution only; quality needs development evidence before transfer claims.
The source64 eight-file approval does not cover the separately blocked v004
seven-file payload. The campaign heartbeat remains active until the full objective
is verified or the user cancels. Read older sections below only as history.


## Historical running state — 2026-10-14 00:17 UTC

The user explicitly approved this exact bundle, destination and run with "yes".
Upload succeeded with all hashes matching; 27 remote CPU tests passed. Approval
and deployment receipts are source64-v001-lily-user-approval.json and
source64-v001-lily-deployment-receipt.json. The rejection below is historical.

Old queue3730785 was cancelled with no child; all unrelated jobs were preserved.
Lily attempt source64-v001-lily-20261014T001500Z failed before model loading because
the /dev/shm alias disappeared. Its logs and status remain intact. Retry
source64-v001-lily-cachepath-20261014T001718Z uses the existing durable public cache
for the identical revision, with exact per-worker launch receipts. No uploaded
file, input, scoring criterion or model parameter changed.

Supervisor67982 and worker67991 are verified live on physical H100 GPU0,
UUID GPU-960126d8-8a7b-27c2-c572-a0d4c94bec60. At00:17:50UTC the real BF16 model
had scored3/12 native32K cases and used24GB GPU memory at100% utilization. The
same queue runs the twelve64K YaRN cases afterward under the same resource and
per-device locks. Continue collection until outcomes; do not duplicate/re-upload.


At 2026-10-13 23:47 UTC the exact payload was explicitly approved and uploaded.
All 27 focused CPU tests passed on remote Transformers5.0.0/Torch2.7.0. One
detached queue, PID3730785, is alive for attempt
`source64-v001-20261013T234649Z`, currently `waiting-for-shared-lock`.
No GPU computation has started. Reuse this supervisor; do not launch another.
See `source64-v001-user-approval.json`, `source64-v001-deployment-receipt.json`,
`source64-v001-remote-cpu-tests.json` and `source64-v001-launch.json`.

The user requested this run on October 13 and then authorized any GPU. The diagnostic compares frozen Qwen3-8B at native 32,768 tokens with explicit YaRN at 65,536 tokens (factor 2, original context 32,768, original rope_theta 1,000,000). It is a development feasibility check, not Ministral translation or a campaign acceptance result.

Each budget uses twelve new deterministic cases: lookup, two-record composition and prose across four placement strata; seed 20261013 and indices 10000–10011. Full source-tokenized chat input must occupy at least 95% of the budget and leave room for 64 generated tokens. Inputs and hashes are saved before model load. Original 16K/32K final criteria and final datasets remain unchanged. Wrong answers remain scored failures; missing, invalid or errored cases fail the computational run and are retained.

The queue selects any unoccupied GPU on the specified host. It acquires the existing shared campaign lock and selected GPU reservation lock, then rechecks processes. Both budgets run sequentially on that GPU. All existing jobs remain untouched. On intake all eight H100s were occupied and reserved, including persistent services; an approved queue cannot promise immediate admission.

## Exact approved source upload

Destination: `ubuntu@209.20.157.40:/home/ubuntu/qwen-ministral-long-context-20261007/source64-v001`.

The prepared archive contains exactly these eight source/test files plus `deployment.json` with their hashes:

- `source64_feasibility.py`
- `source64_queue.py`
- `modeling.py`
- `data.py`
- `chat_protocol.py`
- `tokenization.py`
- `test_source64_feasibility.py`
- `test_source64_queue.py`

Archive: `deployment-bundles/source64-v001.tar.gz`

SHA256: `ad0833601b0f602dc5478fddab89683e808d66696cab6cfd317dc2acaa0b71ae`

Only these files and the manifest were exported. No model weights, datasets, checkpoints, environment files, or credentials were included. The original seven-file v004 upload remains separately pending and was not included. The immutable preparation manifest retains its original pre-approval wording; the separate user-approval and deployment receipts record the subsequent authorization and upload.

Validation: 27 focused CPU tests passed locally and on the remote runtime; local Ruff and compilation passed. Tiny actual Qwen checks exercised YaRN with Transformers4.57.3/5.1.0 locally and5.0.0 remotely. Full model execution and64K quality remain unverified.

Automatic approval review had rejected the earlier v004 upload. The source64 blocker was resolved by the user's explicit reply: "Yes, upload that bundle to that server and run it." Do not request this approval again. That reply approved this exact source64 payload and destination; it did not include the separate original v004 payload.

## Deployment procedure and continuation

1. Inspect remote supervisors, source64 receipts, processes and locks to avoid duplicate work. Deployment and queue launch are now complete; subsequent checks should reuse the recorded supervisor.
2. Upload the immutable archive only if the destination is absent; verify all eight source hashes against the manifest. Never overwrite an existing version.
3. Use the existing remote runtime for focused CPU tests with CUDA_VISIBLE_DEVICES empty. Preserve failures and stop before GPU launch on a test failure.
4. Launch one detached `/usr/bin/python3` queue process from the immutable version with `--root /home/ubuntu/qwen-ministral-long-context-20261007 --bundle source64-v001 --attempt source64-v001-<fresh-UTC>`. Retain its PID, command, launch receipt and log. Queue construction itself allocates no GPU; model admission requires both locks and an unoccupied GPU.
5. Verify the running queue/status, then continue through results. Report actual 32K/64K source accuracy, lengths, fact positions, configuration hashes, memory and elapsed decode/prefill time. This does not measure receiver handoff latency or validate learned transfer. Recalibration for scaled source keys remains separate work.
