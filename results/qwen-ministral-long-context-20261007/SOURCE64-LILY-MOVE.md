# Move the source64 run to lily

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

The user directed use of other available H100s after the first deployment queued
on the occupied server. Fresh read-only inspection found two completely idle
H100 80GB GPUs on lily, `ubuntu@68.209.73.165`, with no held GPU locks or queued
research workers. The exact Qwen3-8B revision is already cached, including all
five weight shards. Existing isolated runtime: Python3.10.12, Torch2.9.1+cu128,
Transformers5.0.0, pytest8.4.2. No rental or model download is required.

## Exact approved transfer

Upload the unchanged archive `deployment-bundles/source64-v001.tar.gz` to
`ubuntu@68.209.73.165:/home/ubuntu/qwen-ministral-long-context-20261007/source64-v001`.
SHA256: `ad0833601b0f602dc5478fddab89683e808d66696cab6cfd317dc2acaa0b71ae`.
The archive contains exactly these eight code/test files plus `deployment.json`:

- `source64_feasibility.py`
- `source64_queue.py`
- `modeling.py`
- `data.py`
- `chat_protocol.py`
- `tokenization.py`
- `test_source64_feasibility.py`
- `test_source64_queue.py`

No credentials, datasets, model weights or private checkpoints are included.
The original immutable preparation manifest retains its first destination;
a separate deployment receipt will bind the new host and unchanged source hashes.

## Historical rejection — resolved by explicit yes

Automatic approval review rejected this relocation before execution: it said
the earlier exact-payload approval covered the first host and "any GPU" did
not specifically authorize private source export to 68.209.73.165. No files
were uploaded or created on lily. Do not retry or bypass through server-to-server
copy, inline reconstruction, another transport or another identity. Explicit
approval of this same bundle to this host is now required.

The original queue3730785 on209.20.157.40 remains intact; its last verified state
was waiting-for-shared-lock. It has not been cancelled or duplicated.

## Approved execution procedure

Run `deploy_source64.py --host ubuntu@68.209.73.165` once after a fresh absence
check. It installs only the approved archive, creates an isolated campaign root,
reuses the existing runtime read-only and points a new public-model alias at the
cached exact revision. It does not modify the existing runtime or cached weights.
Run the same27CPUtests there with CUDA hidden and preserve their receipts.

Then verify that the original queue has no GPU child and still matches its saved
PID/command/attempt. Cancel only that owned waiting queue, retaining a cancellation
receipt and prior status. If a GPU child has already started, reassess and do not
start a duplicate. Launch one lily queue using run_queue with the host-local
campaign resource lock plus existing /tmp/onetriangle-gpu-N.lock reservations.
Do not reuse or bypass the busy host's lock for work on that different machine.
Record the new supervisor and verify an actual GPU worker/prefill before saying
the model experiment is running. Preserve the original source-only feasibility
design, all failures and the full transfer campaign's unchanged acceptance gates.
