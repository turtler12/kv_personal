# A100 hardware amendment

The user supplied the new host `ubuntu@82.70.210.241` after the recorded H100
machines proved occupied. This amendment replaces PLAN.md's H100-only resource
assumption. The training-length comparison and fresh-data requirements remain.

Admission found eight idle A100-SXM4-40GB GPUs with all-to-all NV12 connectivity,
1.7 TiB RAM and 5.7 TB available disk. Their UUIDs and machine fingerprint are
recorded in `a100-readiness-v1.json`. GPU 0 will hold Llama 8B and the mapper;
Qwen's 80 layers will occupy GPUs 1–7 in contiguous groups of
12/12/12/11/11/11/11. Embeddings use GPU 1; final norm and LM head use GPU 7.
Actual placement and absence of CPU/disk model offload require verification.

New comparisons therefore use **eight A100s for transfer versus seven for
native Qwen**, with exactly the same Qwen receiver placement and BF16/SDPA
configuration. Their absolute times cannot be compared as a controlled hardware
experiment with the old four-H100/three-H100 results. The 40GB per-card budget
still requires a complete forward/backward capacity smoke at every length.

Public model downloads and an isolated runtime are authorized setup work and
completed. Subsequent import repairs and tiny GPU attempts are versioned in
CONTINUATION.md; no scientific GPU training process exists yet. Preserve every
setup and failed attempt. Check current receipts before any launch.

The user explicitly approved deploying the experiment code, copying only the
selected2,814,780,726-byte step-512 mapper, and running the comparison on all
eight A100s with “start it all”. See user-start-all-approval-v1.json. Every
training arm will initialize from that same selected parent and a fresh optimizer.
The original is preserved. Check selected-parent-v1/TRANSFER-VERIFIED.json and
the exact parent hash before loading; do not repeat an incomplete transfer blindly.

Private new cases are generated and retained on the A100 host. The old host
retains all old private cases and the exclusion registry. A CPU auditor on the
old host checks the safe fresh-identity projection against its existing registry
and emits a hash-bound attestation only. Training must remain inadmissible until
that attestation verifies the exact new preparation output and zero overlap.

Before any GPU launch, acquire a new campaign lock and all eight standard
`/tmp/onetriangle-gpu-N.lock` leases nonblockingly, check fresh GPU/process
inventory, and bind immutable source/configuration manifests. Fail rather than
wait indefinitely on occupied resources or launch duplicates. Never stop another
job or touch the protected host. Once launched, inherit locks throughout the
supervised campaign. Root owns remote operations and integration.
