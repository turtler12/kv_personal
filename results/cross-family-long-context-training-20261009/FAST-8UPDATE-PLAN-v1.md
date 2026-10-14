# User-approved eight-update comparison

On 11 October the user requested faster execution and GPU computation, then
selected “8 updates at every length.” This supersedes the earlier64-update plan.
The decision and exact quotes are saved in user-eight-update-approval-v1.json.

Train all five arms (8K,16K,32K,48K,64K) for exactly eight updates each. Each starts
from the same approved selected parent with a fresh optimizer and uses the first
eight bases in the existing immutable prepared-file order. The available64-base
training preparation remains unchanged;56bases are unused by each new arm.
Trainer-v9 records available/effective/unused counts, the complete order hash,
the selected order hash and selected base-identity hashes in RESERVED and DONE.
The eight selected bases must be identical and ordered identically across arms.
No arm may be dropped because of quality.

Keep one separate smoke update at every length, using the already separated
smoke bases, before any of the five training arms. Preserve the frozen loss,
learning rate, optimizer, seed, mapper reset, YaRN2/effective65536 and runtime7
native Qwen operations. Receiver placement remains10/12/12/12/12/11/11 on GPUs1–7;
source/mapper remain onGPU0. All nine leases and fresh host/occupancy admission
remain mandatory. Existing complete capacity-v9 and numerical qualification are
reused. No checkpoint or private data is transferred.

The new direct GPU supervisor uses source9 and outputv5. It does not launch a
separate CPU admission controller or repeat the standalone full preflight.
Existing successful v4 template preflight is bound by its immutable digest.
Workers still perform required startup checks and use CPU tokenization, input
staging and metadata bookkeeping. Model computation is onGPU; some CPU memory
staging is retained to fit the40GB cards. “GPU computation” does not mean that
launches, file reads, tokenizers or JSON processing execute on a GPU.

Preserve the stopped v4 controller and its evidence. The user-requested CPU stop
is not a scientific quality/capacity failure. Never restart its64-update queue.
New source/config/phase/deployment/launch receipts must all be actual immutable
bytes; inspect them before any successor action and never duplicate a launch.

## Evaluation

Keep the untouched parent reference and all five trained arms, all five measured
lengths, all64fresh development/final bases, all controls and three paired timing
repeats. The eight-update choice reduces training only; it does not authorize
reducing evaluation or selecting a successful-looking subset. Source prefill and
cold metadata stay inside transfer timing, with the same checkpoint/configuration
for quality and timing and an equivalently placed native receiver baseline.

The installed evaluator-v1 and draftv2 refer to superseded64-update lineages and
must not run. Prepare a versioned successor for45residual checkpoints: five smoke
updates plus five arms of eight updates. Bind the actual direct launch, source
resolution, deployment, configuration and supervisor completion receipts; no
fictional controller completion receipt may be substituted.

To avoid a separate CPU-only job, reconstruct and validate rows/provenance within
the GPU evaluation job after measurement, outside all timing spans. Keep the
independent validation implementation and all existing checks, but report that
validation shares a process with GPU measurement. It is not a separately isolated
CPU audit. A successor final gate must explicitly represent this contract; the old
CPU-only gate cannot be relabeled or fed a false CUDA-uninitialized assertion.
Final cases remain unopened/unhashed until the frozen protocol and complete
validated development result are admitted. Do not tune any arm on these outcomes.

Report this as an eight-update synthetic-recall comparison, with shared bases,
unequal token/compute exposure by length, YaRN and transfer8A100 vsnative7A100.
It does not establish general-language capability. Approximate training compute
is23.4hours from public capacity timings; smoke, model loading, checkpoint writing
and the complete evaluation add time. This is an estimate, not a completion claim.
