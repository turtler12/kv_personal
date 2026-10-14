# KV-Lingo and HeteroFold replication — 2026-10-08

User request: replicate both cross-model KV-cache transfer papers using presently unused H100 GPUs. Initial scope is one published direction per method, including independent quality evaluation. Implementation and validation proceed autonomously.

## Sources and fidelity

- KV-Lingo v1: https://arxiv.org/html/2609.32610v1
- HeteroFold v2: https://arxiv.org/html/2609.32259v2
- HeteroFold author repository: https://github.com/daniel-eai/Prefill-Free-Multi-Agent-LLMs (README placeholder as inspected today).

Neither method currently has complete released source/checkpoints. Both omit model commit IDs, exact data selection and dependency pins. These runs are independent implementations with explicit assumptions; no claim of exact author-artifact reproduction is possible.

## Initial experiments

1. KV-Lingo Qwen3-0.6B → Qwen3-1.7B: one corresponding-layer linear head-mixing map each for K/V, no bias; pre-keynorm key capture; native receiver normalization/RoPE; stage-1 FP64 least squares on 400 conversations, relative eigencutoff 1e-8; stage-2 target-distribution KL for 5000 AdamW steps, batch8 via accumulation, LR1e-4 from paper Table5, cosine5%warmup, WD0, clip1. Frozen BF16 models and FP32 maps. Nemotron natural/packed mixture, 16K prefix/2K continuation caps; dev64 disjoint.
2. HeteroFold Qwen3-4B → Ministral-3-14B: exact shared-character-end alignment, pre-normalization K, three source layers at proportional depth offsets(-4,0,+4), cross-head Recolor, rank16 attention/output-aware K/V correction, folded affine maps. Calibration1600/heldout400 balanced OpenR1 and HotpotQA, four epochs, AdamW3e-4/WD1e-4/clip1.

## Hardware observed

- ubuntu@68.209.74.213: 2×H10080GB idle, PCIe PHB interconnect; KV-Lingo lane.
- ubuntu@68.209.73.165: 2×H10080GB idle, NV18 interconnect; HeteroFold lane.
- ubuntu@209.20.157.40: active services on GPUs0–2 and4–7; GPU3 empty. Do not use this node.
- ant-h100/192.222.53.251: SSH timeout; not used.

Idle observations are not reservations. Each GPU job must first acquire the existing /tmp/onetriangle-gpu-N.lock locks, reject resident compute processes/memory, and retain locks for the child lifetime. Never kill, displace, or alter unrelated jobs. All outputs stay in new /home/ubuntu/kv-paper-replication-20261008 and local results/paper-replication-20261008.

## Execution and acceptance

- Pin code hashes, model revisions, datasets, split source IDs, runtime and topology before results.
- Math tests: least squares recovery, whitening/Procrustes, low-rank folding, alignment Unicode/unequal token boundaries, KL direction/gradients.
- Tiny-model tests: native raw cache reconstructed with correct norm/RoPE gives same continuation logits; gradients reach maps only.
- GPU smoke: native control, one training update, finite nonzero gradients, actual suffix-only receiver path, no accidental shared-prefix receiver prefill during transfer. Smoke is engineering validation only.
- Run paper-sized fit/training when smoke passes. Keep closed-form, uncalibrated and final checkpoints separately. Freeze selection before independent evaluation.
- Report heldout KL/PPL and public task quality with native and no-context controls. Preserve raw predictions and failures. Replication success requires measured agreement with published cells, not merely running a job.
- Report warm switch latency separately from fresh-source-inclusive latency. HeteroFold headline excludes sender prefill. PyTorch-only KV-Lingo timing is explicitly different from the paper vLLM target setup.
- Every reduced count, truncated context, sampled moment row, alternative prompt format, SDPA instead of FA2, single seed or omitted benchmark remains a declared deviation. Never label those as full paper reproduction.

## Current status

See STATUS.md for current execution state and recorded evidence. Engineering runs have completed; these do not establish paper-result agreement.
