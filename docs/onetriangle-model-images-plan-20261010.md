# Additional model images and container benchmarks

Requested October 10, 2026: package the additional successful prefill paths in
Docker, exercise the images on the existing GPUs, and prepare the artifacts for
provider integration.

## Scope and acceptance

1. Llama 3.1 8B → Qwen3-14B: source-only mapped prefill with the frozen sparse
   step-256 mapper and a separate vLLM receiver.
2. Llama 3.1 8B → Qwen2.5-72B-Instruct: source-only mapped prefill with the frozen
   expanded-facts step-512 mapper and a tensor-parallel vLLM receiver.
3. Llama 3.1 8B → Llama 3.3 70B NF4: a separate source-guided text-selection
   runtime. The target performs native prefill on selected original tokens at
   their original positions. This is not KV translation.

Retain the Qwen3-8B → Qwen3-32B default profile and its existing contract.
Preserve model revisions, checkpoint hashes, trained prompt boundaries, token
alignment, BF16 cache layout, and request-isolated import failures. Reject
unsupported layouts and contexts. No retraining or quality-driven tuning of the
saved checkpoints is part of this packaging task.

Each delivered profile needs an actual Docker build, image identity, successful
native/optimized requests, fresh paired timings on identical inputs, quality
counts and raw responses, plus tests for identity and request boundaries.
Benchmarks must include source prefill, transformation/selection, transfer and
generation. Report failures and quality changes; do not assume earlier latency
gains survive a different runtime. Keep production load, general-language quality,
and billing claims separate from bounded container validation.

## Execution

- Generalize the existing exchange and decoder using explicit pinned profiles.
- Add the cross-tokenizer source worker with the existing sparse alignment.
- Extend CUDA IPC ownership to tensor-parallel consumers with one descriptor and
  release acknowledgement per consumer; retain the filesystem correctness path.
- Package the distinct Llama sparse-context runtime independently.
- Prepare provider configuration templates and image/asset manifests. Baseten
  managed-cache import remains contingent on a supported receiver contract;
  no paid deployment or registry publication is implied by a local image build.
- Run CPU checks, then build and test actual GPU containers. Save exact commands,
  image IDs, raw benchmark rows and a final status report.

## Resource boundaries

Live read-only inspection found two idle H100s on 68.209.74.213. The eight-H100
host 209.20.157.40 has this task's original endpoint on GPUs 0–2 and unrelated
work on GPUs 3–7. Respect campaign locks and per-GPU reservations. Recheck before
every allocation; never stop unrelated work. If temporarily replacing our own
development endpoint for the 72B test, verify its launch receipt and restore it
after testing. Never touch the protected host 192.222.52.111.

## Work ownership

- Root: profiles, exchange/receiver, service integration, remote operations,
  container validation and final delivery.
- Cross-family worker: new source-only worker and its focused tests.
- Sparse-context worker: separate Llama text-selection service and tests.
- Existing architecture reviewer: independent profile/IPC review.

Current status: all five model-specific images have been built. The Qwen72B
profile passed actual GPU container validation; Qwen14B needs its accepted
checkpoint before GPU validation. Llama70B validation is tracked separately.
No Baseten deployment or registry publication has occurred. See the final
status and evidence under `results/onetriangle-model-images-20261010/`.
