# Cross-model KV-cache paper replication

Independent implementations of [KV-Lingo v1](https://arxiv.org/html/2609.32610v1) and [HeteroFold v2](https://arxiv.org/html/2609.32259v2). Initial directions are Qwen3-0.6B → Qwen3-1.7B and Qwen3-4B → Ministral-3-14B. Neither paper provides the complete author artifacts needed to recreate its exact run.

Execution state and evidence are in `results/paper-replication-20261008/STATUS.md`. Read `PROTOCOL-CORRECTIONS.md` before comparing scores or timing numbers. Engineering checks are not quality results.

## Implementations

- `kvlingo.py`: corresponding-layer K/V linear maps; pre-key-normalization capture; FP64 least squares; frozen-model KL distillation; native cache controls; checkpointed optimizer/RNG/stream state; held-out KL/PPL and synchronized diagnostic timing.
- `heterofold.py`: shared-character token alignment; three neighboring source layers; corpus-weighted Recolor; joint rank-16 attention/output calibration; receiver-native key normalization and rotary transforms; Ministral query scaling; folded affine maps. Captures and training progress are resumable and bound to model/data/code identities.
- `prepare_data.py`: pinned public Nemotron and OpenR1/HotpotQA corpora, provenance, explicit sampling approximations, source identity split checks, and exact count gates.
- `prepare_native_controls.py`: exact 2K/16K/32K receiver-length numerical controls made from public text. These are not benchmark examples.
- `benchmark_qa.py`: official LongBench Qasper and HotpotQA, 200 cases each; native/mapped/no-context arms; paper sampling settings; token F1 and paired bootstrap intervals. `--map-runtime receiver-bf16` loads resident BF16 maps on the receiver GPU; `cpu-fp32` preserves the earlier CPU reference. Resume identity includes the runtime choice. The official LongBench generation caps are explicitly a reconstruction choice.
- `benchmark_arc.py`: all 1,172 ARC-Challenge test cases, paired native/mapped greedy decoding with the paper's 1,024-token cap, plus three-seed aggregation. The published uncertainty is item-level standard error after averaging each item across seeds. This is a paper-aligned proxy because KV-Lingo does not publish its exact prompt and parser.
- `benchmark_latency.py`: HeteroFold's 4K/16K/32K, batch-two, FlashAttention-2 protocol with immediate matched warm-ups, rotated method order, three repetitions, real peer transfer, and strict native-cache controls. Its public-text timing fixtures differ from the paper's unpublished article selection.
- `verify_arc_native_generate.py`: checks the frozen ARC native outputs against stock Transformers greedy generation. All 1,172 token sequences and decoded outputs matched exactly in the full H100 control; this checks the decoder without tuning the prompt or parser.
- `bootstrap_fa2.py`: builds an isolated FlashAttention-2 overlay without modifying the running calibration environment.
- `audit_prefix_splits.py`: rejects exact normalized input-prefix overlap across training, validation, and evaluation.
- `compact_captures.py`: atomically removes unnecessary backing storage from older committed capture files while preserving tensor values and capture identities.
- `gpu_job.py`: acquires the existing GPU lock files, checks H100 identity and idleness, holds leases for the child process group, and records launch/exit receipts.
- `run_pipeline.py`: executes frozen phase commands sequentially, requires expected outputs, and stops on failure.
- `run_after.py`: waits for explicit successful prerequisites before dispatching one command, with a deadline and process lock. It holds no GPU lease while waiting. Both runners are one-shot jobs.

## Full configurations

`kvlingo.py run` defaults to 400 fit conversations, 5,000 updates, effective batch 8, learning rate 1e-4, 5% warm-up, cosine decay, zero weight decay, clipping 1, 16,384 prefix tokens, 2,048 continuation tokens, and 64 held-out conversations. A `--smoke` run records its reduced scope explicitly. Re-running `run` with the same output directory resumes the last compatible checkpoint.

KV-Lingo's native gate requires exact reconstructed cache tensors, exact native-versus-reconstructed suffix logits under the same execution shape, and correct cache advancement. Full-prefill versus split-prefill BF16 differences are retained as diagnostics. The full campaign uses seeds 42, 43, and 44. All three seeds completed training and full ARC evaluation. Mean transferred accuracy is 49.00% ± 1.36 percentage points item-level standard error, versus 66.64% ± 1.38 native; training-seed sample SD is reported separately. Complete measurements, verified checkpoints, and the native-baseline gap are documented in `results/paper-replication-20261008/KVLINGO-RESULTS.md`.

`heterofold.py` defaults to 1,600 calibration / 400 held-out examples, four epochs, rank 16, AdamW learning rate 3e-4, weight decay 1e-4, and clipping 1. `--stage preflight` compares reconstructed native caches to native split caches; full-prefill differences remain separate numerical diagnostics. Native reconstruction must preserve every suffix token's top prediction and exact cache advancement.

Calibration takes one optimizer step per example after accumulating its layer-mean gradient, for 6,400 updates across four epochs. Examples are reshuffled deterministically each epoch. The paper does not specify calibration batch size, accumulation, ordering, or update count, so these are explicit reproduction choices.

The completed HeteroFold training used remote snapshot `src-v006`, run `heterofold-paper-v002`; its code-bound checkpoint retains that immutable identity. It reused compatible captures from the interrupted first run. The current writer clones short tensor slices before serialization, avoiding storage inflation without changing their values. Full BF16 and FP32 quality results, timing, and checkpoint provenance are in `results/paper-replication-20261008/HETEROFOLD-RESULTS.md`.

The KV-Lingo campaign uses a frozen 10,400-row training pool, including its 400-row stage-1 cohort. Stage 2 reshuffles the pool after each complete cycle and makes 40,000 example presentations per seed. Packed samples are fixed across cycles and seeds. These loader choices are explicit approximations: the paper specifies the mixture and update budget but does not provide its unique sample count or cycling/refresh behavior.

## Runtime and checks

`bootstrap.py` installs isolated, pinned runtimes and downloads the pinned public models. KV-Lingo uses Transformers 4.57.3; Ministral uses Transformers 5.0.0. Both remote runtimes use Torch 2.9.1 with CUDA 12.8. Calibration and quality runs use SDPA. HeteroFold latency uses a separate FlashAttention-2 runtime; KV-Lingo serving-engine latency remains separate work.

Local focused validation:

```sh
research/kv-transfer/.venv/bin/python -m pytest \
  tests/test_paper_kvlingo.py tests/test_paper_heterofold.py \
  tests/test_paper_replication_data.py tests/test_prepare_native_controls.py \
  tests/test_paper_benchmark_qa.py tests/test_paper_benchmark_arc.py \
  tests/test_paper_benchmark_latency.py tests/test_paper_prefix_audit.py \
  tests/test_paper_replication_gpu_job.py tests/test_paper_replication_pipeline.py \
  tests/test_paper_run_after.py -q
```

GPU numerical evidence is required in addition to CPU tests. Exact BF16 HeteroFold reconstruction at 2K/16K/32K is recorded under `heterofold-native-preflight-v003`. Source, model, dataset and split hashes accompany runs; raw predictions are retained alongside aggregate scores.
