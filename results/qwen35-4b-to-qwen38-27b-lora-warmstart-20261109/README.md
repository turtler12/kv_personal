# Qwen3.5-4B to Qwen3.8-27B LoRA mapper warm-start harness

This directory is an isolated, preregistered experiment package. It fine-tunes a target model on a deterministic exact-copy task, then measures whether a general source-to-target soft-prefix mapper adapts to the LoRA-shifted target more efficiently than a matched scratch mapper. No GPU job has been run while preparing this package.

## Important model identity rule

The requested model names may not be public registry identifiers. The harness deliberately contains placeholders rather than guessing IDs. Set `SOURCE_MODEL`, `TARGET_MODEL`, and immutable revisions to verified local snapshots or registry commits. Record those values in the report.

## Design

The data generator derives every case solely from `SHA256(seed:index)`. Train cases are indices 0-2047 and held-out cases 2048-2559, so there is no random-library or process-order dependency. Each answer has one canonical form and evaluation strips only outer whitespace before byte-for-byte comparison.

LoRA rank 16 is attached to `q_proj`, `k_proj`, `v_proj`, and `o_proj` in every transformer layer. This directly changes the attention path and K/V-relevant activations. The language-model head is not adapted. Two-process DDP replicates the BF16 27B weights on two 80GB H100s while optimizer state exists only for the small adapters. Micro-batch 1, gradient accumulation 16, gradient checkpointing, FlashAttention 2, and fused AdamW bound memory use. If an immutable target snapshot has materially different geometry, perform a one-step memory preflight before the full run.

The mapper converts the mean final source hidden state through a layer-normalized low-rank projection into eight target-width soft-prefix vectors. Those vectors enter the target transformer before the textual prompt and therefore create K/V state at every target attention layer. The mapper comparison is controlled: the unchanged general checkpoint, warm-start refinement, and scratch mapper use identical architecture; warm and scratch use the same data, update count, optimizer, seed, and decoding. Mapper arms are evaluated against the LoRA target. The general mapper is an explicit immutable input and must have matching source/target widths, rank 64, and eight prefix tokens.

## Five arms

1. `base_target`: frozen target, no LoRA or mapper.
2. `lora_target`: target plus transformer-layer LoRA.
3. `general_mapper`: LoRA target plus the frozen general mapper.
4. `warmstart_mapper`: general mapper refined for 500 task updates against the LoRA target.
5. `scratch_mapper`: same mapper initialized from scratch and trained for the same 500 updates.

## Run

Use Python 3.11 on a CUDA host with two H100 80GB GPUs. Install `requirements-gpu.txt` in a clean environment, export the five model/checkpoint variables documented at the top of `commands.sh`, then run `bash commands.sh`. The commands are intentionally linear and auditable. Each inference arm runs in a fresh process to release model memory.

Before GPU execution, verify locally:

```bash
cd results/qwen35-4b-to-qwen38-27b-lora-warmstart-20261109
PYTHONPATH=. python -m unittest discover -s tests -v
python -m compileall -q experiment tests
python -m experiment.data --output-dir /tmp/qwen-warmstart-data --train-size 8 --heldout-size 4 --seed 20261109
```

Populate `REPORT_TEMPLATE.md` after the run. Keep generated model artifacts out of Git unless an explicit artifact policy says otherwise. Regenerate `SHA256SUMS` after finalizing source/config files and again inside the execution artifact bundle.

## Runtime dependencies and caveats

- CUDA-capable PyTorch, Transformers, PEFT, Accelerate, FlashAttention 2, safetensors, and NumPy.
- Access to exact pinned source and target model revisions plus the general mapper checkpoint.
- The mapper trainer uses model parallelism across both GPUs and freezes both language models. LoRA training uses two-process DDP.
- Deterministic algorithms and greedy decoding are requested. Kernel-level BF16 reductions can still differ across driver/GPU stacks, so record the complete environment and compare repeat receipts when strict bit reproducibility matters.
- `SHA256SUMS` covers committed harness inputs, not future generated artifacts. Artifact checksums are produced by the final command.
