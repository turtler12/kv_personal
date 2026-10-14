# Dense Latent Communication replication

User request: replicate the method in arXiv:2606.13594v2 using free H100 GPUs,
as a basis for subprompt routing. This is an independent implementation; the
authors have not released code/checkpoints and omit several training details.
The source specification is `docs/dense-latent-replication-spec.md`.

## Scope and isolation

Implement the published directed per-layer/per-KV-group two-layer GELU MLPs,
16x head expansion, shared K/V sigmoid gates, relative-depth layer routing,
and removal/restoration of model-native RoPE. Frozen Qwen3 4B, 8B and 14B.
Begin with 8B->4B; expand to all six directions after engineering controls.
Keep initial engineering, paper-budget training, evaluation, and chained
subprompt-routing experiments separate. A successful launch is not a replicated
quality result.

Code: `research/dense_latent_replication`. Results: this directory. Remote root:
`/home/ubuntu/dense-latent-replication-20261008` on `ubuntu@209.20.157.40`.
Use only GPU3 after taking `/tmp/onetriangle-gpu-3.lock` and confirming no GPU
allocation/process. Other GPUs and the sibling KV-Lingo/HeteroFold campaigns
remain owned by their existing jobs. No paid resources are provisioned.

## Frozen implementation choices for missing paper details

- Torch 2.9.1 / Transformers 4.57.3; BF16 frozen models and autocast, FP32 adapter
  master weights; SDPA attention. Gate logits start at zero; PyTorch-style
  linear initialization; no dropout or residual cache addition.
- Receiver decoder layers use non-reentrant activation checkpointing for
  Phase-II backward. Each recomputation creates a fresh per-layer prefix cache;
  the source cache is immutable. This is a memory/computation tradeoff, checked
  against ordinary forward outputs and adapter gradients. A capacity probe with
  1,024 source and 3,200 receiver tokens and resident AdamW states is required
  before the 14B receiver runs.
- Python round-to-even for equation 12's unspecified rounding ties.
- Phase I: 30,000 optimizer updates, effective batch **1**, AdamW LR1e-3,
  betas(0.9,0.999), weight decay0, gradient clip1, 1,000-step linear warmup,
  constant LR thereafter. Maximum source length1,024. The training objective is
  the raw sum of squared errors over final re-rotated K/V elements (equation7);
  development reports per-element MSE. These batch,
  optimization and length choices are not disclosed by the two-agent paper;
  batch1 is chosen for a single available H100, not represented as author settings.
- Phase II: 2,000 optimizer updates, effective batch1, AdamW LR1e-4, weight
  decay0, clip1; summed trace-token cross entropy including EOS (equation9).
  Deterministic 50/50 aware/unaware
  draws. Receiver-self gold-guided traces from TRAIN-only GSM8K, MATH-algebra,
  ARC-Challenge; persist each trace with receiver revision and input hashes.
- Source and receiver prompts are versioned in code; unaware receiver sees no
  source question/options/gold. Thinking template disabled while prompts ask for
  explicit step-by-step reasoning. Truncated teacher traces are rejected.
- Select the final Phase-II checkpoint, as the paper does. Development metrics
  diagnose engineering failures; independent benchmark test examples never train
  adapters or guide trace construction.

## Required evidence

1. CPU mathematical tests for routing, independent K/V weights, shared gates,
   RoPE inverse with nonzero offsets, and gradient flow.
2. Actual Qwen native-cache reinjection and prefix/suffix numerical controls;
   training update finite gradients only on adapters; immutable source identity
   and code/data manifests.
3. Native, mapped-aware, mapped-unaware and no-source controls on fixed public
   test examples; preserve raw answers, final-answer scores, token counts,
   truncation and forward-length audits. Wrong-cache control checks that the
   receiver uses communicated source information.
4. Report measured mapping time, source-inclusive time-to-first-token and full
   answer latency separately from paper-style estimated FLOPs.
5. Report exact actual update/data counts and every protocol difference. Six
   pairwise experiments do not certify arbitrary sequential cache handoffs.

## Evaluation contract

All six task files and their manifest hashes are required before a scientific
run starts; partial evaluation is allowed only under the engineering flag.
MMLU-Redux annotated wrong-groundtruth items use parseable corrections. Items
with no unique valid label are preserved in data and explicitly excluded from
single-choice accuracy. Original labels remain available for a sensitivity
analysis. Independent Math scoring and prompt settings may differ from authors.

The no-source task prompt is identical across examples, so its deterministic
generation is reused once per task. The wrong-cache control cyclically permutes
mapped-unaware predictions within each task: this exactly reuses the result of
the other cache with the identical task-only prompt, without extra generation
or choosing mismatches based on gold labels. Raw answers remain inspectable.

Scientific training starts from fresh random adapters, never engineering
checkpoints. Supervisor runs the six directions sequentially on GPU3, stops
on first failure, records every command/PID/lease, and requires identical
code/data/protocol to resume. Model and data downloads are cached separately.
