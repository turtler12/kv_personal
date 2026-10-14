# Dense Latent Communication: independent Qwen3 replication

This implements the pair-specific cache adapters from
[Dense Latent Communication, arXiv:2606.13594v2](https://arxiv.org/html/2606.13594v2)
for Qwen3 4B, 8B and 14B. The authors' implementation/checkpoints were not
available when this work began. Optimizer, batch size, prompt and sequence-length
choices are therefore explicit independent choices, not asserted author settings.

Each receiver layer and KV group has separate two-layer GELU networks for K and
V, a shared scalar gate, fixed relative-depth source-layer routing, and source
RoPE removal followed by receiver RoPE restoration. Each directed model pair
needs its own trained adapter. Six pairwise results do not establish arbitrary
multi-hop subprompt routing or transfer to unseen sizes.

## Reproducibility

- `bootstrap.py`: isolated runtime and immutable model revisions.
- `prepare_data.py`: pinned public sources, deterministic train/dev splits,
  benchmark leakage checks, six evaluation sets, and file hashes.
- `modeling.py`: adapter geometry, gates, routing and rotary transforms.
- `runtime.py`: frozen models, prompt boundaries, cache reinjection controls,
  differentiable receiver suffix processing and deterministic generation.
- `train.py`: 30,000 reconstruction updates, then 2,000 generation updates,
  atomic checkpoints, raw answer records and measured timings.
- `campaign.py`: sequential directed pairs under an exclusive GPU lease,
  stopping at the first error with auditable resume state.

The runtime is pinned to Torch 2.9.1 and Transformers 4.57.3. Run tests with
`PYTHONPATH=research python -m pytest tests/test_dense_latent*.py`. CPU runs
without Transformers explicitly skip model integration tests; the H100 runtime
must pass these before a scientific campaign starts.

Prepare data with an absolute destination:

```sh
python research/dense_latent_replication/prepare_data.py --output-dir /absolute/data
```

Run all six pairs using the Python executable in the prepared environment:

```sh
PYTHONPATH=research python -m dense_latent_replication.campaign \
  --models /absolute/models.json --data /absolute/data \
  --output /absolute/campaign \
  --gpu-job /absolute/source/research/paper_replication/gpu_job.py \
  --gpu 3 --max-hours-per-pair 72
```

The GPU wrapper takes the existing host lock and checks that the GPU is idle.
It never displaces another process or chooses another GPU. A fresh attempt
records its PID, command and lease. `--resume` requires identical source,
models, data and protocol. Training checkpoints every 1,000 updates by default.

For an explicitly separate engineering campaign, add `--engineering --pairs
8:4 --phase1-steps 4 --phase2-steps 2 --eval-limit-per-task 1` and use synthetic
engineering data in a separate output directory. These checkpoints must never
initialize the scientific run. Passing this check validates execution, not
benchmark quality.

## Evaluation

Every scientific run requires GSM8K, MATH-500, ARC-Challenge, MMLU-Redux,
MedQA and OpenBookQA. Training uses public TRAIN examples only. Outputs compare
native receiver, mapped aware, mapped unaware, no-source and wrong-cache modes.
The unaware receiver prompt contains no source question, options or answer;
its only question-specific input is the mapped cache. Wrong-cache predictions
are a deterministic cyclic permutation within the same task, reusing exactly
the inference result of that other cache and the identical task-only prompt.

Raw answers, final-answer scores, truncation, token counts, forward lengths,
source prefill, mapping and receiver timings are retained. MMLU-Redux uses valid
annotated label corrections and explicitly excludes ambiguous labels from
single-choice accuracy. Exact counts and exclusions are reported with results.
Math scoring uses exact rational arithmetic and a bounded restricted SymPy
grammar for arithmetic, fractions, radicals, powers and explicit symbols.
It does not cover arbitrary LaTeX, implicit multiplication, sets, inequalities
or units. Raw answers are retained for later grading; numerical parity with
the authors' undisclosed grader is not claimed.

The first configuration uses effective batch 1, source cap 1,024 tokens,
trace/evaluation cap 2,048, BF16 frozen models and FP32 adapter parameters.
Receiver-layer activation checkpointing keeps the 14B training memory bounded;
forward and adapter-gradient parity are tested against ordinary execution.
Both training losses use the paper's raw sums; development cache error is MSE.
AdamW uses LR 1e-3 then 1e-4, zero weight decay, gradient clipping 1, and
1,000 warmup steps in Phase I. These choices need separate sensitivity studies
before claiming reproduction of the authors' exact numerical results.

Experiment records and the current run status are in
`results/dense-latent-replication-20261008/`. The detailed paper specification is
`docs/dense-latent-replication-spec.md`.
