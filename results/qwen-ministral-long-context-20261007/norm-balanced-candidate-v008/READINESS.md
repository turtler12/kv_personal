# Norm-balanced v008 core readiness

Status: local candidate prepared and CPU verified; not deployed, GPU-preflighted,
trained, or evaluated. This candidate implements the development plan SHA256
`86f04fd07106496cc2b52aff4460462ea248404c4f395d3bc2fb9171afa11dc4`.

The authoritative full plan digest is in `candidate-manifest.json`; the plan was
checked against the leader-provided digest before editing.

## Runtime surface

Deploy all eight payload files listed in the manifest. `experiment.py` is changed;
`norm_balance.py` is new. The other six v007 payload files remain byte-identical.
No sampler, normalized cache MSE, alignment, model, mapper architecture, optimizer,
clipping, or inference method changed. The default fixed auxiliary weighting
still follows v007; norm balancing is explicitly opt-in and TRAIN-only.

Use this fixed argument set for v008 training, with independently bound ROOT,
new OUTPUT, and INIT paths:

```text
experiment.py train --root ROOT --output OUTPUT --checkpoint INIT
  --mode joint --rank 64 --seed 20261016 --chunk-size 512
  --calibration-cases 188 --steps 128 --learning-rate 3e-6
  --evaluate-every 32 --dev-cases 12
  --training-budgets 16384 32768 --training-index-policy per-budget
  --cache-supervision-policy fact-mixed --cache-loss-policy norm-balanced
```

The initialization SHA is enforced as
`767e6b3afe4a5da4256241468e679f7feed5122e4f74cd887fa6718643df9b6a`.
The fixed schedule uses TRAIN 188–251 at each budget, alternating lengths.
DEV monitoring remains steps 0/32/64/96/128. Norm-balanced training writes no
best-checkpoint selection: `selection.json` names `step-00128.pt` throughout.

Add `--norm-balance-preflight` to this exact TRAIN command for the required
throwaway one-case execution. Keep `--steps 128`: the flag executes only the first 32K
TRAIN case (schedule step index 1, TRAIN index 188, budget 32768), on a freshly
loaded mapper and new optimizer, per the leader's operator addendum. It runs probes, actual
combined backward, unchanged clipping, and one optimizer update. It skips all
DEV calls and all checkpoint saves. The process instance and updated state must
be discarded; it cannot initialize the real training run.

Successful `preflight.json` records `passed`, `train_cases=1`, `dev_cases=0`,
`checkpoint_saved=false`, `promotable=false`, initialization SHA, elapsed seconds,
per-device peak allocated/reserved bytes, and the complete step record.
`training_schedule_step_index=1` and `executed_optimizer_updates=1` make the
schedule position explicit; the row's existing `step=2` is that schedule
position plus one, not two executed updates. Timing
starts after checkpoint loading and peak reset and includes optimizer creation,
capture, probes, state hashing, backward, optimizer step and reporting. Peak
allocated memory includes resident LMs. Loading itself is outside this timed
region. A failure after timing starts records `preflight-failure.json`, including
unsynchronized elapsed time and peak allocator statistics, then preserves the
normal failed status. A successful receipt is evidence for independent review,
not an automatic authorization or scientific-success gate.

Evaluation uses the unchanged `evaluate` phase with `--split dev --cases 24
--budgets 16384 32768 --evaluation-start-index 36`, mode joint, rank 64, seed
20261016 and chunk size 512. Supply each independently bound fixed step-128
endpoint. Do not pass norm-balanced TRAIN flags for evaluation. The leader owns
paired comparison, advancement criteria, locks, deployment and runtime bindings.
The unchanged arms include no-context. The source arm reconstructs Qwen's own
captured cache; it is not a direct full-prompt source baseline. Existing timing
that adds a single source prefill to warm first-token repeats must not be labeled
repeated cold end-to-end measurement. Both operator addenda are hash-bound in
the manifest.

## Probe and failure semantics

Each objective's actual `autograd.grad` VJP runs over ordered trainable mapper
parameters with `retain_graph=True`, `create_graph=False`. Euclidean norms use
float64 reductions and detached Python floats. The applied coefficient is
`min(5000, max(.05, .1*nB/nC))`; there is no denominator epsilon. Probe tensors
are released before the next probe and before the actual `loss.backward()` of
`B + lambda*C`. The implementation never synthesizes final gradients by adding
the probes.

Exact byte fingerprints compare mapper parameters/buffers, all mapper `.grad`
fields and optimizer state before and after probes. This CPU transfer and hashing
has real overhead, which the GPU preflight must measure. No full second mapper
or optimizer copy is retained; hashing handles one state tensor at a time.
Both LMs must have no trainable parameters and no `.grad` fields before training
and after actual backward. `gradient_norm` is the unchanged clip call's returned
norm of the final combined gradient before clipping to one.

Production passes an empty unused-parameter allowlist: joint CacheMapper is
expected to connect every trainable parameter, matching the existing gradient
diagnostic. Missing identities cause failure unless explicitly reviewed and
allowlisted; entirely disconnected objectives always fail. Connected zero
gradients remain valid components, but zero total norm, nonfinite objectives or
norms, invalid ratios, state mutation, and nonfinite final gradient norms fail.
No optimizer step follows a rejected final gradient norm.

`norm-balance-probes.jsonl` preserves each completed probe receipt before final
backward. `training.jsonl` includes case/sampling identity, unchanged CE/KL/cache
losses, behavior loss, combined loss, final gradient norm, both probe norms,
unclamped/applied coefficient, bound hits, nominal achieved component ratio,
unused identities, state fingerprints, and frozen-LM audits. Probe failures write
`norm-balance-failure.json` with case/sampling identity and exact error; attempt
directories and failures are retained. A 10% nominal component norm is not a
claim about combined-gradient change or AdamW update size.

## Local verification and limits

100 CPU tests pass: inherited sampling and inference checks; exact formula and
both bounds; detached actual backward and AdamW agreement; weak-reference proof
of probe release; populated `.grad` and initialized optimizer state preservation;
parameter/buffer/gradient/optimizer/trainability/mode mutation detection; missing, disconnected,
zero and nonfinite cases; frozen models; immutable CLI settings; wrong checkpoint
rejection; full 128-step toy training and one-case no-save/no-DEV preflight;
failed-attempt receipts; actual checkpointed CacheMapper with a frozen toy
receiver. All ten Python files compile. Ruff passes with only the two unchanged
v007 exceptions (`experiment.py:F401`, `modeling.py:E741`).

Local runtime: Python 3.11.4, PyTorch 2.9.1, Transformers 4.57.3. Tests stub only
the unavailable Transformers 5 MistralCommonBackend import and never instantiate
real LMs. The full-loop CPU fixture redirects its CUDA placement and uses a toy
checkpoint identity; it is not hardware or checkpoint provenance evidence.

Remaining required evidence: independent review, remote runtime/model/tokenizer
bindings, locked/idle Lily GPU one-TRAIN-case execution with real peak memory and
time, then an independently authorized fixed training/comparison attempt. No
remote commands, deployments, model-weight/checkpoint reads, final data, or GPUs
were used while preparing this core. Memory feasibility and task effectiveness
remain unproven.
