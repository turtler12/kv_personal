# CUDA FP32 adapter-training execution pilot v1

## Scope

This is a 64-update execution pilot for the existing Qwen-to-Phi adapter training path. It tests whether the frozen step-4608 adapter can be loaded on CUDA, trained with finite FP32 adapter gradients under the reviewed memory controls, saved at step 64, and structurally reloaded.

It is not an MSE-weight ablation, an optimizer continuation, a resumed epoch, a development screen, or evidence for or against the training objective. The adapter coefficients come from step 4608, but AdamW state, RNG schedule, visit counters, and case order start fresh. Terminal artifacts keep `quality_certified=false` and `promotion_allowed=false`; the protocol sets `scientific_ablation=false`, and runtime evidence additionally sets `training_ablation_allowed=false`. The protocol may set `training_allowed=true` only to authorize this bounded execution.

The pilot cannot select a weight, threshold, case, checkpoint, or qualification dataset. A later three-arm study would require its own reviewed plan, a common pre-multiquery parent, and the full frozen 384-row development evaluation.

## Bound inputs

Before launch, the protocol and independent review must SHA-256 and byte-size bind:

- this plan; the schedule helper and tests; the driver, runtime wrapper, launch helper, and their tests;
- the reviewed CUDA prerequisite plan, driver, review, release, runtime helpers, and the exact frozen scientific-core files;
- `mps-qwen-phi-train-multiquery-v1-memory4/step-04608.pt`, SHA-256 `222d0a6d00551bb3e32d612b12a8a146b919e7f7ce93fc3a6911add78d96c137`;
- the original memory4 config, verification/review evidence, model manifest, tokenizer/configuration files, and public Phi model artifact manifest;
- the original 1,536 training-case and 384 development-case metadata and source-capture lineage;
- a partial source-capture inventory containing exactly 65 training tensors: the 64 scheduled cases plus the unscheduled `cases[0]` dimension sample; and exactly eight fixed development tensors. The complete original metadata remains byte-identical, while unneeded tensors are absent.

No source model is loaded. Runtime downloads, network access, case regeneration or replacement, and frozen-input mutation are forbidden. Staging private source tensors is a separate prerequisite requiring explicit authorization; this plan does not itself authorize upload or launch.

## Fixed schedule and objective

`schedule_contract.py` derives and binds the schedule before model loading:

```text
python schedule_contract.py \
  --cases <bound-train-cases.json> \
  --dev-cases <bound-dev-cases.json> \
  --output <schedule.json>
```

The contract reproduces the frozen campaign logic: `random.Random(20260926)`, shuffle all 1,536 indices, consume with `order.pop()`, increment per-case visits, and call the bound `training_queries(case, visit, 8)`. The pilot executes exactly 64 first visits: 35 natural, 11 relation, seven prose, seven comparison, and four lookup cases. Frozen comparison and natural scheduling use one query; the exact physical total is therefore 218 online-teacher calls and 218 mapped training calls.

The runtime records every step, case ID, category, visit, requested and actual query count, ordered query keys, and canonical question/answer/continuation digests. The 64 records and canonical digest must exactly match the bound schedule. Durable campaign rows independently match step, case ID, actual query count, and ordered query keys. Any mismatch fails the pilot.

The unchanged core runs online target supervision with the position adapter, rank 256, residual rank 64, `mixer_only_steps=0`, `max_new_tokens=8`, learning rate `3e-5`, AdamW epsilon `1e-6`, default weight decay `.01`, `foreach=false`, gradient clipping at 1.0, CE coefficient 1, KL coefficient 1, MSE coefficient `.02`, one prefix-MSE contribution per update, and equal-query-mean CE/KL reduction. The parent checkpoint must contain no optimizer state. The core creates a fresh AdamW optimizer after loading it.

## Implemented runtime evidence

The driver validates all bindings and prerequisite release evidence before loading Torch or models, holds the reviewed shared CUDA lock, rejects conflicting task processes, records admission, and runs one process sequentially.

The runtime loads Phi from the bound FP16 checkpoint basis, records a canonical coefficient manifest, upcasts to FP32, and requires the canonical coefficient manifest to remain equal through that conversion. The CUDA Phi runtime is FP32, finite, and frozen. Its final parameter manifest must equal its post-load manifest. The loaded adapter is FP32, finite, and trainable; its canonical parent manifest is recorded. The adapter is the only trainable module used by the unchanged campaign optimizer.

Forward hooks observe real model calls. Every cached training call requires an FP32 CUDA cache connected to autograd and FP32 finite logits connected to the graph. The 218 online-teacher and 218 mapped-training counts must match the schedule. Durable training rows require the scheduled task/category, finite `loss`, `ce`, `kl`, `mse`, `grad_norm`, and `step_seconds`, with positive recorded pre-clip gradient norm. Every mapped training trace proves cache presence, zero prefix tokens forwarded, no native-prefix use, and no native-prefix generation. Native target calls are supervision; only the mapped recipient communication path carries the source-only claim.

CUDA evidence is recorded after model load, parent-adapter load, each of 64 updates, training completion, and final cleanup. Each sample includes allocated, reserved, allocator-peak, observed process, and free-memory values. The reviewed allocator and process ceilings are enforced at collection time. Final cleanup clears cuBLAS workspaces and cached blocks and requires zero live allocated task bytes. The pilot does not claim per-update post-clip norms, optimizer-state counters, parameter-update norms, or allocator accounting that the runtime does not record.

The unchanged core writes `initial.pt` before training and `step-00064.pt` at the endpoint. The runtime reloads both on CPU with the production adapter loader. It requires schema `mesh-directed-adapter/v2`, steps 0 and 64 respectively, `quality_certified=false`, the bound parent hash, schedule/query provenance, and FP32 finite trainable tensors. The run contract enforces MSE weight `.02`; reload evidence associates that run-level setting with each checkpoint because the frozen checkpoint format does not store MSE weight. The reloaded initial tensor manifest must equal the loaded parent manifest. The reloaded endpoint manifest must differ from the initial manifest, proving that the finite-gradient loop changed adapter coefficients. Each record binds tensor names, shapes, counts, canonical FP32 hashes, aggregate manifest hash, file hash, and byte size; the driver crosslinks both physical checkpoints to runtime evidence and result. This is a structural and coefficient-manifest reload check. It does not replay an endpoint forward pass or claim output parity.

## Eight-case execution smoke

The wrapper scopes the unchanged real evaluator to exactly eight bound development cases at both step 0 and step 64: the lexicographically first comparison, lookup, prose, and relation case, plus the first four natural cases. The schedule contract binds their IDs and case digests. Both calls retain the existing renderer, cache path, generation behavior, and trace checks, and are labeled as pilot subsets with quality and promotion false.

The runtime binds both eight-row raw files and summaries, checks their exact case IDs, and records subset-only/no-screen/no-qualification labels in its evidence without rewriting the frozen raw rows. The two executions only establish that the evaluator runs around the training loop. There is no accuracy, regression, NLL, generation-parity, output-replay, or latency gate. The unchanged core also emits `best.pt` and `selection.json`; they are inert, uninspected byproducts and are explicitly ineligible for reuse or selection. The only pilot endpoint is `step-00064.pt`.

## Completion

The driver writes immutable `RUN`, runtime plan, raw campaign outputs, runtime evidence, result, CUDA memory log, and terminal `DONE` or `FAILED`. Failure evidence and completed rows are preserved. The output directory is never reused.

A valid `DONE` plus exit code zero establishes an operational pass only. It requires valid bindings and release evidence; the exact 64-update/218-query schedule; both bound eight-case smoke inventories; 64 finite positive-gradient updates; the frozen-Phi and differentiable-cache checks; source-only mapped traces; enforced memory ceilings; initial-equals-parent and endpoint-differs coefficient manifests; structural step-0 and step-64 reload records; strict final cleanup; `DONE`; and exit code zero. It never changes the frozen scientific quality gates and cannot qualify or promote a checkpoint.


## Additive audit revision v2

The original runtime audit reduced all cached K/V requires_grad flags with logical OR.
A grad-enabled forward could therefore pass even when one component or layer had been
detached. The v2 runtime requires every observed K and V tensor to have requires_grad
set for grad-enabled cached calls. It retains per-layer/per-component flags in the existing first16-forward diagnostic
samples and aggregate connected/total training-cache tensor counts across all calls.
It does not retain per-layer detail for every forward. The driver also verifies the
v2 runtime schema, exact218 training/teacher call counts and positive equal
connected/total tensor counts. Uncached teacher calls and inference-mode evaluation
continue under their existing contracts.

This strengthens an execution audit; it changes no scientific model computation,
optimizer, schedule, examples, controls, memory budget, quality gate or outcome. A
requires_grad flag alone does not prove a nonzero gradient or establish that a tensor
is connected to a particular adapter parameter. Tests cover the observed detachment
failure and a synthetic tiny adapter/cache backward path. The pilot still makes only
the bounded operational claims above.

Original files, candidate-v3 protocol and previously staged code-v1/plan-v1 remain
unchanged. Candidate-v4 selects the additive runtime and regression tests under
code-v2 and plan-v2 through launch_remote_v2.py. No pilot may launch from the older
readiness approval now that this known audit gap is recorded. The original source-only
and protocol-v2 source-zero evidence remain unchanged.


## Additive startup-loader repair v3

The preserved CUDA attempt `cuda-v1` exited before model loading or training because
the frozen module loader accepts only `path` and `sha256`, while the pilot protocol
correctly also binds `bytes`. Driver v3 verifies the complete sized record again,
requires exactly the frozen CORE_ORDER module set, and passes a fresh two-key view
to the unchanged loader. No file integrity check is removed. The regression uses
the actual frozen loader to reproduce the rejection, verifies successful normalized
loading, and requires wrong byte sizes to fail before adaptation.

The repaired attempt exclusively uses `cuda-v2`, `plan-v3`, the additive driver v3,
and launcher v3. The v2 runtime, all 13 scientific modules, data, schedule, optimizer,
precision, controls and resource/quality gates are unchanged. The full CPU preflight
now also imports the actual frozen scientific modules through the repaired boundary
without loading public model weights or initializing CUDA. The failed first attempt
and its logs, RUN, FAILED, launch and exit evidence remain intact.


## Verified-file closure and import order repair v4

The v3 CPU preflight preserved a second failure before GPU execution: the frozen
runtime imports seven modules while the protocol verifies thirteen scientific and
support files. Driver v4 verifies the exact thirteen-file name/path/hash/size closure
and preserves the original seven-module import order. It does not import the six
additional support files. Regression now imports the actual frozen seven modules
on CPU after verifying all thirteen records. Scientific execution remains unchanged.
The still-unused GPU output remains cuda-v2, with additive code-v4, plan-v4 and
launcher v4. Both previous failures remain preserved.
