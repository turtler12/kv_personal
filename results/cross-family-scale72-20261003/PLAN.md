# Active run — 2026-10-06 04:26 UTC

expanded-facts-v1 launched once on the original host; supervisor2655757.
Registry and preparation passed; independent CPU audit worker2657073 is running.
At 04:26:39 it is alive at 100% CPU. The 512-base product retains all 128 original
bases and has 128 per length. Shared lock retained; GPUs0–3 smoke/training start
automatically only after audit passes. No duplicate or GPU training start yet.
See CONTINUATION.md for exact evidence and the local downstream-draft owners.
The local evaluator/retriever drafts pass 93 tests and static checks. All actual
completion pins remain unresolved; neither draft has been deployed or run
remotely. Final remains UNUSED and all 79 development gates stay unchanged.

# Current continuation — 2026-10-06 04:00 UTC

expanded-facts-v1 is frozen locally for original-host once-only deployment.
Read CONTINUATION.md and dev-next-iteration-analysis-v15.md. The new pool has
512distinctbases,512updates; source expanded-facts-src-v1 manifest2e81e7de…
and policy88a831a7… . Supervisor runs registry/preparation/independentCPUaudit/
8Ksmoke/train only; later evaluation remains separate.195localchecks and static
analysis pass. FinalUNUSED; all79acceptancegates unchanged. No duplicate or
private payload transfer. Earlier campaign phases below are historical.

# Current continuation — 2026-10-06 03:46 UTC

The fixed early20native-cache diagnostic is complete and independently validated:
482/512correct versus493/512mapped and506/512native;1rescue/12regressions.
Its source controls and source-only swaps establish continued source dependence,
but the intervention worsens quality. No partial-native-prefill serving candidate
is justified. Diagnostic PNG/PDF figures, raw rows, canonical audit and RESULTS.md
are saved. Final remains unused and the original79gates remain unchanged.

One larger training-data candidate is in LOCAL planning/preparation only:
512unique bases (128old+384new), same mapper/loss/4contexts,512updates. Read
CONTINUATION.md and forthcoming dev-next-iteration-analysis-v15.md for exact
admission and ownership. No new GPU job or preparation is launched yet. Never
rerun any completed GPU diagnostic, evaluation, training or CPU audit.

# Llama 3.1 8B → Qwen2.5 72B: GPU scaling campaign

**Current continuation:** hardest-record-color-v1 training, evaluation and CPU
verification are complete. Independent validation confirms 75/79 gates pass and
the candidate is rejected. Sparse 1K/2K/4K/8K recall remains 63/64, 64/64, 61/64,
60/64; all sparse outputs match the previous record-order candidate. At 8K,
first-logit latency is 517.02 ms vs native 2178.44 ms (76.27% paired saving).
Real validated PNG/PDF figures, raw rows and RESULTS.md are saved. Final UNUSED.

The next fixed diagnostic is specified in dev-next-iteration-analysis-v14.md
and early-layer-paired-policy-v1.json: use current selected step96 checkpoint,
replace both K/V for the first20 target layers with full-native-cache values,
retain mapped remaining60, and test all2816 frozen original/swapped/control
requests. This is diagnostic only, not a speed experiment or accepted pure-transfer
candidate. Native information remains present in literal zero-source controls.
No further training or final evaluation is admitted. Local source passed review,55 integrated tests and static checks. It was deployed
and launched once at2026-10-06T02:59:41Z, supervisor2649322. It completed all2,816 requests exit0 at03:27:56UTC. Independent postrun decoding/quality validation is pending. Do not duplicate.
Read CONTINUATION.md for live phase, owners, pins and eventual launch receipts.
Never repeat a completed phase or weaken any original development gate.

User requested reclaiming GPUs without current experiments, completing this model
pair, and saving result graphs in the repository. Following the initial automatic
approval rejection and downtime disclosure, the user said "start it bro". The
subsequent named service-manager stops were approved and completed, preserving
files and the active experiment host. See downtime-approval.json and
service-release-completed.json. The campaign is launched once on GPUs0–3;
inspect its supervisor before any action. No downtime approval remains pending.

## Resources

Recheck live processes before every stop. Reclaim DeepSeek serving on
209.20.157.40 (8 H100s), the four serving units on 68.209.74.213 (2 H100s), and
Lingbot on 192.222.58.253 (GH200). Record restartable container/unit identities.
Use graceful service-manager stops. Preserve files, containers and checkpoints.
Leave all of 192.222.52.111 untouched: an OLMo–Granite capture uses GPU1 and its
Ultravox service spans both GPUs. Never reset a GPU or stop an unknown process.

Run the new campaign on 209.20.157.40 using GPUs 0–3 initially: Llama and mapper
on GPU0, Qwen's 80 layers on GPUs1–3 in contiguous 27/27/26 groups. Native Qwen
uses the same receiver placement and precision. Keep GPUs4–7 available. Create
a persistent campaign lock, hold it throughout children, and verify no unrelated
compute process on selected GPUs before admission. Do not transfer the previous
private 32B mapper or any previously denied tensor payload to this host.

## Method and evaluation

Download public pinned Llama3.1-8B-Instruct (same NousResearch mirror revision as
prior work) and official Qwen2.5-72B-Instruct. Train a new pair-specific mapper;
both language models stay frozen. Start with the proven normalized ridge +
rank-64 SiLU residual and answer/EOS CE + 0.05 normalized cache MSE recipe.
BF16 frozen models with SDPA; FP32 trainable mapper, optimized folded BF16 mapper
for final speed measurement. Apply inverse source RoPE, sparse character overlap,
mapping and target RoPE. Add explicit Qwen2 runtime validation, not blanket model
type acceptance. No CPU/disk weight offload. Use eight-layer cache chunks.

First perform native/split-native and RoPE-roundtrip checks, short/1K backward
smoke, and an 8K inference memory check. Start training with 64 unique facts at
128/256/512/1024 tokens and 512 updates. Select checkpoints on disjoint development
accuracy, then answer likelihood and earliest tie. Keep the full development
length curve (1K/2K/4K/8K) separate from final outcomes.

Development success requires valid controls, at least 95% mapped accuracy and
no more than 5 percentage points below native at each length, and positive
paired end-to-end savings at 8K. If this fails, inspect development errors and
run a recorded new training version; candidate changes must be justified from
development evidence. Do not repeatedly probe a final set to make it pass.

Freeze a fresh final set before GPU evaluation: 64 new fact sets reused at
1K/2K/4K/8K, excluding original and swapped train/dev/warmup identities and prior
campaign final identities. Compare native, dense BF16 and sparse BF16, with
three balanced repetitions and the six existing positive/negative/counterfactual
controls. Use exactly one selected checkpoint/configuration for both quality
and timing. Count cold metadata and a fresh Llama prefill every request; report
first-logit latency and paired case-cluster uncertainty. No model-load time.

Preserve every failed attempt and immutable deployed source/output version.
If final quality fails, report it honestly; any subsequent candidate requires
new final facts and a disclosed experiment history. Runtime validity alone is
not model quality success. These initial experiments test synthetic recall;
lengths beyond training are extrapolation, not general-language capability.

## Delivery

Retrieve result JSON/raw rows and independently recompute complete pairing,
exact tokens/EOS, controls, identities/hashes, quality and latency. Save PNG/PDF
quality-versus-length and latency-versus-length plots plus RESULTS.md and raw
metadata under this directory. Continue via the existing follow-up when a
remote phase outlasts a turn, quiet unless meaningful progress/failure/completion.
Pause the follow-up only when requested work and validated reporting are done.

## Current next step: V10 residual-only training

V9 completed and independently failed development (all3,840 rows protocol-valid).
Sparse accuracy60/64 at every length;8K total first-logit517.42ms versus native
2179.98ms, but quality/control/token-parity gates fail. Final remains unused.
Preserve report and four development-v9 figures. See dev-next-iteration-analysis-v5.md.

New immutable src-v9/campaign-v10 branches scientifically from V7 rank64, LR7.5e-6.
Only trainability changes: freeze fitted weight+bias after fresh FP64 ridge and
train down+up. Keep data,512updates,loss,selection,precision,placement,and every
quality/control/latency gate fixed. Fresh captures/ridge/AdamW; no checkpoints
or stages inherited. Smoke exercises the same trainability policy. An original-host
CPU proof before development checks every initial state tensor equals V7 step0,
all affine/static tensors remain bit-identical at allfivecheckpoints, and both
residual tensors train. Source remains onGPU0 and72B receiver onGPUs1–3.

CPU preparation and GPU phases hold the shared nonblocking h100-campaign.lock;
children inherit its descriptor. Validate all1104frozen rows+512derivedswaps,
exclude1004historical identities, and bind exact rejected V7/V9/drift evidence.
No dataset/checkpoint transfer. Local existing data may be reused only after
matching remote hashes. Preserve every immutable attempt and protectedhost.
Run smoke→train→checkpointproof→development→final only on development acceptance.

## Historical V9 runtime repair of rank-128 preparation

V8 CPU preparation failed before any campaign output or GPU launch because the
completed parent tokenizer audit was omitted from the launch package. Preserve
src-v7 and prepare-v8 evidence. Replacement src-v8/campaign-v9 stages that exact
existing audit and binds all failed CPU receipts. No scientific fields change;
the intended capacity test below remains fixed. See PREPARATION-v8-FAILURE.md.

### Intended rank-128 capacity test (V8 design, V9 execution)

The complete V7 precision diagnostic independently validated all 1,280 rows.
Every mode retains identical 8K original-context errors (60/64 correct) and
swapped-context errors (57/64; changed14/16, unchanged43/48). Higher precision
does not rescue the model. CPU token decoding and geometry verification also
passed. See PRECISION-v2-RESULTS.md and its bound raw evidence.

Follow the predeclared capacity test in dev-next-iteration-analysis-v4.md:
immutable src-v8/campaign-v9 changes only residual rank64→128. Keep learning
rate7.5e-6,512 updates, full affine trainability, FP64 ridge,128 training
identities, paired contexts, initialization seed/order, loss, checkpoint
selection, placement, BF16 inference and every evaluation gate fixed. Fit
fresh captures/ridge/AdamW; no checkpoint warm-start. All data JSON remains
byte-identical, including unused final facts.

Before development, a CPU guard must prove that V9 step0's fitted affine and
normalization tensors are bit-identical to V7 step0, both residual up matrices
are zero, and the production mapper returns identical outputs on fixed
synthetic features. Read checkpoints in place on the original host only.
Preserve the four main stage receipts and bind this separate guard receipt.
Rank128 doubles residual parameters but adds only31,457,280 parameters to the
whole mapper. It still requires a new memory smoke and paired timing; no speed
or quality improvement is assumed. Residual-only training is a separate later
hypothesis and is not combined with this candidate.

## Completed discriminator: precision diagnostic after V7 rejection

V7 completed with a protocol-valid development rejection. Its sparse recall was
60/62/61/60 of 64 at 1K/2K/4K/8K. Dense was 61/62/61/60: one 1K question
changes its generated answer between dense and sparse BF16 (all three repeats).
The 8K changed and unchanged wrong-source groups also fail. Final remains unused.

Before another training change, deploy immutable `diagnostics-v2` and write only
to new `precision-diagnostic-v2` on the original host under `h100-campaign.lock`.
Use the same frozen V7 step384 checkpoint, all 64 development questions at both
1K and 8K, and both mapped and wrong-source arms. Compare the five existing
reference FP32, optimized dense TF32, optimized sparse TF32, folded BF16 dense
chunk8 and folded BF16 sparse chunk8 paths: 1,280 diagnostic requests. Preserve
the development policy permitting unchanged counterfactual answers, recording
16 changed and 48 unchanged questions separately. Bind all source, checkpoint,
configuration and data hashes and record exact generated tokens/EOS. No final
text or outcome access, no retraining, no fair serving-time claim. FP32 versus
folded FP32/BF16 prediction-error measurements at one prefix per length are
numerical diagnostics; they are not a full folded-FP32 quality comparison.

This diagnostic tests whether changing numerical execution can recover the
remaining errors. A promising FP32/TF32 candidate must clear the existing primary
95% and all pooled/changed/unchanged wrong-source 90% gates at both lengths,
with finite logits and exact dense/sparse outputs. It then still requires a new
immutable, full four-length paired development run with every original control,
fresh source prefill, cold metadata and positive 8K paired savings before final.
Diagnostic timings cannot establish that speed criterion. Keep V7 rejected.
If higher precision retains the substantive errors, select a single new training
factor from the evidence; do not weaken thresholds or rerun the same candidate.

Also collect a CPU-only analytical mapper-drift report on V6/V7 steps0/384/512,
using original-host checkpoints in place. Report affine/residual parameter drift,
fixed normalization buffers and BF16 folded-parameter quantization error.
No models, captures or evaluation are loaded by that analysis. It may inform
later trainability/capacity choices, but parameter drift alone cannot establish
the cause of answer errors. Preserve its immutable script and output directory.

## Completed candidate v7: lower learning rate after validated v6 rejection

Use immutable `src-v6` / `campaign-v7`. Change only the learning rate from
`1e-5` to `7.5e-6`, retaining the corrected FP64 ridge initialization and all
production source bytes from src-v5. Refit ridge and train fresh AdamW; inherit
no checkpoint or GPU stage. Keep the same 128 training identities, original and
swapped contexts, 128/256/512/1024 buckets, 512 updates, seed and order, rank64,
loss, precision, checkpoint schedule, placement, selection rule and every gate.
All five data JSON files, including untouched final facts, remain byte-identical.

V6 repaired the numerical failure: all dense/sparse tokens and EOS agree. Its
primary sparse counts were 61/59/60/59 of64 at1K/2K/4K/8K, however, and seven
quality/control gates failed. The selected step384 scored486/512 on short-context
selection; step512 fell to480/512 and its NLL rose from0.197 to0.318. The last128
updates covered a balanced mix of lengths and accuracy/NLL worsened in every
bucket. Training makes one shuffled pass over512 rows, so the earlier checkpoint
omitted128 rows; 304/512 updates clipped gradients. A smaller learning rate tests
whether the full pass retains earlier accuracy. The nominal products
512×7.5e-6 and384×1e-5 match; this motivates a test, not an equivalence claim for
AdamW or a guarantee of improvement.

Longer training is a separate possible later experiment. Current eager captures
and GPU ridge fitting cannot safely support an immediate1K–8K training expansion:
capture storage grows from226.75GB to roughly1.81TB and the ridge fit materializes
all rows onGPU0. Do not combine that change with this optimizer experiment.

Require the independently validated v6 rejection and all parent artifact hashes
before CPU preparation. Recheck the existing lock and free selected GPUs before
one new supervisor launch. Run smoke, training, development and conditional final
fresh. If development fails, preserve all outcomes and design the next candidate
from development only. Never weaken gates or tune against final outcomes.

## Evaluation repair, 2026-10-03

The v2 development guard rejected unchanged-answer questions introduced by full
question coverage. The immutable v3 recovery inherits the same trained weights
and frozen data. It explicitly permits unchanged counterfactual answers only in
development controls, keeps all pooled gates, and additionally requires the
changed/unchanged groups separately to meet 90% wrong-source and 95% wrong-native
accuracy. Per length there must be 16 changed and 48 unchanged development cases.
All six controls and every primary timing row remain required. Final controls
retain the original requirement that every counterfactual changes the answer.
This fixes evaluation validity without weakening model quality or latency gates.

## Second training candidate: 128 training identities

The validated v3 development run passed runtime/equivalence and the 8K speed
gate, but achieved only 60/64, 58/64, 58/64 and 59/64 sparse recall across
1K/2K/4K/8K. Training CE was already near zero on most original cases. Test
broader coverage at the same update budget: retain all original 64 training
identities and append 64 deterministic, disjoint identities using seed
`202620030` (original seed plus 10,000). Exclude all historical and current
original/counterfactual identities. Keep the frozen evaluation JSON byte-identical.

Freshly fit ridge using all 512 training cases (128 identities × four lengths),
then train a fresh AdamW optimizer for 512 updates. Keep rank, learning rate,
loss, precision, placement, checkpoint schedule and every acceptance gate fixed.
Record this as `src-v3` / `campaign-v4`; smoke and all later GPU stages run fresh.
Independently audit the prepared token geometry and identity exclusions before
GPU launch. If development rejects again, preserve this candidate and design
the next from development evidence. Final remains forbidden before acceptance.

## Third training candidate: paired factual interventions

The independently validated v4 run passed primary recall at all four lengths
(61/61/61/62 of64), but its 8K unchanged wrong-source control was43/48, one answer
below the unchanged90% gate. Four of the five errors also occur at shorter lengths.
The evidence and exact errors are recorded in dev-next-iteration-analysis-v2.md.

Use src-v4/campaign-v5, a fresh ridge fit and fresh AdamW. Keep all five data JSON
files byte-identical to v4, including unused final facts. For each existing training
case capture both its original prefix and its already-reserved swapped prefix.
Fit ridge using both contexts. Each of the same512 optimizer updates accumulates
half of each context's existing answer/EOS CE+0.05 normalized cache MSE objective,
then clips once and updates once. Ask all eight questions under each actual context.
This supervises six unchanged answers and two changed answers per intervention.

This doubles captures and supervised examples (1,024 contexts;16 questions and32
supervised tokens per update), so training compute is not held constant. Inference
architecture, rank, precision, learning rate, placement,512-update checkpoint
schedule, development selection, all acceptance thresholds and final data remain
unchanged. Run fresh smoke/train/development/final stages under the existing lock.
Preserve all failures; no final stage without full development acceptance.


## Development-only precision diagnostic after v5 rejection

V5 paired training was protocol-valid but scientifically rejected: primary sparse
recall54/33/41/1 of64 across1K/2K/4K/8K and84 dense/sparse token-EOS
mismatches across768 paired comparisons. Final remains untouched. Before selecting
a new training change, compare the frozen v4step512 and v5step384 checkpoints on
the first development fact set, all eight questions, at1K and8K. Test reference
FP32, optimized dense/sparse TF32 and folded dense/sparse BF16 (160 diagnostic requests). Record
finite logits, generated tokens/EOS, actual token geometry and mapper scaling
statistics. Timings are descriptive diagnostics, not acceptance benchmarks.

Use immutable diagnostics-v1 source and precision-diagnostic-v1 output on the
original host under h100-campaign.lock after selected-GPU admission. Preserve
all campaign sources, checkpoint bytes, data, controls and acceptance thresholds.
The diagnostic may justify a later recorded candidate; it cannot promote v5 or
access final outcomes.

## Training-only ridge numerical diagnostic

The precision diagnostic is complete and independently validated. On the fixed
eight-question8K subset, the v5 mapper gets3/8 in FP32/TF32 and0/8 in foldedBF16,
versus8/8 forv4 in all variants. Precision amplifies a regression already present
in FP32. The normalized v5 coefficients also exceed the exact ridge norm bound.

Before selecting new hyperparameters, run ridge-diagnostic-v1 on GPU0 under the
same campaign lock. Use the v5 step0 checkpoint and its frozen training captures
only. Choose its worst-coefficient layer deterministically; compare the existing
FP32 Gram/RHS accumulation followed by FP64 solve against chunked FP64 Gram/RHS
and solve, with unchanged regularization0.01. Bind captures and checkpoint hashes,
record the true-system residual, PSD/eigenvalue/condition evidence and coefficient
norm bound. This is a numerical diagnosis, not development/final evaluation or
a serving benchmark. No receiver model or new quality outcomes are needed.

If this confirms numerical error, a later candidate may correct accumulation
precision while retaining the mathematical objective and frozen protocol. Any
new training/development/final run must use a new immutable source/output and
pass all existing gates.

## Conditional fourth training candidate: stable ridge accumulation

If the independently validated training-only ridge diagnostic confirms the
FP32 sufficient-statistic defect and the FP64 repair, run src-v5/campaign-v6.
Keep all five data files, derived swaps, rank64,512 updates, learning rate1e-5,
loss, inference precision, GPU placement, checkpoint selection and all gates
unchanged. Recompute fresh captures and fresh ridge/AdamW. Preserve FP32
normalization and FP32 trainable state; accumulate X.T@X/n and X.T@Y/n in FP64
chunks of8192 rows, add the same ridge0.01 and solve by FP64 Cholesky. Record
all80 layer residuals, finite/positive-definite checks and coefficient bounds
in train/ridge-fit.json, bound by train/DONE.json. This changes numerical
implementation, not the intended regression objective.

Add the previously deployment-bound cross_family_prefill.py hash to the
campaign config as explicit provenance. No other inference source changes
are allowed. CPU preparation and supervisor refuse launch without the pinned
parent rejection and completed independently audited numerical diagnostic.
Final remains forbidden until every frozen development gate passes.

## Current next step: V11 bounded second training pass

V10 completed and independently failed eight of79development gates. Preserve its
validated rawrows, report andPNG/PDFfigures. Finalremainsunused. Follow
dev-next-iteration-analysis-v6.md: freshsrc-v10/campaign-v11 changes only steps
512→1024 fromV10, atunchanged128checkpointcadence andselectionrule. Thisproduces
ninecandidates andtwovisitspertrainingcase; disclose thelargertraining/selectionbudget.
Keep allfrozendata, residual-onlyrank64, LR7.5e-6, FP64ridge, loss, precision,
placement, controls, latencyaccounting andacceptancegates. CPUproofonoriginalhost
bindsallninecheckpoints andprovesstep0+512mapperstateexactlyequalsV10, frozenfields
unchanged, finiteupdatedresiduals anddeterministictwopasscaseorder. No inherited
captures, weights oroptimizer. No finalwithoutfullunchangeddevelopmentacceptance.
Do not extendthisaxisbeyond1024updates iftheendpointfails orselectionremainsearlier.

## V11 pre-evaluation reproducibility failure diagnostic

The completed1,024-update training passed its runtime stage but failed the exact
V10 step512 mapper-state reproduction requirement. Preserve the failed run and
do not evaluate or retroactively weaken that proof. First-update forward metrics
are exact while gradient norm differs, with the same case order, captures, ridge
fit and step0 state. Quantify this discrepancy before deciding on a successor.

Run one CPU-only, original-host diagnostic under h100-campaign.lock using new
reproducibility-diagnostic-src-v1 source and reproducibility-diagnostic-v1 output.
Hash and mmap-compare V10/V11 shared checkpoints0/128/256/384/512; report frozen
field exactness, residual finite/absolute/relative errors and differences relative
to learned updates. Bind unchanged configuration except budget/source provenance,
data/capture hashes, ridge reports, source manifests and first512 ordered events.
No language model, capture tensors, development/final outcomes or GPU runtime are
needed; checkpoint payloads stay in place. This diagnosis confers no acceptance.

The validated CPU diagnosis found exact initial/frozen state but finite residual
drift beginning with the first backward pass. Before any new training or proof
policy, run four fresh-process, first-update diagnostic replicas: two under
historical V10 source/config, two under V11 source/config. Use identical shared
V10 step0 and the first original/counterfactual capture pair. Keep historical
numerical settings, precision, loss, AdamW and clipping unchanged. Hash/compare
raw gradients before clipping, optimizer moments and the single updated mapper
in original-host scratch output; bind input/checkpoint/source/config/runtime
metadata. Run sequentially under the campaign lock after live GPU admission.
No development/final evaluation, full training, deterministic-policy change, or
scientific gate relaxation is authorized by this diagnostic itself. Within-arm
variation distinguishes runtime nondeterminism from a between-version change;
preserve V11 as failed regardless of its outcome.


## V12: prospective evaluation of an inherited training trajectory

The independently validated four-replay diagnostic demonstrates same-source
backward/update nondeterminism under the historical CUDA policy: all pre-update
state and forward losses match, but both same-source pairs have different `up`
gradients and AdamW updates. This supports an adaptive evaluation-only successor.
It does not rehabilitate V11, estimate a randomness distribution, or establish a
causal benefit from the second pass. V11 remains failed and unevaluated.

Freeze `src-v11`/`campaign-v12` before any new development output. Preserve the
V11 config, data, smoke, preparation and nine checkpoint bytes as explicit,
individually hash-bound links on the original host. The unchanged production
selection/development/final evaluator is imported from immutable `src-v10`.
New wrapper source admits only CPU adoption preparation and GPU evaluation;
it never captures, fits ridge, trains or updates an optimizer. Under the shared
lock, a CPU proof establishes exact initial/frozen fields, finite residual
states, all nine hashes and the two-pass training order. Replace the failed
cross-run bit-identity clause with this disclosed lineage policy, without
inventing a numeric tolerance from the observed drift.

Select among all nine checkpoints using the original rule; retain every quality,
control, token/EOS parity and paired latency gate. Count fresh source prefill and
cold metadata and retain native receiver placement. Final remains unused and
forbidden until every development gate passes. Rehash inherited artifacts before
and after GPU stages. Report candidate performance on synthetic recall and
length extrapolation only, without attributing V10/V12 differences to training
budget alone. `adoption-v12-template.json` defines the exact artifact bindings.


## V13: supervisor admission repair before any inherited-candidate evaluation

Preserve successful CPU-only `src-v11/campaign-v12` preparation as superseded;
no V12 development/final ran. Use new `src-v12/campaign-v13` with the same V11
trajectory and prospective adoption policy, adding explicit final-verdict/content
and stale-log/exit admission guards. Re-run the CPU proof in the new output,
then run unchanged src-v10 development and conditional final under the same lock.
See ADOPTION-v12-GUARD-REPAIR.md. This adds no scientific change or outcome-based
tuning and does not alter the failed V11 requirement or any evaluation gate.
