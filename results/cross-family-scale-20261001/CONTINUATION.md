# Authorized Llama → Qwen scaling campaign

User request: run Llama-3.1-8B-Instruct → Qwen3-14B first, then independently
Llama-3.1-8B-Instruct → Qwen3-32B, using their listed GPUs. Both pairs must be
measured; do not treat a launch as a finished scientific result. Keep replies concise.
No need to ask again for ordinary experiment execution or reversible fixes.

## Live execution

- SSH: `ubuntu@192.222.52.111` (audio_qwen), two H100 80GB GPUs.
- SSH requires the exec tool's `sandbox_permissions: require_escalated` in this
  desktop sandbox; default-sandbox networking fails. Strict known-host checking
  and the existing key work. No credential changes or secret reads are needed.
- Root: `/home/ubuntu/cross-family-scale-20261001`.
- Runtime: `/home/ubuntu/model-mesh-20260926/runtime/bin/python`;
  torch 2.7.0, transformers 4.57.3. Set USE_TF=0 and TOKENIZERS_PARALLELISM=false.
- Deployed immutable code: `src-v4`; PYTHONPATH is its `research` directory.
- Active32B campaign: `campaign-32b-recovery-v1`; supervisor PID394048, child PID394220. Completed14B remains in `campaign-v2/14b-full`. Read current PIDs from status.json.
- Inspect `campaign-32b-recovery-v1/status.json` and `32b-full-expandable-l6/progress.json`, log,
  `FAILED.json` / `DONE.json`, and recorded exit files. PIDs can expire; verify
  command lines before any process action. Never stop unrelated jobs.
- Supervisor `supervise.py` sequentially executes `14b-full`, `32b-pilot`,
  `32b-full`. Each is a fresh process/output directory. A runtime failure stops
  the queue and preserves evidence; a valid low-quality result does not.
- Full runs use default 512 updates / evaluation every 128. The 32B launch
  explicitly passes `--target-first-gpu-layers 6`; do not omit it.
- App heartbeat `finish-llama-to-qwen-scaling-runs` checks every ten minutes in
  this same task. Pause it after both valid experiments and reporting finish.

## Resources and model identity

An existing Ultravox service occupies part of both GPUs and MUST remain intact.
Before launch the free capacity was roughly 40 GiB on GPU0 and 61 GiB on GPU1.
Other authorized servers were occupied: 209.20.157.40 (8 H100), 68.209.74.213
(2 H100), 192.222.58.253 (GH200). Use only free capacity if reconsidering.
Host available RAM was 432 GiB and disk free 4.3 TiB.

Source is the already-cached unquantized **NousResearch mirror** of
Meta-Llama-3.1-8B-Instruct, revision d10aef7999a2b5ba950ab3974312feeedbfe0b77,
under `/home/ubuntu/.cache/huggingface/hub/models--NousResearch--Meta-Llama-3.1-8B-Instruct/snapshots/`.
Do not claim a cryptographic match to Meta's distribution; that was not checked.
Receivers are official Qwen downloads under root `/models/`:
- Qwen3-14B: 40c069824f4251a91eefaf281ebe4c544efd3e18
- Qwen3-32B: 9216db5781bf21249d130ec9da846c4624c16137
Both downloads are complete and pinned. Exact full paths are in launch/config JSON.

Source and mapper use GPU0. Receiver14 uses GPU1. Receiver32 uses embeddings
and first 6 layers on GPU0; remaining 58 layers, norm and lm_head on GPU1.
No CPU/disk weight offload or quantization. BF16 frozen models; FP32 mapper.
The 32B pilot checks the tight memory budget before its full run. If OOM occurs,
inspect recorded peaks and current competing usage; use a new attempt with
explicitly documented placement changes. Never silently change precision or
mix benchmark placements. Full captures use about 34–45 GiB host RAM.

## Protocol

Read PLAN.md for full definitions. The narrow task is eight box-color facts,
not general language transfer. The source receives identical raw Qwen-rendered
prefix text; tokenizers differ and character-overlap alignment is applied.
Training data: 64 unique fact sets × 128/256/512/1024 nominal target tokens.
Development: 16 distinct fact sets, all eight questions and four lengths.
Heldout: 192 distinct fact sets × four lengths, one question per variant.
Canonical original AND swapped fact identities are excluded across splits.
Seeds: full14 202610010, full32 202610020; pilots use separate seeds.

Method matches the earlier technique: target-layer depth mapping plus source
layer zero; normalized ridge .01; per-layer affine + rank64 SiLU residual;
AdamW LR1e-5, eps1e-6, weight decay.001, clip1; answer+EOS CE + .05 normalized
cache MSE. All eight questions accumulated per training prefix/update. Both
language models stay frozen. No explicit target key renormalization.
Checkpoint selected ONLY on dev exact+EOS, then first-token NLL, earliest tie.
Do not tune on the heldout set or reinterpret its failure as a pass.

Eight arms: native, split_native, mapped, wrong_source, wrong_native,
source_zero (before mapper), target_zero (after mapper), no_context.
Per-length descriptive quality gates: native>=95%, mapped within5pp of native,
wrong_source counterfactual>=90%, wrong_native counterfactual>=95%, each zero/
no-context<=40%. Native/split token IDs and EOS must match. Mapped receiver
forward trace must be suffix-only, then single-token decode. Runtime validity
and descriptive quality pass are separate. A valid negative result is a result;
no unbounded tuning campaign is authorized or needed to claim execution done.

Heldout rows include instrumented timing breakdown. Separate paired benchmark
includes boundary-only native/mapped first-logit timing, same selected weights,
case, precision and placement. Report source prefill, mapping, alignment/cache
construction, receiver suffix, native prefill and total. The key
`learned_translation_and_target_cache` is a subtotal: don't sum it again with
its components. Shared-host contention limits performance conclusions.

## Completed validation / attempts

- Local checks: 26 passed, 1 skipped (CUDA-only), Ruff clean.
- Deployed v3 GPU-only cache placement/gradient/content assertion passed directly.
  Server has no pytest; no packages were installed. The existing test function
  was executed by `remote_gpu_smoke.py` with only its pytest decorator removed.
- `14b-pilot-v1`: failed before model loading because Qwen3's template changes
  the final assistant history turn when a user question is appended.
- Opt-in stable_history now derives prefix from the actual complete native
  prompt at its final ChatML user boundary; legacy make_cases behavior remains
  default. Regression test and independent reviewer approved.
- `14b-pilot-v2`: completed, finite gradients, native controls/roundtrip passed.
- `14b-pilot-v3`: completed all 8 pilot updates, covering short and 1024 lengths,
  full controls and timings. All base weights frozen. GPU0 peak allocation
  ~25.7GB; GPU1 ~31.0GB. Tiny pilot quality is NOT a full-data result.
- v3 reuses frozen RoPE cos/sin once per device/length per invocation; exact
  value/gradient and call-count tests passed. No persistent cache.
- Pilot3 JSON/JSONL evidence is copied locally under `remote-evidence/14b-pilot-v3`.
- Source bundles, hashes, launcher code, and plan are stored in this directory.

## Completion work

Confirm full14 reaches ridge and training without resource failure, then let
supervisor run heldout/timing and proceed to32 pilot/full. Repair actual runtime
failures in new source/output versions only, preserving existing raw evidence.
Retrieve final small JSON/JSONL/log artifacts, not giant captures/checkpoints
unless needed. Recompute accuracy/gates and timing from raw rows independently.
Report both pairs with token-length quality and full pipeline timing, clearly
labeling shared-GPU timing and synthetic scope. Do not certify success merely
because DONE exists; inspect `quality.passed`, controls, and validation errors.
Keep notification quiet on unchanged progress; report meaningful completion or
real failure. Pause the heartbeat once all work/results are delivered.

## Campaign-v2 correction (before any full-data training or heldout evaluation)

`campaign-v1/14b-full` failed its native/split-native preflight: one of16
warmup cases returned `blue` versus `blue.`; both were correct under the
existing normalization, but the strict raw-token gate detected the difference.
No heldout outcomes were read or used. That failed attempt is preserved.
Source v4 strengthens the system instruction to exactly one lowercase color
word with no punctuation or explanation. It affects both native and mapped
arms and both model pairs. Gate definitions are unchanged. The 10 relevant
data/legacy tests passed after this optional system_prompt change.
Campaign-v2 uses this new prompt and the successful v3 runtime pilot as a
prerequisite; its own fresh native preflight runs before captures/training.

## Latest verified progress

Campaign-v2 native/split preflight passed16/16 with identical generated token
IDs and termination. An independent local regex-based audit found no original
or swapped fact-identity overlap across train/dev/test/warmup; both base models
are frozen. Evidence: independent-preflight-validation.json. All256 training
captures finished; full ridge started with123,624 aligned rows per layer.
Actual Qwen lengths are nominal through nominal+7; source lengths are
nominal+24 through nominal+32. The mapper has351,354,880 parameters for14B.

Full-data ridge and development evaluation completed. Ridge development
accuracy: 461/512 =90.0390625%; this is NOT heldout evidence. Full training
reached step10/512 at timestamp1790904956 with finite loss0.4428697 and
finite nonzero gradient norm296.3384. GPU0 peak allocation25.71GB, current
reserved30.91GB, free10.40GB; GPU1 peak30.99GB, free33.59GB. Thus the full
14B data/optimizer memory check has passed. Native preflight and pilot are
valid; both final model-pair evaluations remain outstanding and are supervised.

Heartbeat audit: 512/512 training updates recorded; all losses and gradients finite, all8 questions supervised per update. Current stage: training. Final14B heldout/timing and32B work remain pending. Evidence: heartbeat-training-audit-0512.json. No failure or intervention needed.

Heartbeat 2026-10-02 01:58 UTC: full14 heldout is actively writing (4,429/6,144 rows); selected checkpoint is step256. PID392162 alive, GPU work active, no FAILED. Full32 remains queued. No partial heldout scores inspected or tuning performed; no intervention needed.

Full14 completed and independently validated from6,144 raw control rows plus384 paired timing rows. Mapped correct at128/256/512/1024:184/183/179/180 of192, native192/192 each. Overall726/768=94.53125%. At1024: median mapped102.07ms versus native66.16ms (54.3% slower). Quality gap criterion fails512/1024; all control gates pass. Source/mapping/receiver stages preserved in raw rows. Full32 pilot has started and passed native preflight; ridge initialized. User received concise14B results on status request; do not repeat them on unchanged heartbeat.

## 32B memory recovery (verified 2026-10-02 02:12 UTC)

The original `campaign-v2/32b-pilot` failed after step3 during a1024 update: GPU0
tried allocating2GiB, with1.49GiB free and3.14GiB torch-reserved but unused.
The source/eval/training code stayed immutable in src-v4. The runtime agent
launched `campaign-32b-recovery-v1` with
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, preserving all other
settings, including BF16 models, FP32 mapper, first6 target layers onGPU0.
Pilot `32b-pilot-expandable-l6` completed8/8 updates including four1024
backwards, controls and timing, exit0/DONE. Full `32b-full-expandable-l6`
launched with seed202610020 and standard512 steps. Parent independently
verified pilot DONE/noFAILED and full native preflight passed; full capture
reached17/256. Existing service PID68068 remains untouched.

Supervisor PID394048, full child PID394220. Launch manifests explicitly
record allocator env. Read root campaign status and adjacent launch/exit/log
files; no14B rerun. Agent reports pilot peak allocation38.719GB GPU0 and
61.046GB GPU1; very tight free memory, so preserve admission/measurement
checks and never kill unrelated services. Local recovery launchers are
supervise-32b-recovery-v1.py and launch-32b-recovery-v1.py.

User requested timing graph and optimization explanation. Created/visually
verified static research figures in figures/latency-breakdown-14b.{png,svg,pdf},
with reproducible plot_latency.py and source-hashed latency-data.json. PanelA
instrumented192-case mean108.3ms; panelB separate48-pair median102.1ms.
Do not mix these statistics. Proposed performance changes are unmeasured and
have NOT been applied to ongoing model-pair experiments.

Heartbeat 2026-10-02 02:33 UTC: recovered32B full run healthy at384/512 updates (current stagetraining); finite losses/gradients, both base models frozen. Independent split-fact audit and16/16 native/split preflight pass. No heldout rows yet; no intervention needed. Evidence:heartbeat-32b-training-audit-0384.json.

User requested a concrete prefill optimization plan. Saved proposed steps and
acceptance criteria in `.omx/plans/cross-family-prefill-speed-20261001.md`:
profile/optimize both baselines, reduce serial overhead, pipeline source/target
layer groups, and test longer contexts with fresh quality evaluation. No new
optimization benchmark or training run launched. Read-only remote check showed
the32B full run had entered heldout evaluation at timestamp1790908698 with
development-selected checkpoint step512. Preserve this run through final timing.

## Original two-pair campaign complete

Full32B finished successfully at1790910272, selected checkpoint512. Independently
recomputed6144heldoutrows and384pairedtimingrows; row validation and native/split
rawtoken/EOS parity pass. Mapped correct at128/256/512/1024:175/177/176/177 of192;
native191/192/192/192. Overall mapped705/768=91.796875%, native767/768=99.8698%.
At1024 median mapped150.493ms versusnative146.722ms; paired median2.545%slower.
Quality gap gate fails every bucket; other controls pass. These remain synthetic
recall results on sharedH100s. Evidence: independent-32b-final-validation.json,
with frozen checkpoint/hash metadata and raw-row hashes. Both original model
pair outcomes have now been delivered to the user in concise updates.

Do NOT pause the heartbeat yet: user subsequently authorized prefill speed
experiments, documented in results/cross-family-speed-20261002/CONTINUATION.md.
The heartbeat prompt has been updated accordingly. Original32B process exited
and the queued serial optimization run started as PID395198, using the original
14B selected checkpoint on the same host. Preserve the new active experiment.

Original two-pair results and subsequently authorized speed experiments are now
COMPLETE and independently validated. Consolidated outcome:
../cross-family-speed-20261002/RESULTS.md. Translation optimization preserved
fresh synthetic recall quality but did not beat native Qwen. Pipeline final
exit0/DONE validated6272rows; all evidence preserved. Existing follow-up
finish-llama-to-qwen-scaling-runs PAUSED through the app after completion.
No remaining authorized experiment work or GPU job from this campaign.
