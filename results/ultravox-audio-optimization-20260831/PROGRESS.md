# Overnight audio KV-transfer optimization

**Started:** 2026-08-31 06:56 UTC  
**Budget:** 10 hours on two NVIDIA H100 80GB GPUs  
**Goal:** preserve large-model audio quality while decoding near the small model's speed, then reproduce the approach for the practical official Ultravox v0.5 8B → 1B pair. If time remains, repeat the smaller-pair result on pinned v0.3 checkpoints as a robustness check.

## Rules

1. Preserve unrelated GPU jobs and queue behind them.
2. Pin every model, dataset, code revision, seed, and command.
3. Tune only on development/selection data. Do not repeatedly select against the untouched final set.
4. Promote candidates only after native-small, transferred, and native-large comparisons.
5. Record failures and negative results, not only wins.
6. Keep raw trials, checkpoints, and hashes. Model loading is excluded from warm latency but reported separately.

## Starting 70B → 8B result

VoiceBench OpenBookQA indices 384–454, 71 examples. These were untouched for the historical launch result but have since been reused, so they are now historical evidence rather than tonight's final set:

| Arm | Accuracy | Audio + 128-token latency | Decode throughput |
| --- | ---: | ---: | ---: |
| Native Ultravox 8B | 49/71 (69.0%) | 2.04 s | 63.82 tok/s |
| Existing co-resident NF4 70B → BF16 8B transfer | 58/71 (81.7%) | 2.380 s | 59.64 tok/s |
| Native Ultravox 70B | 64/71 (90.1%) | 8.85 s | 14.63 tok/s |

The current ridge map uses normalized-depth two-source-layer features, separate key/value affine maps, ridge λ=10, and 320 training samples. It recovers 12.7 accuracy points over native 8B while retaining 93.46% of native-8B decode throughput. This deployable co-resident path does not meet the original 95% throughput gate, although an earlier serialized BF16 path retained 99.81%. The remaining quality gap is 8.5 points. The main latency penalty is transferred TTFT, not autoregressive decode.

## Evaluation correction and frozen plan

The audit found that OpenBookQA rows 384–454 were reused by NF4 optimization, latency work, public acceptance, and the intermediate-model comparison after the original result. They must not select or confirm new candidates. `EVALUATION_PLAN.json` was frozen at 07:05 UTC before downloading or inspecting the still-unused VoiceBench MMSU, BBH, and IFEval subsets. It defines:

- OpenBookQA 0–319 for training and 320–383 for reusable selection.
- OpenBookQA 384–454 as burned historical evidence.
- A deterministic, one-shot 64-row sample from each of MMSU, BBH, and IFEval for overnight confirmation after candidates are frozen.
- Full provenance, per-example rows, paired bootstrap deltas, Wilson intervals, and 16/64/128/256-token latency measurements.
- An explicit caveat that the 192-row nightly confirmation does not replace the preregistered full final evaluation.

The apparent 54/64 versus 56/64 ridge discrepancy was rechecked directly on the H100 host. The canonical BF16 ridge artifact is 56/64. The NF4-unaware runtime collapses to 30/64, while the separately fitted NF4-aware mapper restores 56/64. The reconstruction-residual validator also recomputes ridge at 56/64. The prior 54/64 report is not supported by the canonical artifacts and will not be used.

## Candidate smaller-model work

The primary practical pair is official Ultravox v0.5 Llama 3.1 8B → v0.5 Llama 3.2 1B. It uses compatible tokenization and KV geometry and fits easily on the two H100s. Existing selection evidence is weak but gives a clear optimization baseline:

| 8B → 1B arm | OpenBookQA selection accuracy |
| --- | ---: |
| Native 1B | 17/64 (26.6%) |
| Best direct ridge, K=4 λ=10 | 22/64 (34.4%) |
| Native 8B source | 48/64 (75.0%) |

Direct 70B → 1B reached only 19/64. Manual 1B-draft/8B-verifier speculation accepted 64% of proposed tokens but delivered 38.5 tok/s versus native 8B's 60.8 tok/s, so it was 1.58× slower and is not being rerun unchanged. The highest-information remaining smaller-pair experiment is supervised nonlinear residual training on the fixed development split.

## Experiment queue

1. Capture four frozen 70B teacher steps for development rows 0–383.
2. Train two NF4-aware 70B → 8B teacher-KL residuals: the registered scale/anchor and a conservative high-anchor variant.
3. In parallel on the next GPU wave, train rank-8 and rank-32 8B → 1B supervised residuals.
4. Select at most one candidate for each pair using OpenBookQA 320–383.
5. Run the frozen one-shot nightly final and multi-length latency only for promoted candidates.
6. If time remains, test fused/batched mapping and the pinned v0.3 8B → 1B replication.

## Live log

- **06:56 UTC:** Campaign initialized. A pre-existing two-GPU Qwen speculative-decoding job (PID 266679) currently owns both H100s, using about 21.4 GiB and 44.2 GiB. It is unrelated to this audio campaign and will not be interrupted. CPU-side audit and experiment preparation continue while the audio jobs queue.
- **06:58 UTC:** Confirmed the frozen 70B → 8B baseline and found reusable same-family 8B → 1B and 70B → 1B capture, ridge, residual, native, and speculative tooling.
- **07:01 UTC:** Four independent read-only audits completed. They verified model pins and artifact hashes, identified the burned OpenBookQA final set, ranked bounded experiments, and recommended the v0.5 8B → 1B pair. Twenty-five CPU-only protocol tests passed in the methodology audit.
- **07:03 UTC:** Re-ran the focused residual suite in the repository environment: 16/16 tests passed. Added an explicit `--source-cache-dir` option so NF4-aware residual training uses NF4 captures rather than silently training on BF16 source caches; the expanded suite is 17/17 and Ruff passes. Commit `63343ea`.
- **07:04 UTC:** The unrelated two-GPU job is still active as PID 267493, using 23.9 GiB on GPU 0 and 51.9 GiB on GPU 1. It remains untouched. Prepared a durable driver that waits for zero compute PIDs before claiming both H100s, then runs the teacher capture and two parallel experiment waves.
- **07:05 UTC:** Froze `EVALUATION_PLAN.json` before opening the prospective VoiceBench subsets.
- **07:07 UTC:** Synchronized the exact scripts and manifests to the H100 host, verified all four development cache inventories, matched local/remote SHA256 values, and passed the remote CLI smoke test. Launched durable driver PID 268928. It is safely queued behind unrelated compute PID 268497 and will begin teacher capture only when both GPUs have no compute owners.
- **07:09 UTC:** The unrelated job released both GPUs. The first driver attempt immediately failed before GPU work because the lean experiment virtualenv has no `pip` module and environment capture called `python -m pip freeze`. No experiment was lost. Replaced this with `importlib.metadata`, preserved the failed environment artifact, and relaunched as PID 269945.
- **07:10 UTC:** Expanded the first wave to eight additional NF4-aware ridge configurations (K ∈ {1,2,4}, λ ∈ {1,10,100}, excluding the completed K=2 λ=10) in paired GPU lanes. Selection is accuracy first, then mean mapping time, against the canonical 56/64 arm. The winning mapper feeds both teacher-KL trials. The frozen prospective MMSU, BBH, and IFEval files also finished downloading without row inspection: 36 Parquet files, 6.2 GiB, with a sealed SHA256 manifest.
- **07:12 UTC:** Detected a new unrelated Qwen scheduler launching PID 270941 on both GPUs after the audio sweep had entered a momentary zero-PID gap. Stopped only the two audio mapper processes and their driver before accepting any contended measurements; preserved their logs under `failed-contention-0712`. The Qwen job was not interrupted. Strengthened the queue to wait for both zero compute PIDs and termination of long-lived external `bash -s` schedulers before relaunching.
- **07:14 UTC:** Added a fail-closed promotion summarizer. It rejects incomplete or degenerate 64-row outputs, requires 70B → 8B to beat 56/64 or tie with lower teacher KL, and requires 8B → 1B to beat 22/64. It cannot open the prospective final. The combined promotion and residual suite passes 21/21 tests and Ruff. Synchronized and smoke-tested it remotely, then relaunched the still-waiting driver as PID 272314.
- **07:15 UTC:** Added the deterministic prospective-sample materializer. It reads only Parquet metadata, applies the exact precommitted SHA256 ordering, fails closed if a subset is too small, and explicitly records that row content remains unopened. It will not run until development candidates are selected. The overnight safeguard suite now passes 25/25 tests plus Ruff.
- **07:22 UTC:** The local ten-minute monitor reached its timeout, but the durable remote driver remained healthy and queued. Unrelated scheduler PID 273115 and its changing two-GPU children still own the H100s; they remain untouched.
- **07:23 UTC:** Corrected a pre-GPU compatibility failure seen in the discarded 07:12 ridge attempts: pinned AutoAWQ 0.2.9 imports the removed Transformers name `PytorchGELUTanh`. The ridge evaluator now installs the same fail-closed alias already validated by the residual path before loading remote Ultravox code. Twenty focused campaign tests and Ruff pass. Commit `02ba616`; deployed remote SHA256 `2dea79cb99aa440e5f21fdb66343d9f4756babc6c3095644b26ea57d3b6168d5`. Driver PID 272314 is still safely waiting, so no candidate was run with the broken loader.
- **07:25 UTC:** Exercised the compatibility alias in the actual remote environment and successfully imported AutoAWQ 0.2.9. Strengthened GPU acquisition after observing successive unrelated SSH schedulers: the driver now requires four consecutive idle checks over 90 seconds before starting. Safely replaced only the queued campaign process group and relaunched as PID 275784; unrelated scheduler PID 274820 and its GPU child were not interrupted. Driver SHA256 is `1462a2465d0ef2e99bee818d00b112e1bb06a846e61ed76dfaf95b5a33940650`.
- **07:33 UTC:** Closed two more preflight gaps while a separate Qwen confirmation job continued using both H100s. The 8B → 1B trainer now has the same validated AutoAWQ compatibility handling and uses the current `dtype` API; 599 repository tests, remote CPU model load, mapper/decoder forward, and CE backward passed (commit `51dd121`, deployed SHA256 `4e9b49f4bd52cb1759f7c4705d5516a6375d65101b1bf11dc1d5216e21297371`). Added a sealed one-shot prospective runner and a two-H100, three-arm 16/64/128/256-token latency runner (commits `92e769d` and `5654d6d`; 18 focused tests and Ruff independently rerun). The prospective runner records all outputs, but BBH scoring remains provisional and IFEval requires the official post-run scorer before any aggregate quality claim.
- **07:35 UTC:** Froze `EVALUATION_AMENDMENT_001.json` before candidate selection or prospective-row materialization. It pins the official VoiceBench evaluator commit and exact scorer file hashes, and strengthens latency acceptance to three warmups and twelve measured repeats at 16, 64, 128, and 256 generated tokens. Commit `93bc9a8`.
- **07:40 UTC:** After four consecutive idle checks, durable driver PID 275784 acquired an uncontended H100 window and began the eight-arm NF4-aware ridge screen. A preflight review caught that the downstream residual architecture had hardcoded the K=2 feature width even though this sweep can select K=1 or K=4. Residual width now derives from the selected mapper artifact, records K and input width in configuration/checkpoint metadata, and rejects inconsistent per-layer K. K=1/2/4 tests, 23 focused tests, and the complete 608-test real-KV suite passed. Commit `81b21c1`; deployed remote SHA256 `ed7bfd15f49aaa6ee96c4cc5d6498bff789aa396ed58486ae63599815a66a08e` before residual training begins.
- **07:42 UTC:** A new unrelated Qwen process (PID 281859) entered both GPUs after the audio sweep began. To preserve the other job and reject contended measurements, stopped only audio process group 275784, moved every partial sweep artifact and log to `failed-contention-074232`, and verified PID 281859 remained running. Relaunched the clean audio driver as PID 282242; it is queued behind the Qwen process and again requires the full 90-second quiet window.
- **07:44 UTC:** Added continuous three-second exclusivity checks after GPU acquisition plus a durable supervisor that writes a contention marker, terminates only the audio process group, quarantines every partial stage artifact, and retries from a clean queue. A simulated contention → quarantine → retry → completion workflow passed. Commit `07c25ef`; remote script hashes are `8030524e...c2275` and `6b22f369...dd9f4`. Supervisor PID 283017 owns queued driver PID 283024; unrelated Qwen PID 282613 remains untouched.
- **07:47 UTC:** Completed the fail-closed official VoiceBench post-run scorer (commit `1fcd4e3`). It verifies the completed-run schema, exact 192 identities, row/result hashes, frozen manifest, mapper/residual hashes, evaluator Git commit, and every imported evaluator source hash before producing per-arm MMSU, BBH, and strict/loose IFEval scores. Aggregate validation passed 13 focused tests, Ruff, compilation, and all 608 real-KV tests. Prepared an isolated remote scoring environment and exercised real hash-pinned MMSU, BBH, and nonempty IFEval instruction paths at 100% on synthetic controls. No prospective row was opened. Exact runtime provenance is stored in `official-scorer-environment.txt`.
- **07:50 UTC:** Added the bounded opt-in 8B → 1B fallback objective (commit `f28d907`). It can optimize full-vocabulary correct-label CE or correct-choice versus aggregate non-choice margin, adds a ridge-cache stability anchor, records invalid greedy outputs, and refuses promotion outside explicit accuracy/invalid-rate bounds. Historical four-choice CE remains the default. Thirteen focused tests, Ruff, compilation, and the contributor's 612-test aggregate run passed; an independent aggregate-worktree rerun also passed all 13 focused tests and Ruff. Durable supervisor PID 284122 and driver PID 284129 remain healthy but queued behind a succession of unrelated GPU jobs. At the checkpoint, unrelated PID 284429 had entered GPU 0; no clean audio candidate has completed, and the supervisor will require a new 90-second exclusive window.
- **07:55 UTC:** Added an opt-in task-aligned 70B → 8B fallback (commits `4d4af72` and `009757a`) without changing the queued teacher-KL baselines. It cycles all 320 training rows, makes first-token full-vocabulary label CE primary, retains four-step 70B-teacher and native-8B KL auxiliaries, evaluates fixed 64-row safety gates every 80 steps, and persists each gated checkpoint. Review caught and fixed an initial integration defect where its learning-rate decay and progress denominator still used the 80-step baseline length rather than the effective 320 steps. The corrected implementation preserves dynamic mapper K, passes 24 focused tests, Ruff, and compilation, and is deployed with matching local/remote SHA256 `98d98103168112b6bb0ee110ee14666b5eff52a9170cea8a981b4566a4583b4d`. The first remote smoke command omitted `PYTHONPATH` and failed before import; the corrected command passed. No GPU job or prospective row was opened by this deployment.
- **07:56 UTC:** Completed the promoted-only official acceptance boundary for the v0.5 8B → 1B pair (commit `2967577`). The public runner now compares native 8B, native 1B, and transferred 8B → 1B against the same frozen 192 identities, but only when a hash-pinned promotion record exactly matches the model revisions, fixed ridge mapper, and optional residual. The official scorer and 3-warmup/12-repeat multi-length latency runner share those arm semantics and fail closed on mismatched hashes. Defaults for 70B → 8B are unchanged. Independent checks passed 25 focused tests and Ruff; the contributor's full run passed 624 tests. All four runtime files were deployed, matched local/remote hashes, and passed remote CLI imports. No prospective row was materialized or opened.
- **08:02 UTC:** The aggregate real-KV suite passed all 638 tests after integrating the greedy-aligned small-pair and task-aligned large-pair objectives. Recurring unrelated Qwen jobs continued to enter the two H100s every 10–60 seconds, so the required 90-second unleased quiet interval could not complete and no new audio measurement was accepted.
- **08:11 UTC:** Replaced the interruption-prone eight-process ridge loop with a reviewed, sealed multi-arm runner (commits `204f4d4` and `7657713`). It loads the 320 paired training caches and 8B evaluator once, validates all model/cache pins, seals every fit and evaluation separately, and keeps verified checkpoints outside quarantined attempts. Independent review found and fixed four resume/provenance/ownership blockers; 43 combined lease, runner, mapper, and shell checks passed. The first CPU-only remote preflight correctly rejected the old eight-example native baseline path. Pointing it to the pinned 455-row target capture then verified all 768 development-cache headers and hashes successfully; input manifest SHA256 is `198ebdbc57d7ed723cae323f911843b735255929ff975cf0d63c60c54f997dad`.
- **08:12 UTC:** Added a minimal dual-H100 lease that allocates one byte per GPU only after an idle ownership snapshot, atomically publishes readiness only after both contexts are visible, then retains the existing 90-second validation and continuous fail-closed guards. It never terminates foreign work; any later foreign owner causes only the audio process group to stop and quarantine. Fourteen focused lease tests, shell syntax, Ruff, and compilation passed (commit `55dd9b8`). Safely stopped only queued audio supervisor 284122/driver 284129, deployed the reviewed runner and lease-enabled driver with hashes `b9847cef...36b63`, `80357ce2...ddd43f`, and `07fc535d...7d189`, and relaunched supervisor 290362/driver 290369. They remain queued behind unrelated Qwen PID 289500 and will claim the next genuinely idle boundary without interrupting it.

## Current lessons

- The existing large-to-small audio transfer already achieves the primary decode-speed goal. Quality and TTFT are the optimization targets.
- Repeatedly tuning against the 71-example untouched set would invalidate the result. Screens must use the existing development/selection split or a newly frozen tuning split.
- Smaller-pair work should reuse compatible tokenizers, RoPE handling, and same-family Ultravox checkpoints whenever possible.
- NF4 distribution shift is material: applying the BF16 mapper in an NF4 source runtime scored 30/64, while the NF4-aware fit restored 56/64. Residual training must therefore consume the NF4 source-cache captures explicitly.
- Lower cache reconstruction error did not imply better task quality: the prior rank-4-key/rank-64-value reconstruction residual reduced MSE but fell from ridge 56/64 to 55/64. Teacher-logit or task-level objectives are required.
- A 1B draft does not automatically accelerate an 8B verifier. The measured speculative path was slower than native 8B and should remain stopped unless a new acceptance/overlap design changes the bottleneck.
- The residual feature width is `(K + 1) × 128`, not always 384. Any mapper search that can choose K must make the residual architecture follow the locked mapper artifact.
- The current 8B → 1B task loss ranks only A/B/C/D even though acceptance uses unconstrained greedy generation. If the baseline residual does not clear 22/64, the next bounded arm should optimize full-vocabulary correct-choice probability while penalizing non-choice mass and preserving a small ridge/native stability anchor.
- GPU-idle snapshots are not sufficient to claim exclusivity while another scheduler can launch new work. The dual-device lease now closes the idle-snapshot-to-acquisition gap, while one-second and three-second ownership witnesses still reject any later collision. Every accepted artifact must carry a clean ownership receipt; partial outputs from an interrupted window remain quarantined and ineligible.

## Next experiments

1. Let durable supervisor PID 290362 keep driver PID 290369 queued until the current unrelated job releases both H100s, then acquire the dual-GPU lease, finish the sealed NF4 mapper screen, and inspect every 64-row candidate artifact before teacher capture and residual training.
2. Compare the two NF4-aware teacher-KL residuals against the exact 56/64 ridge baseline, including stability and KL, not cache MSE alone. If neither reaches 57/64 or improves KL by at least 5%, stop them rather than extending an unproductive branch.
3. Compare rank-8 and rank-32 8B → 1B residuals against 17/64 native 1B and 22/64 ridge. If they stall, run one rank-8 full-vocabulary greedy-aligned arm with an invalid-output guard.
4. Freeze at most one winner per pair, materialize the deterministic prospective sample IDs without inspecting content, run each final once, score with the pinned official VoiceBench evaluator, and execute multi-length latency acceptance.
