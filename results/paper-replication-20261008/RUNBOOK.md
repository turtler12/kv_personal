# Completed replication jobs

Remote root on both hosts: `/home/ubuntu/kv-paper-replication-20261008`. All initial campaign jobs are complete. Final checks at 2026-10-09 09:31 UTC found both GPU locks available on both hosts and no remaining experiment processes or GPU compute processes; see `gpu-release-final.json`.

## KV-Lingo — `ubuntu@68.209.74.213`

- `jobs/kvlingo-paper-gpu0-v002`: seeds42 and44 completed training, held-out evaluation, and ARC successfully. Final pipeline/wrapper exit was 09:29 UTC on 2026-10-09; GPU0 was released. Former supervisor 1916154; original 36-hour bound.
- `jobs/kvlingo-paper-gpu1-v002`: completed seed43 training/evaluation/ARC successfully at 04:07 UTC and released GPU1. Former supervisor 1916191; 24-hour bound.
- Training source: `src-v005/kvlingo.py`; evaluation source: `benchmark-v003`.
- Frozen run specifications: `specs/kvlingo-paper-gpu{0,1}-v002.json`.
- Seed outputs: `runs/kvlingo-paper-seed{42,43,44}-v002`. Check `native-preflight.json`, `stage1.pt`, `stage2-metrics-*.jsonl`, `stage2-last.pt`, `evaluation.json`, and `arc-report.json`.
- Stage-2 optimizer, scheduler, RNG, and stream cursor are saved every 25 updates. Re-running the same training command resumes a compatible checkpoint. Retain its immutable source, models, dataset, and seed.
- CPU aggregate queue `queues/kvlingo-aggregate-v001.json` completed successfully at 09:30 UTC after both original pipelines and GPU wrappers succeeded. Former supervisor 1916229. Output: `runs/kvlingo-three-seed-arc-v001.json`; a hash-verified local copy and independent recomputation are complete.

- Separate native-decoding control `jobs/kvlingo-native-generate-v001` completed all 1,172 questions with stock Transformers generation, exactly matching all custom native tokens/outputs. Former supervisor **1923776**, child **1923781**, one-hour bound; actual successful run about 49 seconds, GPU1 released at 04:23 UTC. Immutable script: `native-generate-v001/verify_arc_native_generate.py`; result: `runs/kvlingo-native-generate-v001/conformance.json`. Local receipts and source snapshot are retained.

## Local completion collection

- Original one-time collector `collect_completed_kvlingo.py` started at 04:20 UTC, former local PID 62750. It stopped before installation when Python 3.10/3.11 paired standard errors differed by one ULP. Its launch receipt, log, failed staging `.kvlingo-completion-staging-sbcw4ctu/`, and immutable source snapshot are retained.
- The corrected collector permits only adjacent floats for that standard error; means, bootstrap endpoints, all arm scores, identities, and protocol checks remain exact. Four focused tests and independent review passed. A fresh foreground collection exited successfully at 09:35 UTC. Evidence: `kvlingo-collector-recovery.json` and `kvlingo-completion-collector-v002.log`. No remote experiment was changed or relaunched.
- Installed and verified: `kvlingo-paper-seed44-v002/`, `checkpoints/kvlingo-seed44.pt`, `kvlingo-three-seed-arc-v001.json`, and `kvlingo-completion-v001/receipt.json`. All copied source hashes, all three per-seed checks, and independent aggregate/bootstrap recomputation passed. Final reports and figures are complete. No collector remains active.

## HeteroFold — `ubuntu@68.209.73.165`

- `jobs/heterofold-paper-v002`: completed native controls, calibration, and all 400 FP32 reference quality cases; successful exit at 01:52 UTC. Former supervisor 28169.
- Training source: `src-v006/heterofold.py`; quality source: `benchmark-v003`.
- Frozen specification: `specs/heterofold-paper-v002.json`.
- Compatible committed captures live in `runs/heterofold-paper-v001/captures`; the first run was interrupted to fix storage inflation. `metadata.pt` is each capture's commit marker.
- Current outputs: `runs/heterofold-paper-v002`. Recolor progress is in `heterofold-progress.pt`; joint optimizer/cursor progress is in `calibration-progress.pt`; selected deployable maps are in `heterofold-folded.pt` and have a hash-verified local copy under `checkpoints/`.
- CPU compaction receipt: `capture-compaction-v001.json` after completion. It preserves logical tensor values and identities.
- Isolated FA2 build: `runtime-fa2`, `setup-fa2-status.json`, `setup-fa2-manifest.json`, and `setup-fa2.log`.
- Original timing queue `queues/heterofold-fa2-latency-v001.json` dispatched once and failed before measurement because ANSI styling hid the topology header. Failure receipts are preserved. Corrected source `latency-v002`, spec `specs/heterofold-fa2-latency-v002.json`, job `jobs/heterofold-fa2-latency-v002` (supervisor 36537) completed successfully. Final timing output: `runs/heterofold-fa2-latency-v002/table4-latency.json`.
- BF16 quality completed successfully at 03:08 UTC; former supervisor **36977**, child pipeline **36986**, job `jobs/heterofold-bf16-quality-v001`. Both GPU leases were released and both GPUs reported 0 MiB used afterward. Immutable source: `quality-bf16-v001`; specification: `specs/heterofold-bf16-quality-v001.json`; output: `runs/heterofold-bf16-quality-v001`. All 400 LongBench cases used the same folded checkpoint, SDPA, and seed 17, with `--map-runtime receiver-bf16`. Reports, raw predictions, pipeline/exit receipts, and local verification are saved locally. No additional HeteroFold jobs remain.

## Inspect and reproduce

Each GPU job writes `launched.json`, `job.log`, and `exit.json`; an admission failure writes `launch-error.json`. Pipeline phase state is `runs/<pipeline-name>/pipeline.json`. A queue's `phase` and `last_inspection` explain what it is waiting for. A failed prerequisite stops dependent work.

GPU admission always uses `/tmp/onetriangle-gpu-N.lock` and checks current processes, memory, and H100 identity. A new launch needs a new job directory because launch claims are exclusive. Inspect the previous exit/failure and repair the cause before resuming with the same compatible training output. Never remove another process's GPU lock or stop an unrelated process. If deliberately stopping one of these jobs, verify the recorded supervisor's current command before sending SIGTERM; its wrapper terminates only its owned child process group.

The dependency runners are one-shot processes with deadlines. They are not recurring task monitors and do not automatically repair failures. Queue state prevents duplicate dispatch; a state already marked launching/running must be reconciled with the recorded process before any recovery.
