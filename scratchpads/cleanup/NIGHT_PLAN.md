# Night of 2026-10-20: plan (user goal: clean code + blazing-fast KVLingo training and evals; ≥10 speedup iterations; document in docs/SPEEDUPS.md)

1. Finish refactor-to-SPEC (workflow w7juh4j13: pipeline, migrate, guards, critic #4), then commit.
2. Fix critic #4 blockers, then phase-3 integration: fit.py / steps / CLI. CPU e2e gate on tiny models (answers → fit → eval → score → plot, kill/resume).
3. Speedup loop (≥10 rounds). Each round:
   a. Two to three read-only scouts find the biggest remaining wins in stage 1, stage 2, evals/generation and caching. They use the latest timings.
   b. One to three implementers, with disjoint files, each add a CPU equivalence test (float tolerance).
   c. Benchmark on the H200 (Qwen 1.7B→8B real recipe: stage-1 docs/s, stage-2 s/step, held-out check time, answer tokens/s, eval items/s). The 4090 is used until the H200 is up.
   d. Append the measured before/after to docs/SPEEDUPS.md and commit.
4. Caching of repeated work: answer sets, natives, stage-1 moments (ν-free), held-out teacher logits, source prefill caches, eval prefix caches, tokenization counts. Each is content-keyed and on durable storage where it is worth it.
5. Final: docs (README/RUN/CONFIGS/EXTEND), push lily after the gate passes, report.

User additions:
- All implementation and refactor agents use the H200 dev pod through scratchpads/cleanup/podtest.sh (see AGENT_BRIEF).
- Every 3 speedup rounds, run a clean/refactor round (dedupe, delete dead code, simplify, critic). Speedup rounds: 1-3, then clean A, then 4-6, then clean B, then 7-9, then clean C, then 10+, then a final clean.

## Morning deliverable (user, 2026-10-20 ~01:40): READY but NOT started
- Legacy results stay readable and plottable, clearly marked LEGACY (labels in plots and tables). New train+eval runs will likely replace them.
- Ready-to-run pipeline configs, each passing `kvt run --plan` (DAG printed, costs shown), NOT launched until the user approves:
  1. `configs/pipelines/ladder-qwen1.7b.toml`: generic kvlingo maps, 1.7B → 4B / 8B / 14B / 32B, plus evals.
  2. `configs/pipelines/mistral.toml`: Ministral-3B → Mistral-Medium-128B, generic + evals.
  3. `configs/pipelines/glm.toml`: GLM-4.7-Flash → GLM-5.3, generic + evals (multi-GPU layout; allow_paid only for what is needed).
  4. `configs/pipelines/qwen8b-task.toml`: Qwen 1.7B → 8B task-specific maps + LoRA/FT controls (optional; same machinery).
- Per pipeline: GPU requirements (which pod), estimated time per stage from the measured perf numbers, and the exact command. Write it in docs/RUN.md and a morning summary.
