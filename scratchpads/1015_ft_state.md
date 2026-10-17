# 1015 fine-tune vs transfer — state + how to continue (2026-10-16 ~01:20 UTC)

Plan: `instructions/1015_finetune_vs_transfer.md` (§11 amendments win). Report skeleton (method section written, DevEval
results pending, uncommitted): `reports/1015_finetune_vs_transfer.md`. DevEval ONLY until its section is committed.

## Code (all committed on lily, pulled on the pod /opt/kv_cache)
| what | file | commit |
|---|---|---|
| SFT of the small model (full / LoRA r64 / KD, gold / 8b_filt / 8b_s0 targets, repo-CV folds, per-epoch bf16 checkpoints in `$KVT_SFT_ROOT`=/dev/shm/ft1015, `sft.json` digest) | `kvt/sft_small.py` | 0c7b31d, c7930ec |
| eval arm `A@sft:<name>-ep<e>` (results keyed by `sft_digest`), `kvt.reason --seeds 1 2 3 4` (models loaded once) | `kvt/reason.py` | 0c7b31d |
| CV benches `deveval_cv0..3` (held-out folds of the 520-item train+val pool) | `kvt/reason_benches.py` | 0c7b31d |
| T variants: `DistillStage.trace_target` (model\|gold\|8b_filt), `trace_loss` (kl\|ce), hashed only when set; `TraceCEObjective`, `TraceCE` | `kvt/runconfig.py`, `kvt/distill.py`, `kvt/reason_distill.py`, `kvt/task_stage2.py` | 0c7b31d |
| CPU tests (27 pass on pod with test_reason_sft_task + test_task_stage2) | `tests/kvt/test_sft1015.py` | |
| queue worker (one per GPU; takes a job only on a GPU with NO compute process), relaunch helper | `tools/ft1015/worker.sh`, `relaunch_workers.sh` | f9b8b57 |
| scorer loop (claims lines of `/root/ft1015/q/toscore.txt` under flock; one loop per harness copy) + serialized scorer | `tools/ft1015/scorer_loop.sh`, `score_deveval.sh` | d380a15 |
| latency (TTFT per item, batch-1 ms/token grid, batch-16 throughput) | `tools/ft1015/latency.py` | c7930ec (smoke OK) |
| analysis: `cv`, `tables` (k-sample paired cluster CIs, NI ±.03, gap closed, latency, plot), `files` | `tools/ft1015/report.py` | e1bfe10, d35c232 |
| queue-line generator: `cv-deveval`, `refit`, `t` (writes sweeps/1015_task_<bench>_<name>.json) | `tools/ft1015/jobs.py` | 4590772 |
| T configs | `sweeps/1015_task_deveval_{lr1e-4,lr1e-3,gold,ce,filt}.json` = rc-f481b3943fb4, rc-da6d61949738, rc-b1970d8a8f03, rc-80c9f05e79b3, rc-ef9fc0696610 | 6c467af, 328f7d6 |

## Validations done
- Gold DevEval targets (fenced signature+docstring+reference body): 520/520 through the extractor (AST equal) and 520/520
  Pass in the harness. 2 docstrings contained a bare ``` line -> dropped in the target.
- SFT smoke: lr=0 full-FT checkpoint generates token-identical texts to native A (seeds 1, 2) -> save/load exact. LoRA and
  KD paths run. Full FT on 390 DevEval items x 3 epochs ~ 4 min; a CV job (fit + 3 ckpts x 130 items x 4 seeds) ~16 min.
- T smoke (gold/ce, gold/kl, model/ce on 4 items): losses decrease; CE metric ok.
- Harness copies `/dev/shm/deveval_c{1,2,3}` (cp -a of /root/deveval; /dev/shm is NOEXEC so every *.so is symlinked to
  /root/deveval's): 500/500 identical scores vs the original on an eval file, 519/520 on the gold pool (imapclient
  `_consume_until_tagged_response` flaked once, passes by hand). Copies share work dir /dev/shm/deveval_work (pass_k
  RESUMES from logs of the same tag -> delete it before any re-validation).

## Data built
- 8B k=4 samples (seeds 1-4, 1024 + retry 4096) on deveval_task_train/val: done + scored (8B pass ~32% train, ~15% val).
- Target files `$KVT_ROOT/reason/deveval_task_{train,val}/targets/{gold,8b_filt}.jsonl`; 8b_filt yield: train 184/454
  passing (270 shortest-finished fallbacks), val 12/66.

## Results so far
F1 (full FT, gold) CV, pooled pass@1 over held-out folds x 4 seeds (fold 3 of lr5e-6 not yet scored):
lr5e-6: ep1 .200, ep2 .210, ep3 .205 (per fold .17/.26/.17-.19). Others pending. Reference to compute: cvA_f* (native A on
the folds, queued) and the 8B samples on the same items (already scored; seeds 1-4).
T lr sweep (val trace KL at the early-stopping best): lr1e-3 .0677 (stopped step 75); lr1e-4 .0667 at step 140 (run
finished fitting; eval running); lr3e-4 = the 1013 map rc-90962817986b (read `distill_es_curve` from its mapper metadata).

## Queue (/root/ft1015/q; only writer = this session; never reuse a job id; check done/ + run/ markers)
- done: dv8b_* (8), dv_f1_lr5e-06_f*, dv_f1_lr1e-05_f*, lat_smoke
- running: t_deveval_gold, t_deveval_lr1e-3, t_deveval_lr1e-4 (fit + k=4 test eval each)
- queued in order: tval_{f481b3943fb4,da6d61949738,90962817986b} (T val pass@1, 66 x 4), cvA_f0..3, t_deveval_ce,
  lat_deveval (native 1.7B/4B/8B + transfer rc-9096 on the 500 eval items), t_deveval_filt, dv_f1_lr2e-05_f*, dv_f2_*
  (8), dv_fkd_* (12), dv_ABT_s1..4 (A, B, T at seeds 1-4), dv_4B_s1..4.
- workers: `bash /opt/kv_cache/tools/ft1015/worker.sh <G>` x4 (gate: GPU with no compute process; GPU 2 = why diagnostic).
  scorer loops: 4 (HARNESS=/root/deveval + 3 copies). Logs: /root/ft1015/logs/<job id>.log, worker<G>.log, scorer.log.

## NOT yet queued (next steps)
1. After CV is scored: `python tools/ft1015/report.py cv --family dv_f1 --lrs 5e-06 1e-05 2e-05` (also dv_f2 with
   `--lrs 0.0001 0.0003`, dv_fkd) -> selected (lr, epoch) per family = max pooled CV score.
2. Refits (`python tools/ft1015/jobs.py refit --bench deveval --family dv_f1 --target gold --mode full --lr <lr>
   --epochs 1 2 3 --seeds 0 1 2`, KD: `--family dv_fkd --target 8b_s0 --extra --kd`; F2: `--mode lora`; F3: `--family dv_f3
   --target 8b_filt` at F1's lr; oracle: seed-0 refits of EVERY lr of F1 and F-KD, all 3 epochs evaluated; 4B FT:
   `--base 4B` winner recipe seed 0) -> append to any.txt (they announce themselves to toscore.txt).
   NB refit evals all listed epochs on the 500 test items with seeds 1-4; keep checkpoints until done, then copy only the
   selected final models to /workspace/lambda_OT/kvt/sft1015/ once.
3. T: select lr by val KL (es best); report val pass@1 (tval_* jobs) next to it. Then 2 extra seeds of the selected lr
   (`jobs.py t --variants '[{"name":"s1","lr":...,"seed":1},{"name":"s2",...,"seed":2}]'`; generate ON THE POD, scp the
   JSON back, commit, delete on pod, pull). If the selected lr != 3e-4, refit T-gold / T-ce / T-filt at it.
4. Latency: lat_deveval queued. TTFT of F/LoRA arms = native:1.7B; 4B = native:4B; T* = transfer kind.
5. `report.py tables spec.json --md ... --plot plots/1015_finetune_vs_transfer_deveval.png` with a spec listing arms
   (fits = arm labels per pair; LoRA r3/r32 = seed 0 only, H100, labelled), ni_pairs [[F-KD,T],[F1,T-ce],[F2,T-ce],
   [F3,T-filt]], then write + commit the DevEval section, message the coordinator, then QMSum.

## Gotchas
- Scoring is the bottleneck (items of one repo run sequentially; CV folds have 4-11 repos): ~20 min per CV job per
  harness -> 4 loops. One scorer per harness copy (flock), never two on the same Source_Code.
- `KVT_DEVEVAL_ROOT=/root/deveval_work/logs_local` (local; set in score_deveval.sh). Never poll /workspace in loops; never
  `pgrep -f`/`pkill -f` inside an ssh command line (script files only). /root has ~8 GB free; checkpoints on /dev/shm.
- Another agent's queue (/root/dcq/ov/worker.sh) and the why diagnostic (/root/why_long) also run on this pod.
- The k=4 protocol = sampling seeds 1-4 for every arm (seed-0 rows of A/B/T are the old H100/H200 single samples; not
  mixed in).

## Update 2026-10-16 ~04:50 UTC (pod being replaced; FREEZE on the old pod)
- Decisions (coordinator): F2 CV dropped (F2 reported from eval refits only, "best on eval (oracle)"); CV k = 2 (seeds 1-2;
  selection only); eval scoring order = seeds 1-2 of epochs 2-3, then epoch 1, then seeds 3-4 (scorer_loop.sh 0dec5dd,
  committed, NOT yet pulled on the pod); latency parked (GPUs throttled); 4B parked (/root/ft1015/q/parked.txt).
- T lr selected = 3e-4 (val KL .0635 vs 1e-4 .0654 at cap, 1e-3 .0677); T seeds 1/2 = rc-9ff36148914d / rc-ce2610f0279e
  (queued). T val pass@1 jobs tval_* queued.
- Done on the old pod: dv8b_* (8B k=4 train/val, scored), F1 CV lr5e-6 + lr1e-5 (generated; lr5e-6 folds 0-2 scored
  .200/.210/.205 by epoch over 3 folds), T lr1e-4 / lr1e-3 / T-gold fits + k=4 eval generation (partly scored), dv_ABT_s1..4
  (A/B/T k=4 generated; scoring in progress), F-KD refits lr5e-6/1e-5/2e-5 running at the freeze.
- Incidents: /root disk filled by a completion's recursive /tmp/tmpXXXX/subfolder (watchdog tools/ft1015/tmp_watchdog.sh);
  score_deveval.sh was truncated 03:17-03:42 (fixed; failed units re-queued); scoring CPU-capped ~8k completions/h.

## Restore checklist (new pod)
Persisting already (on /workspace, written by kvt.reason / scorers): every result .jsonl + .scores.jsonl under
$KVT_ROOT/reason/{deveval,deveval_cv*,deveval_task_*}/, target files (deveval_task_*/targets/{gold,8b_filt}.jsonl), mapper
store (T variants, under $KVT_MAPPER_ROOT/1.7B-to-8B), run-config registry.
Lost unless copied (local / RAM): (1) /root/ft1015/q/{any.txt,parked.txt,toscore.txt,scored.txt,claimed.txt,done/,
run/,relaunch.log} + /root/ft1015/logs (small, < 50 MB); (2) /dev/shm/ft1015/<name>-ep*/ SFT checkpoints (3.4 GB each,
model.safetensors + sft.json; the sft.json records alone are needed so A@sft results keep their digest -- copy every
sft.json, and the model.safetensors only of checkpoints still to be evaluated or selected); (3) harness copies
/dev/shm/deveval_c* (do NOT copy: rebuild with tools/ft1015/make_harness_copy.sh from /root/deveval, then validate).
On the new pod: setup_pod.sh (models incl. 1.7B/4B/8B in /dev/shm), DevEval harness (tools/deveval_harness.sh ->
/root/deveval, /root/deveval-venv; constraints from $HF_HOME/kvt-raw/deveval), copy back queue state, KVT_SFT_ROOT
records, pull lily, relaunch workers (tools/ft1015/worker.sh <G>) + tmp watchdog + scorer loops
(tools/ft1015/restart_scorers.sh <harnesses>). Jobs that were running at the freeze (run/ markers) must be re-run
under NEW ids (their outputs may be partial: kvt.reason resumes appends per item; sft_small refuses existing
checkpoint dirs -> new --out names).

## NEW POD (2026-10-16 05:00 UTC): root@103.196.86.10 -p 25129 (2x H200, 192 cores); old pod retired
- Env /root/kvenv-gpu.sh (+ KVT_SFT_ROOT=/root/sftroot/ft1015, KVT_DEVEVAL_SCORER_VERSION=deveval-score-v1-pod2).
  ALL 1015 DevEval scores are re-scored on this pod under v1-pod2 (old-pod scores were biased low by CPU load: T lr1e-4
  s2 140 -> 149 passes). Old v1 rows stay on disk, unread.
- Harness: /root/deveval restored from backup, 1,021 Source_Code files differing from the pinned HF tarball restored to
  pristine (leftover completions); validated: gold pool 520/520, eval check 112/112 identical. Copies /root/deveval_c1..c3
  (plain cp -a on /, exec ok) validated identical under load (TimeOut 2-3/500). Scorer loops: 4 (one per harness).
- Queue: interrupted F-KD refits re-queued as dv_fkd_lr*_s0r; F2 CV + duplicate t_deveval_seed1/2 parked; CV at k=2
  (--seeds 1 2) moved to the END with cvA / tval (run only if time). Checkpoints in /root/sftroot/ft1015.
- F1-aug (round-1 decision 1): kvt/deveval_aug.py; gate (a) 520/520 official prompts regenerated exactly; gate (b)
  3,632 synthetic items (32 train repos, round robin, max 231/repo; 9,388 candidates, 271 too long, 5 extractor fails
  dropped) all pass the extractor check; file /root/ft1015/aug/deveval_aug_v1.jsonl. Gate (c) GPU smoke queued
  (aug_smoke). F1-aug run: after F1's oracle lr is known (spec labels "F1-aug lr? ep*" -> fill in).
- report.py: oracle row per family, TimeOut per arm, H1 / H3 strata (spec tools/ft1015/spec_deveval_eval.json).

## 2026-10-16 ~09:00 UTC: DevEval section committed (see git log: reports/1015_finetune_vs_transfer.md)
Oracle rows vs T: F-KD .259 (-.047), F1 .258 (-.048), F1-aug .260 (-.046); T .306, A .251, B .390. D1/D2 in report.
Pending DevEval: T s1 (rc-9ff36148914d), T-filt (rc-ef9fc0696610), F3 lr5e-6, k=4 follow-ups (fu_*), TimeOut re-test
(tools/ft1015/rescore_timeouts.py on every 1015 result file at low load), then regenerate tables with report.py and
update the section. CV / cvA / tval dropped. Next: QMSum (design in coordinator message: A/B/T k=4, F-KD lr1e-5 and F1
lr5e-6 on 1,280 train, epoch by val key-fact recall k=2, interaction test vs DevEval).
- Restore checklist addition: pip install rouge-score==0.1.2 (+ nltk) into /opt/kv-venv for tools/qmsum_score.py (ROUGE-L).

## 2026-10-16 ~11:25 UTC: BOTH sections final (commit 3700b41a)
- DevEval (k=4 after TimeOut re-test): A .251, B .391, T .307; FT oracles F-KD .259 / F1 .256 / F1-aug .254 / F3 .267
  (k=2) -> all transfer better (CIs < 0); paired F1 vs T-ce -.029 [-.053, -.004]; F3 vs T-filt -.045.
- QMSum (k=4): A .329, B .394, T .332, F-KD ep1 (val-selected) .350 (+.019 vs T [+.000, +.039]), F1 ep3 .302.
  Interaction Δ_DevEval − Δ_QMSum = +.066 [+.031, +.100] -> SUPPORTED. QMSum D1: T KL .559 vs F-KD .653 (1.17x;
  DevEval 2.9x). Span diagnostic (238 specific queries, relevant turns only): B−A +.048, T−A −.024, GC −51% -> (b).
- Selected models copied once (single writer) to /workspace/lambda_OT/kvt/sft1015/ (+ all_sft_records.tar).
- Pod GPUs idle; workers / scorer loops / judge loop / tmp watchdog still running on 103.196.86.10:25129.
- Not done: latency, 4B, repo-CV, F2, extra T seed, forgetting check.

## 2026-10-16 ~16:30 UTC: standardised FT recipes + plot (builder session; coordinator amendments)
Plan (coordinator, amended): DevEval repo-CV (4 folds over the 520 pool, k = 1 seed 1, lr {5e-6,1e-5,2e-5} x ep {1,2,3},
argmax pooled pass@1, ties -> lower lr then earlier epoch) for F1 (gold CE) and F-KD = **fkdf** (CE + KL(8B) on the 8B's
FINISHED responses only: `sft_small train --kd --finished-only`; DevEval 442/454 train, folds filtered the same way;
QMSum 1280/1280). Final FT ids = the map's train ids minus unfinished 8B responses (verified: F1/QMSum records == map ids).
- Code: 247b023 (--finished-only, jobs.py cv-deveval --lrs/--seeds/--id-prefix/--native), 8fb49cc / 4e17584 (8b_think
  targets with gen_ids, thinking-on prompts, chunked CE/KL > 4,096 rows, teacher memo of HIDDEN states, eval-loss
  --trace-tokens; kvt.reason KVT_REASON_SAVE_IDS=1), 5de51e4 (plot: A + FT bars replace LoRA, reason_ci kind "ft" / cfg
  "sft:<name>"), a72393e (plot validator, report.py val thinking-on + strict ties). GPU check: old vs new code, lr 0,
  DevEval fold-0 24 items KD: CE/KL identical to 6 decimals every step, grad norm within 0.1%; chunked (128 rows) same.
  Memory: longbench2 longest item 31.8k prompt + 8,192 answer with KD: peak 107.7 GB.
- Queue: CV jobs cv1_dv_{fkdf,f1}_lr*_f* + cv1_cvA_f* in any.txt (F1 lr5e-6 / 1e-5 CV generations reused, seed 1).
  Pod helper scripts in /root/ft1015/scripts (qprepend.sh / qfront.sh edit any.txt under claim.lock). Builder 2 appends
  bcb_* / math_* jobs to the same any.txt (under claim.lock); its pilots go to the front.
- **INCIDENT (scoring):** /root/deveval_work/score on this pod held 3,044 pass_k logs restored from the OLD loaded pod;
  run_pass_k resumes from a log with the same tag (path+repo+completions, no scorer version) -> 1,792 (file, repo) units
  "re-scored" under v1-pod2 were old-pod results (incl. plot seed-0 files, A/B/T eval files, F1 CV, 8B task samples).
  Fix: tag now includes the scorer version (07a87c6 + CPU test); old logs archived; user decision: ONE clean rescore
  under **deveval-score-v2-clean** (kvenv-gpu.sh switched 16:23 UTC; fresh /root/deveval_work/{score,rescore}; old
  scorer queue state archived as *.v1pod2.<ts>.txt; 4 loops x 12 workers fixed; TimeOut re-test applied uniformly at the
  end). Now only CV lines are scored; every other DevEval file waits for the final clean pass. Report reads v2-clean only.

## BUILDER 2 (MATH-500 + BigCodeBench) -- state, 2026-10-16 ~17:00 UTC
- Code (side branch `b2-wip` until GPU smokes pass, then merged into lily): `kvt/gen_math500.py`, `kvt/gen_bcb.py`,
  `tools/math_verify_worker.py`, `tools/bcb_worker.py`, `tools/bcb_harness.sh`, `tests/kvt/test_b2_gen.py` (8 pass);
  registrations in kvt/taskdata.py, kvt/reason_benches.py, tools/gen_analyze.py, tools/reason_ci.py (cluster noun),
  kvt/task_configs.py (retry budget). Pre-registration: end of reports/1015_finetune_vs_transfer.md.
- Pod clone: /root/b2/kv_cache (my jobs `cd` there; PYTHONPATH=/root/b2/kv_cache). Envs: /root/b2/mvenv (math-verify
  0.8.0, latex2sympy2_extended 1.10.2), /root/bcb/venv (py3.10, BCB requirements-eval @ 09dd993f; built by
  tools/bcb_harness.sh, log /root/b2/harness.log). Score rows keyed by scorer version + env hash (never reused across envs).
- MATH task file built ($HF_HOME/kvt-raw/taskdata/math500-v1.json): train 7,398 (1,280 used) / val 100 stratified; 0 eval
  overlap, 2 dups. Gold: MATH-500 solution boxes vs answers 500/500; train/val gold 1,280/1,280 + 100/100.
- Queue (/root/ft1015/q/any.txt, append under flock claim.lock): math_pilot_s0 (A/B/Bq 50 items), math_probe
  (outputs /root/b2/out/math_probe_*.json).
- Next: BCB gold (3 runs) -> bcb_scorable.json -> splits -> bcb_pilot_s0; score pilots; [REPORT] go rule B-A >= .08.
- 17:40 UTC: BCB gold 1,126/1,140 (bcb_scorable.json frozen), splits built (eval 500/96 groups, val 62, train 564), gold
  targets 626/626 pass. PILOTS (seed 0, 50 items): MATH A .70 / B .76 / Bq 0; BCB A .40 / B .46 / Bq 0 -> B-A = .06 on
  both < .08 go rule -> both STOPPED pending coordinator. Pilot rows scored (native files under $KVT_ROOT/reason/
  {math500,bcb}/native/, scores in _scores/). Probe: /root/b2/out/math_probe_{1.7B,8B}.json (local).
- ~19:00 UTC: re-pilot at 4,096 / 16,384, n = 200 (jobs b2p2_math, b2p2_bcb): MATH A .680 B .840 (+.160 [.10,.22]);
  BCB A .320 B .515 (+.195 [.13,.25], 72 groups) -> BOTH GO. Protocol budget = 4,096 / 16,384 (modules updated).
  Waiting for the coordinator's step-3 confirmation (8B targets on task train+val -> T, F-KD, F1; k=4 eval).
- ~19:40 UTC: step-3 GO (coordinator). Queued FIFO: b2_chainT_{math500,bcb} (8B s0 targets train+val at 4096/16384 ->
  kvt learn T (rc-b4fb9b1d6e07 / rc-acb576d4a353, T4096) -> T eval 500 x seeds 0-4), b2_AB_{math500,bcb} (A, B 500 x
  seeds 0-4). FT (F-KD, F1) waits for builder 1's DevEval-CV lr + sft_small build_gold hook (it.answer) + jobs.py
  GEN/N_EVAL entries. Score with `python -m kvt.gen_{math500,bcb} score <files> --workers <=48` (pod clone).
- 19:55 UTC: CV picks (v2-clean, k=1): F1 lr1e-5 ep2 (.192), F-KD(fkdf) lr5e-6 ep3 (.198); A .171, 8B .296 (tables:
  /root/ft1015/cv_dv_{f1,fkdf}.json). DevEval k=4 (pre TimeOut re-test): A .252, B .391, T .307, F-KD-CV .259
  (dv_fkdf_lr5e-06_s0-ep3, 442 ids), F1-CV .249 (dv_f1_lr1e-05_s0-ep2) -> transfer better. Spec tools/ft1015/spec_deveval_v2.json.
- Clean pass driver /root/ft1015/scripts/clean_driver.sh (groups clean_g2..g4 appended to toscore.txt in order).
- QMSum retrain at CV lrs: q_fkdf_lr5e-06_s0, q_f1_lr1e-05_s0 (val k=2 via judge loop) -> then test k=4 + seed 0.
- Phase 4 (go given, <= 12 GPU-h): th8b_<bench> (8B seed 0, 4096+8192, gen_ids, LOCAL /root/ft1015/reason_local;
  copy to /workspace once at the end), th_fkdf_<bench>_lr5e-06_s0 (waits for its targets; val evals for zebralogic /
  quality / contractnli). ZebraLogic targets: train 300/465 finished (64.5%), val 36/52.

## BUILDER 3 (thinking-on "FT gold" big-model targets) -- 2026-10-16 ~22:00 UTC: DROPPED by user decision
- User decision: no purple bar on the six thinking-on benches (pink only). All OpenRouter generation stopped; no runner
  left on the pod; no target file published (no `bigqwen.jsonl` under $KVT_ROOT/reason); nothing trained.
- Code committed (lily): kvt/gold_traces.py, tools/ft1015/or_traces.py, tests/kvt/test_gold_traces.py (8 pass on pod).
- Rows kept on the pod, local: /root/b3/or/raw/<bench>.<slug>.jsonl (slugs: q38 = Qwen3.8-2.4T/Alibaba, q35 =
  Qwen3.5-397B/Alibaba, q235 = Qwen3-235B-thinking-2507/Venice, g3fA / g3fAh = Gemini 3 Flash reasoning field (summary
  -> failed raw check), g3fB = Gemini visible write-up (smoke 5/bench + partial full ZebraLogic phase 1, ~360 rows),
  g3fBh = 2 rows). Logs /root/b3/or/logs; clone /root/b3/kv_cache; local taskdata copy /root/b3/hf.
- Spend: $5.56 (raw-file ledger) + at most ~$0.5 from aborted 2.4T reasoning-budget / stream-abort tests (unlogged,
  unfinished). The key's total usage ($23.19) also includes the key's other users.
- Findings worth keeping: Qwen raw reasoning is exposed (reasoning_tokens ~= text tokens); Alibaba ignores max_tokens
  (2.4T ZebraLogic traces to 21k, 33% over the student budget); Gemini 3 Flash returns summaries / encrypted thoughts
  only; Gemini visible write-ups: ZebraLogic .19 correct/sample.
- 2026-10-16 ~23:00 UTC: v2-clean final (uniform TimeOut re-test 21:56-22:42, 8 workers, load 13.9 -> 12.5: 0/1,693
  passes, 1,503 Error) -> DevEval numbers unchanged. QMSum refits at CV lrs: F-KD lr5e-6 ep3 .358 (+.026 vs T, FT
  better), F1 lr1e-5 ep3 .308; interaction +.075 [+.040, +.111] SUPPORTED. D1 R: DevEval 3.08, QMSum 1.26.
- INCIDENT (git): builder 2's commit 21a7e2cc swept my uncommitted DevEval report edits from the shared working tree
  into its commit (before coordinator review). Rule: commit with explicit paths only (`git commit <paths>`), never -a.
- Stage-1 plot: render from HEAD with the G2n8 flags (mirror of V at /root/ft1015/plot/v2_g2n8); image goes to
  local plots/ + /workspace/lambda_OT/kvt/plots/ (previous kept as 1013_p1_accuracy_prev.png) after the auditor check.
- 2026-10-17 ~00:30 UTC: DONE (both benches). Headline T = trace-1024 maps (math rc-cdb7968ee8e1, bcb rc-3301dd41ada8);
  4,096 maps = side contrast (ties). MATH k=4: A .721 B .843 T .803 F-KD(ep3) .735 F1(ep1) .293; R 5.1x.
  BCB k=4: A .305 B .496 T .446 F-KD(ep2) .305 F1(ep3) .285; R 3.3x. Report section "MATH-500 and BigCodeBench
  (builder 2): results" (landed in commit 40973184 via the shared index). Tables: /root/b2/out/{math500,bcb}_main.md
  (tools/ft1015/report.py tables tools/b2_spec_*.json). Scorer env spec: /workspace/lambda_OT/kvt/bcb_env/.
  /dev/shm captures removed. Nothing of mine queued.
- INCIDENT (disk, 2026-10-16 ~23:45 UTC): pod / 100% full (sftroot 214 GB); th_fkdf_quality died on ENOSPC saving a checkpoint.
  Deleted model.safetensors ONLY (every sft.json kept) of 45 evaluated, scored, unselected checkpoints (141 GB, ~3.2 GB each):
    bcb_f1_lr1e-05_s0-ep1 bcb_f1_lr1e-05_s0-ep2 bcb_fkd_lr5e-06_s0-ep1 bcb_fkd_lr5e-06_s0-ep3 dv_f1_lr1e-05_s0-ep1 
  dv_f1_lr1e-05_s0-ep3 dv_f1_lr2e-05_s0-ep1 dv_f1_lr2e-05_s0-ep2 dv_f1_lr2e-05_s0-ep3 dv_f1_lr5e-06_s0-ep1 
  dv_f1_lr5e-06_s0-ep2 dv_f1_lr5e-06_s0-ep3 dv_f1aug_lr1e-05_s0-ep1 dv_f1aug_lr1e-05_s0-ep2 dv_f1aug_lr1e-05_s0-ep3 
  dv_f3_lr5e-06_s0-ep1 dv_f3_lr5e-06_s0-ep2 dv_f3_lr5e-06_s0-ep3 dv_fkd_lr1e-05_s0r-ep1 dv_fkd_lr1e-05_s0r-ep2 
  dv_fkd_lr1e-05_s0r-ep3 dv_fkd_lr2e-05_s0r-ep1 dv_fkd_lr2e-05_s0r-ep2 dv_fkd_lr2e-05_s0r-ep3 dv_fkd_lr5e-06_s0r-ep1 
  dv_fkd_lr5e-06_s0r-ep2 dv_fkd_lr5e-06_s0r-ep3 dv_fkdf_lr5e-06_s0-ep1 dv_fkdf_lr5e-06_s0-ep2 math_f1_lr1e-05_s0-ep2 
  math_f1_lr1e-05_s0-ep3 math_fkd_lr5e-06_s0-ep1 math_fkd_lr5e-06_s0-ep2 q_f1_lr1e-05_s0-ep1 q_f1_lr1e-05_s0-ep2 
  q_f1_lr5e-06_s0-ep1 q_f1_lr5e-06_s0-ep2 q_f1_lr5e-06_s0-ep3 q_fkd_lr1e-05_s0-ep1 q_fkd_lr1e-05_s0-ep2 
  q_fkd_lr1e-05_s0-ep3 q_fkdf_lr5e-06_s0-ep1 q_fkdf_lr5e-06_s0-ep2 th_fkdf_quality_lr5e-06_s0-ep1 
  th_fkdf_quality_lr5e-06_s0-ep2 
  Kept weights: the 8 selected (dv_fkdf_lr5e-06_s0-ep3, dv_f1_lr1e-05_s0-ep2, q_fkdf_lr5e-06_s0-ep3, q_f1_lr1e-05_s0-ep3,
  math_fkd_lr5e-06_s0-ep3, math_f1_lr1e-05_s0-ep1, bcb_fkd_lr5e-06_s0-ep2, bcb_f1_lr1e-05_s0-ep3) + every th_fkdf_* epoch pending selection.

## 2026-10-17 ~02:05 UTC: FINAL (builder 1) — ready for shutdown
- Done: DevEval repo-CV picks (F1 lr1e-5 ep2, F-KD finished-only lr5e-6 ep3), v2-clean clean scoring + uniform TimeOut
  re-test, QMSum refits at the CV lrs (F-KD ep3, F1 ep3), thinking-on F-KD on 6 benches (val k=2: ZL ep3, QuALITY ep3,
  CNLI ep2; E* = 3 for BAMBOO / LongHealth / LongBench v2), R mechanism test (rho .44, p .10), report sections committed
  (3e0aec37, df766967), plot stages 1-3 (final render from df766967 with the G2n8 + G2n8-sup1k flags; sha256 b4291d9c;
  local plots/ + /workspace/lambda_OT/kvt/plots/, previous as _prev).
- Selected checkpoints (model + sft.json, sha256-verified copies) in /workspace/lambda_OT/kvt/sft1015/: dv_fkdf_lr5e-06_s0-ep3,
  dv_f1_lr1e-05_s0-ep2, q_fkdf_lr5e-06_s0-ep3, q_f1_lr1e-05_s0-ep3, math_fkd_lr5e-06_s0-ep3, math_f1_lr1e-05_s0-ep1,
  bcb_fkd_lr5e-06_s0-ep2, bcb_f1_lr1e-05_s0-ep3, th_fkdf_{zebralogic,quality}_lr5e-06_s0b-ep3,
  th_fkdf_contractnli_lr5e-06_s0b-ep2, th_fkdf_{longhealth,bamboo}_lr5e-06_s0-ep3, th_fkdf_longbench2_lr5e-06_s0b-ep3.
- Backup dir /workspace/lambda_OT/kvt/ft1015_backup/2026-10-17/ (all sha256-verified): sft_records (176 sft.json),
  ft1015_state (/root/ft1015: queue, logs, scripts, tables / json, plot renders; minus code copies + v2 mirrors),
  reason_local (8B thinking-on targets incl. gen_ids; also copied file-by-file into reason/<b>_task_*/), deveval_work_logs
  (pass_k logs v2-clean + archives), b2_local, b2_mvenv, bcb_venv (env hashes), bcb_harness, b3_local (minus its git clone),
  pod_env (kvenv-gpu.sh incl. v2-clean key).
- Resume: pod restore = setup_pod.sh + DevEval harness (tools/deveval_harness.sh; validate) + untar ft1015_state into /,
  sft records into /root/sftroot/ft1015, selected weights from sft1015/; scorer key deveval-score-v2-clean; the v2 mirrors
  are re-copied from /workspace/lambda_OT/kvt/v2_sup1k (read-only).
