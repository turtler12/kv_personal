# Brief — fine-tune the small model vs KV-cache transfer (handoff to a dedicated session)

You own ONE direction: show, honestly and convincingly, whether / where task-specific KV-cache transfer (Qwen3-1.7B
prefills the context → learned linear map → Qwen3-8B decodes) beats the strongest reasonable fine-tuned Qwen3-1.7B (and
Qwen3-4B native) on **quality AND latency**, for **DevEval (code) first, then QMSum (summarization)**. The other session
keeps the "why do generic maps fail on long outputs" diagnostic (`reports/1015_why_long_output.md`, tools/why_long_*) —
don't touch those files or the pod dir `/root/why_long/`.

## Read first
1. `instructions/1015_finetune_vs_transfer.md` — the plan **including §11 design-review amendments** (they win).
2. `scratchpads/1015_ft_state.md` — exact current state written by the agent that built and ran it so far (job ids,
   what's done / running / queued / not queued, commands to continue, gotchas). If missing, reconstruct from the pod
   queue `/root/ft1015/q` and the commits below.
3. `scratchpads/1015_canonical_finetune_baseline.md` — recipe research (why the old LoRA baseline was weak, standard SFT
   practice, hosted-service defaults, pitfalls).
4. CLAUDE.md (hard rules: one knob at a time, paired clustered CIs, ties are ties, GPU smoke for new code paths,
   **limit /workspace traffic**, never `pgrep -f`/`pkill -f` patterns inside an ssh command line).

## User decisions (binding)
- **DevEval only until its section of `reports/1015_finetune_vs_transfer.md` is committed; then QMSum.** No QMSum work
  of any kind before that.
- Thinking-on benchmarks are out of scope for this comparison (no gold reasoning).
- The fine-tuning baseline must be one a skeptical reviewer accepts as strong (no strawman); the user wants to show
  transfer is better where it is, and accept where it isn't.
- Arms the user asked for explicitly: fine-tuned 1.7B (gold), and **transfer trained on the gold answers through 8B**
  (T-gold; plus T-ce = CE on gold through the mapped cache).

## Arms (approved trimmed set; DevEval)
A 1.7B · 4B native (+ 4B fine-tuned, winner recipe, 1 seed) · B 8B · F1 full-FT CE on gold · F2 LoRA r64 on gold ·
F-KD full-FT CE + KL to 8B logits on 8B answers · F3 full-FT CE on rejection-filtered 8B answers (k=4, shortest passing;
184/454 train items have a passing sample) · T task KVLingo map (lr sweep {1e-4, 3e-4, 1e-3} by val KL; also report val
pass@1) · T-gold · T-ce · T-filt (T refit on F3's filtered set) · existing LoRA r3/r32 (H100, seed 0, 1 sample —
labelled). Headline contrasts: **T vs F-KD** (same teacher/loss family/items; only where the parameters live differs),
F1/F2 vs T-ce (CE on gold), F3 vs T-filt, T vs T-gold (target text). 3 training seeds for the headline arms (best of
F1/F-KD, and T); others 1 seed, labelled.

## Protocol
- Data: task-map splits (`kvt/taskdata.py`, `deveval-v1`): 454 train / 66 val items; eval 500 items / 76 repos
  (disjoint repos). Gold targets = reference bodies (520/520 pass extractor + harness).
- Selection: repo-grouped 4-fold CV over the 520 train+val items (k=4 samples per held-out item) for F1/F2/F-KD lr ×
  epoch; F3 reuses F1's choice; refit on train with the chosen config.
- Final eval: k=4 sampling seeds (1–4) per test item for EVERY arm, all fresh on H200 with the same code (A, B, 4B, T
  re-run too); score = per-item mean pass@1; paired, repo-clustered 95% CIs; **pre-registered non-inferiority margin
  ±.03** ("FT within margin and faster → FT wins"). Oracle row (best on eval) labelled.
- Latency: one engine for every arm (kvt.reason compiled static-cache decode): TTFT incl. map + cache move, decode
  ms/token vs cache length, total per item for the arm's own output length (median / p90), batch-16 throughput per GPU
  + resident memory; measured tok/s vs parameter-bandwidth ratio. Plot quality vs latency
  (`plots/1015_finetune_vs_transfer_deveval.png`), 4B on it.

## Where things are
- Code (branch lily): `kvt/sft_small.py` (completion-only SFT, full / LoRA / KD, targets gold / 8b_filt / 8b_s0,
  repo-CV), `kvt/reason.py` arm `A@sft:<name>` + `--seeds`, `kvt/reason_benches.py` `deveval_cv0..3`, task-map variants
  `trace_target` (model / gold / 8b_filt) + `trace_loss` (kl / ce) in runconfig/distill/reason_distill/task_stage2
  (hashed only when set), `tools/ft1015/` (worker.sh, jobs.py, score_deveval.sh, scorer_loop.sh, latency.py, report.py),
  configs `sweeps/1015_task_deveval_*.json`.
- Pod: 4×H200 `ssh -o ConnectTimeout=15 root@213.181.111.137 -p 12261 -i ~/.ssh/id_ed25519`; code /opt/kv_cache (sparse
  checkout; pull with `ssh -A … 'cd /opt/kv_cache && git pull -q --ff-only ssh://git@ssh.github.com:443/TrustAI-Inc/kv_cache.git lily'`
  after `eval "$(ssh-agent -s)"; ssh-add ~/.ssh/id_ed25519_github`); env `source /root/kvenv-gpu.sh` (shared 1013 store
  /workspace/lambda_OT/kvt); queue `/root/ft1015/q` (any.txt, done/, workers 0–3, scorer loop, toscore.txt); SFT
  checkpoints in /dev/shm/ft1015 (RAM disk; local /root has ~11 GB free); DevEval harness /root/deveval (+3 copies on
  /dev/shm), scoring with `KVT_DEVEVAL_ROOT=/root/deveval_work/logs_local`, ONE scorer per harness copy.
- GPU sharing: the "why" session uses at most GPU 2 for a short while (stage-1-base runs), then none. The fine-tune
  workers only take a GPU with no compute process.
- Status at handoff (~01:15 UTC 10-16): 17 / 62 queued DevEval jobs done (8B k=4 samples; F1 lr 5e-6 and 1e-5 × 4
  folds); T lr-sweep val evals running; remaining CV (F1 2e-5, F2 ×2, F-KD ×3, × 4 folds), T-gold / T-ce / T-filt,
  k=4 evals of A/B/T/4B, latency queued; refits, seeds, report NOT yet queued. ETA DevEval section ≈ 4–5 h.

## Existing reference numbers (H100 1013 runs / earlier, seed 0, 1 sample — to be superseded by the k=4 H200 re-runs)
DevEval pass@1: 1.7B .274 · 4B .356 · 8B .380 · task KVLingo map .306 · task HeteroFold .306 · LoRA r3/r32 .264/.260 ·
best generic map .224. QMSum key-fact recall: 1.7B .322 · 4B .380 · 8B .395 · task KVLingo .344 · LoRA .343/.346 ·
best generic .312.

## Deliverable
`reports/1015_finetune_vs_transfer.md` (method incl. pre-registered margin before results; tables with paired CIs vs
1.7B, vs the best FT, vs 4B; latency table; the quality-vs-latency plot; selection details incl. CV curves and seed
spread; verdict per benchmark; honest caveats), DevEval section committed first, then QMSum. Message the user when the
DevEval section lands.
