# 1018 non-Qwen generic map — live state (ERNIE-4.5 0.3B → 21B-A3B, G2n8-sup1k recipe)

Report: `reports/1018_nonqwen_generic.md`. Recipe: `sweeps/1017_receiver_sup1k.json` (rc-8660e1807241), unchanged;
only the pair changes (`--prefill ernie-0.3B --decode ernie-21B`).

## Pod
`ssh -o ConnectTimeout=15 root@213.181.111.129 -p 19659 -i ~/.ssh/id_ed25519` (4×H200). Local helper:
`.rs1018/pod.sh` (`pod.sh 'cmd'` or `pod.sh <<'EOF' ... EOF`). Helper scripts mirrored in `.rs1018/` (untracked).
- Env: `source /root/e18_env.sh` (= /root/rs_env.sh inputs + outputs under /root/e18: reason, cache, mappers,
  runconfigs, runs, plots, policy_cont; KVT_TEACHER_STORE=off).
- Weights: /root/hf-ernie (local disk, 42 GB), symlinked into $HF_HUB_CACHE=/dev/shm/hf-hub.
  ERNIE-4.5-0.3B-PT b565cf6caebdb7a1eadf00100857b1ed5e044f12; ERNIE-4.5-21B-A3B-PT
  87db95487941cb39592ee0abca3b9155a6d19c5c. Re-download: `bash /root/rs1018/dl_ernie.sh` (2 streams).
- sentencepiece 0.2.2 + protobuf 7.36.2 installed in /opt/kv-venv (tsinghua mirror; the ERNIE tokenizer needs them).
- Queue: /root/e18/q/gpu<G>.txt (`name<TAB>cmd`), workers `setsid nohup bash /root/e18/worker.sh <G> &`; a worker
  starts a job only when the other builder's /root/rs/q/gpu<G>.txt is empty AND GPU <G> has no compute process.
  Logs /root/e18/logs/<name>.log; STOP: touch /root/e18/q/STOP<G>.

## Status
- 05:00 UTC M0: freed the 5 Qwen capture-store entries (342 GB; /root/rs1018/m0_freed.log); /dev/shm 93% → 25%.
  ERNIE downloaded. Qwen weights kept (other builder's think evals still running).
- 05:10 M2 base docs: all 240 generic-mix pool docs reach 32,768 ERNIE tokens (ERNIE/Qwen token ratio median 1.06),
  so the base doc set is unchanged (no shortfall).
- Code (CPU, 3 sub-builders): arch (RoPE interleaved, KV-head mismatch 2→4, registry), chat/data (kvt/chat.py,
  stage-2 prompts, policy answers, QuALITY), kvt.reason (chat + ring decode + memory tables).
- 05:42 7-step smoke ERNIE: all pass except step 5 (ring vs HF generate) = bf16 near-ties only (margin <= .125 logit;
  .rs1018/diag5.py); CPU fp32 exact. 05:50 gen_ernie21B (1,380 answers, MoE eager, ~0.8 s/step at 64 slots, ~3 h).
  06:02 captures warm (0.3B 86 s, 21B 519 s; 31 GB in /dev/shm/kvt-cap). 06:05 stage-1 base (scratch learn stopped at
  stage 2, /root/e18/base1.sh): held-out NRMSE .4275; base cache copied to /root/e18/mappers/<pair>/_base_cache.
  ERNIE prompts: 20 / 1,380 over 8,192 ERNIE tokens (max 10,317), kept.
- 06:20 RE-PLAN (user): primary = Ministral-3-3B -> Mistral-Medium-3.5-128B; ERNIE = POC on GPU0 only (queue gpu0:
  gen -> fit_ernie -> QuALITY-off smoke -> natives -> map); Ling dropped. Mistral downloads: /root/rs1018/dl_mistral.sh
  (3B -> /root/hf-mistral, 128B FP8 model-*.safetensors -> /dev/shm/hf-mistral; 2 streams).
  Code: kvt/mistral3.py (4.57 Ministral3 + FP8-dequant loader + device_map), multi-GPU receiver (capture / distill /
  arm / reason), chat family mistral3 = the receiver's template, reasoning_effort none, for every arm.
- 06:40 Mistral 9-step smoke ALL PASS (GPUs 1-3; `tools/mistral_smoke.py`). Qwen 4B-32B weights removed from /dev/shm
  (log /root/rs1018/m0_freed.log; the shared Qwen3 tokenizer.json blob was re-downloaded for 1.7B).
- Mistral base docs: only 215/240 reach 32,768 Mistral tokens (23 puzzle + 2 web short, 31,573-32,758) -> context
  31,500 (same 232 docs / order): /root/e18/runconfigs/mistral_sup1k_L31500.json (rc-f6d4a0544319) and
  mistral_base_nu8_L31500.json (base only, rc-5e8e943f7ce6). ERNIE base-only: /root/e18/runconfigs/base_nu8.json
  (rc-15070586ee33).
- Policy generation slot rule (65,536 // longest prompt) gives 6 slots for the long-prompt group -> restarted group 2
  with KVT_POLICY_SLOTS (ERNIE 48, Mistral 24; per-row streams independent of slots; group 1 files reused).
- ERNIE QuALITY-off (paired, 50 docs): 0.3B .360, base map .474, 21B .692; base − 0.3B +.114 [+.072, +.158]*,
  gap recovered .34 [.23, .46].
- Ministral-3B natives: QuALITY-off .696; DevEval .268 (134/500; 63 out of budget at 4,096); QMSum judged (274).
- Pending on GPUs 1-3 (worker1 queue): mgen_b -> mwarm_tgt -> mbase -> mnat128_quality -> mbasemap_quality; then the
  stage-2 fit (rc-f6d4a0544319). GPU0 (worker0): gen_ernie21B_b -> r2_ernie -> fit_ernie -> QuALITY smoke / natives / map.
- Tables: `tools/receiver_sweep_table.py --source <src> --models <src> <recv> --map <recv>=rc-<hash> --benches off/quality_d50q10`
  (source /root/e18_env.sh; CUDA_VISIBLE_DEVICES=).
- 11:17 ERNIE fit early-stopped (step 385, best held-out KL .1996 @ 365). QuALITY-off sup1k map .530 (−0.3B +.170*,
  gap rec .51); − base map +.056*; --native-sink 1 identical (.530). R2 K .709 / V .517. Prefill speedup 26× (1k) /
  9.5× (8k) vs the eager-MoE receiver. map_diag (base): position-0-native does not help; keys-only-mapped KL < all.
- Mistral stage 2 (mfit, rc-f6d4a0544319): base KL 5.55 -> .183 @ 145 (12:30), 55.8 s/step; wall-clock stop armed at
  13:30 UTC (/root/e18/stop_at.sh touches /root/e18/q/STOP_MFIT -> stops at the next held-out check, best-so-far).
- Then worker1 queue: mmap_quality, mbasemap_quality, mdiag (pre-registered readout in the report), mmap/mbasemap
  _quality_sink1, maptime_mistral, mdeveval_B, mdeveval_map (score: bash /root/e18/score_deveval.sh <files>).
- Sync to /workspace (ONE writer): bash /root/e18/sync_ws.sh -> /workspace/lambda_OT/kvt/nonqwen1018/{reason,cache,
  mappers,runconfigs} + policy_answers/<M>/cap1024.

## Resume (new pod)
1. code: clone lily to /opt/kv_cache_e18; env /root/e18_env.sh (sources /root/rs_env.sh; outputs /root/e18/*).
   sentencepiece + protobuf into /opt/kv-venv (uv, tsinghua mirror).
2. weights: /root/rs1018/dl_ernie.sh (ERNIE -> /root/hf-ernie), /root/rs1018/dl_mistral.sh (3B -> /root/hf-mistral,
   128B FP8 model-*.safetensors -> /dev/shm/hf-mistral); symlink the repo dirs into $HF_HUB_CACHE (/dev/shm/hf-hub).
3. results: rsync /workspace/lambda_OT/kvt/nonqwen1018/{reason,cache,mappers,runconfigs} -> /root/e18/ (serially);
   answers: /workspace/lambda_OT/kvt/policy_answers/{ernie-21B,mistral-128B}/cap1024 -> /root/e18/policy_cont.
4. workers: setsid nohup bash /root/e18/worker.sh <G> & (queue /root/e18/q/gpu<G>.txt; GPUs 1-3 jobs set
   CUDA_VISIBLE_DEVICES=1,2,3 KVT_RECEIVER_GPUS=0,1,2 in the line).
- 13:30 Mistral fit stopped by the wall clock at step 215 (best held-out KL .1706 @ 199; 3/4 patience used).
  QuALITY letters: map .254 / base .252 (chance); native sink 1 / 4 / 16: .638 / .642 / .628 (3B .696, 128B .886).
  QuALITY chat format (diagnostic): 3B .698, map .678 (tie, −.020), sink1 .670, 128B .882. map_diag readout in report.
  DevEval: 3B .280, map .384 (+.104*). Prefill 12.8× (1k) / 14.8× (8k). ERNIE DevEval (3 arms) running on GPU0.
- 15:30 STILL RUNNING at hand-off (they finish ~16:00 UTC; /root/e18/finish.sh then scores every DevEval file and
  syncs to /workspace once):
  * GPU0: edeveval (ERNIE: 21B native done, map arm, then 0.3B arm A), then eqmsum (judge: bash /root/e18/judge_qmsum.sh <files>).
  * GPUs 1-3: mdeveval_B8 (128B native DevEval, batch 10; the auto-batch run OOMed on GPU 2 after 69 rows).
  Readout: `source /root/e18_env.sh; CUDA_VISIBLE_DEVICES= HF_DATASETS_OFFLINE=1 python tools/receiver_sweep_table.py
  --source ernie-0.3B --models ernie-0.3B ernie-21B --map ernie-21B=rc-8660e1807241 --benches gen/deveval off/quality_d50q10`
  and `--source ministral-3B --models ministral-3B mistral-128B --map mistral-128B=rc-f6d4a0544319 --benches gen/deveval
  off/quality_d50q10`. Chat-format QuALITY: `python /root/e18/paired_cache.py ministral-3B mistral-128B quality_d50q10_chat "A->B(ctx)@rc-f6d4a0544319"`.
- Pod helper scripts mirrored in .rs1018/pod_scripts/ (untracked). Workers keep polling: touch /root/e18/q/STOP<G> to stop.
- 16:15 FINAL: all jobs done, scored (DevEval v2-clean, QMSum judged) and synced once to /workspace/lambda_OT/kvt/
  nonqwen1018/. ERNIE DevEval .072 / map .208 / .320 (gap rec .55); ERNIE QMSum .212 / .220 / .419 (tie). Mistral DevEval
  .280 / map .384 / 128B .494 (gap rec .49). Workers stopped (STOP files); pod idle; /dev/shm left as is (Mistral
  128B weights + ERNIE/Mistral stage-1 captures).

## 2026-10-18 evening: NEW POD (Mistral format fix + full evals for the plot)
`ssh -o ConnectTimeout=15 root@212.247.220.199 -p 18380 -i ~/.ssh/id_ed25519` (4×H200, 352 GB /dev/shm, 300 GB disk).
Local helper `.rs1018/pod.sh` now points here; new pod scripts mirrored in `.rs1018/p2/` (untracked).
- Code /opt/kv_cache (lily), venv /opt/kv-venv (uv sync, PyPI OK on this pod). Env: `source /root/rs/rs_env.sh`
  (= /workspace/kvenv-gpu.sh + LOCAL roots under /root/m18: mappers, runconfigs, cache, reason, runs, plots, q, logs;
  HF_HOME=/root/hf (datasets + kvt-raw copied once), HF_HUB_CACHE=/dev/shm/hf-hub, KVT_DEVEVAL_SCORER_VERSION v2-clean).
- Weights at the registry pins in /dev/shm/hf-hub (`/root/rs/dl_mistral.sh`, 2 streams): 3B b6d637be, 128B 22b2b868 (FP8, 133 GB).
- Restored (`/root/rs/restore.sh`, one serial reader): nonqwen1018/{runconfigs,cache,reason} + the Mistral mapper pair.
  sup1k map = mapper-k8-l0.01-s16-std0-c08951762ba6-ridge_distill (rc-f6d4a0544319, digest 9898681…, sha 4283aee6…);
  base-only = 3b1546d5a7a4.
- User decisions: map the ENTIRE cache (no native sink / layers), no retrain, the one map = sup1k unchanged; thinking-off
  groups = raw letters / option text + `<s>` (`--bos`, commit 110a3bf3); kvt.reason benches = chat format + `<s>`;
  ZebraLogic = `zebralogic_cot` (6779f7b). Guard: mistral3 prompts must start with `<s>` once.
- Screen QuALITY _bos n200: 3B .710, map .670, 128B .870; map − 3B −.040 [−.115, +.035] tie.
- Queues (`/root/rs/worker.sh <Q> <DEVS>`, `/root/m18/q/<Q>.txt`, logs /root/m18/logs/<name>.log, STOP: touch
  /root/m18/q/STOP_<Q>): `big` on GPUs 0,1,2 (128B native B + map; QMSum → off_longqa → MATH → BCB → off_short → 5 think →
  zebralogic_cot); `g3` on GPU 3 (3B arm A of the reason benches). Kill a job: `bash /root/rs/killjob.sh <substr>...`
  (kvt.reason resumes finished rows).
- Table: `tools/receiver_sweep_table.py --source ministral-3B --models ministral-3B mistral-128B --map
  mistral-128B=rc-f6d4a0544319 --benches off/quality_d50q10_bos ...` (CUDA_VISIBLE_DEVICES=).

## 2026-10-18 ~21:40 UTC: the 4×H200 pod DIED (RunPod-side, during warm_128B_bos; reboot wiped /dev/shm, then gone)
Lost (pod-local only, never synced — lesson: mirror to /workspace continuously): the 3B BOS natives (8 off benches n200,
zebralogic_cot, MATH-500, BCB + scores), the QuALITY BOS screen rows (3B .710 / ν8 map .670 / 128B .870), the partial
128B QMSum (248/274), the ν16 no-BOS checkpoint (best held-out KL .1761 @ 59, archived intermediate), the scorer envs.
Safe on /workspace: nonqwen1018 (ν8 map c08951762ba6 + base, DevEval 3 arms + scores (H200), QMSum 3B + judge, QuALITY
letters/chat rows), policy_answers/mistral-128B/cap1024, bcb_env reference files. Code: all on lily.
New-pod kit (`.rs1018/p2/`, copy to /root/rs/): setup_new.sh (venv ∥ weights ∥ restore, then rouge-score, Qwen3-1.7B
tokenizer, mk_runconfigs.sh, DevEval / BCB / MATH scorer envs, sync loop), restore.sh (ONE /workspace reader; the live
mirror mistral1018 last), sync_loop.sh (ONE writer every 600 s: /root/m18/{runconfigs,cache,reason,mappers incl.
_base_cache + _resume,runs,plots,logs,q} -> /workspace/lambda_OT/kvt/mistral1018), worker.sh, killjob.sh,
scorer_env.sh / score_gen.sh. Local watcher: `.rs1018/watch_local.sh` (Monitor; alerts only). `.rs1018/pod_addr` = "ip port".
Stage-2 crash-resume = kvt/resume.py (KVLingo: params + AdamW + best + early-stop tracker at every held-out check =
every 5 steps; key includes the GPU model, so it resumes on the same GPU type only); the base is saved in _base_cache.

## 2026-10-19 ~06:10 UTC: 2×B200 pod STOPPED by the user (finish on a fresh pod)
Last pod: `ssh -o ConnectTimeout=20 root@216.243.220.137 -p 11260 -i ~/.ssh/id_ed25519` (2×B200; gone after the stop).
Mirror: `/workspace/lambda_OT/kvt/mistral1018/` (manual full sync 06:02–06:09 UTC, ok=1: all 3 mapper safetensors +
runconfigs, cache, reason incl. scores and the PARTIAL zebralogic_cot native file, runs, logs, q). Kit scripts: all in
`tools/mistral1018_pod/` (copy to /root/rs/ on the new pod).

**Results so far (all B200, paired, clustered 95% CIs; `tools/plot_1018_mistral.py --table-only`):**
- DevEval (v2-clean, 500 items / 76 repos): 3B **.294** [.249, .340] (B200 re-run in nat_deveval, `deveval/native/
  ministral-3B/full-983797628e.jsonl`; the H200 run .280 sits in `_h200/`, not plotted), map ν16+BOS **.426**, 128B
  **.490** (full-3dd7c7562b); map − 3B +.132 [+.093, +.171]*, map − 128B −.064*, gap recovered .67 [.52, .83].
- QuALITY-off (raw letters + `<s>`, 200 q / 20 docs): 3B **.715** / map **.705** / 128B **.880**; map − 3B −.010
  [−.075, +.040] (tie), gap recovered −.06 [−.63, .23].
- Natives done + scored: QMSum 3B .452 / 128B .493; MATH-500 .820 / .935; BCB .380 / .610 (scorer
  bcb-score-v1+env-31ee2bc7f098 = kvt.gen_bcb.scorer_key() on the pod; MATH math500-score-v1+env-9899c2d7a885).
- zebralogic_cot natives: 128B first pass 200/200 done, its out-of-budget retry (25 rows, 8,192) was at 3/25 at the
  stop; the 3B arm not started. Map arm not started.

**Resume on a fresh 2×B200 pod (in order):**
1. `ssh-add ~/.ssh/id_ed25519_github; ssh -A ...`; clone lily to /opt/kv_cache; `mkdir -p /root/rs; cp
   /opt/kv_cache/tools/mistral1018_pod/* /root/rs/`; `bash /root/rs/setup_new.sh` = venv ∥ weights (`dl_mistral.sh`:
   3B b6d637bef2393152b3da2b2fde72eecdee30557e, 128B FP8 22b2b868a15677cfa6061277ed2f653d1349a9ab → /dev/shm/hf-hub,
   2 streams, 133 GB) ∥ `restore.sh` (ONE /workspace reader; the mistral1018 mirror last) → Qwen3-1.7B tokenizer,
   `mk_runconfigs.sh`, /nonexistent_path, DevEval + BCB scorer envs, `sync_loop.sh 600` (ONE writer).
   OpenRouter key for the QMSum judge: /root/.openrouter_key (scripts only; re-create on the new pod).
2. Check: `ls /root/m18/mappers/ministral-3B-to-mistral-128B/` has mapper-k16-l0.01-s16-std0-696d874cea7b-
   ridge_distill (rc-fdbb2bdf6ef3, digest 00b9341abcba); `/root/m18/runconfigs/mistral_sup1k_nu16_bos_L31500.json`.
3. Queue `/root/m18/q/big.txt` (restored from the mirror): full_zebralogic_cot, full_deveval, full_qmsum, full_longqa,
   full_math500, full_bcb, full_shortqa (map-only kvt.reason lines: no `--arms`, `--cfg rc-fdbb2bdf6ef3`; the
   evaluate-benchmark lines run all 3 arms, `--bos`, n 200). PREPEND the native ZebraLogic job (it was popped):
   `nat_zebralogic_cot<TAB>KVT_RECEIVER_GPUS=0,1 KVT_MODEL_GPUS=mistral-128B=2 KVT_RECEIVER_GPU0_SHARE=1.0
   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True /opt/kv-venv/bin/python -m kvt.reason --prefill ministral-3B
   --decode mistral-128B --arms A B --batch 8 --bench zebralogic_cot --examples 200 --retry-oob-from 4096 --max-new 8192`
   (kvt.reason skips finished rows: only the 128B retry rows + the 3B arm run).
4. Workers / helpers: `setsid nohup bash /root/rs/worker.sh big 0,1 &`; `setsid nohup bash /root/rs/autoscore.sh &`
   (scores deveval / qmsum / math500 / bcb when their nat_/full_ job ends; reset `/root/m18/q/autoscore.done` entries
   only if a bench needs re-scoring). Local watcher: `cp tools/mistral1018_pod/{pod.sh,watch_local.sh} .rs1018/`, write `.rs1018/pod_addr`
   = "<ip> <port>", then Monitor `bash .rs1018/watch_local.sh` (alerts + job start/end events; pod.sh reads pod_addr
   from its own directory).
5. After full_zebralogic_cot ends: `bash /root/rs/core3_cmd.sh` → /root/m18/plots/1018_mistral_accuracy_core3.{png,md,json}
   (QuALITY / ZebraLogic / DevEval; `plot_1018_mistral.py --only ...`); `bash /root/rs/sync_once.sh` (forced pass, same
   flock as the loop); copy the png to the repo plots/ + /workspace/lambda_OT/kvt/plots/, commit.
6. Then the rest of big.txt → 13-eval plot: `tools/plot_1018_mistral.py --out plots/1018_mistral_accuracy.png
   --table-md ... --table-json ...` (report §3 table).
**B200 layout:** the 128B over both GPUs, 44 / 44 layers (`KVT_RECEIVER_GPU0_SHARE=1.0`), batch 8 for kvt.reason
(auto batch assumed an even split and OOMed with the default 33 / 55 split); evaluate-benchmark `--gpus 1` with
`KVT_RECEIVER_GPUS=0,1 KVT_MODEL_GPUS=mistral-128B=2`. Eager decode across 2 devices (~70 ms / step at 8 slots,
ZebraLogic 128B native ≈ 1.2 h for 200 items).
