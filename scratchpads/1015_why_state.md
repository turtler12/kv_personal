# 1015 why — live state (round 3 why + round 4 generic training)

Pod: `ssh -o ConnectTimeout=15 root@103.196.86.29 -p 10763 -i ~/.ssh/id_ed25519` (2×H200, both GPUs ours; never touch
`/root/ft1015`). Code `/opt/kv_cache` (lily), env `/root/kvenv-gpu.sh` + `/root/r3/env3.sh` (local-store roots).
Plan: `scratchpads/1015_why_refocus.md`; goal update (user, 10-16): ONE GENERIC map that beats 1.7B on long outputs
(ZebraLogic 200, DevEval ≥200, QMSum 274). Report: `reports/1015_why_long_output.md` §8 (round 3), §9 (round 4).

## Restored (2026-10-16 05:03–05:2x UTC)
`/root/why_long/` (working dir), `/dev/shm/why_long_store/`, `/dev/shm/why_long_maps/` from
`/workspace/lambda_OT/kvt/analysis/why_long_state/` (restore scripts `/root/restore2.sh`). GPU clocks under load:
~1,500 MHz at the 700 W cap (reason 0x4 SW power cap, normal), 670 TFLOPS bf16 — NOT throttled.

## Job runner
- `/root/r3/run3.sh <gpu> <log> "<cmd>"` (logs `/root/why_long/logs/<log>.log`, start/end in `/root/r3/run3.log`).
- `/root/r3/worker3.sh <gpu>` pops `/root/r3/queue3.txt` (`name<TAB>cmd`) only when the GPU has no compute process;
  `touch /root/r3/STOP3` stops after the current job.

## Running / done / next (2026-10-16 16:55 UTC)
- PLAN (report §10.4): canonical generic v2 = G2n8 + knobs that clearly help on stage-2 val KL + proxies
  (G2n8long full outputs; G2n8text only if it ties G2n8; G4n16s65 NOT adopted: val .0725 > G4 .0694). Then fresh
  ZebraLogic 274 + DevEval 500 vs 1.7B; if beats/ties: all-eval screen (short QA, long QA letters, reasoning-on set,
  DevEval) vs 1.7B / 8B / rc-a11b / rc-3ba4 / G4, with a macro "gap closed" table.
- running: GPU0 G2n8long_fit (ETA ~18:50; tmux promoteLong moves px_G2n8long to the queue front when it ends);
  GPU1 G2n8text_fit → px_G2n8text; then the all-eval screen reference lines (as_*; tools/allscreen_jobs.py --name G4,
  ~2.8 GPU-h; table: `python tools/allscreen_table.py --name <NAME>`). Canonical map lines: allscreen_jobs.py --name <NAME>.
- tools: stage-2 val KL = early-stop "best heldout KL" in each fit log; proxies `why_round3.py proxy`, drift to 8k
  `/root/r3/drift8k.py <readout subs>`; fresh set `/root/r3/conf.py <arms>` after `kvt.reason --examples 474`.
## Resume
Re-run the restore (above) if /dev/shm was wiped, `bash /opt/kv_cache/tools/setup_pod.sh 1.7B 8B` for weights, then
restart workers: `cd /root/r3 && rm -f STOP3 && setsid nohup ./worker3.sh 0 >/dev/null 2>&1 </dev/null &` (and 1).
Every round-3 output skips finished items (npz per item), so re-running a command resumes it.
