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

## Running / done / next (2026-10-16 22:45 UTC)
- CANONICAL = G2n8 (ν 8 kept by user decision). Not adopted: G4, G4n16s65, G2n8long, G2n8text, G5, G2n8-full (lr 3e-5
  .1287, 1e-5 .1096 vs .1004), ν12 cancelled by the user. Generic drift metric: mild, does not track ZebraLogic (§10.8).
- done: G2n8s1 seed refit (§10.10); G2n8 MATH-500 .816 / BCB .458 (1016 §2, 5cbec738; BCB footnote ac360159).
- running GPU0 (manual, /root/r4/sup1k_fit.sh, log /root/r4/logs/G2n8sup1k_fit.log): G2n8-sup1k fit rc-8660e1807241
  (continuation 1024 + coupled context_len 9216; truncated store files via tools/truncate_policy_store.py).
  When it ends: `python3 /root/r3/qsup1k.py` queues lvzb_G2n8sup1k (resolve -> /root/r4/maps, long-val, ZebraLogic 474)
  and full_dev_G2n8sup1k (DevEval 500 + score).
- API: G2n8-q38 resume generation (key limit raised; /root/r4/logs/teacher_gen_q38_resume.log; 877 done before,
  first run $22.05). Then: package (tools/selfstudy_teacher.py package --name generic-selfstudy-q38), pin rev in
  kvt/reasoning_corpus.py, `python -m kvt.generic_data configs --base /root/r4/G2n8.json --which G2n8q38 --out-dir
  /root/r4`, then `bash /root/r4/q38_fit.sh` on GPU1 (smoke + fit), readouts per §10.9.
## Resume
Re-run the restore (above) if /dev/shm was wiped, `bash /opt/kv_cache/tools/setup_pod.sh 1.7B 8B` for weights, then
restart workers: `cd /root/r3 && rm -f STOP3 && setsid nohup ./worker3.sh 0 >/dev/null 2>&1 </dev/null &` (and 1).
Every round-3 output skips finished items (npz per item), so re-running a command resumes it.
