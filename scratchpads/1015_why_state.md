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

## Running / done / next (2026-10-16 16:30 UTC)
- FINAL so far (report §10): G4 beats 1.7B on DevEval / QuALITY-think / QuALITY letters; ties (leaning toward a loss)
  on ZebraLogic (fresh). G4 seed 1 reproduces. ν sweep on generic validation KL → ν16 (65M base), ν12 on the pool.
  G5 (75% logic): no gain. key_renorm: broken + premise false.
- running: GPU0 G2n8long_fit (rc-456c2cd9d847: full natural output, cap 16384, L 24576, 16 policy slots); GPU1
  G4n16s65 (tools/stage2_on_base.py: G4 stage 2 on the 65M-token ν16 base).
- queue: px_G4n16s65 (tfx + ZebraLogic-50 + 8k-token drift), base8k_G2n8 (G2n8 drift at 8k, same 50 items),
  px_G2n8long. Drift table: `python /root/r3/drift8k.py G2n8_8k G2n8long_8k G4n16s65_8k`.
- subagent building `generic-selfstudy-text` (G2n8-text: real continuations, no generation) → /root/r4/G2n8text.json.
- TODO for G2n8long: hit rate of the 16384 cap + per-family supervised-token share before/after (from
  /root/r4/policy_store), selection by stage-2 held-out KL; fresh 274 only if drift drops clearly.
## Resume
Re-run the restore (above) if /dev/shm was wiped, `bash /opt/kv_cache/tools/setup_pod.sh 1.7B 8B` for weights, then
restart workers: `cd /root/r3 && rm -f STOP3 && setsid nohup ./worker3.sh 0 >/dev/null 2>&1 </dev/null &` (and 1).
Every round-3 output skips finished items (npz per item), so re-running a command resumes it.
