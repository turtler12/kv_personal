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

## Running / done / next (2026-10-16 ~05:30 UTC)
- DONE round 3: d1 (late ratio task base 3.40 ≥ 1.8; task map 1.07), a2 (matched-R² F .905: cliff domain-general),
  a0 (length not the confound), b0 (stage-2 delta ≈ V only in weight norm), b1 (K and V each ~¾ of stage-2 gain,
  layers 12–23 carry .80; attention-weighted R² < uniform, not raised by stage 2). Report §8.2.
- key_renorm arm BROKEN (rc-3ba4 emits "." -> 0/200); rows archived to /root/why_long/broken/keyrenorm_1016; not debugged.
- DONE: a1 DevEval oracle (in-sample ridge R² .69/.54, F .77; oracle map F .096) — report §8.3. temp-0.3 retry done
  (rows in local reason store; not yet tabulated).
- running (05:38 UTC): GPU0 R1_mlp_fit (rc-3ba4 + learned.adapter=mlp, /root/r4/R1_mlp.json, rc hash 5a0d273048a6),
  GPU1 R2_steps640_fit (rc-3ba4 + learned.steps 640, /root/r4/R2_steps640.json, 49ca5d588ea4). Local store
  /root/r4/store (KVT_MAPPER_ROOT/KVT_RUNCONFIG_ROOT). Fits need HF_DATASETS_OFFLINE=0 (FineWeb doc selection).
- subagents: (1) G1 pool `domain:generic-mix` + G2 self-study corpus + G2p config (rc-3ba4 base + self-study; control
  rc-0e5719) + a ≥90M-token generic doc stream /root/gen_raw/generic_stream/; (2) tools/why_scale.py streaming
  stage-1 moments (data ladder 0.65M→6.5M→65M tokens; capacity rungs; in-sample capacity ceilings on DevEval).
- next: G2p fit (long pole) → G1 → G2; scale run; tfx proxies (ZebraLogic 50 + DevEval 100) for every new map;
  ZebraLogic 200 only for promising arms; G3 (M1 vs C) from the best G2. QMSum DROPPED (user).
## Resume
Re-run the restore (above) if /dev/shm was wiped, `bash /opt/kv_cache/tools/setup_pod.sh 1.7B 8B` for weights, then
restart workers: `cd /root/r3 && rm -f STOP3 && setsid nohup ./worker3.sh 0 >/dev/null 2>&1 </dev/null &` (and 1).
Every round-3 output skips finished items (npz per item), so re-running a command resumes it.
