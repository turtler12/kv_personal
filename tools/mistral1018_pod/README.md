# 1018 Mistral pod kit (copy to /root/rs/ on the pod)
Bootstrap: clone lily to /opt/kv_cache (ssh -A), scp this dir to /root/rs/, `bash /root/rs/setup_new.sh` (venv ∥ weights ∥
restore from /workspace, scorer envs, sync loop). Env: `source /root/rs/rs_env.sh` (local roots /root/m18).
Crash safety: sync_loop.sh = ONE writer mirroring /root/m18 (results, run configs, mapper store incl. _base_cache and
_resume = kvt/resume.py stage-2 checkpoints) to /workspace/lambda_OT/kvt/mistral1018 every 600 s; restore.sh reads it
back last. watch_local.sh / pod.sh run on the LOCAL machine (pod address in .rs1018/pod_addr). Report:
reports/1018_nonqwen_generic.md; state: scratchpads/1018_nonqwen_state.md.
