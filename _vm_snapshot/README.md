# Final snapshot of the lead VM `onetriangle` (2026-11-02)

This branch is `lily` at the time of the snapshot plus everything code-like on the VM that was not in git:
- `plots/` and `.claude/settings.local.json` (gitignored in the repo);
- `_vm_snapshot/kvwp/`: the ~/kvwp notes (MAP_LESSONS.md, FINAL_CONCLUSIONS.md, EVAL_PROTOCOL.md, per-run write-ups,
  eval item lists) and loose scripts;
- `_vm_snapshot/WORKSPACE.md`: the guide to the RunPod /workspace volume.

## Where everything else is
- **Code history:** every local branch's commits are on GitHub. Branches that only existed on the VM are under
  `vm-archive/<branch>`.
- **Maps, results, answers, data:** Cloudflare R2 bucket `onetriangle-research` (rclone remote `medha:`):
  - `lily_vm/` = ~/kv_cache, including `weights/`: one canonical map per pair plus the Gemma R6n overlay; see
    `weights/README.md`;
  - `lily_vm/_home/` = other VM home items (q35_artifacts maps, restore points, data refs, Claude Code sessions);
  - `lily_workspace/` = the cleaned RunPod /workspace (kvt/, experiments/, archive/; see WORKSPACE.md).
- **Better Gemma map (R6n):** `docs/GEMMA4_R6N_MAP.md` on branch `fixmaps-gemma`.

## Branches on origin at snapshot time
- `anchors` f7d0f334 2026-10-28
- `anchors2` 3d529b1a 2026-10-28
- `benchmark/q25-full-campaign` e96b4ed3 2026-10-24
- `dsv4` cb3d3e56 2026-10-28
- `dsv4-gpu` a3a4eb3b 2026-10-29
- `experiment/3b-72b-1m` a0b709d5 2026-10-23
- `exportdec` 6f46db2a 2026-10-28
- `fastpath` 991bb032 2026-10-28
- `fixmaps` d5f34a3c 2026-10-30
- `fixmaps-conv` b56042f5 2026-10-29
- `fixmaps-gemma` 2f1688cf 2026-10-30
- `fixmaps-joint` 0ac81bd5 2026-10-30
- `fixmaps-joint-gemma` 2ff09efa 2026-10-30
- `fixmaps-joint-run` 90f20f90 2026-10-30
- `fixmaps-qwen` 7d6cd48b 2026-10-30
- `gpuprefix` 1d64a200 2026-10-28
- `hy3` a119a718 2026-10-28
- `improve` 2fc6d2f9 2026-10-29
- `jobnatives` 1c1599d8 2026-10-28
- `lily` 0ba2da6a 2026-11-02
- `lowrank` ff20c3ca 2026-10-29
- `main` c12af535 2026-10-22
- `manifold-1015` 6df7964d 2026-10-16
- `medha-72b` c762c537 2026-10-18
- `podops` 7d013518 2026-10-28
- `podops2` 26ec4f94 2026-10-28
- `prefixspeed` 0fed8a04 2026-10-28
- `prefixspeed2` 23c568a9 2026-10-28
- `proxy` e28efc34 2026-10-28
- `q35graph` 2445feb6 2026-10-27
- `r4plot` 410dfe75 2026-10-28
- `research/kv-transfer-h100-diagnostics` 06776fb3 2026-10-07
- `round4-g2n8` 8dbe7c37 2026-10-19
- `task-adapter-sdk` 286862d6 2026-10-29
- `vgemma` 1aa8f401 2026-10-28
- `vllmsrc` bc956f9d 2026-10-27
- `vllmsrc2` c09da369 2026-10-28
- `vm-archive/b300speed` e6aee990 2026-10-26
- `vm-archive/hy3fix4` 3953dacf 2026-10-28
- `vm-archive/mistral` 44f5bdb4 2026-10-26
- `vm-archive/r4-gemma-local` 7c696d57 2026-10-28
- `vm-archive/vllmenv` d29fa342 2026-10-26
- `vq35` 09dff1c8 2026-10-28
