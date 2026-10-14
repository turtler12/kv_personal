# Read-only audit: deepseek_host and experiments

Observed 2026-10-13 21:43–21:45 UTC. No remote mutations or job stops.

## deepseek_host — 209.20.157.40, eight H100 80GB

- GPU0: 16,171 MiB, Qwen3-8B prefill for chat endpoint port8780, PID3391547.
- GPU1: 38,215 MiB, first half Qwen3-32B decoder, same PID/endpoint.
- GPU2: 31,791 MiB, second half Qwen3-32B decoder, same PID/endpoint.
- GPU3: 29,157 MiB, active Dense Latent Communication scientific replication, Qwen3-4B→8B evaluation, PID3450926, lease supervisor3450920, campaign3208322; observed 60–62% GPU utilization.
- GPU4: 17,965 MiB, Qwen3-8B prefill, older cache demo port8776, PID2509666.
- GPU5: 33,545 MiB, first half Qwen3-32B decoder, same PID/endpoint.
- GPU6: 33,563 MiB, second half Qwen3-32B decoder, same PID/endpoint.
- GPU7: 64,149 MiB, Qwen3-32B no-context control server port8777, PID2518292; its source Qwen3-8B lives on CPU.

All seven serving GPUs were 0% utilization at two snapshots; no established TCP connections on these three ports. Port8780 logs show only health requests since its Oct11 06:44 restart, last Oct11 06:45 (before this audit). Its prior event file last modified Oct8. Port8776 last inference Oct5 06:37 and last pre-audit health Oct5 09:43. Port8777 last inference Oct5 05:54 and last pre-audit health Oct5 07:09. These are continuously resident services and have no completion ETA. Idle use is strongly evidenced, but importance of keeping the chat endpoint available is a product decision.

Port8780's run-directory name contains `llama70`, but actual health/model responses confirm Qwen3-8B and Qwen3-32B with V4 mapper loaded. Port8776 lists the same models but its mapped edge reports loaded=false; don't infer functioning mapper merely from its process environment.

GPU3 current pair started Oct11 17:52 UTC. Both training phases complete (30,000 reconstruction updates and 2,000 generation updates); evaluation has finished ARC-Challenge, GSM8K, MATH500, MedQA and is at MMLU-Redux row3081/5620. Remaining MMLU at the last 100-row pace of 23.37 sec/row is about16.5h; OpenBookQA (500 examples) follows, so approximately19h total is plausible but low-confidence. The 72-hour per-pair watchdog expires Oct14 17:52 UTC, about20h after audit. Completion may approach the watchdog; evaluation pace can vary by task. Four further directed pairs are queued automatically: 4→14, 8→14, 14→4, 14→8. 8→4 is already complete. Whole campaign has no reliable ETA and requires several more days if retained. GPU3 will not automatically become free after this pair if the campaign succeeds.

Purpose: independently replicate Dense Latent Communication pairwise cache adapters on frozen Qwen3 4B/8B/14B using reconstruction and generation training, then native/mapped-aware/mapped-unaware/no-source/wrong-cache controls on six benchmarks. This is a separate text-model scientific campaign from Ultravox.

Recommended cleanup candidates: old port8776 and port8777 servers first (four H100s), then port8780 (three more) if the live chat endpoint is unnecessary. Preserve GPU3 active experiment and its saved checkpoints/evaluation rows. Stop via supervisors, not only child PIDs, if cleanup is authorized by the leader. Supervisors:2509659,2518288,3391537; port8780 additionally holds flock parent3391533. No systemd user service owns these; process cgroups are login-session scopes.

## experiments — 68.209.74.213, two H100 80GB

Both GPUs are entirely empty:1MiB used each, no compute PIDs. MIG is enabled with one full-size instance per physical GPU; GPU utilization field is N/A for this configuration. Capacity is available now, with MIG configuration awareness needed for distributed use. Disk:4.2TiB free of5.4TiB.

One stale CPU-only watcher PID291809 has been running43 days. It waits with `pgrep -f` for an old Qwen speculative benchmark string that appears in its own shell command, so it likely self-matches indefinitely. It uses no GPU and can be cleaned separately. No active model service or experiment process found in user-process and running-service snapshots.

## Evidence

Raw host-prefixed files in this directory: `*-initial.txt`, `*-details.txt`, `209.20.157.40-progress.txt`, `209.20.157.40-campaign.txt`, `209.20.157.40-models-eta.txt`, `209.20.157.40-health.txt`.
