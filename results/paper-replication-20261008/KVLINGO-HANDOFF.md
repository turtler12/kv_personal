# Planned third-seed handoff

Prepared 2026-10-09 03:29 UTC; abandoned without changing jobs at 04:07 UTC. **The guard refused before creating an intent or signaling a process: ARC reached 395/1,172 cases in about 45 seconds. Moving seed44 would save only about a minute, so the original schedule is retained. Seed44 follows seed42 ARC on host213. No second-host seed44 job, replacement aggregate, or collector was launched.**

The remainder records the prepared, unexecuted plan. The one-shot collector (`collect_kvlingo_seed44.py`) and replacement specs must not be launched against the retained original schedule.

HeteroFold has finished, leaving both H100s on `68.209.73.165` free. Running the already planned KV-Lingo seed 44 there can overlap its training with seed 42's ARC evaluation. The model direction, datasets, seeds, update budget, prompts, and decoding remain unchanged.

Preparation is complete: the 11 named source/data files match host213 hashes, the isolated `runtime-kvlingo` has the same seven relevant package versions, and both complete model snapshot identities match. The existing HeteroFold runtime was preserved. Receipts are in `kvlingo-seed44-host165-setup/`, `kvlingo-seed44-staging-identity.json`, `kvlingo-model-identities.json`, and `kvlingo-reschedule-preparation.json`.

The two replacement specs are staged remotely and locally: `kvlingo-seed42-arc-v003.json` on host213 and `kvlingo-seed44-host165-v001.json` on host165. The seed42 ARC command is byte-for-byte identical to the original phase. Seed44 changes only the verified isolated Python and source paths; output paths remain canonical. The new aggregation spec is prepared locally as `kvlingo-aggregate-after-v002.json` and is not launched.

Handoff sequence:

1. Require the original GPU0 pipeline's `seed42-training` phase to have exit code zero and no missing outputs; require its current phase to be `seed42-arc`; require no `seed44-training` phase or seed44 output on host213. If seed44 has started, abandon migration and keep the original schedule.
2. Recheck that host165 still has an idle H100 before stopping anything; if its spare capacity has been taken, keep the original schedule. Verify the original supervisor 1916154 and child pipeline 1916159 still have the recorded commands. Verify the final seed42 checkpoint has 5,000 updates and its completed held-out report passes cache controls.
3. Terminate only that original GPU0 supervisor during ARC. Preserve its honest intentional-stop receipt and verify its process group has ended and its GPU lease is released. Do not pause a parent with SIGSTOP, edit its loaded spec, or forge a successful original pipeline exit.
4. Inspect any partial ARC JSONL. Retain every complete valid row; if a termination left an incomplete trailing record, preserve the original file before repairing only that tail. Resume identity must remain unchanged.
5. Write a handoff receipt at remote `kvlingo-reschedule-v001.json` containing the verified seed42 training completion/update count and proof that the original future seed44 dispatch is disabled. Launch the ARC-only replacement on host213 GPU0 using a new job directory. Launch seed44 training+ARC on an idle GPU on host165 using the existing GPU admission wrapper and a new job directory.
6. Let the original finite aggregate queue retain its failed/superseded prerequisite state. Launch the prepared replacement aggregate queue in a new state file. It requires the successful ARC-only seed42 job, the unchanged seed43 job, and the verified seed44 import.
7. After seed44's host165 pipeline and GPU wrapper both succeed, copy its complete run through a staging directory. Verify hashes, its 5,000 training updates, and report identities. Abort if host213's canonical seed44 destination exists or its original pipeline ever dispatched seed44. Atomically install the verified run, with host165 receipts under `imports/kvlingo-seed44-host165-v001/`, and write the import receipt required by the new aggregate. Do not treat host165 PIDs as local host213 processes.

The existing recurring-agent approval remains pending. This is a change to the finite experiment schedule, with no new experiment or recurring repair agent. Collection and verification remain part of the active replication task.
