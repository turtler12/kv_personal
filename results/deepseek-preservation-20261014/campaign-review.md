# Dense-latent campaign preservation review

Read-only SSH snapshot of `deepseek_host` /209.20.157.40 on **2026-10-14 at20:12UTC**. No process was signaled, stopped or changed; no remote file was written/deleted. All evidence is in [campaign-status.json](campaign-status.json), including deployed source text, process identity, small manifests/reports and JSONL integrity checks. This is a preservation/stop recommendation, not a completed backup or tested restoration.

## Current six-pair state

- **Qwen3-8B→4B: complete**, `engineering:false`, six benchmark summaries and **10,384 parseable evaluation rows**,408,925,700bytes. No invalid JSON row found.
- **Qwen3-4B→8B: complete**, `engineering:false`, six benchmark summaries and **10,384 parseable evaluation rows**,413,562,982bytes. No invalid JSON row found.
- **Qwen3-4B→14B: active evaluation**, after **30,000phase1 and2,000phase2 training updates**. Last throttled progress451/1172ARC questions at20:10:31UTC; follow-up file scan found457complete parseable rows (~14.37MB). It was still writing, so row count/size are not a consistent final snapshot.
- **Qwen3-8B→14B,14B→4B,14B→8B: not started** in this full campaign. Manifest schedules them next; their pair directories do not exist.

Completed results are scientifically distinct from the128-question short-budget ladder pilot. Newly retrieved report examples:4→8ARC native1096/1172,mapped-aware1095/1172,mapped-unaware1077/1172;8→4ARC1069/1172,1086/1172,1072/1172 respectively. All task-level counts are retained in the JSON; this preservation audit did not independently rescore answers or validate scientific comparability. Do not claim a completed six-direction replication.

## Exact process identities

Recheck PID **and start ticks** immediately before acting; IDs below are a snapshot. `/proc/<pid>/stat` start ticks are boot-relative identifiers.

- Controller **3208322**, start **2026-10-10 01:58:00UTC**,ticks**431911664**,PPID1,PGID3207691. Command `python -u -m dense_latent_replication.campaign ... --gpu 3 --max-hours-per-pair 72 --resume`.
- Child GPU wrapper **3797910**, start **2026-10-14 12:29:00UTC**,ticks**470257698**,PPID3208322,PGID3207691.
- Evaluation/training worker **3797915**, start **2026-10-14 12:29:01UTC**,ticks**470257723**,PPID3797910,**PGID3797915** (separate child session).

Other writers on the host: port8776 wrapper2509659→server2509666;port8777 wrapper2518288→server2518292;port8780flock3391533→wrapper3391537→server3391547; backend3724143/frontend3724216. Their identities/start ticks are retained where inspected. These serve requests and may write result logs; freezing the campaign alone does not make a full-host backup quiescent. The other preservation lane should coordinate service-managed writers and external ingress. Do not infer that 0% GPU utilization means no future writes.

## Safest bounded stop recommendation — not executed

1. Prevent new externally triggered launches and stop accepting serving writes through their owning services, coordinated with the other preservation lane.
2. Revalidate the campaign controller's PID/startticks/command. Send **SIGTERM to controller3208322 only** (`kill -TERM 3208322` after identity check), not a broad process-name kill and not SIGKILL.
3. Deployed `campaign.py` lines344–352 records termination, sets a stop flag, and sends SIGTERM to its current wrapper. `gpu_job.py` lines76–82 forwards SIGTERM to the worker's **separate process group**. `train.py` lines253–255 records `stop-requested`.
4. Worker evaluation checks the stop flag **between complete question records**, lines461–465, and raises `InterruptedError('evaluation interrupted; rows are resumable')`. A question currently generating all arms may finish first; allow a bounded wait rather than immediately escalating. Training has already finished; its persisted phase2step2000checkpoint is not dependent on this stop creating a new checkpoint.
5. Confirm controller,wrapper,worker have exited; worker no longer appears in GPU compute listing; `exit.json` and terminal statuses exist. **Expected terminal label can be `failed`/InterruptedError**, not a new successful result: `main()` intentionally records caught termination as failed, while existing completed rows/checkpoints are retained.
6. Verify all writer processes for the backed-up paths are quiescent, then capture stable sizes/mtimes and SHA256 manifest. Validate JSONL final line and parseability before backup. Back up all paths below, verify backup manifest/checksums and critical checkpoint readability before any deletion. If normal stop does not finish, inspect its current row/children; do not automatically SIGKILL or alter experiment code merely for speed.

Campaign-level TERM prevents advancement to the next pair. Signaling only the worker leaves the orchestration state unmanaged. The wrapper's72-hour deadline has a45-second TERM→KILL fallback, but ordinary external TERM has no such automatic escalation. No special pause signal or durable pause command was found; stop-and-resume is the implemented route.

## Critical preservation paths and resume facts

All paths below are remote under `/home/ubuntu/dense-latent-replication-20261008/`. Preserve the complete121G project root if practical; do not just save the reported final metrics.

- **`campaign-full-v001/`** in full (~19G in earlier storage audit): all pair checkpoints, manifests, metrics/events/development data, receiver-generated training traces, rejected/skipped traces, native controls, complete/partial raw evaluation JSONL, exclusions, wrong-cache results, small evaluation summaries, campaign manifest/events/status and per-attempt leases/logs/exit receipts.
- **`campaign-full-v001/pairs/qwen3-4b-to-14b/latest.pt`**:4,043,271,557bytes,last-written17:40:38UTC, checkpoint metadata phase2step2000. Both `phase1-final.pt` and `phase2-final.pt`:1,347,757,908bytes each.
- Completed4→8`latest.pt`:3,638,946,821bytes;8→4`latest.pt`:3,638,946,757bytes. Each pair also has phase1/phase2final snapshots of1,212,982,932bytes each.
- **`source-v006/`**: exact executed campaign, training, data/modeling/runtime and GPU-job code. Campaign manifest hashes code and is compared exactly on resume. Preserve other source revisions/run scripts/engineering evidence too if saving whole root.
- **`data-v004/` + `models-scientific.json`**: immutable training/development/evaluation files, hashes and precise source/target identities. Old/data-engineering directories are separate and must not be mistaken for full scientific inputs.
- **`cache/hub/models--Qwen--Qwen3-4B`**, revision`1cfa9a7208912126459214e8b04321603b3df60c`; **Qwen3-14B** revision`40c069824f4251a91eefaf281ebe4c544efd3e18`; preserve **snapshot symlink targets/blobs** as well as snapshot paths.
- **`pinned-models/Qwen3-8B/b968826d9c46dd6066d109eabc6255188de91218`**: independent persistent8Bcopy, not the earlier `/dev/shm` origin named in provenance. Preserve all shards/config/tokenizer files. Base weights can potentially be re-fetched by exact revision, but that is not a verified restore plan.
- **`runtime/`**, package/version metadata and launch command/environment declarations needed to reconstruct runtime. Virtualenv paths may be absolute; copying a directory alone does not prove portability.

Deployed `save()` writes a temporary `.tmp` then atomically renames to`latest.pt`. Payload includes **adapter state, optimizer state, Python RNG, Torch CPU RNG, all CUDA RNG states, stage/step and metadata**. Final phase snapshots have adapter+metadata/stage/step only; they are not substitutes for the optimizer checkpoint when resuming training.

`--resume` requires identical campaign manifest and per-run metadata. It restores `latest.pt`; phase2step2000means no remaining optimizer updates before evaluation. Evaluation parses existing JSONL and skips seen questionIDs, supporting continuation after a clean row-boundary stop. Completed pairs are skipped only when both `progress.json` sayscomplete and `evaluation.json` is valid with`engineering:false`. All code facts are inspected, but **checkpoint tensors were not torch-loaded, checksummed anew, or restore-tested in this audit**. Do not promise bitwise-identical or portable resume until backup validation passes.

## Stop condition for this read-only assignment

Current state, graceful-stop mechanism, writer identities and critical checkpoint/input paths are documented. No cleanup is authorized for this worker to execute. Parent must obtain verified backup evidence before deleting remote originals.
