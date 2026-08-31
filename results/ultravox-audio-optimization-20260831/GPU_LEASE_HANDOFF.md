# Dual-H100 lease handoff integration

## Scope and observed contention pattern

This change is local design and test work only. It did **not** contact the H100
host, launch a CUDA process, replace a running script, or modify a remote file.

The retained campaign log shows independent Qwen launches repeatedly replacing
one another on both GPUs. Their compute PIDs changed across launches, and a
long-lived remote `bash -s` scheduler could create a new process inside a
momentary zero-compute-PID gap. The old driver correctly left every Qwen process
alone, but its four pre-acquisition checks could be reset forever by that launch
pattern. A filesystem lock would not solve this because the independent launchers
do not share the audio campaign's lock protocol.

## Handoff protocol

`run_remote_campaign.sh` now performs this sequence inside the process group that
`supervise_remote_campaign.sh` already creates with `setsid`:

1. Wait indefinitely until one ownership snapshot reports zero compute PIDs.
   Exact `bash -s` scheduler PIDs are logged as non-owning observations, so a
   parked scheduler cannot starve acquisition. A failed `nvidia-smi` compute
   query is never interpreted as idle.
2. Immediately start `gpu_dual_lease.py` as a child in the same audio process
   group. The helper repeats both observations before initializing CUDA, records
   scheduler PIDs in atomic readiness metadata, and gates only on CUDA ownership.
3. In one process, retain the primary context and allocate the configured reservation on GPU
   0, recheck ownership, then do the same on GPU 1 and recheck again. The helper
   publishes `.gpu-lease.ready` with atomic `os.replace` only after its PID is
   visible through `nvidia-smi` on both requested GPU UUIDs.
4. Start the existing outer process-group guard, now lease-aware, validate atomic
   readiness once, and immediately begin model loading. The first operational run
   showed that the independent scheduler ignored a low-memory lease after 90
   seconds, so waiting did not improve safety and left the GPUs looking idle. The
   lease's one-second witness and outer three-second guard run throughout the
   entire campaign and still stop only audio work on any later collision. On the
   helper's first ownership probe that sees any additional CUDA PID in the audio
   PGID, it allocates a one-byte replacement on each GPU and frees each 16-GiB
   allocation. The helper PID, retained primary contexts, readiness file, and both
   fail-closed ownership witnesses remain live. This prevents the helper reservation
   from combining with balanced BF16 70B placement at roughly 70 GiB per GPU.
5. Treat the lease PID and later campaign CUDA PIDs as owned only when their live
   PGID equals the audio driver's PGID. An exact `bash -s` scheduler is observed
   and recorded but neither blocks the lease nor terminates active audio work. If
   it later launches CUDA compute, the existing one-second helper and three-second
   outer guards detect the foreign compute PID. Any such PID, PID that disappears
   between the `nvidia-smi` snapshot and PGID lookup, lost lease, malformed
   inventory, or failed compute ownership query writes the first contention marker
   and terminates only the audio process group. The existing supervisor then
   quarantines and retries. No foreign PID or scheduler is signaled.
6. On every normal, error, signal, or contention exit, the driver stops the guard,
   stops and reaps the lease, removes readiness, and releases the driver lock. The
   helper also frees both allocations and releases both primary-context references
   in reverse order. On `SIGKILL` or host failure, the kernel/driver reclaims the
   process CUDA resources, and a later driver removes stale readiness before use.

The helper defaults to one application byte per GPU. This campaign explicitly
requests 16 GiB per 80 GiB H100 so cooperative launchers see a material reservation
during CPU-side loading. The patched BF16 70B model is about 140 GB and balanced
placement can approach 70 GB per device, so the reservation is not retained after
campaign CUDA work becomes visible. Readiness atomically records the initial and
current bytes per GPU, handoff UTC time, and triggering same-PGID worker PID(s).
Before handoff the time is null, the worker list is empty, and both byte counts are
16 GiB. After the one-time handoff current bytes is 1. CUDA context and driver
metadata still consume implementation-dependent memory, but the helper PID and
primary contexts remain stable without Torch, Transformers, model weights, or pools.

## Exact deployment integration

Do not edit a remotely owned driver in place. At the next normal supervisor
lifecycle boundary, after confirming no audio driver owns `.driver.lock`:

1. Read the current remote `run_remote_campaign.sh` and merge only the lease
   hunks, preserving any newer campaign stages.
2. Copy `gpu_dual_lease.py` beside the driver at
   `$HOME/ultravox_campaign/overnight-audio-20260831/gpu_dual_lease.py`.
3. Keep `LEASE_HELPER="$RUN/gpu_dual_lease.py"`. Do not point it at a mutable
   checkout path.
4. `supervise_remote_campaign.sh` gives each attempt a separate `setsid`
   process group and quarantines only attempts carrying `.contention-abort`.
   Before quarantine or retry it retains that PGID, sends SIGTERM, waits up to
   five seconds, then sends SIGKILL only to surviving members of the same
   audio-owned group. This closes the observed case where a CPU-side 70B loader
   outlived the driver shell after the guard's first SIGTERM.
5. Before replacing the queued audio attempt, run CPU-only checks against the
   merged files:

   ```bash
   bash -n run_remote_campaign.sh
   bash -n supervise_remote_campaign.sh
   python -m py_compile gpu_dual_lease.py
   python -m unittest test_gpu_dual_lease.py -v
   ```

6. Stop or replace only the queued **audio** process through its supervisor's
   normal lifecycle. Do not signal, pause, renice, or otherwise alter a Qwen PID or
   scheduler. Relaunch the audio supervisor normally. The first real lease is GPU
   work, so it is deliberately not part of local or remote preflight.
7. Confirm logs show, in order, the zero-owner snapshot, atomic dual-GPU readiness,
   one readiness validation, and immediate model loading under both continuous
   guards. Preserve the helper SHA-256 already added to `environment.txt`.

`RESUMABLE_RIDGE_SWEEP.md` remains compatible. Its proposed multi-arm runner and
its own one-second witness accept same-PGID compute, so the lease is an owned PID,
not foreign contention. If that runner is deployed later, retain both witnesses
and the outer guard.

## Validation without GPUs

`test_gpu_dual_lease.py` is CPU-only. It covers strict CSV parsing, same-PGID versus
foreign ownership, parked-scheduler tolerance and recording, exact two-GPU coverage,
the one-byte default and configured allocation propagation, one-time shrink only
after an additional same-PGID CUDA PID, handoff readiness metadata, foreign-PID
fail-closed behavior, reverse cleanup after full and partial acquisition, atomic
readiness, first-witness contention markers, shell syntax, immediate-start ordering,
same-process-group launch, and the prohibition on signaling a foreign PID. It does
not invoke `nvidia-smi`, load `libcuda`, or initialize CUDA.

## Residual risks and deliberate fail-closed behavior

- CUDA has no transactional cross-device context-acquisition primitive. The two
  configured allocations are sequential. A foreign launch can therefore overlap the
  few instructions between them. Checks run before acquisition, after each GPU,
  and before readiness. Such a race produces no accepted campaign work, releases
  only the lease, marks contention, and never signals the foreign job.
- Shrinking also replaces the two allocations sequentially. The one-byte allocation
  is created before its 16-GiB predecessor is freed, preserving CUDA visibility and
  the primary context. Any CUDA API error aborts audio work rather than claiming a
  successful handoff, and normal cleanup releases whichever allocations remain.
- A scheduler that ignores visible compute owners can still launch after the lease.
  The scheduler process alone remains harmless; once its foreign CUDA PID becomes
  visible, both audio witnesses abort only the audio group. The one-second and
  three-second polling intervals bound detection rather than preventing overlap.
- Scheduler recognition intentionally preserves the existing exact `bash -s`
  contract. A scheduler with another command line is caught when it creates a
  compute PID, not necessarily before. Broad process-name matching could disrupt
  or reject unrelated shell sessions and is not introduced here.
- `nvidia-smi` visibility can lag or transiently fail. The helper allows up to 15
  seconds only for its own PID to become visible. All other query failures abort or
  keep the campaign queued. This can create false-negative acquisition attempts,
  never false ownership.
- A short-lived process can disappear between `nvidia-smi` and its PGID lookup.
  That ambiguous snapshot aborts only the audio group rather than assuming the PID
  was harmless. The vanished PID is never signaled, so unrelated work remains
  protected at the cost of a conservative retry.
- The primary CUDA context has driver-dependent overhead beyond the configured
  allocation. Confirm actual memory on the target driver before operational use.
  Do not relax the ownership checks in response to overhead.
- MPS, MIG remapping, container PID namespaces, or restricted `/proc` visibility
  can make PID/UUID/PGID attribution incomplete. The current helper rejects those
  conditions. Supporting them requires a separately reviewed ownership protocol,
  not a fallback that assumes idle.
