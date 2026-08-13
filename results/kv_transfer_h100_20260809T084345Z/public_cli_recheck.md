# Final H100 public CLI recheck

Date: 2026-08-09 UTC  
Run: `qwen3-0p6b-to-1p7b-h100-20260809T084345Z`

These commands used the final deployed harness through
`python -m router.research.real_kv_transfer` in the locked research project.

| Case | Invocation boundary | Observed output | Exit |
|---|---|---|---:|
| Fresh doctor | Final config plus a new immutable run directory | `passed=true`; H100 81,559 MiB, Ubuntu 22.04 x86-64, 26 CPUs, 221 GiB RAM, CUDA 12.8, BF16; L40S deviation warning | 0 |
| Stale default doctor directory | Final config plus a directory created by an older config | `run directory already belongs to a different config` | 2 |
| Latency after quality failure | Final retained run | `required prior stage 'evaluate' did not pass` | 2 |
| Final report | Final retained hot-storage run | `passed=false`, `outcome=quality_failure`; implementation checks pass, mapped top-1 is 0.61 against 0.80 | 1 |
| NFS final report replay | Persistent 7.1 GiB run after copying off hot storage | Same machine-readable `quality_failure`, 0.61 observed against 0.80 | 1 |
| NFS latency-gate replay | Persistent run after copying off hot storage | `required prior stage 'evaluate' did not pass`; no forbidden latency work started | 2 |

The observations establish the intended public acceptance behavior:

1. the supported H100 environment is usable;
2. immutable run manifests prevent cross-config reuse;
3. latency cannot bypass a failed quality stage;
4. the final public verdict is a quality failure rather than a setup or harness failure;
5. the retained NFS copy independently drives the same public report and gate behavior after leaving hot local storage;
6. five key hot/NFS artifacts match byte-for-byte by SHA-256: run manifest, evaluation, verdict, and both evaluate/report stage records.

Machine-readable replay evidence is retained in `nfs_public_replay.json`.
