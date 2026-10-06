# First-update replay: runtime nondeterminism confirmed

Four fresh processes ran one production training update each on GPUs 0–3 of the
original H100 host. Two used V10 source; two used V11 source. All used the same
V10 step-0 checkpoint, original/swapped capture pair and historical numerical
settings. No development or final evaluation ran.

All four had identical starting weights and forward CE, MSE and total loss.
Within the V10 pair, the `up` gradient differed by 0.8472% in relative L2 norm;
within the V11 pair, it differed by 0.8066%. The resulting first AdamW updates
also differed (4.8184% and 4.4793% relative L2). The initially zero `down` gradient
and its resulting state were exact. This directly demonstrates process-to-process
backward/update nondeterminism under both versions. Two replicas per version
cannot estimate distributions or identify the responsible CUDA kernel.

All four processes exited successfully; the aggregate completed at
1791144603.222625. Twelve JSON metadata artifacts were retrieved and independently
validated. Private scratch tensors remain on the original host. The audit makes
no quality, speed, acceptance or general-language claim.

- Aggregate SHA-256: `3599d9d43eac00531d4f0ecccdbea75c45bdfce97c3fe9c8e6beb8b015e81882`
- Independent audit SHA-256: `e3377c4259b806f983115b15fb82360fae56ed380761ad1f7f30cc72364e9ab2`
- Raw metadata: `remote-evidence/first-update-diagnostic-v1/`
- Audit: `remote-evidence/independent-first-update-diagnostic-v1-validation.json`

V11 remains a failed, unevaluated attempt. The next candidate is an explicitly
protocol-amended evaluation successor frozen before any new development outcome.
It adopts the completed trajectory with exact provenance and finite/frozen-state
checks, retains every evaluation gate, and makes no causal training-budget claim.
