# 72B campaign: lower-LR evaluation v3 launched after admission repair

## Current live attempt

Original host ubuntu@209.20.157.40; root /home/ubuntu/cross-family-scale72-20261003.
Preserve the entire host192.222.52.111 and all unrelated workloads. Approved
service release is complete; no further stop or deletion is needed. GPU0–3 are
reserved for this experiment; preserve PID2509666 on4–6 and2518292 on7.

Completed training length-adaptation-v2 is unchanged and must never be rerun.
Separate8K smoke and all128 updates exited0; train DONE
6848c74984ec7d82129719b269e35d80899f21957e92fe1d935cf0eb4d3a9a49.
The sole scientific change from length-adaptation-v1 is LR7.5e-6 to3.75e-6,
starting again from V13step1024 with the identical enriched128-update schedule.
Same rank64 residual-only mapper, frozen affine/stats, losses, precision,
placement and checkpoint steps0/32/64/96/128. See dev-next-iteration-analysis-v8.md.
Training manifest c0046c7fec7eb6b7a4d4c538539958acd09197abc69a93cb19f51e492c75a9a8.

Failed evaluation-v2 supervisor2536292 stopped before any GPU admission/output.
It expected the predecessor schedule hash inside a five-key rejection dictionary;
the valid preparation audit records that hash separately. Preserve failed source,
launch and log. Do not relaunch evaluation-v2. Exact metadata, absence evidence,
and independently reproduced diagnosis are in
remote-evidence/length-adaptation-evaluation-v2-admission-failure-transfer-manifest.json
and independent-evaluation-v2-admission-failure-diagnosis.json. See
EVALUATION-v2-ADMISSION-FAILURE.md. No quality/timing outcome was produced by v2.

New immutable length-adaptation-evaluation-src-v3 writes only to
length-adaptation-evaluation-v3. Its science is byte-identical to evaluator-v2
except the campaign/output name. Supervisor fixes the metadata shape while
retaining exact separate schedule verification and binding all failed-v2 evidence.
Manifest971bc83d13ebeeb0c3700f21b0542cdd84a67caa11764c20e51c43da8289330d;
evaluatorc34ffe9d530147135e5dfc22adfa8ba814bf784c3d4f8fcd2ccb9af47712c3d5;
supervisorb8b5e5cb7c943c40d09df803c5d3394ac5b724e09e9663aaff18fb6f860238db.
Deployment completed at1791191761.5253558; do not stage again or mutate sources.
22 targeted/inherited tests, Ruff/Pyright and independent critic review pass.

Full original-host CPU preflight completed at1791191837.025434, validating
metadata, failed attempt, all five private checkpoint hashes/states, frozen
parameters, training order and source provenance. CUDA was not initialized.
Receipt remote-evidence/length-adaptation-evaluation-v3-cpu-preflight-v1.json
SHAe42392a8dc7da475f8bad95dda3d214d6199efa4585e27ebf76aa29def8cfac0.

Development launched EXACTLY ONCE at1791191869.5746257, supervisor2552433.
Inspect length-adaptation-evaluation-v3-development-launch.json and
-development-supervisor.json/log, then -development.log/-development-exit.json
and development/DONE.json. Never launch a duplicate. Latest snapshot1791194622
confirms supervisor2552433 and worker2552557 healthy on exactly GPUs0–3. All five
checkpoint-selection passes completed; paired development reached234/256 cases in the8K bucket.
No runtime error or terminal outcome is recorded. Do not read partial accuracy
as a result or run post-timing CPU audits while the GPU stage holds the lock.
Preserve snapshots/length-adaptation-evaluation-v3-status-1791194622.json.
Prelaunch GPUs0–3 were each81080MiB free;
unrelated GPUs4–7 jobs preserved. Source+mapperGPU0, receiver27/27/26 onGPU1–3.
The supervisor acquires h100-campaign.lock and retains it through the GPU child.

## Ready post-timing validation

Staged immutable completed-lower-lr-adaptation-audit-src-v2, NOT YET RUN.
Manifestb199cd253980e52eea9e78f6dd8ee367afccaa1f0b724cf6b341b4b6307883a1;
run_completed_lower_lr_adaptation_audits_v2.py
9cf956d174a84b44318d769a7d4769ec536c52bd1cc1b3d0753b4d1dc7e1e174;
run_completed_lower_lr_adaptation_decode_audit_v2.py
70186acd894eef9b1143b3826c0a1491feb71863d0f0888f096b5df63e5663b2.
Both scripts require hidden CUDA, terminal GPU timing, exclusive new outputs and
shared lock. Run sequentially only after the current GPU evaluation is terminal,
using runtime-v2/bin/python. They write four metadata products to
evaluation-v3/audits-v1; checkpoints/tensors stay on this original host.
Preserve local earlier lower-LR audit *_v1.py, which were never deployed/run.
19 targeted tests, Ruff/Pyright and independent read-only review pass.

Local strict validator validate_lower_lr_adaptation_development_v2.py frozen SHA
b9fc7d77a77110d77817579a2f8a44b3b98b3d5d80d7c8da0e8d6f4fb97526e9;
testsf946c42d3718cf5d98cee9f7148fc12de029970856cb5dff44bfe0057715d016.
8 tests, Ruff/Pyright/compile and independent critic review pass. Root ran its
real preparation/training/failure branches successfully. Full validation pending
completed selector, all3840 paired rows and CPU audits. Evidence:
remote-evidence/local-evaluation-v3-repair-validation.json. Do not fabricate
missing results or promote the candidate from partial outputs.

Retrieve completed JSON/generated raw rows only. Reuse already-local paired
cases after exact remote SHA match; do not retrieve frozen datasets or schedule
text. Run the strict validator, then save new PNG/PDF plots/RESULTS.md. The frozen
512-question selector,256 paired cases,79 gates and independent final firewall
remain unchanged. Final is a separate phase, UNUSED and forbidden until all
independent development gates pass. Preserve any rejection; next training change
must be justified by development only. Existing heartbeat stays active.

## Latest validated result and delivered artifacts

length-adaptation-v1 and length-adaptation-evaluation-v1 completed. Do not rerun.
Selected adaptation update64, checkpoint
7516199cf277d73854baf32d8c7f8dc1ca771cd3684f65726a517b17249d3174.
Short selector496/512; sparse1K/2K/4K/8K counts63/63/61/59 of64; native63/63/64/64.
Dense and sparse saved output IDs/termination flags agree everywhere. Four frozen
gates fail: changed wrong-source controls at1K/4K (14/16),8K sparse recall and8K
native gap. Scientific rejection is valid; no fresh final ran.8K median first-logit
517.72ms versus2180.17ms,76.25% paired savings. Every timing includes fresh source
prefill+cold metadata. Native3H100 versus transfer4H100; not equal-GPU throughput.
Synthetic recall only,8 shared fact sets per length, adaptively reused development.
All1K–8K lengths were represented in the selected checkpoint's training.

Strict audit: remote-evidence/length-adaptation-evaluation-v1/independent-development-validation.json,
SHA01503a36264fdfbabe48b7d3630ab78455783298a3712f93604fe3a1ce02780b.
It rechecks all3840 paired rows, all5×512 selection rows, controls, hashes,
checkpoint/config/placement and independently recomputes quality and paired timing.
Validatorvalidate_length_adaptation_development_v2.py:
a67859d48d1af89a52d0cb3a87f372598d38dcea7f5e1185b048a43d53fb9bb3.
17 tests/Ruff/Pyright and root/critic review pass; plotter reproduced the full audit.
RESULTS.md and DEVELOPMENT-length-adaptation-v1-RESULTS.md contain the report;
development-length-adaptation-v1-quality/latency PNG/PDF are saved and visually
verified, including Poppler PDF renders. Delivery evidence:
remote-evidence/length-adaptation-v1-delivery-validation.json.
The producer omits terminal EOS IDs: saved answers/IDs, recorded termination flags
and forward/cache traces are verified, but omitted terminal IDs cannot be recovered.

## Preserved CPU audit failure and repair

Post-timing audit-v1 failed with stale serialized source_tokens in all256 padded
cases. Actual re-tokenized source/target/suffix counts matched the raw run. The
successful V13 tokenizer audit had recorded exactly the same stale IDs. No GPU
output, frozen dataset or scientific gate changed. Preserve failed runner2516128,
child2516129 and completed-length-adaptation-cpu-audit-run-v1, failed source
completed-length-adaptation-audit-src-v1 and failure/diagnostic receipts.

Repaired immutable source completed-length-adaptation-audit-src-v2 has manifest
da507e020e2c08e40eac638051086c40f9dfe4ec323e12a9ac764d44897edaea. Runner2527012
launched once at1791177057.0380056. Tokenizer/checkpoint child2527013 exited0 at
1791177133.2147448; decode child2527189 exited0 at1791177148.4650087. All four
products under length-adaptation-evaluation-v1/audits-v2 were retrieved and
hash-verified;14 metadata/receipt files,21636bytes. See
remote-evidence/completed-length-adaptation-cpu-audits-v2-transfer-manifest.json.
The repair pins stale IDs to BOTH tokenizer hashes in the strict V13 audit,
checks fresh actual geometry against3840 rows, and rehashes private tensors in
place. No private checkpoints/tensors or frozen dataset text were transferred.

## Boundaries and continuation

No transfers of previously denied private checkpoints/tensors. Never retrieve
frozen datasets or prepare/schedule.json text; completed audit/hash/count metadata
and raw generated results are allowed. Already-local paired cases may be reused
only after matching original-host hashes. Preserve all failed attempts.
Source+mapperGPU0; Qwen80layers onGPU1/2/3 as27/27/26. BF16 frozen LMs/SDPA,
FP32 trainable mapper, folded BF16 dense/sparse chunk8 inference. No CPU/disk offload.
Use the same selected checkpoint/config for quality and timing, preserve native
placement, and count fresh source prefill/cold metadata. No quality claim from
partial outputs. Do not tune final; any later final test must be fresh and disclosed.

Earlier14B/32B sparse/scaling/speed campaigns are complete; never rerun them.
Keep the existing heartbeat active. Pause only after requested success and validated
results are delivered. Quiet while unchanged. Historical timeline, failed attempts,
prior guards and all V13 evidence are preserved in
history/CONTINUATION-before-length-adaptation-v2.md and its linked records.
