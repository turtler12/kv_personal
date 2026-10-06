# 72B campaign: lower-learning-rate training complete; evaluation admission repair

Latest inspection at1791189121.3015: evaluation-v2 supervisor2536292 exited before
GPU admission with `independent preparation predecessor binding differs`. There
is no evaluation-v2 output directory, worker log/exit, supervisor JSON, or final
artifact. GPU0–3 are empty. Preserve the failed source, launch and log; never
relaunch evaluation-v2 or retrain the completed length-adaptation-v2 candidate.
The guard mistakenly expects the predecessor schedule hash inside a five-key
rejection dictionary; the successful preparation audit records that hash in its
separate `predecessor_schedule_sha256` field, which is already checked exactly.
New LOCAL evaluation-src-v3/output evaluation-v3 repair is being reviewed; it is
not yet deployed or launched. Same checkpoints and frozen scientific protocol.
Exact failed bytes and absence evidence are saved in
remote-evidence/length-adaptation-evaluation-v2-admission-failure-transfer-manifest.json.
See EVALUATION-v2-ADMISSION-FAILURE.md and the independent reproduction in
remote-evidence/independent-evaluation-v2-admission-failure-diagnosis.json.
Later launch status below is historical.

Post-timing lower-LR audit source *_v1.py was reviewed/tested but never deployed
or run because it targets the failed evaluation-v2. Preserve it. Root is preparing
new *_v2.py auditors for completed-lower-lr-adaptation-audit-src-v2 and future
evaluation-v3/audits-v1. Local validate_lower_lr_adaptation_development_v2.py is
also being prepared; its real preparation/training branch passes. These new
CPU auditors/validator are not frozen or staged yet. Run only after GPU timing
is terminal, with checkpoint tensors kept on the original host.

## Current live attempt

Original host: ubuntu@209.20.157.40. Root:
/home/ubuntu/cross-family-scale72-20261003. Protect the entire host192.222.52.111.
Service release was approved and completed; no further stop or deletion is needed.
Preserve all unrelated processes and disk data, including jobs on GPUs4–7.

New immutable training source length-adaptation-src-v2, output length-adaptation-v2.
CPU preparation2529445/2529446 completed exit0 at1791177533.4238813.
Independent CPU audit runner2529818 completed exit0 at1791177637.1800086.
Six completed metadata files were retrieved/hash-verified. Root independently
confirmed identical enriched schedule, assignment/order, identities, tokenizers,
supervision and non-optimizer config. Evidence:
remote-evidence/independent-length-adaptation-v2-preparation-validation.json.
Prepare DONEfd7cdcbb6870354200a6c1864e52e860475c1a8e19e46e1f1c575e47033b8315;
CPU auditfd5d22cd05ce0f6cc29c82e2d1d25de713aa2b1bf7a8a0dc32fc12c44c8ba3f6;
config6ff89fadd94c0de4a1a045342803f65372f42b2d06bdc0d6df361b6e05802257.

GPU phase launched exactly once at1791179162.9265497, supervisor2532603.
Inspect length-adaptation-v2-launch.json, -supervisor.json/log, then its smoke and
train log/exit/DONE files. Never launch a duplicate. Prelaunch GPUs0–3 each had
81080MiB free and no compute processes. Preserve PID2509666 on4–6 and2518292
on7. Supervisor holds/inherits h100-campaign.lock, runs a separate8K smoke, then
reloads the parent checkpoint and fresh optimizer for training. Inspect any
failure before a new immutable repair; never mutate or rerun an existing attempt.
Do not re-run completed CPU preparation or audit.

GPU smoke2532608 completed exit0 at1791179249.285413; training2532803 completed
all128 updates, exit0 at1791181185.8871741. Supervisor2532603 now records
training_complete_evaluation_pending. Eleven completed metadata files were
retrieved/hash-verified; independent local checks validate finite events/states,
32 updates per length, identical initial state hashes, frozen affine/stats at all
five checkpoints, changed residual parameters, and original27/27/26 placement.
See remote-evidence/length-adaptation-v2-training-transfer-manifest.json and
independent-length-adaptation-v2-training-metadata-validation.json.
Train DONE6848c74984ec7d82129719b269e35d80899f21957e92fe1d935cf0eb4d3a9a49;
state proofa1670b1b73820e67c79828b232d47981118c886ffc2ba91e8ac85915515b7771;
smoke DONEfdba0627002e1ba7bf60ec5ffed7ae20e25824a4793dd54ac999653d90192440.
Private checkpoints remain original-host only. Do not rerun any training phase.

The sole scientific change from length-adaptation-v1 is LR7.5e-6 →3.75e-6. Restart
from the same V13step1024 checkpoint, not the selected adaptation checkpoint.
Keep residual-only rank64,128 updates, exact v1 enriched schedule and seeds,
all losses/AdamW fields except LR, checkpoint steps0/32/64/96/128, inference
precision and placement unchanged. Separate8K smoke then fresh parent reload and
fresh optimizer. No new ridge fit or capture collection. See
PLAN.md and dev-next-iteration-analysis-v8.md. The strict v1 rejection is now
validated, and its audit has been staged at its canonical evaluation path.

Deployment receipt: remote-evidence/length-adaptation-v2-deployment.json.
Training manifest c0046c7fec7eb6b7a4d4c538539958acd09197abc69a93cb19f51e492c75a9a8.
Trainer1cae0338ba10ef12a20cbbc289e14a6242c20519e1254638577b92a09ced5403;
supervisor74bc0f3a963097d81f998cee1fc0cfb614992a662f1c4c3422831e49ee75e375;
preparation auditor36c2b66de9fa7ae05fe08ae49e9b911d2dbbcb5ae3e4a828d2d206eccb1e955d;
policy5736e781b23f7d6abb18005f3c9f610b1213fa8bdf8d6bce5befcc4dfd730acd.
24 targeted tests, Ruff/Pyright, compilation and independent critic review pass.
A prelaunch code-review bug was fixed before staging: schedule comparison must
occur after full metadata/counterfactual enrichment. The remote staged policy
was checked against actual predecessor hashes before preparation launch.

Evaluation source length-adaptation-evaluation-src-v2 is already staged once;
output length-adaptation-evaluation-v2 was launched exactly once for development
at1791181307.5681527, supervisor2536292. Inspect
length-adaptation-evaluation-v2-development-launch.json and -supervisor.json/log,
then -development.log/-development-exit.json and development artifacts. Never
launch a duplicate or stage again. Prelaunch GPUs0–3 were empty; unrelated
PID2509666 on4–6 and2518292 on7 were preserved. The supervisor first runs the
CPU in-place five-checkpoint state/hash proof before GPU admission. Evaluation manifest477c9e86305af19f618b41a1121e7f14649602acc1da282ab3d0f478eade5173;
evaluatorc65b04a8f7f302f80915700291615ba653a27a01aa27b78bcc3a34b47cf8f83d;
supervisora06e8844f47d0a246fb2109367079e320c350ee6b58abdf1ee240d9ab0c8bae4.
Use runtime-v2/bin/python; CPU tensor verification precedes GPU admission. Its
final config-equality guard received18 tests/Ruff/Pyright; root and independent delta review passed. The staged source is immutable.
Training is complete and evaluation is launched as above. The512-row selector,256-case
3840-row paired development, all79 gates and final audit firewall stay frozen.
Final is a separate phase, forbidden until all development gates and independent
raw-row validation pass. Final data remain unused.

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
