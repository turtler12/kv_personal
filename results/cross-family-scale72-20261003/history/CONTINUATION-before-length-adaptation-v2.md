# 72B campaign: long-context development rejected; independent audit repair

Current update: length-adaptation-evaluation-v1 completed256/256 cases and3840
paired rows. Worker2509094 exited2 at1791168784.8523333; supervisor2508965 is
development_rejected. Selected adaptationstep64, checkpoint
7516199cf277d73854baf32d8c7f8dc1ca771cd3684f65726a517b17249d3174,
won short-context selection496/512. Four frozen gates fail: changed wrong-source
controls at1K and4K, plus8K sparse recall andnative gap. Raw counts sparse
63/63/61/59 of64 versus native63/63/64/64. These are provisional until the full
independent CPU-backed validation passes. No final test ran. Nineteen completed
result/raw-output files were retrieved and hash-verified; paired cases were
reused from already-local V13 bytes after matching the remote hash. See
remote-evidence/length-adaptation-evaluation-v1-development-transfer-manifest.json.

Post-timing CPU audits launched once: runner2516128, source
completed-length-adaptation-audit-src-v1, run receipts
completed-length-adaptation-cpu-audit-run-v1. Worker2516129 exited1 at
1791169796.8633022 with tokenizer_audit line298: paired token geometry differs.
No audit product was written and decode never launched. Preserve this failed
attempt; do not rerun or mutate it. Failure logs/receipts were retrieved under
remote-evidence/completed-length-adaptation-cpu-audit-run-v1 and bound by
completed-length-adaptation-cpu-audit-v1-failure-transfer-manifest.json.
Root CPU-only diagnostic independently re-tokenized all256 cases. The only failed
v1 audit clause is the inherited serialized source_tokens field (159), stale after
length padding; actual source/target/suffix counts match every checked raw sparse
row. The successful V13 audit explicitly recorded these same256 stale IDs.
Preserve frozen case bytes and audit actual geometry instead; diagnostic evidence
is remote-evidence/length-adaptation-tokenizer-audit-failure-diagnostic.json.
The reviewed CPU audit repair is staged as completed-length-adaptation-audit-src-v2,
manifest da507e020e2c08e40eac638051086c40f9dfe4ec323e12a9ac764d44897edaea.
18 tests, Ruff, Pyright, compilation, root and independent critic review pass.
Auditor838a99f9ed9091046075d086da1aafb3a4bafad442a5a26fe229b21035a1c674;
decode4205268b28458aad9cda23f2e47d759bad8b162ebc71599fdf2ccc5871e45835.
Launched exactly once at1791177057.0380056: runner2527012, receipts
completed-length-adaptation-cpu-audit-run-v2. Outputs are only under
length-adaptation-evaluation-v1/audits-v2. Inspect those receipts; never duplicate.
mapper_drift_impl owns the local independent validatorv2 repair.
Preserve all GPU results, frozen data, controls, precision and selection. Review
and validate the repair before one CPU-only attempt; no GPU rerun is needed to
repair an audit implementation defect. Native/transfer quality and latency must
remain provisional until all independent checks pass. dev-next-iteration-analysis-v8.md
proposes halving adaptation LR only, conditional on this strict rejection audit.
Local next-candidate preparation is authorized; no next GPU run before the audit. Unrelated PID2509666 on
GPUs4–6 and PID2518292 onGPU7 remain untouched; GPUs0–3 were empty at
1791176803.965877. That prelaunch snapshot recorded absent v2 directories; the later launch above supersedes it.

V13 completed development256/256 with3,840 paired rows, exit2 at1791151744.6147144.
No final test ran. Independent validation passed; scientific acceptance failed.
All nine private checkpoint payloads were rehashed in place. CPU audits verified
actual tokenization and decoded4,608 selection rows plus3,840 paired rows.
Strict audit SHA256949881f84ff73fffa3dd0528d69c556fbcbf6f12cc57875ed6c5a533ad22486a.
The selected step1024 is3129108a3321e101227efcaa7806a0ce9b7090ba60d7c34edb483ecb51a73fa5.
Sparse counts1K/2K/4K/8K:63/61/60/57 of64; native63/63/64/64. Paired median
first-logit savings48.07/64.94/72.39/76.22%. Seven quality/control/parity gates fail.
One8K question differs between dense and sparse in allthree repeats. Preserve V13;
do not rerun or report it as final success. Source/evaluation policy were unchanged.

RESULTS.md, DEVELOPMENT-v13-RESULTS.md and development-v13-quality/latency PNG/PDF
are saved and visually verified. The delivery evidence is
remote-evidence/development-v13-delivery-validation.json. Original long-caption
layout artifacts are preserved in history/figures-v13-layout-v1. EOS terminal IDs
were omitted by the producer: decoded answers/IDs, recorded termination flags and
forward/cache geometry are checked, but the omitted EOS ID cannot be recovered.
The figures/report disclose synthetic recall and2K–8K extrapolation, adaptive V11
adoption, first-logit scope, and native3H100 versus transfer4H100 resources.

## Active successor: bounded long-context adaptation

Original host remains ubuntu@209.20.157.40; root
/home/ubuntu/cross-family-scale72-20261003. New immutable source
length-adaptation-src-v1; output length-adaptation-v1. CPU preparation2498659/2498660 completed exit0 at1791160181.6226192. The independent
CPU auditor2498853 exited0 at1791160248.5208046. Its audit SHA256 is
1fabe152946deb1926dbcc15965cbd15143e4fe1a9df3a9d14fff2eed48db55a; prepare DONE
f28479d6dc7eea7d80df3fd05152b4316719857f4da174991e9ab69deed1cba2. Six completed
metadata receipts were retrieved/hash-verified; no schedule text transferred.
GPU phase launched exactly once at1791160290.268381: supervisor2498997, smoke
worker2499002. The8K paired backward smoke exited0 at1791160382.6348872.
Its finite-gradient, exact-frozen-state, changed-residual and27/27/26 receiver
placement checks passed; peak reserved memory was69.668GiB onGPU0. The three
completed smoke JSON receipts were retrieved and independently hash-validated
in remote-evidence/independent-length-adaptation-v1-smoke-validation.json.
Smoke DONE SHA2567c4e9f5e4fa825161d664048e3dbe8fbef4f47a89fd32652b3ceedba371d7a45;
result4eb8595fe3aca716a179c23277b7f58e99bea950c8dfcd6bd99bce3d3eab622b.
Training worker2499198 completed all128 updates and exited0 at1791162411.3465817.
Supervisor2498997 now records training_complete_evaluation_pending. Eight completed
metadata files were retrieved with byte-count/SHA256 verification; independent
local metadata validation passed, with32 updates at each1K/2K/4K/8K and all recorded
metrics/state checks finite. See remote-evidence/length-adaptation-v1-training-transfer-manifest.json
and independent-length-adaptation-v1-training-metadata-validation.json. Train DONE
SHA256a62df9a8959853754719e0c97a2c1e6bc0caa2170d63361fe8934d666e87b834.
All five private checkpoints stay on the original host. Actual tensor verification
is performed by the evaluation supervisor before GPU admission.

Development evaluation launched exactly once at1791165610.6956139 with supervisor
2508965. Source length-adaptation-evaluation-src-v1 and output
length-adaptation-evaluation-v1. Inspect length-adaptation-evaluation-v1-development-launch.json,
the -development-supervisor.json and -development-supervisor.log, followed by
-development.log and -development-exit.json. Do not duplicate. The supervisor
uses runtime-v2 Python, initially hides CUDA for in-place tensor verification,
then holds/inherits h100-campaign.lock and admits empty GPUs0–3 only.
Prelaunch snapshot1791165590.3723576 confirmed0–3 empty with81,080MiB free each;
unrelated PID2502095 occupies GPUs4–6 (19,108/42,114/36,170MiB). Preserve it.
Snapshot1791165724.558801 confirms the CPU tensor proof passed and worker2509094
is loading the frozen models on0–3. Supervisor status is running/development;
no failure or exit receipt exists. Allfivecheckpoint hashes and completed-training
bindings appear in verified_training. No new quality result or final test exists yet.
Root independently matched this admission snapshot to the retrieved completed
training and immutable source hashes; evidence is
remote-evidence/independent-length-adaptation-evaluation-v1-admission-validation.json
(SHA256e7fa0231d87838e885a1fa78d35b3f93e6e10f32ba39582bfc52da1ba497b801).
Snapshot1791165828.516343 records434/512 rows in the first selection checkpoint,
with a healthy worker and no failure/exit/final artifact. Do not treat partial
selection outcomes as a completed quality result. Shared-host PID2502095 remains
outside the selected GPUs; retain the admission inventory for latency reporting.

Latest heartbeat snapshot1791167974.492511 confirms allfive512-row selection
products are complete and paired development is212/256 cases (3,189 raw rows,
including the next partial case). Worker2509094 remains active onGPUs0–3;
no failure, exit or final artifact exists. An unrelated successor PID2509666
now occupies GPUs4–6 and remains untouched. See
remote-evidence/snapshots/length-adaptation-evaluation-v1-status-1791167974.json.
No post-timing CPU audit or duplicate job was launched. Wait for terminal paired
evaluation before audits, result retrieval and independent validation.

Manifest14dfb3a61bbe3dddb2035f82005aacaa122181ac4def3756f094eb69cf6ffe23;
trainer a4adb1da8d2684ae722c5a0604cae8a6de1880cd93ca46802e702557cdba7e7d;
supervisor c6403943a7b78ea7495d355a172aa4d3ea2c4f50be8e522d8c7890ff0c1c12e2;
CPU auditor f9b34ba1b256f70b052c8b95eb547ac0c4717eeaf324f84c0735b737d869433a;
policy076c6fc7b7ff1b176879779f3e42cc62f893c5f1297fcf6c6c973a4f86ef4520.
Source imports exactly immutable src-v10 production helpers. Combined21 targeted
tests, Ruff/Pyright/compile and independent prelaunch review passed. The policy
and independent V13 audit were staged; no datasets, captures or tensors transferred.

The candidate warm-starts V13 step1024, freezes affine/normalization/layer mapping,
and trains residual down/up only for128 updates. One visit per128 frozen training
identity, balanced32each1K/2K/4K/8K. Assignment seed202610041; separate order
seed202610042. Original/swapped16-question/32-token CE+0.05MSE supervision,
same7.5e-6 AdamW. Capture one pair on demand, discard it; no disk capture collection.
A separate8K paired backward smoke must pass finite/frozen/memory/placement checks;
training reloads the parent checkpoint with fresh AdamW. Checkpoints0/32/64/96/128.
No causal length-effect claim;1K–8K will now be represented in training.

Preparation, smoke and training are complete; do not rerun them. Development is
launched as described above and preserves any failure. Inspect failures before any
repair; use new immutable source/output versions. Retrieve only proof/hash/count
metadata, not schedule text or private tensors. Do not stop other jobs.

The existing512-row short-context selection rule and full256-case3,840-row paired
development gates remain fixed, including dense/sparse parity and allcontrols.
Same selected checkpoint/configuration for quality and timing; fresh source and
cold metadata; original3receiverGPUplacement. Only fully accepted development
may use the frozenunusedfinalset. The evaluation wrapper and separate-phase
supervisor were staged once at1791162027.2205107 while training continued. They
were subsequently launched once as described above. The source is immutable length-adaptation-evaluation-src-v1;
see remote-evidence/length-adaptation-evaluation-v1-deployment.json. Do not stage
it again or mutate its files. The frozen
manifest is af4169b96faba65fc112aec1c69b85608d5736fc72b0cb616e8a64d1e75a4fb0;
evaluator26e85d5f820302b26682c61a32c0a8c916550496eb1670366df22b4ed38e3598;
supervisor66949443bb24cbea37d271ee9fb6a094dc2130c8212674ba629eec50e6fc3a0b.
Root and independent critic reviews,14tests,Ruff,Pyright and compile pass.
The production-owned selection summary is not written twice; accepted development
uses a separate non-circular check and stops pending independent audit. Final is
a distinct phase requiring a completed independent raw-row audit receipt.
Read EVALUATION-length-adaptation-v1-READINESS.md for validation requirements.
The independent completed-development validator is reviewed and ready. Its SHA256
is3fecbb22b639ca43638ec674947c5600c20497baa2e53bce9524a5f38ca861c9;
tests e9c167d854de36e30d3fb1b402b0db810bb280041b5158570e9870ada2fa0ab1.
Eleven targeted tests, Ruff/Pyright/compilation, real completed-training metadata
checks and independent critic review pass. Full validation must wait for the
completed GPU and post-timing CPU products. See
remote-evidence/local-length-adaptation-result-validation-readiness-v1.json.
The plotter plot_length_adaptation_development_v1.py is prepared and lint/typecheck/
compile clean, but has not generated any new figures. It requires a reproducible
strict raw-row audit; inspect its rendered PNG/PDF before delivery. Selectedstep0
is explicitly distinguished from a checkpoint that received length adaptation.
The
original-host post-timing CPU auditors passed15tests, Ruff, Pyright, compilation
and independent critic review. Their hashes are a3388054275acbcbcfd582671c07ee46e586d88895cdab173ca93d5ada519037
and4f08367d6022024a9a8e3732579ddbe46146abe7878b382cb9b915025f8f6eff.
They were staged once at1791165709.9988046 in immutable
completed-length-adaptation-audit-src-v1, manifest
047f6f1260c1a5d5857c6d5fe5fcace626ce84cdce3e432f0ea2343924a9b240.
See remote-evidence/completed-length-adaptation-audits-v1-deployment.json.
They have not been run. Run them only after GPU timing is terminal,
under the same lock, then retrieve metadata/raw outputs and independently validate.
Do not manufacture acceptance metadata. The evaluation supervisor already uses
runtime-v2/bin/python because CPU guards import Torch.
See dev-next-iteration-analysis-v7.md and PLAN.md. Keep heartbeat active.

## Boundaries and completed audit receipts

Preserve all failed attempts/private tensors and the entire protected192.222.52.111
host. Service downtime was approved andcompleted; no additional stop orapprovalneeded.
V13 CPU audit workers2497738/2497818 both exited0 at1791159595.426662/
1791159618.6658974. Source completed-v13-audit-src-v1, logs/exit receipts
completed-v13-cpu-audit-run-v1. Outputs were retrieved in
remote-evidence/completed-v13-cpu-audit-transfer-manifest.json. Do not rerun.
All previously denied dataset/checkpoint transfer boundaries remain in force.

## Historical V13 running/prelaunch state

V13 GPU evaluation launched exactly once at **1791148204.6439595**
(2026-10-04 21:10:04 UTC). Supervisor **2480788**, development worker **2480819**.
It admitted GPUs0–3 empty with 81,080 MiB free each and holds h100-campaign.lock.
Latest snapshot `remote-evidence/snapshots/v13-gpu-running-status.json` at
1791148299.1199508 confirms worker2480819 actively occupies GPUs0–3 (22,411 /
48,589 / 46,209 / 46,907 MiB) in development, with no final. GPUs4–7 are empty.
The initial admission snapshot is `remote-evidence/snapshots/v13-launch-status.json`.
Read the live supervisor and logs; do not duplicate or rerun preparation.
Source remains immutable **src-v12**, output **campaign-v13**, actual production
evaluator **src-v10**. V11 stays failed/unevaluated; V12 prepared/unevaluated.

Completed V13 CPU proof worker **2480614**
passed all nine checkpoint hash/frozen/finite/order checks. Proof SHA256
`68971c98dab3ff55d4823495f04a9dda86e03a96d49834a9f5e7a0ea3dce5eb4`;
adoption SHA256 `adad7bbcca63216757445dc7fce0a3cfbc5a9cc1551616aa0c03d04edebc68dc`.
Root independent prelaunch audit passed and independently recomputed the two-pass
case order and metadata bindings; SHA256
`705d3110c2797a2dd51a8c05d000e76e62213668d7b10f89211d357eded949c7`.
Five completed preparation JSON files were retrieved; 26 inherited non-tensor
files were reused from already-local V11 bytes after exact remote adoption hashes.
No dataset/capture/checkpoint tensor payload was transferred.

Local-only V13 validators are now ready: validate_results_v13.py SHA256
`6d43d687506c96b9d62b7ad5b041f16edb17ead1103ffccccca54f2291e19c12`,
validate_development_v13.py SHA256
`82479678ecb3dbc3e8e5a3a95394c0dda951c43571eca6bb81199c1ac7b9eb3a`.
Their lineage/tamper fixtures, completed V10 raw-row regression, compile/Ruff/
Pyright passed. They have not yet run on completed real V13 results. Before
reporting, review these wrappers against completed evidence and adapt the
original-host post-timing tokenizer/checkpoint/output-decode audit wrappers to
the V13 adoption schema (existing V11 wrappers are unused and cannot be run
unchanged). Wait until GPU timing is complete before CPU hashing/tokenizer audits.
Retrieve only allowlisted completed result/raw-output/audit metadata, validate
same selected checkpoint for quality/timing, then generate adaptive-candidate
research PNG/PDF figures and report. Do not claim causal second-pass benefit.

## Historical V13 preparation

**Current successor is src-v12/campaign-v13.** V12 CPU preparation passed all
nine checkpoint checks, but final source review found two supervisor guard gaps.
Preserve src-v11/campaign-v12 as superseded before any GPU evaluation. V13 repairs
explicit accepted-verdict/selection/fresh-development checks and stale stage-log/
exit admission, with unchanged scientific policy and inherited V11 trajectory.
See ADOPTION-v12-GUARD-REPAIR.md. V11 remains failed and unevaluated; V12 remains
prepared and unevaluated. No final outcomes have been used.

V13 source manifest SHA256
`6dc0a9a28ca4cd3ce1eee332bcd49992617676a3b2f4e155c7e34a9f6bb519ad`;
supervisor `e3109f2fd99bb7d28911049e11f75e54c35c516e7824bb539e35e0946b74cfe8`;
proof `4ecf995cdc07c5d7c62e547ff41ff561a9af63b75c27201baf686aece8245e35`;
template `6a1f4d4caaaafd23cf942eb2fc630d64e7791d0d6dfbefc96824100eb4024015`.
Six focused tests, compile, Ruff, Pyright and independent review pass.
CPU preparation **2480613** launched once at1791148120.3070965. Inspect
prepare-v13-supervisor.json, prepare-v13.log, campaign-v13-adoption-proof.log
and campaign-v13/adoption-proof.json and adoption-preparation-DONE.json.
No V13 GPU evaluation has launched yet. Never duplicate preparation. After
independent completed-proof validation, launch exactly once with
`python3 -u /home/ubuntu/cross-family-scale72-20261003/src-v12/supervise_v13.py --phase gpu`.
The shared lock, exact parent bindings and idle-GPU admission remain mandatory.

## Historical V12 adoption preparation

The four first-update replicas completed successfully; aggregate finished at
1791144603.222625. Independent audit SHA256
`e3377c4259b806f983115b15fb82360fae56ed380761ad1f7f30cc72364e9ab2` passes all twelve
retrieved metadata artifacts. Both same-source pairs have exact prestate and
forward CE/MSE/loss but different `up` gradients and AdamW updates. This confirms
runtime nondeterminism under both historical source versions, without locating
the CUDA kernel or estimating distributions. See FIRST-UPDATE-DIAGNOSTIC-RESULTS.md.

New adaptive evaluation-only successor **src-v11/campaign-v12** adopts the nine
completed V11 checkpoints in place. V11 remains failed and unevaluated. The
disclosed prospective protocol replaces cross-run bit identity with exact
execution lineage and finite/frozen-state checks; no numeric tolerance is
substituted. All scientific evaluation gates and the production evaluator from
immutable src-v10 are unchanged. No retraining or new final data/outcomes.
Only individually allowlisted, hash-bound read-only artifact links are created.

New immutable source manifest SHA256
`b2b519654d851f0a419d99dc32e4f05d8b04d74c7b1dfc78cba5a232ee3eae23`;
supervisor SHA256 `aa3b5977fd87f8d30c8fdab19485e9fed0219e146f4ac00ee2eabfde5f4046df`;
proof SHA256 `02d97e9bea6634b77ce2145f8b2e7d181d5ca1af58d555d031e4744b0107a063`.
CPU preparation launched once: **2480242**, started1791147925.752637. Inspect
prepare-v12-supervisor.json, prepare-v12.log, campaign-v12-adoption-proof.log,
campaign-v12/adoption-proof.json and adoption-preparation-DONE.json. It holds
the existing lock with CUDA hidden. No V12 GPU evaluation has launched yet.
Do not duplicate preparation or modify immutable src-v11. Read adoption.json
and verify completed proof before a single `supervise_v12.py --phase gpu` launch.
Root and critic have reviewed the protocol; final source review is in progress.
Five focused supervisor tests, Ruff and Pyright passed. Local V12 independent
result validators are being implemented by mapper_drift_impl and are not deployed.

## Historical first-update diagnostic launch

The four first-update replays are now launched once on the original 209 host:
supervisor **2474946**, started **1791144375.2522302**. New immutable source is
`first-update-diagnostic-src-v1`; output is `first-update-diagnostic-v1`.
Inspect its supervisor/exit JSON and A1/A2/B1/B2 logs before any action; never
launch a duplicate. Source manifest SHA256 is
`5b436e30de5ab8d6e7aa33605b8bc2e1a0ffc7d12bc88587defd594ac7bf719d`.
Diagnostic SHA256 `922c2bc6ee6b647ab513d044f55918a35ccb04529b32b56fa241537c54c0fed1`;
supervisor SHA256 `671a8012db4eb88cb991b4b2dab29e52a0594ec7126ab40bca35e2de00554141`.
Five targeted tests, Ruff, Pyright and independent read-only review passed.
All four replicas use shared V10 step0 and the first original/swapped capture
pair, historical numerical settings, one production update and fresh processes.
The existing lock and idle-GPU admission protect GPUs0–3. Private scratch tensors
are retained on the host. Retrieve only aggregate/result/DONE/supervisor metadata.
No V11 evaluation, full training or proof-policy change is part of this diagnostic.

V11 is **failed and unevaluated**, not running. Training worker2404153 completed
all1,024 updates and exited0 at1791101021.6342182. CPU proof worker2411883 exited1
at1791101043.0897212 because step512 mapper state `down` differs from V10.
Supervisor2403982 stopped before development; no development/final directory or
proof artifact exists. GPUs were empty at1791102418.6211805. Do not restart the failed supervisor,
rerun training, relax its exact proof, or evaluate this candidate as accepted.
Failure evidence: campaign-v11-proof-failure-transfer-manifest.json,
campaign-v11-supervisor.json and campaign-v11-checkpoint-proof.log under
remote-evidence. All completed training metadata and2,049 event lines are local.

Local independent comparisons: first512 case IDs, frozen data, capture metadata,
ridge layer records and step0 mapper state match V10. First-step loss/CE/MSE are
exact, but gradient norm differs0.4162384272→0.4165791869; forward loss diverges
atstep2. The driver diff changes only checkpoint/budget scheduling. This suggests
CUDA backward nondeterminism, but is not a causal proof or grounds to loosen the
recorded invariant. New CPU-only diagnose_two_pass_repro_v1.py is being reviewed
before staging to reproducibility-diagnostic-src-v1 and running once into
reproducibility-diagnostic-v1/result.json on the original host under the shared
lock. It compares common checkpoints0/128/256/384/512 in place, validates unchanged
inputs, and reports exact/finite/difference and update-relative statistics only.
Diagnostic source is now frozen and launched exactly once on209: supervisor
**2415254**, started1791103241.0471897. Script SHA256
2a76b8db3e2c42e6b6486a5ed4f44c49d6296bf3696a0ad2b219c65c37bf5363;
runner SHA256e298594cf90a9742b177180ece66bbfbed86438a2006a8e1ce158c771b962c0e.
Local/remote receipt: reproducibility-diagnostic-v1-launch.json. Inspect
reproducibility-diagnostic-v1-exit.json, reproducibility-diagnostic-v1.log and
reproducibility-diagnostic-v1/result.json; do not launch a duplicate. It acquires
the existing lock and CUDA is hidden. GPUs were empty before launch. Mutation
fixtures, numerical checks, actual event checks, Ruff/Pyright and independent
review passed. Keep V11 immutable and final unused.

CPU diagnostic completed exit0 at1791103277.5981545. Result SHA256
0814c4d4278ecfea5bffa2077a5a278856d0975ff24bdbde7681ad3afbb8f122;
independent-reproducibility-diagnostic-v1-validation.json SHA256
aba3fb6fc5dd45838528dd284d44d348c05cf743ab9731925183a0de9be1ce93.
All state atstep0 and all seven frozen fields atallfive common checkpoints are
exact and finite. Residual weights diverge: atstep512, down/up differences are
0.7555%/3.6426% of their learned-update norms, with update cosines0.9999728/0.9993364.
This supports an accumulated optimizer perturbation; it does not prove the cause.
Full V10 events include development progress, while local V10 events preserve the
completed1,537-line training prefix. A separate hash-only receipt binds both
scopes: reproducibility-diagnostic-v1-events-prefix-bindings.json. No data/tensors
were transferred. Initial local arithmetic consistency audit failed only from
FP64 reduction cancellation (~1e-10); its empty file is retained as .failed-empty.
The validator now uses a dimension-derived FP64 reduction error bound for scalar
identity consistency. The exact tensor-reproduction requirement remains failed.

Next bounded diagnostic is being implemented locally: four fresh-process first
training-update replicas (A1/A2 historicalV10, B1/B2 V11), unchanged numerical
settings, exact shared step0 and first capture pair. Compare raw gradients,
one AdamW update and state in scratch output only; no evaluation/full training.
This preparation phase is now complete; the reviewed launch is recorded above.
Root owns the frozen diagnostic source and launch records. All private tensors
and data stay on the original host.

Post-completion audit helpers and V11 plotter are prepared locally but cannot
run against failed V11: run_completed_v11_audits.py, run_completed_v11_decode_audit.py,
plot_development_v11.py. Nothing from these helpers has been deployed or run on
the host. A future valid successor needs its own explicit provenance and outputs.

## Historical V11 running state

Current attempt is **src-v10/campaign-v11** on ubuntu@209.20.157.40.
Supervisor **2403982** launched once at1791095727.8755553 (2026-10-04
06:35:27 UTC), acquired h100-campaign.lock and admitted GPUs0–3 idle with
81,080 MiB free each. Smoke worker **2403987** finished exit0 at1791095794.312423.
Training worker **2404153** is healthy at943/1024 updates as of1791100674.188273
(2026-10-04 07:57:54 UTC). It is the only GPU process; GPUs4–7 remain empty.
Snapshot: remote-evidence/snapshots/v11-status-20261004T075754Z-compact.json.
Launch: remote-evidence/campaign-v11-launch.json. No final exists.

CPU preparation and independent prelaunch/strict lineage validation completed
before launch. Both preparation children exited0; supervisor2403664 completed
at1791095583.876538. Independent prelaunch audit SHA256
044efa7a07c3af988a3ea71bf70303f3e928b682840f870d9396c8287ac8d3c3;
config2ee9c2627fbe5cca0e8795e5e1d6b3dc71160161e1fbd3551dabd590e4227b36;
iterationff8572998ea9125529c56b44185a686600661c48cd91cc88afd2b96c6bd7e838.
Seven preparation metadata files were retrieved; frozen data were reused from
existing local V10 bytes only after exact remote hashes matched. Read-only
independent review confirmed the readiness bindings and unchanged protocol.

Next: inspect campaign-v11-supervisor.json, campaign-v11/progress.json and
recorded stage logs/exits. Do not launch another supervisor or rerun phases.
Sequence: smoke → train1024 updates → original-host CPU checkpoint proof →
development → final only if all unchanged development gates pass. Use local
validate_smoke_v6.py, validate_ridge_v11.py, validate_training_v7.py,
validate_selection_v5.py, validate_development_v11.py and validate_results_v11.py.
Completed training event prefix is2049 lines (1load+1024capture+1024updates);
preserve a supervisor snapshot at training completion before later refreshes.
The proof is train/residual-two-pass-checkpoint-proof.json and binds all nine
checkpoints plus exact V10 step0/512 state and deterministic two-pass case order.
Retrieve only approved result/raw-output/audit metadata, never private tensors
or frozen data contents. Reuse local frozen data/capture-context metadata only
after exact remote hashes match. Do not hash large checkpoint payloads during
paired GPU timing. This attempt is a bounded convergence test; no success claim.

V11 smoke and capture metadata independently validated successfully this heartbeat.
Transfer manifest: remote-evidence/campaign-v11-smoke-capture-metadata-transfer-manifest.json.
Twelve completed metadata/raw-output files were retrieved; capture-context and
manifest contents were reused from local V10 bytes after exact remote hashes,
with only capture event counters/IDs/time extracted. All1,024 captures and ordered
context records match; declared tensor bytes226,750,276,608 remain on the host.
Audit: campaign-v11-capture-metadata-validation-v1.json SHA256
126aebedf461d965da0ca6838756d766cb22f9f6e246e3066100498f5530a495.
Smoke validates four-H100 placement, native/split token+EOS equivalence, finite
paired backward, RoPE round trips and finite8K runtime only. It is not mapped
quality/latency acceptance. Ridge report matches V10 after substituting only
config SHA; the completed-training ridge audit still requires train/DONE.json.

V10 completed all256 paired development cases, development exit2 at1791094515.174257;
supervisor2391934 is development_rejected. No final ran. AllGPUprocesses were empty
on209 at1791094943.5034995. Source src-v9/campaign-v10 remains immutable.
CPU post-timing audits ran once in audits-v10 (PID2402732) under h100-campaign.lock
and completed; private datasets/tensors stayed in place. Completed result/raw
metadata retrieved; paired-cases reused from existing local V7 bytes only after
remote hash1f3d307234328bbae1c896b86d05c44cd1a1a0bc590e2d1a74e61a9c794c80e1 matched.

Strict validation PASSES protocol3840rows, but8/79scientific gates fail. Selected
step512 checkpoint2a56276243304a757e024b9cf711f36227776c84bcab05b24f3075b9b61f29f9.
Sparse accuracy61/61/58/58 of64 across1K/2K/4K/8K; native63/63/64/64.
Sparse first-logit ms130.08/179.43/286.39/517.82; native252.44/513.82/1039.23/2179.65.
Paired savings48.50/65.07/72.44/76.23%. Changed wrong-source14/16,15/16,14/16,14/16.
One8Kquestion differs dense/sparse inallthree repeats. No final success claim.

Evidence:
- independent-development-validation-v10.json SHA25c55a7d76d1f96684fb019798fe6964a61db1e2df8edc68641da0f3a0cda51d
- CPU tokenizer audit SHA f89968ce93406a3796af3e28c075522fa288545a61dab3d7c0c324b781c6f12d
- five-checkpoint rehash audit SHA56cf53f092c18755b7baa3e7f190bd0317d8a3c0e300eb3608ac3767f0d146a6
- completed CPU receipt SHAd3a84ecebcd01ea3626794e25bb4a23d4db16258acb5aa8c5f35ca1ce2266b9d
- DEVELOPMENT-v10-RESULTS.md plus development-v10-quality.png/.pdf and
  development-v10-latency.png/.pdf saved and visually inspected. Generator SHA
  1dee711708d9d950b55e1e998642d43310bc11a2d72859b133ac867631cc69fa.

Current work: run NEW src-v10/campaign-v11, scientific parentV10, only steps
512→1024. Samefrozendata/rank64/LR7.5e-6/residual-only/FP64ridge/loss/placement/gates.
Freshcaptures/ridge/AdamW;128checkpointcadence→9candidates. CPUproof must establish
allstate at0+512 equalsV10, frozenfields allnine, finiteupdatedresiduals, samefirst
512caseorder, deterministictwopasses andeach512casetwice. Stop thisaxis at1024;
see dev-next-iteration-analysis-v6.md. Shortaccuracyimproving butNLL/longcontext
regression meanthisisaconvergencetest, notassumedqualityfix.

V11 source/proof/preparation/validator successors passed60targetedtests,
Ruff/Pyright/compilation and independent critical review. V9/V10 development
replays reproduce all3840rows' metrics/gates exactly; metric/gate ASTsunchanged.
Deployment src-v10 completed with161archiveentries/160manifestfiles; onlyproduction
cross_family_scale72.py changed. ManifestSHA58a3d5c807d21be5fff3a0a279b2fb6935fda5df1f11e59f19dd7d5463e951f6;
archiveSHA5099d99fc2b41d6304feb09d46bdd6f4f9e7f88faaa66d68057551c1c67b96fa.
Receipt remote-evidence/deployment-v10-receipt.json. Sourceisimmutable now.
CPUpreparation supervisor2403664 launched at1791095556.9321105 via
python3 -u /home/ubuntu/cross-family-scale72-20261003/src-v10/supervise_v11.py --phase prepare.
Launchreceiptremote-evidence/prepare-v11-launch.json. Preparation is now complete;
prepare-v11-supervisor.json, prepare-v11-exit.json and independent prelaunch
validation were checked before the single GPU launch recorded above.
Preserve192.222.52.111 entirely; no more service actions or approvals pending.
Use existing209h100-campaign.lock; privatecheckpoint/dataset transferrejectionsremain.

## Historical V10 state before completed-development audit

# 72B campaign: V10 trained and audited; paired development running

Current attempt is **src-v9/campaign-v10** on ubuntu@209.20.157.40 under
/home/ubuntu/cross-family-scale72-20261003. Supervisor2391934 holds
h100-campaign.lock. Smoke worker2391940 and training worker2392105 finished
with exit0. All512 training updates and the original-host CPU residual-only
checkpoint proof passed; proof worker2397507 exit0. Development worker2397549
is healthy at238/256 paired cases as of1791094194.2980978 (2026-10-04 06:09:54UTC).
Latest live snapshot: remote-evidence/snapshots/v10-status-20261004T060954Z-compact.json.
Only the existing development worker occupies GPUs0–3. No verdict/final exists.
No paired development results or final outcomes have been retrieved yet.
No errors or duplicate jobs were observed. GPUs0–3 were admitted idle with
81,080MiB free each; GPUs4–7 remain available. Source/mapper use GPU0;
Qwen uses GPUs1–3. No service actions or approvals are pending.

Never touch protected host192.222.52.111. Do not rerun completed phases,
launch duplicates, export private tensors, or bypass the frozen-dataset
transfer rejection. Keep all failed attempts and deployed sources immutable.

## Current protocol and next steps

V10 branches scientifically from V7, with rank64 and LR7.5e-6. Its only
scientific change is freezing fitted mapper weight/bias after FP64 ridge and
training down/up. It uses fresh captures, ridge and AdamW, with512 updates.
The five data files,512 derived swaps, loss, checkpoint selection, precision,
placement, timing accounting and every acceptance gate remain unchanged.
See dev-next-iteration-analysis-v5.md and PLAN.md. V9 is comparison evidence;
no checkpoint or stage is inherited from either prior campaign.

Inspect campaign-v10-supervisor.json, campaign-v10/progress.json and the
recorded stage logs/exits. Supervisor command:
python3 -u /home/ubuntu/cross-family-scale72-20261003/src-v9/supervise_v10.py --phase gpu

Sequence: smoke → train → CPU checkpoint proof → development → final only
if every development gate passes. The proof is written to
train/residual-only-checkpoint-proof.json. It must show all step0 tensors
match V7 step0; seven affine/static fields stay bit-identical at all five
checkpoints; both residual tensors train; and all state and payload hashes
pass. It runs on the original host with CUDA hidden under the inherited lock.
Do not rehash large checkpoint files during paired GPU timing.

Use new local validate_results_v10.py, validate_development_v10.py,
validate_smoke_v5.py, validate_training_v6.py and validate_selection_v4.py. Retrieve completed result,
audit and raw-output metadata only. Reuse already-local frozen data only
after exact remote hash matching. Validate quality and timing using the same
selected checkpoint/configuration. No72B final evaluation has run yet.

Independent V10 smoke validation now PASSES using completed smoke output and
train/models.json. Audit: remote-evidence/campaign-v10-smoke-validation-v1.json,
SHA2566475e0b1511941cc2d31782e63435e080580cfa008b099d185db4aecef8de8a9.
It verifies native/split preflight, paired finite backward, residual-only named
parameter counts, RoPE round trips, four-H100 placement and finite8K runtime.
This establishes smoke validity only, not mapped quality or latency acceptance.

A metadata retrieval containing paired-capture-contexts.json was rejected by
automatic approval review before execution because its content scope was not
established. The permitted safer retrieval omitted those contents and returned
only SHA256, row count and key names. Existing local V7 bytes were reused after
matching V10 hash992842169fdd84b8c83b211b752561a5a12f3f04a40af3763efa91eae44b9585.
No context contents or tensor payloads were downloaded. Record is in the latest
metadata snapshot. Continue using hash-only comparison and existing local bytes.

Capture metadata validation PASSES. Audit:
remote-evidence/campaign-v10-capture-metadata-validation-v1.json,
SHA2563b1c03717542f9fcfc79305e38d1878edbbec31f74a5b15d1562857ded3db420.
All1,024 manifest entries, ordered capture events and context records match
512 originals plus512 swaps; declared bytes226,750,276,608. Manifest and context
metadata are byte-identical to V7 and were reused locally after remote SHA
matching. Capture tensors remain on the original host and were not independently
loaded or rehashed. The extracted event fields are allowlisted counters/IDs only.

Completed ridge report SHA2562387d7e30fe73bcd98ec1b176d0ffb74dd7a83cf7fac4ed315383164c644ba24;
training-policy SHA256415004370d94c302cb4268a3897c94db373e6599a5f9bf8401d3713fd8f48df3.
New LOCAL-ONLY helper validate_ridge_v10.py is ready, not deployed. Its SHA256 is
38050805cd1bd47df155c491bca1c1a0f28904d3a38e50c685eaada092889548.
It reuses the strict FP64 evidence check, pins the validated V7 audit, and compares
all80 layer diagnostics exactly after substituting only the configuration hash.
It correctly refuses to produce a completed-training audit before train/DONE.
Ruff, Pyright, compilation and focused missing-DONE/numerical-tamper checks pass.
It has now passed against completed train/DONE; audit details follow.
Do not rerun smoke, preparation, captures, ridge fitting, training, or selection.
No new GPU work was launched in this heartbeat. Paired/final outcomes remain pending.

## Completed V10 training, proof and selection audit

Retrieved17 completed metadata/raw-output files only. Frozen datasets, capture
context contents and tensor payloads were not transferred. Transfer manifest:
remote-evidence/campaign-v10-completed-training-selection-transfer-manifest.json.
The events.jsonl copy is the exact first1537 complete lines:1load,1024capture,
512training. All timestamps precede train/DONE; do not replace it with an active
full event log. Preserve campaign-v10-supervisor-at-train-completion.json when
later refreshing the mutable supervisor receipt.

Independent completed-training audit passes512 ordered finite updates,512unique
cases with16questions/32supervised tokens each, allcapture/ridge/prelaunch/smoke
bindings and the five-checkpoint proof. All V10 step0 state equals V7 step0;
seven affine/static fields stay bit-identical across allfive checkpoints, both
down/up train, allstate isfinite, allfivepayload hashes were checked in place.

Audit SHA256 values:
- residual-only proof:1c7105016c4331b3cb5bf4f43474df05c35af0834df3da62d0148bc6c08b457a
- campaign-v10-ridge-validation-v1.json:a5875f35f00ed3c4a6b0409bd8269e280634aafff6a100e47e1b52408b96726c
- campaign-v10-training-validation-v1.json:4bc472a5f821a334101a868d1b5e4c2ba655240a2c44893b56bfd813d6d9f5dc
- campaign-v10-selection-validation-v1.json:310da188914a86dfdd7b9debdf8ccc0c0d27a9886a95298225ba9d4440d30291

Local-only validator successors repair audit compatibility without changing the
experiment: validate_training_v6 accepts the V10 prelaunch audit's exact top-level
iteration/config hash schema; legacy paths stay unchanged. validate_selection_v4
uses strict validate_results_v10. Five focused tests, V9 regression replays,
Ruff,Pyright and compilation pass. Old validators and deployed src-v9 are unchanged.

All5x512 short selection rows pass. Correct at steps0/128/256/384/512:
419/440/468/472/478. Selected step512 (478/512=93.359375%,NLL0.2489897533),
checkpoint2a56276243304a757e024b9cf711f36227776c84bcab05b24f3075b9b61f29f9.
An independent read-only reviewer verified the17-file transfer manifest, all
training/proof/selection bindings, and V10 step0 versus V7 step0: every shared
non-timing output, token, EOS and NLL field is identical across all512 rows.

This is reference-FP32 short-context selection only, not paired BF16 long-context
quality, acceptance, final evidence, or speed. Keep this checkpoint fixed.

After GPU timing completes, run the prepared local-only run_completed_v10_audits.py
from the staged immutable audits-v10 directory on209 under the existing lock. It must
refuse while the supervisor is running final/development. Wrapper SHA256:
a7ea670e372cb1a8321ddf5b42ff7d367c5f528563e92302df35a62dc30bb477.
It binds the residual proof, selection and supervisor, holds the shared lock,
writes exclusively, and passed compilation/Ruff/Pyright plus completed/running/
exclusive-write fixtures. Independent read-only review approved the wrapper.
Both wrapper and pinned tokenizer script are now staged in immutable audits-v10;
receipt remote-evidence/audits-v10-deployment.json records1791094232.907658.
NO audit process has been launched; GPU development is still running. Tokenizer auditing and checkpoint hashing are CPU-only, no dataset/tensor download. Then retrieve completed
results/raw rows plus audit metadata; reuse frozen paired-cases via local V7 bytes
only after exact remote SHA match. Use validate_development_v10 and, only if final
ran, validate_results_v10. Do not interpret partial paired results or launch duplicates.

Local plot_development_v10.py is prepared (not run), SHA256
9c9fdf6511771a547aa7013496de2fa32742f06912cdf38efb68324153c055cd.
It requires completed protocol-valid3840-row V10 audit and exact raw/selection/
tokenizer/verdict bindings, supports accepted or rejected status, and refuses to
overwrite any of its five outputs. Compilation/Ruff/Pyright and accepted/rejected/
tampered-verdict/existing-output fixtures pass. Run only after strict development
validation, then inspect both PNGs and PDFs before reporting. No V10 plot/report or
placeholder outcomes have been generated. GPU phase still runs; automation remains
active and there is no new failure or required user action.

## V10 preparation and validation evidence

CPU supervisor2391778 completed both preparation stages with exit0. It held
the shared nonblocking campaign lock, passed its descriptor to children,
and checked1,104 frozen rows plus512 swaps and1,004 historical exclusions.
Local campaign-v10-prelaunch-validation-v1.json and the new strict
_require_iteration route both passed before the GPU launch. Six data files
were reused from existing local V7 copies after remote hashes matched;
no dataset or tensor contents were downloaded.

Deployment has135 archive entries and134 manifest files. Only production
module cross_family_scale72.py changes; the new policy is opt-in. Driver
and focused tests:30 passed. CPU proof:3 mutation tests passed. Ruff,
Pyright and compilation passed; independent critic approved the protocol,
preparation, supervisor and proof. Existing V9 smoke/training/development
replay passes unchanged, with identical metric/control/gate functions.

Key SHA256 values:
- deployment-manifest-v9.json:1d36e5c8b4902213ce48499c7dd96ead8ac412a5070c43a6161a9ba9c276428e
- deploy-v9.tar.gz:d115fda07d8f25c60fecd9ea1d3310345d5eaca8e35708c407193a9ad951c044
- config:a922615518cfe66e3a5dc36a6b71eda60514b68daa5b7651a18f23a7cb73305e
- iteration:a6efbdf2c1a7898f960eb0ebc1fdab2eccd302d3cc6305e56504f9c56b3abe05
- prepare/DONE:ab747b98d44992bdf032702c6ea5f5853669fa9375d4a2c7193da0d4535b2d3e
- CPU tokenizer audit:ad9a20efdc4c947edeb333469912531b5fee828778fb6fe625fa43d6e779c5ec

Remote deployment, launch, CPU preparation receipts and metadata-transfer
manifest are saved under remote-evidence. Preserve src-v9; any runtime
repair needs a new immutable source/output version.

## Completed V9 result

All3,840 raw paired rows are independently protocol-valid, but13/79 scientific
gates fail. Selected step384 checkpoint:
197abd365013750e7591204e208e117bfa99c4c33d74cd7774dea311cce2ceb7.
Sparse accuracy is60/64 (93.75%) at1K/2K/4K/8K; native is63/63/64/64.
Sparse first-logit milliseconds:129.32/179.07/285.99/517.42.
Native milliseconds:252.81/513.56/1039.95/2179.98.
Paired savings:48.84/65.12/72.50/76.26%.
Quality, changed-counterfactual controls and8K dense/sparse exact-output
parity fail. This is rejected development, not a successful final result.

Strict audit:5e5e282b73b9a641c1466d9e944a7500ad5a82e0c4bcc7516f720559292a44c6.
Post-completion original-host tokenization and all five checkpoint hashes
passed. CPU receipt:e7a74c3abd5ddce9fdd8189ff80d5d967628dd87155d1d5dd1c1bebb62b9cd39.
Saved and visually checked DEVELOPMENT-v9-RESULTS.md,
development-v9-quality.png/.pdf and development-v9-latency.png/.pdf.
These measure synthetic eight-record recall, with2K–8K extrapolation and
first-logit latency only. Native uses three receiver H100s; transfer uses
four total. They do not establish general-language capability.

The existing follow-up remains active. Pause only after the requested72B
experiment and validated final report/graphs are delivered. Stay quiet while
progress is unchanged or non-actionable.

## Historical record before V10 launch

# 72B campaign: V9 completed; development rejected, next candidate pending

The rank-128 candidate src-v8/campaign-v9 completed all 256 paired development
cases (3,840 raw rows); development exit2, supervisor development_rejected.
No final has run. Strict local validate_development_v9.py passed protocol checks
but confirmed failed scientific gates. Completed result/raw-row metadata was
retrieved; frozen paired cases were reused from existing local V7 bytes after
remote SHA matching. No frozen datasets or tensors were downloaded.

CPU audits completed after timing stopped on original host209 under the campaign
lock, audits-v9 PID2390987. Fresh tokenization audit and all five checkpoint
payload SHA256 hashes pass; selected step384 remains fixed. Receipt and scripts
are preserved. No GPU job or service change was launched during this audit.
Evidence: remote-evidence/independent-development-validation-v9.json,
campaign-v9-checkpoint-hash-validation-v1.json and
campaign-v9-completed-cpu-audits.json. Rank128 did not meet acceptance; retain it
as rejected development. Root is comparing errors with V7 before choosing one
new training change. V9 plots/report are being generated from validated data.
Do not rerun completed stages, export datasets/tensors, or touch192.222.52.111.
No new scientific successor has been launched yet.

## Historical record before V9 completion

# 72B campaign: V9 trained; paired development running

**Current state — 2026-10-03 21:15 UTC.** The rank-128 candidate completed smoke
and all512 training updates with exit0, then passed the original-host CPU
step-zero equivalence guard. Its single development worker2351540 is running
under supervisor2346675 and h100-campaign.lock on GPUs0–3. Source src-v8,
output campaign-v9. Latest live snapshot is
remote-evidence/snapshots/v9-status-20261003T211516Z-compact.json:210/256 paired cases,
no development exit/verdict or final outcome. Only the existing worker occupies
GPUs0–3. No new job, service change, payload access or interim outcome retrieval.
Do not launch duplicates.

Completed smoke/training/selection results and raw measurement rows were
retrieved with no frozen dataset or tensor transfer. See
remote-evidence/campaign-v9-completed-training-selection-transfer-manifest.json.
The first retrieval hit an automatic-review timeout without executing; one
permitted retry succeeded. Preserve events.jsonl as the exact1537-line prefix
through training DONE; full downloaded log is events-at-training-retrieval.jsonl.
Preserve campaign-v9-supervisor-at-train-completion.json separately from future
supervisor updates. Its development-running state binds the completed train/proof.

Step-zero proof SHA256342d6f3f1bb85644ee2c50efc1f358b343cbe914df12cdaad4a4f710e8f4c3af
passes exact affine/static equality, zero up matrices, and bit-identical
production-forward predictions. Checkpoints were read/rehashed in place by the
CPU checker; no tensors moved. It proves initialization equality, not quality.

Independent selection audit is complete:
remote-evidence/campaign-v9-selection-validation-v1.json SHA2560bfc7e33427835b20fb99ee5787fb4dcf1e20488fe6ec6b2e5ba188b8dd3010d.
All5×512 raw rows validated. Step0/128/256/384/512 correct419/452/473/482/482.
Selected step384 SHA256197abd365013750e7591204e208e117bfa99c4c33d74cd7774dea311cce2ceb7;
it ties512 on accuracy but has lowerNLL0.34843446 versus0.48602106. Keep this
checkpoint fixed for paired quality and timing. These are128–1024 reference-FP32
selection results; no long-context acceptance or final quality claim yet.

Local smoke validator v3 incorrectly assumed every initial8Ksmoke reaches its
8-token cap. V9 correctly terminates early after5non-EOS tokens, with forward
lengths[15,1,1,1,1,1] and finalcache8219. New local validate_smoke_v4.py and
validate_training_v4.py correct only this EOS-aware audit geometry; deployed
experiment/source/output is unchanged. Six regression/mutation tests pass,
covering actual V7 truncated and V9 early-terminated rows. Old validators remain
preserved. Independent smoke, capture, ridge, selection and combined-training
audits are complete and passed. These establish runtime/protocol correctness,
not paired quality/latency or final acceptance.

Completed audit hashes (all under remote-evidence):
- campaign-v9-smoke-validation-v1.json:89f2f8f8270368f5e4660335bb49a6de85493965163e6e988a077fe4cd6228cf
- campaign-v9-capture-metadata-validation-v1.json:73a7b889072a85f928c6e6787f49ca2d44f6bb8cd2a5e4e2f0303e8075ac7417
- campaign-v9-ridge-validation-v1.json:d4f1cb4645a3a1303d1edd2f12337f4ec82065e0a15488b565746ada7d999326
- campaign-v9-training-validation-v1.json:2c8fc267b7b43d28ae28d2dd1df44678ed16525918a5f7308b5b76cf2b7ee39a
Capture manifest/contexts are byte-identical toV7;1,024contexts and226,750,276,608
bytes declared. All80FP64ridge layer records matchV7 exactly apart from report
configSHA;494,272rows/layer, finite/SPD/coefficientbounds/residual checks passed.
Training audit verifies512 finite ordered updates, full512case coverage,
16questions/32tokens per update, five checkpoint manifest and stable1537events.
Step0 payload was independently rehashed by the CPU proof; all five candidate
payloads still need the usual in-place rehash after GPU timing finishes. Do not
rehash large payloads while paired timing is active. No tensors transferred.

The metadata-only transport record is additionally bound by
campaign-v9-preparation-transport-binding-v1.json; it proves all7metadata hashes
and6already-local frozen files match the remote digests without dataset download.
Do not rerun completed preparation, smoke, training, selection or diagnostics.

## Immediate next steps

Inspect campaign-v9-supervisor.json, campaign-v9/progress.json,
campaign-v9-<stage>.log and campaign-v9-<stage>-exit.json on
ubuntu@209.20.157.40 under /home/ubuntu/cross-family-scale72-20261003. The command
is python3 -u <root>/src-v8/supervise_v9.py. It runs smoke → train → CPU step-zero
proof → development → final only after every frozen development gate passes.
Preserve all failed attempts and the entire protected192.222.52.111 host.
No service actions or approvals are pending. All private tensors stay on209.

Use NEW local validators validate_results_v9.py, validate_development_v9.py,
validate_smoke_v4.py, validate_training_v4.py and validate_selection_v3.py.
The rank128 scientific schema remains scale72-rank128/v1; the new strict
validator pins campaign-v9/src-v8 and the subordinate runtime-repair schema.
Old validators remain unchanged. Collect actual raw outputs before claiming
quality or speed. Recompute hashes, exact answers/EOS, paired total timing and
controls using one selected checkpoint/configuration. Save accepted final
PNG/PDF plots and RESULTS.md only after validation; no72Bfinal has run yet.

After training exits0, supervise_v9.py runs verify_rank128_step0_v2.py on CPU
under the inherited campaign lock. It must prove V9 and V7 step0 affine/static
state bit-identical, both up matrices zero, and identical production-forward
outputs on fixed synthetic features. Output train/step0-rank-equivalence.json;
separate supervisor rank_step0_validation receipt. Do not bypass a failure.
Retrieve the stable training event prefix and supervisor snapshot after proof
completion/development start for validate_training_v4.py. Keep payloads in place.

## Completed runtime repair and preparation

V8 CPU preparation failed immediately (exit1) because the V7 tokenizer audit
was omitted from its package. No campaign-v8 output directory or GPU launch
was created. Preserved src-v7 and all prepare-v8 receipts/log; see
PREPARATION-v8-FAILURE.md and remote-evidence/prepare-v8-failure-inventory.json.
New src-v8/campaign-v9 repairs packaging only; the scientific parent remains
rejected campaign-v7. The exact audit4222837597732da7fdb7ba08ea0afa37347d44776f29e9e48e9806f7ea2e46f7
was staged at the required remote root. Four failed CPU artifact hashes are
pinned through prep, audit, launch and strict local validation.

V9 CPU supervisor2346411 completed both stages with exit0 at1791056576.1327283.
Independent local prelaunch validation passed:
remote-evidence/campaign-v9-prelaunch-validation-v1.json SHA2561f5fd17ba6c23018e472e321b12c4d554b4a9d16bf4e6eb0dc4dd9be9d4e39ae.
It verifies exact rank-only config/source/data, all1,104 frozen rows via the
original-host CPU audit,512 byte-identical derived swaps, completed CPU commands,
and runtime-repair provenance. No scientific gates or final outcomes changed.

A dataset-inclusive retrieval command was rejected by automatic approval review
before execution, because it would transfer frozen source dataset contents.
Do not retry or bypass that transfer. A permitted safer retrieval returned only
seven audit/configuration metadata files and SHA256 digests of the data. The
already-existing local campaign-v7 frozen data copies were reused after exact
remote hash matching. No dataset bytes were downloaded in the V9 retrieval.
Record: remote-evidence/campaign-v9-preparation-metadata-transfer-manifest.json.
Future retrievals should remain result/audit/raw-output metadata, with frozen
input data validated against existing local copies and remote hashes.

Deployment: deploy-v8.tar.gz SHA256e3d024339b67505577d5c43e7f40e5b92f36257a0dd0dc8970202e824790798f;
deployment-manifest-v8.json SHA25643d3262ea8302766d69f09e9aa0a1791109c187b429c42ea1aeeb2be3735a755.
All118 archive entries /117manifest files independently verified; no production
module changed. Receipt remote-evidence/deployment-v8-receipt.json. Independent
review approved;11focused tests+8mutation subtests, compilation,Ruff,Pyright passed.
The new development validator reproduces all3,840 V7 audit rows/metrics/gates
and provenance except its expected validator-source hash.

V9 config SHA2568c019b5b08df65c6c30a2a72570b9610ccf8cc4f74910490d30a7ba4ea253c7f;
iteration00a258e3fded8fdbe42a39f5eb00910db4d1805d872b8a721cfd8943f8ece58d;
prepareDONE0428a809c7215b5d5e9c649cf296d4570d4b0c14c1c114a17ae738d3bf4beb20;
CPUaudit2996d8e3f83e56660999fffc68cfdcd4c57db9b4907d2418b625f665b5d14a34;
CPUexit7eb2540f52666ff09ce2da8ec926910a9a75411a61ae0ec9088bdd8e5be42e3a.
Admission found no GPU jobs,81,080MiB free per selected GPU,1.863TB available
host RAM,26.386TB disk. Source/mapperGPU0, receiver27/27/26 layers onGPUs1/2/3;
native uses the same3receiver GPUs, transfer adds1source GPU.

## Scientific state

Rank64→128 is the only scientific change versus V7. Keep LR7.5e-6,512updates,
full affine trainability, FP64 ridge, paired original/swapped training, all5data
files, losses, selection, placement, BF16 inference and frozen evaluation gates.
Fresh captures/ridge/AdamW; no checkpoint warm-start. Precision-diagnostic-v2
completed and independently validated1,280 requests: every precision path keeps
8K primary60/64 and wrong-source57/64 (changed14/16, unchanged43/48). Higher
precision did not rescue quality. See PRECISION-v2-RESULTS.md. Rank is a capacity
hypothesis, not a proven bottleneck. Residual-only training is a separate later
hypothesis. V7 remains scientifically rejected. Its development PNG/PDF figures
and report are saved; they are not accepted final results.

Keep the existing follow-up ACTIVE until accepted final quality/control/paired
speed results and validated research-style graph delivery. These experiments
measure synthetic recall; lengths beyond1K are extrapolation, not general-language
capability. Do not rerun any completed14B/32B campaign.

## Superseded historical records below

# 72B campaign: V8 rank-128 CPU preparation running

**Current state — 2026-10-03 19:36 UTC.** The V7 precision diagnostic completed successfully at1791055612.8432815; all1,280 rows and original-host token decoding are independently validated. It did not rescue quality: every path has the same8K primary60/64 and wrong-source57/64 (changed14/16, unchanged43/48). V7 stays rejected; final remains unseen. See PRECISION-v2-RESULTS.md.

The next fixed candidate is src-v7/campaign-v8: residual rank64→128 ONLY, keeping V7 LR7.5e-6,512updates, full affine trainability, FP64ridge, pairedtraining, all data, precision/placement/evaluation and gates unchanged. Fresh captures/ridge/AdamW; no checkpoint warm-start. The CPU supervisor2345723 launched once at1791056187.5268576 and is preparing/auditing the candidate. Inspect prepare-v8-supervisor.json, prepare-v8-exit.json, prepare-v8.log and prepare-v8-launch.json on209.20.157.40. No V8 GPU supervisor has launched yet. Do not launch duplicates.

Immutable deployment verified all98archive entries/97manifest files. deploy-v7.tar.gz SHA256f8d6e75f9f02755af34bf9ef5bbfdcb50ced5c608f9535372e16f61e64bc4759; deployment-manifest-v7.json SHA25665349c96d77ed5eae9e20d9a4a9e396b4bc2641d00a6528bd9476a0e45444e19. All production module bytes unchanged. Receipt remote-evidence/deployment-v7-receipt.json. Exact original validate_results.py remains52a993...; NEW validate_results_v8.py / validate_development_v8.py and stage helper *_v2.py add rank lineage without altering historical audits.18focused tests+4subtests, compilation,Ruff,Pyright passed; actualV7 regression matches every prior audit field except the new validator hash. Independent reviews passed after correcting proof schema and preserving stale stage logs/exits; stage exit writes now exclusive.

After train exits0, supervise_v8.py runs CPU verify_rank128_step0_v1.py under the inherited campaign lock before development. It must prove bit-identical affine/static ridge state versus V7step0, zero up matrices and exact production-forward equality on fixed synthetic features; no private tensors leave the host. Output train/step0-rank-equivalence.json and separate supervisor rank_step0_validation receipt. Main completed list remains smoke/train/development/final. New strict development/final validation requires this proof. Do not bypass it if it fails.

Next: inspect the existing CPU preparation, retrieve/independently validate its completed13JSONfiles and exactrank-only configuration/source/data/derived512cases. If successful, recheck GPU/process inventory and launch ONE existing src-v7/supervise_v8.py under h100-campaign.lock. Preserve all other jobs and entire192.222.52.111; no service actions or tensor transfers. Keep follow-up active until final quality/control/paired-time acceptance and graph delivery.

Precision diagnostic evidence: completed-precision-diagnostic-v2.tar.gz SHA2565f72f4752047278c8bf360a18e3734cf4b93bbdd00c684c778425a327cb57179; resultf98197791a5212092e6248447fae34b2b557fff6e0dbb48e03125440c09ef60b; rowse62ab7d2856a16fb7c9bb3743b076ac9a31dc9f22dfb97805e20a434e8ba47df; DONEb3679336d24bc964eb95ce7df3eadd99bfe7bf95cacf8f93af382f86481d67ee. Independent raw/provenanceaudit043ee147b28961badc23077f273c26d157fe03bac9e0bf486c31bef9c14024fc; tokenauditded665ff91615a9bac9025c20e189e05e22aa01204757799a7266f4e553e6a3e. The token audit completedexit0 CPUonly with script63f8e05d1deadf72f67353c68bb1a1964d3108d9d99ca842df536445ffe3b987, original-host token-audit-v2-source. Exact remote launchJSON whitespace differs from the semantically identical locally saved receipt; preserved separately as precision-diagnostic-v2-launch-remote-exact.json and explicitly mapped by transportmanifest. No diagnostic rerun needed. TerminalEOSID is omitted by producer; decoder checks answer IDs and mainaudit checks stopflag/cache/forwardgeometry. Timing is diagnostic only.

## Completed V7 and earlier history (historical statuses below are superseded)

# 72B campaign: v7 rejected; fixed-checkpoint precision diagnostic running

**Current state — 2026-10-03 19:20 UTC.** The bounded precision-diagnostic-v2 is running under h100-campaign.lock on the original209.20.157.40 host, supervisor2343431/worker2343436. Latest snapshot remote-evidence/snapshots/precision-diagnostic-v2-status-20261003T192025Z.json confirms464/1,280 requests complete, no ERROR/exit/DONE, and the sole GPU worker on GPUs0–3. No duplicate launch. V7 development previously completed with scientific rejection: supervisor2319235/worker2324088 exited at1791044691.8998184 (development exit2, status development_rejected). Source/output src-v6/campaign-v7 remain immutable. Strict independent audit remote-evidence/independent-development-validation-v7.json SHA256 be4d1a504667c37b197861a5d3b5d0e4d8d2aa7e42365c2b7260607a60ae54f9 validates all3,840 raw rows and reproduces seven failed gates. Final remains untouched. No new training campaign has been selected or launched.

Native/dense/sparse primary counts at1K/2K/4K/8K are63/61/60,63/62/62,64/61/61,64/60/60 (each/64). All logits finite; there is a1K dense/sparse exact-output mismatch. Failed gates: dense/sparse token+EOS equality;1K sparse95%;8K sparse95%, native gap5pp, changed and unchanged wrong-source90%, pooled wrong-source90%. Sparse8K paired savings remain positive. Use the strict audit for exact timing; development is not final success. Local error analysis is complete at dev-next-iteration-analysis-v4.md. V7 development-only scientific PNG/PDF figures and DEVELOPMENT-v7-RESULTS.md are saved and visually checked, reproduced by plot_development_v7.py. The active diagnostics-v2 / precision-diagnostic-v2 tests numerical execution before another training change; see PLAN.md.

Retrieved completed-development-v7.tar.gz SHA25646b3b35d697eb455e205356049de1f9732073e789c7cfa77f9f8a4d808acaa3f. REJECTED SHA25693b84a561e3625bdeb67e025c2086e806837de1bd59bd02cad9714f992dfbc10; pairedrows a1d9064c9af04594cdf87db9ccb3682ba781493e9531048768074d32fb7dc154; summary79371b6e0c246f91e3da874f2bded6a101ce71b375856b54f38ab96979700718; supervisor e1ef34068668cd176633a8c31fe67b411437fbbb45701be5af7186cdc538a517; developmentexit1a812c6fa3e66c8194604664cae7f2ec074b528e5cd817d31c67a08e279b6cb9. Transfermanifest saved separately. Stable training events/supervisor snapshot were preserved.

Independent original-host CPU token audit passed256cases (campaign-v7-development-tokenizer-audit.json SHA2564222837597732da7fdb7ba08ea0afa37347d44776f29e9e48e9806f7ea2e46f7). All five checkpoint payloads independently rehashed in place after timing stopped, holding the campaign lock (campaign-v7-checkpoint-hash-validation-v1.json SHA2568f055e7a3b23ed527f977c64033f60c79d582198bc9caa12a2f051e3ab7cd6e1). No tensors transferred; no jobs or services changed.

Completed selection.json and all five candidate raw JSONL/summaries were retrieved in completed-selection-v7.tar.gz SHA256 9820cd0d968372d0e450c784f7a8575ad82724d5cb9f76e4e9e1cc4075ae0971. The exact 11 JSON/text files were hashed before and after remote archive construction and after local extraction; bindings are in remote-evidence/campaign-v7-selection-transfer-manifest.json. Selection JSON SHA256 963772c33af3e714d57ce761341a72607f4032db2f229a4fc3872dc22e67fbfc. Independent selection audit passed: remote-evidence/campaign-v7-selection-validation-v1.json SHA256 6b1997f4068a43b799659e31aaee38844f0ca0181af573e6c0aad89ad66568dd. All five 512-row raw products match 64 frozen dev cases expanded into 512 ordered questions, identities, train/dev separation, 1,004 historical exclusions, finite metrics, EOS geometry, summaries, training checkpoint digests and fixed selection rule. Recomputed correct counts are 419/467/455/478/477 at steps 0/128/256/384/512. Selected step384 has 478/512 (93.359375%) and first-token NLL 0.25151649036613266. New local read-only validate_selection_v1.py passes compilation, Ruff, diff check and byte-identical audit reproduction; deployed source is unchanged. The lower LR did not improve short-context selection relative to v6's 486/512; the completed long-context rejection is recorded above. Selected producer checkpoint is step384 SHA256 4d19a9c67ff1c055a02c0f2e6a67dfce9c0606f5f26ee430eb9ed588a783e3b2; keep it fixed for paired quality and timing. These selection outcomes are reference-FP32 128–1024-token development, not final or long-context acceptance.

Completed training JSON, coverage and stable raw training events were retrieved in completed-training-v7.tar.gz (SHA256 cd91c189a0a08d787d26e3652888462fcf86bc3259f383193baf0fd91e3ba6ff). Independent audit passed: remote-evidence/campaign-v7-training-validation-v1.json SHA256 78b0c82553aae361e0ba028e36e155b0a91c40d3748d37375ef312a0d10b3281. It verifies strict V7 lineage, paired capture metadata, 1,024 capture events, 512 finite ordered updates at 16 questions/32 supervised tokens, all 512 coverage rows (8+8 questions), FP64 ridge/DONE binding, smoke/train exit 0 receipts, source/model/placement provenance and the five-checkpoint manifest. New read-only helper validate_training_v1.py passes compilation, Ruff and byte-identical audit reproduction. This establishes completed training only; no selection, quality, latency or final result is claimed.

Training artifacts: train/DONE.json SHA256 3e362502edc38549f5d60ad931cc9abaa4d57ceae17c38f5e9321ac69237a446; coverage.json 6d65e83c53924f396ce5287ea31f632e58e52b72d2b5586bf531d5f7fd8efd00; events.jsonl 7c7a1368e3172cda292274b978b1bcc08fd230110d2db52ab459138f7ddfa000; train exit abec3746f2ed09d97e66765147a73b843f71f2929a3de0e7b705f58bde08c646; immutable supervisor-at-train-completion e2443ce05854adf8061d30a3cfda6abc90ba6656e4b0efdd036afaa2d391513b. Preserve this supervisor snapshot and events.jsonl (the exact newline-complete remote prefix through train DONE) when retrieving later appended events/supervisor: save later versions separately.

The five checkpoint producer hashes for steps 0/128/256/384/512 are respectively 2543dae24db658c7ad9835ebe7ac9d6720ba707142d54f165719a1eecd85bd41, 6996ccf290ddca44a23d3f6839449d9b3278f7f32de18fef9b9ebaa97d34ca4f, b39133e7947eed60d4d79382a49ee33b93ceecb89edae6be55e28bf1b6530151, 4d19a9c67ff1c055a02c0f2e6a67dfce9c0606f5f26ee430eb9ed588a783e3b2, 73a3c86f4d7748f050878caa6fd79342168bb48447845ec17ebdc2429da69dee. Each file is 2,814,781,302 bytes. All five manifest digests are now independently rehashed in place; see completed hash audit above. All tensors remain on the original host.

V7 paired development, tokenizer audit and checkpoint rehash are complete. Preserve selected step384 and all completed artifacts. The next training candidate depends on the running precision diagnostic. Do not overwrite the completed training event prefix or immutable supervisor snapshot.

Completed smoke JSON, all64native-preflight raw rows and train/models.json were retrieved in completed-smoke-v7.tar.gz SHA256afdded54efadadf149355e45953dcbd67c50d94a7ff3e513fa04aa7df73fa0b3. Independent smoke audit passed: remote-evidence/campaign-v7-smoke-validation-v1.json SHA25634a1e5a38fb381c0cacf4b7ce88de86f32487f6a7280c5898a5e816f2189aa72. It verifies recorded hashes/exit0, finite positive-gradient paired128/1024 backward at16questions/32tokens, all64preflight rows and exact native/split token+EOS parity, RoPE roundtrip, frozen models/source hashes/4H100 placement, and finite optimized8K output. This establishes runtime viability only, not answer quality or speed. SmokeDONESHA2562bfd29d7ea346fc80b53f6ae2aa98d154045369cb69ebcaac6f2e8e50dfba598; smokeexitSHA256c857bbcce6ee0b99a27c6fa7fc24aff22becb56a332b9b234f4e6d0de9eff7f9.

New read-only local helpers validate_smoke_v1.py and validate_capture_metadata_v1.py pass Ruff/compilation or execution and v6 regression checks; they do not alter deployed source. The capture metadata audit is now complete: remote-evidence/campaign-v7-capture-metadata-validation-v1.json SHA256ce589241e2abbf77d26ffae796ae00a6b9aa4831aaebe3268e50e861c1faafa7. It verifies1,024unique manifestentries/ordered original+swapped contexts/events against512original+512derived frozen cases and recomputedfactidentities/tokenmetadata. Declaredcapturebytes226,750,276,608; manifest andcontexts byte-identical to v6. This is metadata-only: tensorpayloads stayremote, not independently loaded or rehashed. No trainingcompletion/quality/speedclaim.

CapturemanifestSHA2563b2d420c0cac14470112728557321c47f98dee392915f3b3df4ef7ca01bbe3f8; pairedcontextsSHA256992842169fdd84b8c83b211b752561a5a12f3f04a40af3763efa91eae44b9585; captureeventextractSHA256ae1cb424d6abbad959c96507367015ce2f0d48fd6feeb6305fc91b19cdf2fccf. Completedridge-fit.jsonSHA2563ca0c592325d747142ff1391455756299cb0201c6e4ffd69de15a1850601a5a2 is independently validated: remote-evidence/campaign-v7-ridge-validation-v1.json SHA2560813740b4473d8c398cb0c40a18854b414e78b63f730f3693324b42f4fbb9032. All80orderedlayerrecords exactly match validatedv6:494,272rows, ridge.01, FP64statistics/Cholesky, FP32normalization/output, finiteweights/SPD/bounds, highestFP32/TF32false. Maxresidual4.2541e-15; maxabsweight.241567; maxcolumnnorm2.000033 vsminimumridgebound4.999996. Onlyridge-reportconfigSHA differs. Training DONE was absent when the ridge-only audit was created. Its binding is now verified by the completed-training audit above; checkpoint hashes and completed quality/speed are independently validated in the later audits at the top of this record. No remoteGPUwork or tensorpayloadaccess was added.

CPU preparation supervisor2319058 completed both stages with exit0 at1791038415.40365. All1,104 frozen rows and512 derived swaps audited without CUDA. Retrieved13JSON artifacts in completed-preparation-v7.tar.gz (SHA256cf3f0efe43ebb068e28ad8cbfd5dbc05f55f05022beab4e2596cc5b49ca0e0ed). Independent local prelaunch audit passed: remote-evidence/campaign-v7-prelaunch-validation-v1.json SHA256c06e963406f65079feef81542608196d44218c5ecc0e1db3532761a43a04c1b9. It binds exact LR-only config/source/data, recheck provenance,512 byte-identical derived swaps and completedCPUreceipts.

V7 configSHA256cbadd87905ab34d49e576884b681926e223b4a924c096e688f48cc54c6db3ce5; iterationSHA2564c3e812efb499cab304cd93b27081d1388562513120108239c7722d8908be77a; prepareDONESHA25691e47b7b33c70d20e73f7214356aff3b981c7bf2f46bb6873614f2c906d1ef89; CPUauditSHA256c35780fbed5a1ddbbe735336805c92c7c8155606e4a22ed0435cf20b203d45e5; CPUexitSHA256db89067065fed8b483174e2c90da5dfffcc1574ca3d3f2dc471af335c17d2fcc. GPUadmission: no existingGPUjobs, four selectedGPUs81,080MiBfree each,1,865,375,506,432bytesavailableRAM and26,627,223,314,432bytesdisk. No service stops or tensor transfers.

Next follow-up: inspect the existing precision-diagnostic-v2 supervisor/progress/exit first. Retrieve completed result.json, rows.jsonl, DONE and receipts only after completion; independently validate source/checkpoint/config/case bindings, the complete1,280-row matrix, exact generated tokens/EOS and subgroup scores. No tensor transfer and no duplicate job. A standalone local validate_precision_diagnostic_v2.py is implemented (SHA256a2eb9c444f26500cd16dfb0510abb7ea76d6b84897df70213901050dd873b2ca); eight validity/mutation tests, Ruff, compilation and Pyright pass. Independent review found missing actual-parent-audit and exact-command-chain bindings; both were corrected and root-checked. Actual completed-artifact execution remains pending. Preserve all completed V7 evidence. Choose the next candidate only from development/diagnostic evidence; final stays unseen until all original four-length paired development gates pass. Keep follow-up active until requested final delivery. Do not confuse src-v6 (source) with campaign-v6 (rejected parent).

The v6 selected step384 omits128 of512 shuffled training rows. Step512 worsened selection accuracy486→480/512 and NLL0.197→0.318 across all buckets despite a balanced final quarter.304/512 gradients clipped. Lower LR tests full-row coverage with smaller updates. Longer training remains a separate future experiment requiring memory-safe ridge/capture work; do not combine changes.

V7 implementation and independent read-only review are complete. Focused tests accept a valid fixture and reject six semantic/provenance mutations; v6 revalidation reproduces all3,840-row outcomes exactly. Ruff/compilation pass. Targeted Pyright passed with the actual research Python/import path; optional-match guards were added in CPU validation before freezing. Archive deploy-v6.tar.gz SHA25657778591a1b13e8f2d7fa86414afbf18b48f3235ebf8d5c3a60e2c0a2b49ed62; deployment-manifest-v6.json SHA25656d292f005b91eee1df18e64633368fe6caf26e199726a87d8ff13d33cbcda33. All77members/76manifestfiles verified on host, changed production modules[]. Receipt remote-evidence/deployment-v6-receipt.json. Source scripts are immutable now; fixes require a new version. No private tensors moved.

Read-only snapshot remote-evidence/snapshots/v7-preparation-status-20261003T143318Z.json verified no GPU/process workload, free campaign lock and no v6 final. SelectedGPU0–3 each81,080MiB free; disk26.63TB free. Preserve all services, data and protected host192.222.52.111.

V6 scientific PNG/PDF graphs and report are saved: development-v6-quality.png/.pdf, development-v6-latency.png/.pdf, DEVELOPMENT-v6-RESULTS.md. plot_development_v6.py reproduces them from the strict audit. They explicitly label failed development, synthetic recall/extrapolation, first-logit timing with fresh source/cold metadata, and the extra source H100. Not final results.

The prior v6 audit binds historical validate_results.py hash cd5434df02433a45b2ee43dac584bf84534077b42817806ebe80eb4842d9a3b2. Those exact old script bytes were not archived; do not claim an available historical snapshot. A separately saved complete recheck, remote-evidence/independent-development-validation-v6-recheck-v1.json SHA25678c0e39150677f8105b151b7ea7132d27cdb04cef9f6aeda3231d9faeb7e1fbb, uses the current reviewed validator and matches EVERY original audit field (all metrics, gates, real artifact hashes, selection artifacts, counts, verdict) except the validator hash. Both audits are preserved; deployment/iteration bind the new recheck and its script. This is a provenance repair, not a changed scientific outcome.

## Active V7 precision investigation

Reviewed immutable sources deployed under diagnostics-v2 on209.20.157.40. Archive deploy-diagnostics-v2.tar.gz SHA2565f65ede34e753c5ccbe6cb422d6f43364e65983acb29880345ab36192f11cfa2; diagnostics-v2-manifest.json SHA2565ea26c09fc911a6faace6b50db72f092df6cd432296dbea0346e04ada54fe25c. All three source hashes verified remotely; production src-v6 unchanged. New scripts: diagnose_v7_precision_v1.py SHA256752dcf920abe1b57b1faffb332812ee641a1b22134fbd9d4654bf1572194a82d; supervise_v7_precision_diagnostic_v1.py SHA256cf1486483df4c6f93be049204ec6ada47072cfa572c3291275c65a8e52dcb52c; mapper-drift-diagnostic-v1.py SHA256114848497c9d8341222b261b600ec8cc06b519f0525866dac42fb8971eb5b014. Independent reviews and compile/Ruff/Pyright passed;128frozen-case/1280request synthetic matrix check and missing-row rejection passed. Preservation and CPUcheckpointpath issues were corrected before immutable deployment.

CPU-only mapper-drift-diagnostic-v1 completed exit0 at1791054878.5813172 (PID2343187, launch1791054772.8986156). It read V6/V7 step0/384/512 checkpoint parameters in place, with no model/capture/evaluation/final access or tensor transfer. Retrieved completed-mapper-drift-diagnostic-v1.tar.gz SHA256f68152d69f696b36efb8847363e2c8e42ee408ea3df6f4ca1e77a98b461079d2; resultSHA256803ca748476db6fe21764b548eb8543a6f70a7ee42e3ddf0f97cd219d7b75fd8; DONESHA2561d73007b6d4be22871a12656215104deb8e919539ecaedc551b9011ae7c32b64. Independent read-only review and root audit passed all artifact/source/config/six-checkpoint bindings,531finite numeric fields, counts and reported static/step0 invariants. Audit remote-evidence/mapper-drift-diagnostic-v1-independent-validation.json SHA256cbed8968fe6671fe5c1028cbeae224096ef9d41871d028e49a61b21ef9c5b9b8; concise mapper-drift-diagnostic-v1-REVIEW.md. Lower LR reduced parameter drift; folded BF16 parameter rounding remains about0.16%relativeL2. This does not establish any cause of answer errors. No CPU rerun.

GPU precision-diagnostic-v2 then launched once at1791054908.544831 after CPU lock release. Supervisor2343431/worker2343436 hold h100-campaign.lock; all selected GPUs had81,080MiBfree/no workloads at admission. Source diagnostics-v2 is immutable. Launch receipt remote-evidence/precision-diagnostic-v2-launch.json, remote supervisor precision-diagnostic-v2-supervisor.json, logs precision-diagnostic-v2.log and precision-diagnostic-v2-supervisor-stdout.log, exit precision-diagnostic-v2-exit.json. Output progress.json/result.json/rows.jsonl/DONE.json/ERROR.json are under precision-diagnostic-v2. Latest verified progress464/1,280 at19:20UTC; sole worker on GPUs0–3, no errors. Inspect this existing run; never relaunch or overwrite any diagnostic source/output/receipt. Reversible runtime repairs require new versioned names.

A supplementary CPU token audit was independently reviewed, hardened and deployed under NEW immutable token-audit-v2-source/audit_precision_tokens_v2.py (local audit_precision_tokens_v2.py), SHA25663f8e05d1deadf72f67353c68bb1a1964d3108d9d99ca842df536445ffe3b987. Deployment receipt remote-evidence/precision-token-audit-v2-deployment.json. It has NOT run. Only after GPU diagnostic completion/lock release, run runtime-v2/bin/python with CUDA_VISIBLE_DEVICES empty, --root /home/ubuntu/cross-family-scale72-20261003 and --output /home/ubuntu/cross-family-scale72-20261003/precision-diagnostic-v2-token-audit-v1.json. It acquires h100-campaign.lock, decodes every generated ID sequence with pinned public target tokenizer, recomputes correctness and retokenizes128cases under both tokenizers; no models/checkpoints/final loaded. Retrieve this JSON with raw results and bind its hashes. The terminal EOS ID is omitted by the producer; the raw-row validator checks stop flag/cache/forward geometry, while CPU audit excludes embedded EOS IDs. Do not overclaim independent observation of the omitted EOS token.

The GPU plan is fixed at V7selected384, all64questions at1K/8K, mapped+wrong_source, five FP32/TF32/BF16dense/sparse variants,1,280 requests. `allow_unchanged_counterfactual=True` preserves frozen16changed/48unchangeddevelopmentgroups. Numerical folding comparisons are additional diagnostics. No final data and no fair serving-time claim. Supervisor refuses existing output/receipt/log/exit artifacts, verifies frozen source/rejection and checks selectedGPUsfree under lock. A later candidate requires complete frozen four-length paired quality/control/timing acceptance; diagnostics alone cannot promote to final.

## Validated parent v6 record

**Current state — 2026-10-03 14:30 UTC.** Campaign-v6 finished with scientific development rejection (exit 2 at 1791037585.3083951). Supervisor 2308134 / worker 2312908 exited; no GPU processes remained in snapshot remote-evidence/snapshots/campaign-v6-status-20261003T142659Z.json. All 3,840 paired rows and receipts are retrieved. Strict independent validation passed protocol validity and confirmed rejection: remote-evidence/independent-development-validation-v6.json SHA256 148dd6d167a9be8cb98b029266a6f1ffec778919366d8dbdae83bce9285c8b64. Step384 remains the evaluated checkpoint. No final stage ran. Preserve src-v5/campaign-v6 unchanged; do not rerun stages. The next bounded candidate is now planned as src-v6/campaign-v7: reduce only LR from1e-5 to7.5e-6. No successor launched yet; see the current section above.

## Latest attempt / next steps

- V6 validated primary native/dense/sparse counts (/64) at1K/2K/4K/8K:63/61/61,63/59/59,64/60/60,64/59/59. All dense/sparse generated-token/EOS comparisons match; all logits finite. Sparse first-logit medians130.03/179.40/286.19/517.36ms, native253.04/513.95/1039.75/2180.57ms; paired sparse savings48.67/65.08/72.47/76.26%. Speed passes, but this is still a rejected synthetic-recall result.
- Wrong-source changed/unchanged correct counts:1K15/16+46/48;2K15/16+45/48;4K15/16+44/48;8K14/16+44/48. Failed gates:primarysparse≥95% andgap≤5pp at2K/4K/8K, plus8Kchangedwrongsource≥90%. Every other gate passes. Do not weaken thresholds or use this candidate for final.
- Original-host CPU tokenization of all256developmentcases passed: campaign-v6-development-tokenizer-audit.json SHA256 cf2a952037ae776b49d4c83174c695ef0fcb1a577e07c136f5c6a7bdd75be2ff. All five checkpoint payloads independently rehashed in place after timing stopped: campaign-v6-checkpoint-hash-validation-v1.json SHA256 57d124d6748c4b4e254a0930c32192b7824af62a62977227cb64e9f1f949d9f8. No private tensors transferred.
- Development artifact hashes: REJECTED4f490e901d95167f36aa8cfca06e8249a962cf3c1a17a7f7de76fe83c2ce8bfa; pairedrows9413a1f9a1b932e255a89765c1ed9a2a2d6f870500db465cad20648e2c3d1c9a; summarye39978ab07434987228bf61e8b6c2a85ab59dc5608bd0647c0998d814fc61dab; supervisor8a510d355df61606e8410f9a5c9a422506a53f8481fe3aed4d0f5a014599f532; developmentexit23fef5ddd21b8adbc941bcfe7aa12ab194772b1422ecbb924fe4e49de1226083.
- Parallel local tasks: qwen72_runtime owns dev-next-iteration-analysis-v3.md (development error structure); v7_training_dynamics is a read-only optimizer/length review; inkling_cache_contract owns new v6 development-only plots/report from the strict audit. Root owns nextplan/source/provenance/launch. No agent has GPU/remote mutation authority.
- Host209.20.157.40, root/home/ubuntu/cross-family-scale72-20261003; protect the entire192.222.52.111 host. All service release is complete; no stops or approvals needed.
- Source/output src-v5 / campaign-v6, runtime-v2. Source/mapperGPU0; receiver27/27/26layers onGPUs1/2/3. Nativeusesidenticalreceiverplacement; transferaddsoneH100.
- Completed command: python3 -u <root>/src-v5/supervise_v6.py. Inspect campaign-v6-supervisor.json, campaign-v6-<stage>.log, campaign-v6-<stage>-exit.json and campaign-v6/progress.json. Launchreceipt campaign-v6-launch.json. Supervisor 2308134; last worker 2312908 (development, exited 2).
- Completed training DONE, coverage, raw training event log and train exit receipt were retrieved. Strict independent completed-training validation passed at remote-evidence/campaign-v6-training-validation-v1.json (SHA256 b6fc70a576c466c5a65d8f177854288b5c6a163d322e1dd42b3e1f456ff0fc48): FP64 lineage and ridge DONE binding, all 1,024 capture records, 512 finite ordered 16-question/32-token updates, 512 coverage rows (8+8), five-checkpoint manifest schedule, smoke artifact bindings and new exit 0/supervisor receipt. It makes no quality/speed claim. Completed selection.json and all five 512-row selection files/summaries were retrieved. Independent selection validation passed: remote-evidence/campaign-v6-selection-validation-v1.json SHA256 3d4950f170bea051c7aa526ced3fd7711f963e6c0f2bb8fe3460a118c734a4a4. All five raw 512-row candidates match frozen development questions/identities, exclusions, summaries, and training checkpoint hashes; the selected step maximizes the frozen accuracy/NLL/earliest rule. Development verdict/raw rows/receipts, CPU token audit and independent checkpoint rehash are now complete and validated; preserve all tensors on host. The supervisor proceeds automatically to final only after all frozen development gates pass. Keep the selected checkpoint/configuration fixed for quality and timing; do not substitute weights.
- Training artifact SHA256: train/DONE.json ed3fd433afc968b18127188990a64e5da87b39d2426c564e60e24fc4bdd365e1; coverage.json 6d65e83c53924f396ce5287ea31f632e58e52b72d2b5586bf531d5f7fd8efd00; events.jsonl 2d43f390ddf5045100e3fdd03480344c3404e86652c3336d34c5eb0e07bed038 (retrieved through training completion); train-exit.json 6aaa1135e3a722ef64ba378f88d664755b53be568c21531b6e8bbd402e48eeea. DONE binds ridge-fit and smoke DONE. Independently rehash all five checkpoint payloads in place after GPU timing is finished; no tensor transfer.
- V6 checkpoint manifest (step 384 selected): step-00000.pt 17396b3f33b9c5507654edc14d47d790280421dd1a1f3596fc3c3c5f06a4b97e; step-00128.pt b08f691a7b1042f0b453d78957aba552ed3350e33e0096772f51ffc083b2d232; step-00256.pt f267f32f9fb7cf25cb35ee9292d85b8bf8f56a9a7a31d6adb402f06f513f3245; step-00384.pt 7ebcaab363ef0011c232d3dff411589c22ef2a92a4856ae6ba336eb54e0ab15b; step-00512.pt 49060b844583b704b313a913c136ede39b021fbc2ce57a4488e5ba013f5f47d2. All payloads remain on the original host.
- Selection JSON SHA256 96d35578489b264f0d27a397cbc1bbd7cbdd0d5c35c7c8caf290010fd283608a. Its independently recomputed candidate counts at steps 0/128/256/384/512 are 419/476/476/486/480 of512; selected step384 has first-token NLL .19700166006432163. These are reference-FP32 128–1024-token checkpoint-selection scores, not optimized BF16 long-context acceptance or fresh-final quality. Do not switch to step512.
- Independent smoke audit passed: remote-evidence/campaign-v6-smoke-validation-v1.json SHA256 12c07dcb06378343b74a6a9f824ccb43d6ca99705d41794c361adaf6820435a7. It verifies artifact/exit bindings, finite paired backward at 128/1024 (16 questions/32 tokens), all 64 preflight rows and exact native/split token/EOS parity, RoPE roundtrips, frozen placement and finite optimized 8K output. This establishes runtime viability only. Smoke DONE SHA256 b0a1ac8ec1eeeab81e147c8b7f2bec443a5e5b6764898524b819176f61d3b112; smoke-exit SHA256 7721dd3f0cbec2c64fee3b860ef9bff6b0ca4a712f09ca89214ce700d85665f7.
- Independent capture-metadata audit passed: remote-evidence/campaign-v6-capture-metadata-validation-v1.json SHA256 360b7940dac5cb4b9a6c1b42f75301c99ca981a7bcdfca298ca0d8b76382fe91. All 1,024 unique manifest entries, ordered original/swapped context identities and token hashes, and completion events match the 512 frozen original + 512 derived training cases. Declared capture bytes 226,750,276,608. The v6 manifest is byte-identical to v5 (SHA256 3b2d420c0cac14470112728557321c47f98dee392915f3b3df4ef7ca01bbe3f8); capture tensors remain remote and were not independently rehashed in this metadata audit. Capture events SHA256 be8efcae3c8127256845493a2c1d0fc53b73d9ae48a043814ed701b58a31ad92; paired contexts SHA256 992842169fdd84b8c83b211b752561a5a12f3f04a40af3763efa91eae44b9585.
- Independent 80-layer numerical audit passed: remote-evidence/campaign-v6-ridge-validation-v1.json SHA256 92866b3e15470c6b8820f4b00572133c06b1cd4beac524e096db802cd670601a. Retrieved train/ridge-fit.json SHA256 b1f87f2cac506614166173a7be79180fcd74c5567423b082e06c12f6e02c1a19 binds the frozen config/capture manifest/paired contexts. Every layer reports 494,272 rows, unchanged ridge .01, FP64 normalized statistics/Cholesky, finite weights, SPD and coefficient-bound success; highest FP32 execution and TF32 false. Maximum residual 4.254e-15, maximum absolute weight .24157, maximum output-column norm 2.00003 versus bounds about 5. Layer 0 matches the earlier independent FP64 reference within 7e-9. These records support numerical correctness, not answer quality or speed. Training DONE binds ridge-fit and the strict completed-training audit passed. All checkpoint payloads were independently rehashed after timing stopped.
- CPU preparation supervisor2307907 completed both preparation and independent tokenization with exit0 at1791031321.5721002. All1,104datarows and512derivedswaps audited CPUonly. Completedmetadata/dataJSONretrieved underremote-evidence/campaign-v6 and completed-preparation-v6.tar.gz.
- Independent localprelaunch validation passed: remote-evidence/campaign-v6-prelaunch-validation-v1.json SHA256cdc703dca648f1c6ec23b220dd7a4935e1104ba148f7fbf9a63f3121173467de. It binds numericalproof, v5rejection, byteidenticaldata,512swaps andcompletedCPUaudit.
- ConfigSHA256dfae9637b71fc060076aeb2ba13b4953d3544e95df43e3aa766d0566c17fb5a0; iterationSHA256316b65afa2f5d0a1a1f5f533818f601c8c7c7c75574001a49c77d6aa2942b1aa; prepareDONESHA256185d41d981becd35162a1e5405b6b7af5a48fe2ee90e2aa9e98caa21d63441f3; CPUauditSHA2562a838399fc3d248be55dfd2e83b7d7fc630d4e828a05da3e3d9b46edc10ea69b.
- All source/tests reviewed. Relevant59tests and integrated37tests passed, Ruff/Pyright clean. Root corrected the candidate CPU validator's parent/newprefillhash comparison beforedeployment. Onlyproductionmodules cross_family_prefill.py andcross_family_scale72.py changed.
- deploy-v5.tar.gz SHA256334056f3018d7a6f7e0318ec3a080fc91b2c4697444f64377d66da5cda4940d8; manifestSHA2564a67964fbf616542deff3d4a41a387240368ba03df3cd776cba03dba76c93da5. All67archive members/66manifestfiles verified onhost. Local deployment-v5-receipt.json underremote-evidence. No tensor transfer.
- Independent numericalauditSHA2561d9e237d279854936b15bf4d3fe4f4631c5cfd79dc026ab3ebaa2b7d2a189f21. Remote immutablecopy independent-ridge-diagnostic-v1-validation.json; also packaged as src-v5/ridge-diagnostic-v1-validation.json.
- Lastadmission: noGPUjobs, allselectedGPUs81,080MiBfree, hostmemory1,871,279,120,384bytesavailable and26,868,100,227,072bytesdiskfree. No unrelatedjobs stopped.

## V6 numerical correction and frozen protocol

Same v5 paired data, fresh captures/ridge/AdamW, rank64,512updates,lr1e-5, CE(answer+EOS)+.05normalizedcacheMSE, checkpoint schedule0/128/256/384/512. Same FP32 normalization/FP32 trainable state. New opt-in --ridge-accumulation fp64 computes X.T@X/n and X.T@Y/n in FP64 rowchunks8192, adds unchangedridge.01, and uses FP64 Cholesky. It checks finiteweights, SPD, residual<=1e-8 and per-output ridgebound; all80layerdiagnostics are recorded in train/ridge-fit.json and bound by train/DONE.json. Config additionally binds cross_family_prefill.py, previously bound only by deploymentmanifest. Actual FP32execution is explicitly highest/TF32false and recorded.

Every train/dev/test/warmup/final data file and all inference/quality/control/pairedtiming gates are unchanged. Same selectedcheckpoint/config for quality and speed. No claim of improved answerquality yet. Numerical correctness does not guarantee development/final acceptance. Modelinference remains BF16 with foldedBF16dense/sparsemapper; only initialization's normal-equation computation changed.

validate_results.py/validate_development.py now understand scale72-fp64-ridge/v1 ->src-v5, exactv5parent+diagnosticlineage, byteidenticaldata, addedprefillhash, and80layer ridge-fit evidence. V5regression audit stillvalidlyrejects. Use newoutputpaths forv6; preserve allhistoricalaudits.

## Completed ridge diagnostic proof

Original source/output ridge-diagnostics-v1/ridge-diagnostic-v1 (supervisor2307022/worker2307027) completed; do notrerun. All1024trainingcapturepayloads (226,750,276,608bytes) were rehashed in place,494,272rows. No models, development/finaldata or tensor export. Deterministic worststep0layer0 reproduced savedweights bit-for-bit. FP32regularizedGram minimum eigenvalue-.0209814 andCholeskyinfo764 (notSPD); maxcoefficient76.868, maxcolumnnorm1340.315 vsbound5.0000017. FP64 accumulation restores minimum eigenvalue~.01 andCholesky0; maxcoefficient.234644/maxcolumnnorm.691225, residual2.59e-15. The oldweights have13.07% residual against the FP64system. This proves an initialization numerical defect and supports the same-objective repair.

Retrieved resultSHA25639bb14e56aa7f8a2e3d985fa51d53bbaa7a6baba615c117aafdac64726ee752a; DONESHA256b9929ff59ad4591f18ce85d3cfe0086cc40daa98fc30494e46d57c78fb6b1341; supervisorSHA256b76b7c5f1408e370deb91b312093e443c347eabed9dea1e0b4df3c2c9f0b3101; exitSHA256d8e4f7fb859085fae952927f2bd91fe268767ea14c1dabb1fc6f7dec0d587aa6. Independent validation passed at remote-evidence/ridge-diagnostic-v1-validation.json, with all three validation/proof/repair flags true; a separate agent reviewed rawJSON and causal limitations. It makes no answerquality or servinglatency claim.

## Completed precision diagnostic

Earlier precision-diagnostic-v1 also completed and its160request matrix independently validated (auditSHA25698015702f3100a1a34320558dd0e9bcb808682c5933def183531be804aa5a07a). Onefixeddevelopmentfactset×8questions at1K/8K. At8K v4step512 got8/8 inallvariants; v5step384 got3/8 inFP32/TF32 versus0/8 inBF16. Precisionamplified anunderlyingregression; BF16alone wasnot thecause. Allresults/sources preserved; detailedprovenance is in history/CONTINUATION-before-campaign-v6.md.

## Validated failed v5 outcome

Strict independent audit passed protocol validity and reproduced the rejection: remote-evidence/independent-development-validation-v5.json SHA25638ebdab6e92188c5455542de44178d3acfdd2ada90d089052a00c2932aa54d86. All3,840 paired rows complete. Native/dense/sparse correct counts at1K/2K/4K/8K:63/54/54,63/33/33,64/41/41,64/1/1 (each/64). Wrong-source changed/unchanged counts:11/16+41/48,10/16+31/48,10/16+30/48,1/16+0/48. Dense/sparse exact token/EOS mismatches:3/24/0/57 across192 comparisons per length. All logits finite. Sparse total first-logit medians129.46/179.16/286.09/517.05ms; paired savings48.80/65.13/72.47/76.28%. These speed values do not establish a usable result because quality collapsed.

Selected step384 SHA2561c5251b00aaaea14b31e348fa5929395d1d5d894a49e1d229716918cd932ecc6 remains the fixed failed candidate. Its FP32 short-context selection486/512 contrasts with optimizedBF16 long-context collapse. BF16/folding sensitivity is a hypothesis, not established causality: v4 used the same optimized path successfully, and dense/sparse collapse similarly. The next bounded diagnostic compares v4step512 and v5step384 at1K/8K across referenceFP32, optimized dense/sparse TF32 and folded dense/sparse BF16 on one fixed development fact set ×8questions. No final data, no training or fair speed claim; preserve the frozen campaign and all thresholds.

Completed original-host audits: campaign-v5-development-tokenizer-audit.json SHA2569ba505c04e36b3cef147e3edf25100876b10aea74bc55153ab7633e422e66d5d (256cases), and campaign-v5-checkpoint-hash-validation-v1.json SHA2562b44a925786726203e974ce0393e9c60055520589ec5c8acac6ad345c9c0998e (all five checkpoint payloads independently rehashed in place, none transferred). REJECTED SHA256e36e164d44e5e261266ab9d66753c3ef34356507872de0b46768978cdd90bd15; raw paired rows SHA256c3bba8cebe63f9134a59994bec0f38bbf043cbd50c0bad50ba233628639765f6; supervisor SHA256196eaab9dee05d50082ccca48b62ef9c4b70347f73975d0203bbdcd55bb36f4c.

Completed training JSON, coverage and raw metric rows were retrieved. train/DONE.json SHA256c20f4af3c72d1f2c0d432408ee6339940a32c7927c74d5c71f177686991cfead; train/coverage.json6d65e83c53924f396ce5287ea31f632e58e52b72d2b5586bf531d5f7fd8efd00; events.jsonlbe1642bccde024078af1b6f9518ed5bef741fc0e103d6a1076a69cfae4c7e0f0; train-exit189bd5b0cd78b83de60ad1fadc75997e14be71216ccd9d0074104102f116d928. Five checkpoint hashes are in DONE; step384 is now selected. Step512bcec52930ed36fd99a1a503b5dce37c2e1109ca6828bb36b7dc1b6c606743857 remains a saved unselected candidate. Independent training audit passed: remote-evidence/campaign-v5-training-validation-v1.json SHA256aaf783c455130afcb669046b0f5bb68cdbf6c292a84cac2614354a3b33c3820e. It verifies strict paired lineage, all1,024 capture metadata entries,512 finite ordered16-question/32-token updates,512 coverage rows (8+8 questions), the five-checkpoint manifest, smoke binding, fresh exit0 receipts and frozen placement; it makes no development/final quality claim. All checkpoint payload hashes have now been independently verified in place after timing stopped; no tensor transfer.

Independent selection audit passed: remote-evidence/campaign-v5-selection-validation-v1.json SHA2565e47fd6776efb82d2ef1f7a1ce5048250fe9f07e91d35685887b3a4550e49d1e. All five512-row raw candidate files and summaries were retrieved; frozen dev questions/identities, train disjointness, candidate hash bindings and selection rule were checked. Correct counts for steps0/128/256/384/512:328/468/462/486/482 of512. Selected step384 has first-token NLL0.2570257935809006. Selection JSON SHA256cde65db86fc1e14e042663d5206c2f53bdcef2d19488d0facf693305f145d1dd. These are128–1024-token checkpoint-selection scores, not long-context acceptance or final results. Preserve step384 for paired quality and timing; do not substitute step512.

Completed v5 smoke JSON and native-preflight raw rows were retrieved, with train/models.json and the smoke exit receipt. Smoke DONE SHA256d62d65271922d94c196f8564cc00fd8a66777b922da66cfaf69c0fb09ccad606 records both128/1024 backward buckets, no native-preflight validation errors, and finite optimized8K output. Independent audit passed: remote-evidence/campaign-v5-smoke-validation-v1.json (SHA2563db101de39bcedd436efe3f26d71961be0883a0420cc75303985300e5d6c0c6b). It verifies all five recorded artifact hashes, paired16-question/32-token finite positive gradients,64 finite preflight rows with exact native/split token and EOS parity, RoPE roundtrips, model/GPU placement, and finite optimized8K output. Smoke success establishes runtime viability, not mapped quality or speed.

CPU preparation supervisor2294472 completed both preparation and independent tokenization audit with exit0 by1791022665.3550375. All1,104 frozen data rows and512 derived swaps passed; no CUDA initialization. JSON/text metadata retrieved; no tensors transferred. Independent local prelaunch audit also passed, at remote-evidence/campaign-v5-prelaunch-validation-v1.json (SHA25659c0ccb0798f4b2b40a8452d597477d63d23b6a9a435dc39409fb28c56e2b6e2), binding parent v4 rejection, both changed source modules, all data bytes, and all512 derived cases.

## Historical v5 paths and provenance

- Local: /Users/medha/Desktop/yc/kv_cache/results/cross-family-scale72-20261003
- Remote root: /home/ubuntu/cross-family-scale72-20261003 on ubuntu@209.20.157.40
- Successor source/output: src-v4 / campaign-v5; runtime-v2; exclusive h100-campaign.lock.
- CPU preparation: src-v4/prepare_paired_training_v1.py, then src-v4/validate_prepared_v3.py, CUDA_VISIBLE_DEVICES empty. Launch/exit/log: prepare-v5-launch.json, prepare-v5-exit.json, prepare-v5.log.
- Completed v5 GPU supervisor command: python3 -u <root>/src-v4/supervise_v5.py. Receipt is campaign-v5-supervisor.json; logs/exit records have campaign-v5 prefixes. Launch receipt is campaign-v5-launch.json.
- deploy-v4.tar.gz SHA256: d4eb1c63d9f039cf64ac5b3f19562a22e72a29e1f8be96207f65fd76d1926119
- deployment-manifest-v4.json SHA256: 6063a8eab51beb6a4513edc797087cd2bded156e60defb47738262fb2d01c338
- All58 archive members verified locally and remotely;57 source/provenance files plus manifest. No checkpoint/tensor transfer.
- v5 config SHA256: 5bf843cecfec6c13f3755f652e95b8b742d06d39d849ca7291a0a343f8bd9dd6
- v5 prepare DONE SHA256: b8aa69f1d984e4d71687af275d8c2635b710b77aa41b445d44d7fe9d8e8d712c
- v5 iteration SHA256: cf7e503037dad9bdefdf3b510678ea5fa14b8aaf3a3c9faeb35a4dea057e661a
- v5 derived counterpart file SHA256: 7ad4859da6636530ceef3ef6ed1c5751e1692999a9c0bc33e4ed5a5caf60b513
- v5 independent CPU audit SHA256: 3ca89801ef15ec9b3f9988d960e525ceb1b78caf1e20cfa58896ced9cc099366

Source changes are limited to cross_family_scale.py and cross_family_scale72.py plus CPU tests. Paired helper and integrated driver passed31 targeted tests, Ruff and Pyright. Independent read-only review found no deployment blocker; supervisor now validates the exact paired iteration declaration, manifest version and all CPU-audit counts. It checks300GiB available host RAM and disk before GPU admission. Recorded admission capacity:1744GiB host RAM,25247GiB disk, no GPU jobs before this campaign launched. Preserve the entire protected host192.222.52.111.

## Scientific change: paired original/swapped training

V5 preserves all five train/dev/test/warmup/final JSON files byte-for-byte from v4. Same128 training bases × four128/256/512/1024-token buckets,512 optimizer updates, rank64, lr1e-5, ridge0.01, CE(answer+EOS)+0.05 normalized cache MSE, checkpoint schedule0/128/256/384/512.

For each training row, capture the original context and its already-reserved swapped-fact context. Fit a fresh ridge on both. Each optimizer update sequentially accumulates half of each context objective, asks all8 questions under each actual prefix, clips once and updates once. Thus16 questions/32 supervised tokens per update and1,024 capture files; training compute doubles while optimizer steps and inference stay fixed. Fresh AdamW and ridge; no checkpoint warm-start or inherited GPU stages.

The CPU audit writes prepare/derived-counterfactual-cases.json (512 ordered swaps), verifies all actual tokenization/labels/identities, and hashes it in prepare/independent-tokenizer-audit.json. Smoke/train load that frozen file. Captures are indexed0000.pt and0000-counterfactual.pt etc. train/paired-capture-contexts.json binds the1,024 original/counterfactual rows; events are completed1..1024. Coverage512 rows must each show questions16, original_questions8, counterfactual_questions8. GPU graphs remain sequential; expected host capture memory/disk~211GiB.

Completed capture metadata was retrieved and independently validated: remote-evidence/campaign-v5-capture-metadata-validation-v1.json SHA2569430eb62a1eaa0b6b5cb44c8502e2a5c89e6bad8a98efd15c8f4698b8ab6a9d4. It confirms1,024 unique manifest files, exact ordered original/swapped pairs bound to all512 frozen training cases, actual prefix identities/token hashes, and matching completed1..1024 events. Input hashes: capture-manifest.json3b2d420c0cac14470112728557321c47f98dee392915f3b3df4ef7ca01bbe3f8; paired-capture-contexts.json992842169fdd84b8c83b211b752561a5a12f3f04a40af3763efa91eae44b9585; capture-events-extract.json8f25e6876312e8bf2ae8a76c21fc87f56683b4a3b5ca0f3ccb286f095fa05253. This was a capture metadata audit only: tensor payloads remain remote and were not independently rehashed. Training was incomplete when that capture-only audit was written; its later completion is independently audited above.

See PLAN.md and dev-next-iteration-analysis-v2.md. Four of v4's five remaining8K control errors also occurred at shorter lengths, so this change targets swapped-context supervision rather than8K-specific tuning. No final outcomes have been evaluated.

## Validated parent v4 outcome

V4 supervisor2285565 / development worker2288190 finished at1791021654.975222 with exit2, status development_rejected. No final directory exists. Its selected step512 SHA256 is f0ef2e3d25d13a61e2fe7dc1fe186d90552eb3423e5c5346ad208073c67d6e8e.

All3,840 paired development rows passed independent protocol validation. Primary native/dense/sparse recall at1K/2K/4K/8K:63/61/61,63/61/61,64/61/61,64/62/62 (each /64). Sparse latency medians129.189,178.847,285.557,517.108ms; paired native savings48.925%,65.177%,72.525%,76.265%. Dense/sparse generated tokens and EOS matched exactly. All primary quality/gap/runtime/speed gates passed.

The sole failed gate:8K unchanged wrong-source control43/48=89.58%, below90% (44/48 required). Changed subgroup15/16 and pooled58/64 passed. Do not weaken the failing threshold or advance v4 to final.

- Strict audit: remote-evidence/independent-development-validation-v4.json SHA25610582f592659d868910695e8233af6573a860b0e7fe4c2b082678783eabf1ca3.
- REJECTED SHA25688a40cb7a302e9bdd66db50785d5a3b31a30c35660050f14c816211306abc09f.
- Supervisor SHA256ea1cfce93418b26337e7968a9929b93097b14170ab580832ccc7f9d7c082867c.
- Fresh CPU token audit: campaign-v4-development-tokenizer-audit.json SHA256a299e9d4280260712af08b62635f6dc9d71f80f91d9c1e650238e15df512b5c5.
- Five checkpoint payloads independently rehashed in place: campaign-v4-checkpoint-hash-validation-v1.json SHA25670df2a3e48fff6b03789d3af4f481be53d210eeeee2d8262d9771b6e6563b7dc. Tensors remain remote.
- Development-only real PNG/PDF figures: development-v4-quality and development-v4-latency. DEVELOPMENT-v4-RESULTS.md explains rejection; plot_development_v4.py reproduces them. No final success claim.

## Frozen evaluation and runtime

Source NousResearch/Meta-Llama-3.1-8B-Instruct revision d10aef7999a2b5ba950ab3974312feeedbfe0b77 (32layers); target Qwen/Qwen2.5-72B-Instruct revision1793d8dc84ca3da170f80213bdb82b082f9a65c0 (80layers). All54 public files staged; no redownload. Source/mapper GPU0; BF16 Qwen layers27/27/26 on GPUs1/2/3, no offload. Native uses the identical three receiver GPUs; transfer adds one source H100. FP32 mapper training, folded BF16 dense/sparse evaluation with eight-layer chunks.

Count fresh source prefill and cold metadata on every request. Use the same selected checkpoint/configuration for quality and first-logit latency. Three balanced repetitions. Selection rule: highest development exact accuracy, then lower first-token NLL, then earliest checkpoint. Require native/sparse≥95% per length, gap≤5pp, finite logits, dense/sparse and native/split exact generated tokens/EOS, six controls including unchanged/changed subgroup gates, and positive paired8K savings. No final without full development acceptance. Final has64 fresh fact sets reused at four lengths; if it ever fails, later candidates need a disclosed fresh final set.

These experiments test synthetic eight-record recall.2K–8K extrapolate beyond1K training; no general-language capability claim. Development has8 shared fact sets ×8questions per length, not64 independent facts; do not use independent-question confidence intervals.

Frozen exclusions SHA256405afc5dfd4b4fd265725df1b7787c3d6a08bc77ad082e38af2e622255c85f5b (1,004 historical identities). Data hashes:
- train.json81895b15a43d7ab86b35f4481ab68c0ef997263927502900dbbd586d8e994856
- dev.json0c806a4250870c3581b17b45514d98fc4c0d87b704102d7759349e90063cdd91
- test.jsonf6a463750e86d046ef26911a99892f30de88e7a5d40ab57062d95101424fbe4a
- warmup.json97d26a6349050249e01a41f795f8f1cbc2fbb4cd379d55faec43919da54de832
- final.json97f8b615d45791e67a40ee88943d4314c6b2feedd3b017c7f502f7fcb5ab57eb

## Validation / follow-through

validate_results.py and validate_development.py support strict v5 lineage, including CPU-audited derived cases, ordered1024 capture map/events, finite16-question/32-token updates and512paired coverage rows. V3/v4 regressions pass and all published audit bytes are preserved. Full v5 validation waits for real runtime artifacts. Do not overwrite the original independent-development-validation-v1.json or the v4 audit; pass a new --output for v5.

Actual development verdict files are ACCEPTED.json or REJECTED.json. Development audit can run while accepted final is executing. Final audit requires a stable completed supervisor receipt with all four new stages exited0. Collect JSON/raw rows only, validate hashes/identities/pairing/exact outputs/EOS/controls/placement/total timing, and save final real PNG/PDF and RESULTS.md from validated outcomes.

Development paired cases have stale inherited source-token metadata unused by runtime. After paired timing stops, run audit_development_tokens_v1.py CPU-only for v5 and save campaign-v5-development-tokenizer-audit.json. Use actual token counts from that audit; do not mutate frozen cases. If development rejects, preserve all evidence and design the next version from development data. Keep the existing heartbeat active until requested work and validated delivery are complete.

## Authorization and protected resources

The user approved disclosed service downtime with “start it bro”. All named unit stops completed; no approval is pending and no additional stops are needed. See downtime-approval.json, service-release-completed.json, SERVICE-RELEASE.md. Preserve all disk files, services and failed attempts. Never touch192.222.52.111 or its OLMo–Granite/Ultravox workloads; never transfer previously denied checkpoints/tensors. All72B checkpoints stay on209.20.157.40.

Prior detailed records are preserved in history/CONTINUATION-before-campaign-v5.md and earlier history. Current approval and v5 state supersede historical pending-approval/running-v2/v3/v4 notes.


V5 development-only report/graphs saved and visually verified: DEVELOPMENT-v5-RESULTS.md, development-v5-quality.png/.pdf, development-v5-latency.png/.pdf; plot_development_v5.py reproduces them. They explicitly show rejected quality/parity, synthetic recall/extrapolation and the extra-source-GPU latency caveat. They are not final results.
