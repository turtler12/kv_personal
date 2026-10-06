# 72B campaign: record-order training complete; evaluation runtime repair in progress

## Current action — immutable evaluation v2 repair

Training record-order-v1 completed128updates at1791239065.0496526, exit0.
Original GPU supervisor2616277 and worker2616529 are finished; GPUs0–3 are free.
Completed12metadata products retrieved in record-order-v1-completed-transfer.json.
Train DONE SHA c7565c88272ff4d7e42eb9cf6bc52ab3da3b16226ffd0e5b65764ed304d9466a.
Independent reviewer verified all hashes,128unique bases/32perlength, all finite
four-context losses, objective arithmetic, five checkpoint/state-proof records,
unchanged source/config/parent and27/27/26placement. Actual tensor verification
still requires the original-host CPU preflight. Do not retrain or transfer tensors.

Evaluation src-v1 deployed once at1791239708.9851058. Its first CPU preflight
FAILED at1791239731.0533543: immutable trainer `_load_bound` cannot import its
sibling `record_order_objective_v1` when loaded from the evaluation directory.
No GPU evaluation/output/supervisor exists for evaluation-v1; no final was read.
Preserve deployed evalsrc-v1 and all failed receipts. Do not rerun its preflight
or launch development-v1. Evidence:
remote-evidence/record-order-evaluation-v1-preflight-failure-inspection.json.
Exact remote deployment/reserved/FAILED hashes are98b46c0a793c4cdbba52dcc9e3bbb3907adb48f45b5b99ffcb39b39387c0b7a3,
53e8465f2c54cde0387d5a6afa2ab59e95a110d2be678cc52ed2a73b842cd8bf,
99474c6139a03efed53d1914ff7de65cf5110c28753206737f616c2dc763cf08.

New local source/output versions record-order-evaluation-src-v2 /
record-order-evaluation-v2 are being prepared. Runtime-only repair: hash-verified
training sibling modules are resolved temporarily and interpreter state restored;
training source/config/checkpoints, all data, selector, timing and79gates unchanged.
V2 must bind the failed v1 receipts and absence of v1 GPU/final output. Expected
recovery field contract:record-order-runtime-recovery-v2.json. It is not a produced
v2preflight receipt. No v2source has been deployed and no v2phase has launched.

Ownership:hybrid_diagnostic_review owns evaluate/supervise_record_order_v2+tests;
validator_schema_review owns completed CPU audit/decode/strict validator v2+tests;
root owns v2deployers/retrievers/tests/manifests;v7_training_dynamics independently
reviews. Preserve all v1files. CPUversion:completed-record-order-audit-src-v2,
completed-record-order-cpu-audit-run-v2,evaluation-v2/audits-v2. Training stays v1.
Operational v2files currently contain fail-closed UNFROZEN hash sentinels: freeze
only after source review, then run targeted tests/static checks and CPU preflight.
Do not use the v1evaluation launch commands in the historical readiness section below.

## Current outcome

Llama3.1-8B to Qwen2.5-72B attention-response-v1 is COMPLETE and independently
REJECTED on development. All 128 training updates, five checkpoint evaluations,
3,840 paired/control rows, and original-host CPU audits finished. Do not rerun them.
Selected update32 SHA e3cd9dc2f4485a951609fb607d727861af0faba8d324b62bae9c15416613f3eb.
Sparse correct at1K/2K/4K/8K:63/62/62/59of64; native63/63/64/64.
8K sparse517.436ms versus native2179.668ms; paired median saving76.2603%.
Exactly75of79gates pass. Failures:8K sparse accuracy<95%,native gap>5pp,
4K changed-answer wrong-source14/16<90%, and one8K dense/sparse output mismatch.
Final is still UNUSED. The scientific rejection is not a runtime failure.

The canonical independent audit is local:
remote-evidence/attention-response-evaluation-v1/independent-development-validation.json
SHA265f577b8abe9b749af3d4b6e2f50083d0993d012c0fbe9497685a4cb56b0aa4.
Validator validate_attention_response_development_v1.py SHA
 dd4b651f1b898ce1c3d15458238fa2d507cbf9e1a0bb7bf2a8c3b2f69ec99bbf.
Canonical audit was staged byte-identically back on the original host under the
campaign lock at1791233446.258183. Receipt:
remote-evidence/attention-response-v1-validation-staging.json. Only aggregate
validation metadata was staged; no private data or GPU job was involved.

RESULTS.md and DEVELOPMENT-attention-response-v1-RESULTS.md now report this result.
Quality/time PNG and PDF:development-attention-response-v1-quality/latency.{png,pdf}.
Root rendered both PDFs through Poppler and visually verified complete, readable
figures without clipping. Delivery receipt:
remote-evidence/attention-response-v1-delivery-validation.json
SHA9d4defe9ffe6cc9a2405cb5329acdc608618838e0f8376c6636239eaeb2ae772.
Plotter SHA7d4b547ddab513936a9fb067996a77a137af59a12f204e780f4ff4b1c5c588b8.
Report and graphs use the same selected checkpoint and independently recomputed audit.
Comparison:remote-evidence/attention-response-v1-vs-neighbor-margin-v1-descriptive-comparison.json.
Previous RESULTS.md preserved in history/RESULTS-before-attention-response-v1.md.

## Original-host completed phases and retrieval

Host ubuntu@209.20.157.40; root /home/ubuntu/cross-family-scale72-20261003.
Training attention-response-v1 finished exit0; all five payloads/frozen tensors were
independently checked in place. No checkpoint or frozen dataset was transferred.
Evaluation supervisor2606829/worker2606922 finished exit2 at1791231472.0660768.
DONE SHAba13af238bbe26ede2a5be03702b4def4d1bb96f90728852b48417d24b603075.
Terminal supervisor SHA214c5e6140361057ed5482b9a213f898ac53ecf811fc59fc7cfa95fad0d436e3.
All20allowlisted result products are retrieved; manifest:
remote-evidence/attention-response-evaluation-v1-completed-transfer.json.
Reuse existing local V13 paired cases only after matching frozen SHA
1f3d307234328bbae1c896b86d05c44cd1a1a0bc590e2d1a74e61a9c794c80e1.

Reviewed CPU source completed-attention-response-audit-src-v1 was deployed once at
1791231686.476502, manifestf036813b1487376b19a90762fb42036b0a268d87339bd50830b3afef9482a238.
Sequential CPU runner2611854 launched once at1791231700.4970934 in
completed-attention-response-cpu-audit-run-v1. Tokenizer/checkpoint child2611855 and
decode child2612065 both exited0; all audits finished1791231835.6958878.
All15allowlisted proof/terminal files retrieved; manifest:
remote-evidence/attention-response-evaluation-v1-cpu-audits-transfer.json.
CPU combined proof SHA495f5a53dfb1d7f8ea4030243994326d3d5b516901cd5d38ecc21e7472c8908d;
decode proof SHAbbe779862aa8142b6df3565ff7ff1a0983d2d69badaa406e4b31982ff99ab4d4.
The v1 local CPU retrieval wrapper missed a transfer-metadata `kind` field and
failed before any local evidence write. Preserve its failure receipt. v2 corrected
only that field, retrieved completed evidence successfully, and never reran an audit.
Do not rerun any deploy/launch/evaluation/training/audit command for this attempt.

## Active candidate: record-order-v1 training running

Read prospective dev-next-iteration-analysis-v12.md, reviewed OKAY by independent
critic after exact RNG/audit pins/compute caveat were added. Plan SHA
8bfb8844c4b01be18ff81050a9d126ee5945e70bafb6def5577e8f300d388d5b.
Candidate record-order-v1, source record-order-src-v1. Start fresh from original
V13step1024 parent and the neighbor-margin recipe, not attention-response weights.
Only change: one deterministic train-only record permutation per base, giving
four factual/counterfactual contexts averaged at.25 within each fixed optimizer
update. Exact seed202610052 and algorithm are in the plan. Preserve128updates,
original schedule/base-to-length assignment,rank64residual,LR3.75e-6,CE+.05MSE+.1hinge,
checkpoints0/32/64/96/128,precision,placement,selector and all79gates.
No cosine term. Sequential capture/backward then one clip/step bounds memory.
No matched-compute control: do not attribute any future gain solely to order diversity.

Native agent ownership (not remote supervisors):
- hybrid_diagnostic_review:train_record_order_v1.py,record_order_objective_v1.py/tests.
- validator_schema_review:supervise_record_order_v1.py,audit_record_order_preparation_v1.py,
  build_record_order_policy_v1.py/tests and generated policy after source freeze.
- v7_training_dynamics:read-only independent plan/source/contract critic.
- root:plan, integration, review, deployment/admission, final validation and reporting.
A new executor could not spawn because the native agent limit was reached; ownership
was explicitly reassigned. Reuse the three agents above. They are not GPU processes.
Source passed independent cross-file review. Trainer/objective have75passing
focused tests,Ruff/Pyright clean; immutable source hashes are
hashes e74e62ae92ce65cba3382c1b0f2de79bcbb13c39a0cf22900617507a3ba903c8 and
35764fc4bfeb6b3719e984ac77f66be5b3e01d6bded9658952d71e756e87e296.
Supervisor/auditor/builder have66passing focused tests,Ruff/Pyright clean;
deployer has41passing tests and independent review. Critic independently reran
all141scientific-source tests and41deployer tests successfully. Policy was generated
deterministically and allfour phase bundles verified against the same manifest.
Source manifest SHAfc3d560b98b8cb164fdb7e1865c4cf3fe5f14d6267126e51b5d76a7f8bf5ef66;
policy SHA05dde3fe2d99c04abc45d108a6098b2308eaba33555535fbc58d79a247701665.
Read remote-evidence/record-order-v1-local-readiness.json for local evidence.
Deployment completed once at1791233853.7077382; receipt
remote-evidence/record-order-v1-deploy-receipt.json. CPU prepare supervisor2615246
launched once at1791234009.9962783. Receipt
remote-evidence/record-order-v1-prepare-receipt.json. Preparation completed exit0;
terminal supervisor SHA7e13a2e4620341a0d371b568e6e30ebf1e2d3443e8804c74e079686147f5fa49.
Config SHA c1a468265c3c8241c66c8b15676d3512546bb05ba31b5f5ccf584ea9abc260c5;
prepare/DONE SHA12037c29ff0bab0354bf57c5f1df2bf4957b9ac48f19c02da23767930ad0729a.
Independent audit supervisor2615753 completed exit0 at1791234433.5981355.
Proof SHAbcb12687ac8028bbd2bf0ab3802949d2181e3313d375ecb5a0af7052d410e453;
terminal SHA8a3e8df11aa4ed77b538b31e33581f917f7ca7e4705cb85653b7d5734549f5a5.
Root separately verified20strict claims and all available aggregate/digest bindings;
receipt remote-evidence/record-order-v1-independent-preparation-local-check.json.
One ad hoc local check originally expected config.schedule_sha256; the actual field
is predecessor_schedule_sha256. Corrected the read-only local check, which then
passed. No deployed code/data changed and no remote phase was rerun.

GPU supervisor2616277 launched ONCE at1791234548.4662313, receipt
remote-evidence/record-order-v1-gpu-receipt.json. It holds h100-campaign.lock.
8Ksmoke worker2616285 finished exit0 at1791234676.3631136. DONE SHA
7c71157fa680ee4753afbc4a8e7419cfc17ab506c770153484181b965a7724be;
result SHA f822216cd329a40c690b4411c747501f2f4ce1264c29af8d7c9a82f24246aaf1.
Root verified finite four-context loss/gradient,32questions/64labels,8192targettokens,
unchanged27/27/26receiver placement, no dev/final access and completed hash bindings.
Snapshot1791234679 confirms train worker2616529 started under the same supervisor;
the smoke model was released and fresh parent/model loading begins for training.
Latest snapshot1791238542 (2026-10-05 22:15UTC) confirms112of128updates completed,
with finite losses and gradients, worker2616529 onGPUs0–3 and unrelated services
unchanged. Peak reserved GPU0 memory is71.29GB (66.4GiB). Continue this same active
run; do not launch an evaluation until terminal training is verified.
Unrelated services2509666/2518292remain onGPUs4–7. Do not stop them.
Do not rerun deploy, prepare, audit, smoke, train or the gpu launch.
Use inspect_record_order_v1.py for read-only
status and completed metadata retrieval; its allowlist excludes checkpoint/data.
The running GPU supervisor automatically runs8Ksmoke then fresh128-update training.
Inspect any failure and preserve the immutable source/output before a repair.

Next-stage LOCAL source is already prepared/reviewed, NOT remotely deployed:
- evaluate_record_order_v1.py SHA6101640453fb897e8b175cc03af2d76f8f799e791c0f5ab6e08eb0c66a943ec5;
  supervise_record_order_evaluation_v1.py SHAafb158977f424cbaf5f8c77f6d712e67bdfa52e4e647927e54728dc8d1bcd81f.
  Two-file manifest deployment-manifest-record-order-evaluation-v1.json
  SHA5b70c9697b8556ff4fcf876e84a8b6d20cb96f84debd2e6d05b8557ff02d9fbc.
 189focusedtests+Ruff/Pyright pass; critic independently56tests/OKAY. Actual
 configc1a468... is pinned; five checkpoints,selector,pairedtiming and all79gates
 unchanged. Deployment must await terminal training and recheck source hashes,
 lock/freeGPU admission and absence of any previous evaluation attempt.
- run_completed_record_order_audits_v1.py SHA494a546f43bf4b40187f5e0f6b335eeae0d522edccd16ce4abcd2f74397c8638;
  run_completed_record_order_decode_audit_v1.py SHA423b7d85c80a45df8fd6d44341a1c90a076a600b0c0909dc00103b9ad32b3ee2.
  Manifest deployment-manifest-completed-record-order-audits-v1.json
  SHAb99cd03330e73e01c8886f268425cd64cc114d8614d8400cc3c723f9f0f0f669.
 73focusedtests+Ruff/Pyright and independentcritic pass. Postrun CPU proof rehashes
 private schedule/negative/augmentation arrays on-host and returns only aggregate
 hashes/counts. Never transfer these arrays or checkpoints. Run after terminal
 development timing, not concurrently with GPU timing.
- validate_record_order_development_v1.py is finalized at SHA
 eedea8b51d0d73d101ed30896b5be38e74eff4b9feb04d540bd0f0b6add370ea.
 All pins resolved;89tests+Ruff/Pyright and finalindependentcritic pass. It validates
 actual retrieved preparation metadata and requires matching augmentation proofs
 on allfour CPU products. Full development validation has NOT run; outcomes do
 not yet exist. Source/test/manifest readiness receipt:
 remote-evidence/record-order-v1-next-stage-local-readiness.json.
Operational deployment/retrieval utilities are now also prepared and independently
reviewed locally; no remote phase was launched with them. Root combined suite:
127tests pass, Ruff clean, Pyright0. Frozen utility hashes and review evidence:
remote-evidence/record-order-v1-operations-local-readiness.json
SHAcf82ce00d6834e70f955b18e16537579931b066333cd46c5ef5437cf282bc10d.
The initial retrieval review required exact live configuration/manifest bindings;
these were fixed and independently reviewed before remote use. Scientific source,
protocol and all79gates are unchanged.

Next commands, executed from repo root with research/kv-transfer/.venv/bin/python
and this results directory as the script path, in the following order:
1. After terminal training, retrieve_record_order_training_v1.py retrieves only12
   completed metadata products; independently inspect128updates and terminal proof.
2. deploy_record_order_evaluation_v1.py deploy, then preflight, then development:
   three separate once-only actions. Each requires completed training and lock,
   source, configuration and phase-admission checks. Preserve any failure and never
   rerun a phase after an ambiguous client return; inspect remote evidence first.
3. inspect_record_order_evaluation_v1.py monitors and retrieves20completed products,
   including3840paired rows and512selector rows per checkpoint. No input data.
4. After terminal development, deploy_completed_record_order_audits_v1.py deploy,
   then launch (separate once-only commands) runs sequential original-host CPU
   tokenizer/checkpoint and decode audits. Shared campaign lock remains enforced.
5. retrieve_completed_record_order_audits_v1.py retrieves exactly15proof/receipt
   products; no checkpoints, schedules, negative/augmentation arrays or final data.
6. Run validate_record_order_development_v1.py on the actual completed evidence.
   Every independent gate must pass before admitting any fresh final evaluation.
No evaluation, completed CPU audit, or final phase has launched for record-order-v1.
Keep future runtime receipts/results absent until actually produced.
Original-host CPU-only preparation and independent audit must prove all permutations,
identity/Q&A/negative/boundary/answer-EOS/geometry/schedule constraints before GPU smoke.
Any preparation failure is preserved and repaired in a new immutable version.
Training runtime estimate64–75min plus approximately52min development;
no success or completion guarantee. No final evaluation unless every independent
development gate passes. Keep follow-up active after a rejected candidate.

## Resource and scientific boundaries

Preserve all of192.222.52.111 and unrelated209host services onGPUs4–7
(PIDs2509666 and2518292 in last snapshot1791231927). GPUs0–3 were empty after this
completed attempt; recheck live processes and h100-campaign.lock immediately before
any new admission. Approved service release is complete; no stop/delete is needed.
Never transfer private checkpoints,tensors,frozen datasets or prepare/schedule.json.
Source+mapperGPU0;Qwen80layers27/27/26 onGPUs1/2/3. Native uses3H100s;transfer4.
Timing counts fresh source prefill+cold metadata and ends at first answer logit.
These are adaptive synthetic eight-record recall with8shared factsets per length;
all1K–8Klengths were trained, no general-language or beyond-training extrapolation claim.
Stored generated IDs omit terminal EOS; verified saved IDs/termination/geometry cannot
recover that omitted ID. Selector rows omit per-row checkpoint/stage; bind all10
selector products to terminal supervisor and verified checkpoints, disclose this limit.

Earlier14B/32B and all previous72B attempts remain complete; never rerun them.
Detailed previous continuation preserved in history/CONTINUATION-before-record-order-v1.md
and its linked history. Pause the existing heartbeat only after requested success
and validated reporting are complete, not during preparation or after rejection.
