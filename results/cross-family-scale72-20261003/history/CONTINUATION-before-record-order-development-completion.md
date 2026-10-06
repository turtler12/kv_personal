# 72B campaign: record-order evaluation v2 is running

## Active remote phase

Original host: ubuntu@209.20.157.40, root /home/ubuntu/cross-family-scale72-20261003.
Candidate training is record-order-v1; current evaluation is record-order-evaluation-v2.
Evaluation source record-order-evaluation-src-v2 was deployed once at1791240197.2213244.
CPU preflight passed at1791240272.4342055, CUDA uninitialized, with all five checkpoint
payloads and immutable training/configuration proofs checked in place.
Development launched ONCE at1791240373.9066389. Supervisor2625895, worker2625992.
Snapshot remote-evidence/snapshots/record-order-evaluation-v2-status-1791243394584204000.json
confirms the same worker is running on GPUs 0–3. Checkpoint selection is finished;
paired development evaluation has reached 249 of 256 cases, with advancing progress
timestamps and no runtime error in the captured logs. GPU memory is
32,713/51,443/48,821/49,537 MiB on GPUs 0/1/2/3 respectively.
Unrelated processes 2509666 and 2518292 remain on GPUs 4–7. No completed development
products have been retrieved yet. The latest snapshot replaces the earlier CPU-only
startup and checkpoint-selection snapshots; no additional job was launched.
The supervisor holds h100-campaign.lock. Never launch another evaluation or stop jobs.

Local phase receipts:
- remote-evidence/record-order-evaluation-v2-deploy-receipt.json
- remote-evidence/record-order-evaluation-v2-preflight-receipt.json
- remote-evidence/record-order-evaluation-v2-development-receipt.json
Preflight receipt SHA3bf5f0b7b97e998d2facdfff261829f8a67f3a1d654f63a7ad9422b03360e31f.
No postrun CPU audit has launched and final remains UNUSED. Do not rerun deploy,
preflight, development, training, preparation, or smoke. Quality is not yet measured
for this candidate. Prior comparable development runs took approximately52minutes;
this is not a guarantee of scientific success or final completion.

## Next actions

Use research/kv-transfer/.venv/bin/python with scripts in this results directory.
1. inspect_record_order_evaluation_v2.py reads status and, only when terminal,
   retrieves20allowlisted completed products:3,840paired/control rows and512selector
   rows for each of five checkpoints. Preserve either acceptance or rejection.
2. After terminal development and retrieval, deploy_completed_record_order_audits_v2.py
   deploy, then launch, as separate ONCE-ONLY commands. CPU source is
   completed-record-order-audit-src-v2; wrapper is completed-record-order-cpu-audit-run-v2;
   outputs are record-order-evaluation-v2/audits-v2. It runs tokenizer/checkpoint then
   decode audits sequentially under the shared campaign lock. No GPU timing overlap.
3. retrieve_completed_record_order_audits_v2.py retrieves exactly15proof/receipt files.
4. validate_record_order_development_v2.py must independently validate actual outputs,
   all hashes, exclusions, five checkpoints, 2,560selector rows, full paired/control
   rows, exact saved tokens/EOS termination, geometry, placement and all79criteria.
   Reuse existing local V13 cases only after frozen SHA
   1f3d307234328bbae1c896b86d05c44cd1a1a0bc590e2d1a74e61a9c794c80e1 matches.
5. Deliver honest development results/plots; only an independently accepted candidate
   may proceed to the still-fresh final protocol. A rejection requires a documented
   development-based new candidate, not tuning on final. Keep heartbeat ACTIVE until
   requested success and validated reporting are delivered.

The strict validator is1a25bd2159017bdb538c9139171a3a6d683a4fcd11207b0d5840fe43af6bfb65.
It has not run against production v2results, which do not exist yet. Postrun sources
and utilities are local/reviewed but NOT deployed. No future result files are fabricated.

## Frozen v2 sources and completed readiness

plot_record_order_development_v2.py is locally ready and reviewed, with 30 tests
passing for both the author and root. Read remote-evidence/record-order-plotter-v2-readiness.json
for exact source/test hashes. It reproduces the strict independent audit before generating
real PNG/PDF outputs with stem development-record-order-v2; no figures or report exist yet.
The 20 frozen v2 readiness hashes and local V13 paired-case hash were rechecked
on 2026-10-05 at 23:34 UTC and match.

Evaluation two-file manifest4455c86b3fd167582504d88b555eb682eeca9ec3175399d3155586c4938944e9:
- evaluate_record_order_v2.py52108f4d03a4517bc5db70018aa2ccffd8c6d38aec1498bb5510b71583160b28
- supervise_record_order_evaluation_v2.pye5504965f37dffe2265a08f5699f83fb88eea20d4e7695d309da82eb6c680efe
CPU two-file manifestd8cbbd46ac242f9cd4eb50d7ac85f05ca841cf730b2b9b89219210c027331032:
- run_completed_record_order_audits_v2.py39d5cac7e3cd4636a9a2c67c7507f0b3ab8d7f1d9e9002c99a3ff6fc2ec500f0
- run_completed_record_order_decode_audit_v2.py06c636c63d17dfe9e6bb5654d54f3604c4265dc612b5ee84eb679d3006b33c73
Exact20source/test/contract hashes and review evidence:
remote-evidence/record-order-evaluation-v2-local-readiness.json
SHA706edd0f54dffa60142d28425df2fa9401f7d7299e7901b57a1d1f8028b4b941.
Evaluator/supervisor222tests, deployer43tests, combined operations133tests;
independent CPU/strict/utility review234tests. Ruff/Pyright pass. Scientific functions
are AST-identical after normalizing candidate names. There are no unresolved source pins.
Native reviewers/owners available for bounded follow-up:
hybrid_diagnostic_review,evaluator/loader;validator_schema_review,CPU/strict validator;
v7_training_dynamics,read-only independent critic;root,deployment/retrieval/reporting.
Do not spawn replacements just to duplicate their completed work.

## Completed training and preserved failed preflight

Record-order-v1 training finished exit0 at1791239065.0496526 after128updates.
Supervisor2616277/worker2616529 are finished. Train DONE
c7565c88272ff4d7e42eb9cf6bc52ab3da3b16226ffd0e5b65764ed304d9466a;
terminal supervisorba94d6d44b0249acbb746613f1f036548669a1c275c47ca29cb1864b06dab470.
All12metadata artifacts retrieved in remote-evidence/record-order-v1-completed-transfer.json.
Root and independent reviewer verified128unique bases/32perlength, finite metrics,
fourcontexts/32questions/64labels per update, objective arithmetic, frozen fields,
and five checkpoint records. Additional local check:
remote-evidence/record-order-v1-completed-training-local-check.json.
Actual tensor/private-array verification subsequently passed in original-host v2preflight.
Training source manifestfc3d560b98b8cb164fdb7e1865c4cf3fe5f14d6267126e51b5d76a7f8bf5ef66;
configc1a468265c3c8241c66c8b15676d3512546bb05ba31b5f5ccf584ea9abc260c5;
policy05dde3fe2d99c04abc45d108a6098b2308eaba33555535fbc58d79a247701665.
Prepare/audit/smoke and training were launched once and all succeeded. Do not repeat.

Evaluation-v1 first CPU preflight failed before GPU: loading the trainer by file path
could not locate its sibling record_order_objective_v1. No v1GPU evaluation or final
was run. Source and all failed receipts are preserved unchanged. Exact predecessor
metadata hashes:deployment98b46c0a793c4cdbba52dcc9e3bbb3907adb48f45b5b99ffcb39b39387c0b7a3,
reserved53e8465f2c54cde0387d5a6afa2ab59e95a110d2be678cc52ed2a73b842cd8bf,
FAILED99474c6139a03efed53d1914ff7de65cf5110c28753206737f616c2dc763cf08.
Evidence:remote-evidence/record-order-evaluation-v1-preflight-failure-inspection.json.
V2 loads exact hash-verified siblings temporarily, checks origin, restores interpreter
state, and binds this failed-v1 lineage. Training and scientific protocol are unchanged.
Read RUNTIME-REPAIR-record-order-evaluation-v2.md and record-order-runtime-recovery-v2.json.
Never rerun evaluation-v1 commands. No checkpoint/private dataset transfer occurred.

## Scientific and resource boundaries

Record-order prospective plan:dev-next-iteration-analysis-v12.md,
SHA8bfb8844c4b01be18ff81050a9d126ee5945e70bafb6def5577e8f300d388d5b.
It starts fresh from original V13step1024 checkpoint3129108a3321e101227efcaa7806a0ce9b7090ba60d7c34edb483ecb51a73fa5.
Rank64residual-only; LR3.75e-6; CE+.05cacheMSE+.1neighbor hinge; no attention cosine.
One deterministic train-only record permutation per base adds shuffled factual and
counterfactual contexts, each of four contexts weighted.25;128updates and original
length schedule remain fixed. No matched-compute control, so any improvement cannot
be attributed solely to record ordering. Selector checkpoints0/32/64/96/128 unchanged.

Preserve all of192.222.52.111 and unrelated209host services2509666(GPUs4–6) and
2518292(GPU7). Approved service release is complete; no further stop/delete is needed.
Keep all checkpoints/tensors/frozen datasets/private schedules/negative arrays and
record-order arrays on the original host. Never bypass earlier transfer rejection.
Source+mapperGPU0;Qwen80layers27/27/26 onGPUs1/2/3. Native uses3H100s;transfer4.
Timing counts cold metadata+fresh Llama prefill and ends at first-answer logit,
excluding complete answer decoding and model loading. Quality and timing use the
same selected checkpoint/configuration. Evaluation is synthetic eight-record recall,
with8shared factsets perlength and dependent questions; all1K–8Klengths were trained.
No general-language or beyond-training-length claim. Saved generated IDs omit terminal
EOS: audit saved tokens, termination and geometry, and disclose this limitation.
Selector rows omit per-row checkpoint/stage; bind products to verified terminal evidence.

## Last validated scientific result

Attention-response-v1 is complete and independently REJECTED75/79gates. Selectedstep32
SHAe3cd9dc2f4485a951609fb607d727861af0faba8d324b62bae9c15416613f3eb.
Sparse correct1K/2K/4K/8K:63/62/62/59of64; native63/63/64/64.
8Ksparse517.436ms versus native2179.668ms, pairedsaving76.2603%.
Failures:8Ksparse<95%,nativegap>5pp,4Kchanged-answer wrong-source14/16<90%,
one8Kdense/sparse output mismatch. FinalUNUSED. RESULTS.md and real PNG/PDF quality/time
plots were delivered. Canonical audit265f577b8abe9b749af3d4b6e2f50083d0993d012c0fbe9497685a4cb56b0aa4.
All earlier14B/32B/72Battempts are complete; never rerun them. Historical continuation,
including all original training/smoke pins and previous readiness, is preserved in
history/CONTINUATION-before-evaluation-v2-launch.md and its linked history.
