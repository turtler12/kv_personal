# 72B campaign: attention-response training active; evaluation prepared

## Current state

Original host ubuntu@209.20.157.40, root /home/ubuntu/cross-family-scale72-20261003.
Preserve all of host192.222.52.111 and unrelated209hostGPUs4–7 services (PIDs2509666,
2518292 at latest snapshot1791227345). Training worker2603042 owns GPUs0–3 and
holds h100-campaign.lock. No service stops or deletions remain necessary.
Never transfer private tensors/checkpoints or frozen datasets/schedule off209host.

Neighbor-margin training, development and K/V hybrid diagnostic are COMPLETE;
do not rerun. Final remains unused. Current translator still fails4of79gates.
Selectedneighborstep64 SHA430e54a5990af6fefc442e055ff4df9edb6cd4f5a3e66e4151dda93fc2c58ec2.
Dense/sparse recall63/63/62/58of64 at1K/2K/4K/8K; native63/63/64/64.
8K sparse517.25ms vsnative2179.64ms tofirstanswerlogit, freshsource+coldmetadata,
4vs3H100s. RESULTS.md and validatedPNG/PDF graphs already saved; see deliveryreceipt
remote-evidence/neighbor-margin-v1-delivery-validation.json. Synthetic adaptive
8-record recall only; all lengths trained, eightsharedfactsets/length.

Neighbor strictauditv3 SHA790cb6fea51e93659af0c2a06940b5ab8692ca725f982f4804a876cd516c45e7.
Hybrid strictauditv2 completed, canonical
remote-evidence/neighbor-kv-hybrid-v1/independent-validation.json SHA
2700a4c730e037079c3405f6b99e354b7f12ff56d9f57b658fcfa63b95d2d185.
Validatorv2 SHA126352e14966c22b0e927493d31f3a297858347178bedd20ecacf1ae201d0afe.
Its44tests/Ruff/Pyright passed; v2 onlyadds typingcastsafterruntimeguards.
Preserved prior audit as independent-validation-v1.json; metrics identical.

All2048hybridrequests,1024unmixedanchors, activegold, exactdecode/observedEOS,
80layergeometry,placement,hashes,terminalreceipts verified. HybridDONE
94ff0507bdc0fdd35e92001dd54259f669208b7d48180031c43d68b450eb2a91,
rowsaf55052b36b10b85c0329053a5eb3071dc74638bd773e1ae7e9e81cfa109bc70.
CPUauditv2 passed CUDAuninitialized SHA
127b0a46e45ac4f813a37b46759b91260b8a63deff6a9e20ca7886d09af12064.
FailedCPUwrapperv1 preserved, noGPUrerun. See
DIAGNOSTIC-neighbor-kv-hybrid-v1-RESULTS.md for evidence/limitations.
Native506/512,mapped490/512,nativeKmappedV481/512,mappedKnativeV429/512.
Khybridrescues15/breaks24mappedanswers; Vhybridrescues10/breaks71.
NouniqueK/Vcause orhybridservingspeedclaim.

NEXTprospectivecandidate attention-response-v1/sourceattention-response-src-v1:
plan dev-next-iteration-analysis-v11.md. Addonly0.05meanFP32cosinedistanceof
native/mappedattentionresponsesenteringall80o_proj modules atanswer/EOSpositions;
retainCE+.05cacheMSE+.1neighborhinge, exact128schedule/LR3.75e-6/rank64residual-only.
Freshoriginalv13step1024parent, notselectedneighborcheckpoint. Teachercaptureuses
existingnativeprefixprefill and8no-gradsuffixforwards/context; retains only2positions
asCPUdetachedvectors thenreleasesnativecache. No extra inferencepathcost.
New source attention-response-src-v1 deployed1791225482.3219008; manifest
59e1fb519f746b2e9493b3434fda293a1b10250f124377d024a6495d17ab6702.
PolicySHAa5ddd0b9e9ccc15b65e060b278cefb48872859dbe5b55d7bc08c66f45b005b07;
trainer78bb5c84f1023f0cb7d539b8d4899fbfc8d8c1ec73cf7b474dd27e123e2b8c72;
objective827d56f5af480240347b3211c66ea62f475098798398bd02cf1556544389c937.
115localtests pass; Ruff/Pyright andindependentcriticreviews pass. Sourceimmutable,
noeditswithoutnewversion. Rootlocalreadinessreceipt bindsall8sourcefiles.
CPUprepare supervisor2602395 completed; DONE
7d08fd07159e18dd3e87ad8488982d47e5b1a561b2244ffe538066f96353c920,
confige5ee536c596628c7d2f77cb8351bf68d9d7dd33ba45af5db1335266e974bd425.
ScheduleSHAexact6ff8a...,128uniqueidentities,32eachlength,CUDAuninitialized.
IndependentCPUaudit supervisor2602664 COMPLETE; auditSHA
5d2db0941217d0aa82e339fd48f1b39b0c2af6d6024e4220dd5c3368fe3166cc;
terminalsupervisorSHAa5908bbebbaef4b6a4b6d6481e030149ed3cd88234091bfe21e9135f717533b9.
Local metadata cross-check saved attention-response-v1-local-preparation-validation.json.
GPUphase launchedONCE at1791225731.7785726, supervisor2602839. It runs8Ksmoke then
freshoriginalparentload128updatetrainonlyifthememory/gradientfrozenstatechecks pass.
8Ksmoke COMPLETED andindependentlychecked: DONE
190d850cc1303c0520fda12199210e215e966eb046069e0cd266e812e28d5b1a;
result275a207d34d1d5b9b99ec26c2b56aefa637be1d69b7bfa9550ebf594cb4da4b6.
Localreceipt attention-response-v1-local-smoke-validation.json. Finitegrad0.468855,
attentioncosinedistance0.239237,lossreconstructionvalid; bothresidualtensorschanged,
affine/statsunchanged. PeakallocatedGiB65.071/55.350/53.029/53.398onGPU0/1/2/3.
Training worker2603042 remains active. Latest snapshot1791227345 shows stage=train,
83/128 updates completed, finite metrics. Step83 (8K): attention cosine distance
0.172025, gradient norm0.107730, total loss0.0187841. GPU0 peak allocated70.159GB,
reserved71.288GB. This progress does not establish evaluation quality.
No runtimefailure; all4selectedGPUsusedandunrelated4–7processespreserved. Thisisruntimevalidationonly,notqualityacceptance.
Inspectattention-response-v1-supervisor.json, -smoke/-train logsandexitreceipts;
never rerun deployer gpu. Itholds h100-campaign.lock andpreservesGPUs4–7.
Useinspect_attention_response_v1.py (readonlyallowlistedmetadata; nofrozenschedule).
Nextinspecttrainingprogress/completion; ifruntimefails,preserveevidenceandrepair
newimmutableversion withoutchanging declaredscience. Full79gates/finalfirewallunchanged.
Local FUTURE evaluator and supervisor are ready and independently reviewed:
evaluate_attention_response_v1.py SHAe693e41a2c67ee932f6edba345550167dd531fadb3f54497bb3134315078f4af;
supervise_attention_response_evaluation_v1.py SHA6c051ad163cee1b1ce441e42b20d365fe8de1094db970700a84172d5535239f2.
152 targeted CPU tests pass; Ruff/Pyright clean, critic finds no blocker. Receipt:
remote-evidence/attention-response-evaluation-v1-local-readiness.json.
These files are NOT deployed. Future source/output attention-response-evaluation-src-v1
and attention-response-evaluation-v1. Local manifest
deployment-manifest-attention-response-evaluation-v1.json SHA
c578e0bce786551ffcbbda65a7367c4802402b8345806a10dd9cbf4ac6d6137f.
Deployer deploy_attention_response_evaluation_v1.py SHA
9c686498a4cc08df8a1e20bae4bf4e2a2fd79c4a3fd547eb4076c1dd9f7e7e0c;
32 tests and final critic delta review pass. Source-only deploy, CPU preflight,
and development phases only; immutable reservation receipts, lock and GPU checks.
Training retriever retrieve_attention_response_training_v1.py SHA
fa95076d6901309f38d99b96667fba13769f59d82a1260dfb1b7c0452e9f8795.
Evaluation inspector inspect_attention_response_evaluation_v1.py SHA
1f9a0357570d2a41871ec6bed4ab5b9e79caa5fe3a4645544fc691777e7ecae0.
38 retrieval tests pass, including generated remote programs against localfixtures;
Ruff/Pyright clean. No utility has made a remote call yet. Readiness receipts under
remote-evidence/attention-response-evaluation-v1-{deployment,retrieval}-readiness.json.

NEXT: use existing training inspector first. After terminal training completion,
run the completed training retriever (no tensors or frozen data), independently
check scalar loss/coverage/receipt hashes, then run the deployer phases sequentially:
`deploy`, `preflight`, and only after reviewing successful CPU proof, `development`.
Each invocation uses research/kv-transfer/.venv/bin/python and the local script path.
Do not deploy or run CPU preflight while training holds the campaign lock.
Remote preflight proof is attention-response-evaluation-v1-preflight.json.
Development launch/supervisor/exit names begin attention-response-evaluation-v1-development.
Do not repeat a phase if any reservation/launch/output exists; inspect first.
Then inspect with the new evaluation inspector; reuse local frozen paired-cases by
hash instead of retrieving them. Independent post-run checkpoint/tokenizer/decode
audits and full raw-row validation are still required after GPU development.
Final stays unused; preserve failures in new immutable versions, never loosen79gates.

## Historical records (superseded where current state differs)

# 72B campaign: neighbor-margin training complete; development evaluation launched

## Current state

Original host ubuntu@209.20.157.40; root /home/ubuntu/cross-family-scale72-20261003.
Preserve the entire host192.222.52.111. Approved service release is complete;
no stop or deletion remains necessary. All private checkpoints/tensors stay on
this original209host. Do not retrieve frozen datasets or prepare/schedule.json.

LATEST1791199971: neighbor-margin-v1 training completed128/128updates and exited0
at1791199427.3208838. Supervisor2560854/worker2561031 are gone; selected GPUs0–3
were empty81080MiBfree at1791199788.7210119. Train DONE SHA
2f007a97faa7d0eb26b76388b5635a8a702027a8e660988ea37f53157cb57e81;
all scalar metrics finite; margin active in22updates. Completion metadata retrieved
and hash verified:remote-evidence/neighbor-margin-v1-training-completion-transfer-manifest.json.
Immutable neighbor-margin-evaluation-src-v1 deployed1791199844.8288076 underlock,
manifest312c58ff407d93bf57694b8cff8cbfa6c3a3ff23fe62535aecd57d80653539d9.
CPU-only checkpoint/admission preflight2564569 passed at1791199924.016178,
exit0/CUDAuninitialized. Receipt SHA
73fd5a853753c631fbfeb6c04c106c3f31137bade0a6d835cda57778beff4d90 verifies allfive
checkpoints in place, parent initialization, finite/frozen tensors, objective and
source/data/protocol bindings. No private tensor transferred. Independent local
training metadata review also passed, stored in
remote-evidence/neighbor-margin-v1-local-training-metadata-review.json.
Development supervisor2564797 launched EXACTLY ONCE at1791199971.176377 after
rechecking sources, terminal training receipt and empty GPUs0–3 underlock.
Inspect neighbor-margin-evaluation-v1-development-launch.json,
-development-supervisor.log/-development-supervisor.json and -development.log,
-development-exit.json/-development-FAILED.json, plus neighbor-margin-evaluation-v1.
It holds the campaign lock and evaluates5checkpoints/2560selectorrows followed by
3840paired/controlrows at1K/2K/4K/8K. Never duplicate or run CPU audits concurrently.
Final has NOT launched and still requires full independent development acceptance.
Earlier progress snapshots below are historical.
At1791202043.08854 evaluation supervisor2564797 and worker2564894 are running
normally. The selector finished and paired development reached197/256cases,
including the8Ksection; the latest progress event was1791202028.966555. No exit
or failure receipt exists. Preserve the active lock and all other services.
Snapshot:remote-evidence/snapshots/neighbor-margin-evaluation-status-1791202043.json.

Training length-adaptation-v2 and repaired length-adaptation-evaluation-v3 are
COMPLETE. Never rerun them. Evaluation supervisor2552433 and worker2552557 exited;
worker exit2 at1791195028.523738 means scientific development rejection, not a
runtime failure. All five512-row checkpoint evaluations and all3840 paired/control
rows completed. Selected adaptation step64, checkpoint SHA256
baac4dc5aaf4e5df99f44b7055361e83f0336888358830777eb5c1d97005f2d3.

Post-timing CPU runner2558346 completed at1791195905.6337762. Checkpoint/tokenizer
child2558347 and decoder2558471 exited0. Four audit products are under
length-adaptation-evaluation-v3/audits-v1. Transfer manifests and all raw result
metadata are local in remote-evidence; no private tensors/data were transferred.
Source completed-lower-lr-adaptation-audit-src-v2 manifest
b199cd253980e52eea9e78f6dd8ee367afccaa1f0b724cf6b341b4b6307883a1.

The full independent validator passed protocol and failed science. Canonical audit
remote-evidence/length-adaptation-evaluation-v3/independent-development-validation.json
SHA57c78ff73758d073280deb74dca7a30a157018ea0bcbfea50ca37b5df77db805.
An exact metadata copy is now staged at the original-host path
length-adaptation-evaluation-v3/independent-development-validation.json.
Validator validate_lower_lr_adaptation_development_v2.py SHA
b9fc7d77a77110d77817579a2f8a44b3b98b3d5d80d7c8da0e8d6f4fb97526e9.

## Validated result and delivery

Short selector498/512; sparse and dense1K/2K/4K/8K counts63/63/62/58 of64;
native63/63/64/64. Exactly75/79 gates pass. Failed: changed-answer wrong-source
at1K/4K (14/16 each),8K sparse recall below95%, and8K native gap above5pp.
8K first-answer-logit medians517.14ms sparse versus2179.38ms native, paired
savings76.2603%. Relative to prior adaptation,4K improves one answer while8K
loses one; lower LR has not established an improvement. Final remains UNUSED.

All3840 rows and2560 selector rows were independently recomputed, checkpoint/state
hashes audited in place, tokenization/decode/placement/controls verified. Producer
omits terminal EOS IDs: saved answer IDs and recorded termination/geometry are
verified; omitted IDs cannot be recovered. Do not claim observed EOS-ID equality.

DEVELOPMENT-lower-lr-adaptation-v2-RESULTS.md and RESULTS.md report this result.
New development-lower-lr-adaptation-v2-quality/latency PNG/PDF are saved. Plotter
recomputes the strict audit and checks its equality before rendering. Root reviewed
Poppler PDF renders. Delivery receipt:
remote-evidence/lower-lr-adaptation-v2-delivery-validation.json.
These are adaptive synthetic eight-record recall development results;8shared fact
sets per length. All1K–8K lengths were represented in training. Native uses3H100s,
transfer4H100s; this is not equal-GPU throughput. Every timing includes fresh source
prefill and cold metadata, ending at first answer logit, not full decoding.

## Candidate preparation and completed training history

Read dev-next-iteration-analysis-v9.md. Immutable neighbor-margin-src-v1 is deployed
at1791197205.506274, manifest7a0ac78ae0c8d2fda5c2007892e32f47cd52de58ef9262d0cdeabe2d104a0f31.
CPU preparation launched EXACTLY ONCE at1791197234.5217254, supervisor2560508.
Inspect prepare-neighbor-margin-v1-launch.json/supervisor.json/supervisor.log and
neighbor-margin-v1-prepare.log/-prepare-exit.json plus prepare/DONE.json.
Never relaunch or overwrite. Preparation completed: child2560509 exit0 at1791197289.3466907. Config SHA
de2504a07a3994c8f21dd34ad24cbc168b867df849bb32a933a1e0a8a9884342;
prepare DONEdf4b576e4b1c737d327ddcb97b172a77720521c526407797987b0962c954c98e.
Exact schedule matches predecessor6ff8a0d44ef26c7d5c3c03e7607948c5fee641d2bd1487bb02786af48baca4fb.
Producer reports1576eligible pairs across256contexts, min4/max7 per context,
zero token collisions,256first-record skips and216same-color skips.
Independent CPU prep audit launched once, runner2560686 at1791197327.724357.
Inspect neighbor-margin-v1-preparation-audit-launch/log/exit and
neighbor-margin-v1/prepare/independent-audit.json. Do not duplicate it.
Independent CPU audit exited0 at1791197354.3263876; SHA
318bfdb86c928869ca5066ba261672ce9a402b179424f9ef147465916dccad0f.
It reproduced all1576eligible pairs, exact schedule, tokenization/negative hashes,
zero collisions and frozen source/identity bindings, with CUDA uninitialized.
GPU smoke/train supervisor2560854 launched EXACTLY ONCE at1791197411.1793826.
Launch receipt neighbor-margin-v1-launch.json binds source/audit hashes and live
admission: selected GPUs0–3 each81080MiBfree; unrelated4–7processes preserved.
Inspect neighbor-margin-v1-supervisor.json/log, smoke/train log/exit/DONE products.
The training supervisor held h100-campaign.lock through its separate8Ksmoke and
fresh128update training processes. Both are complete; never rerun them.
At1791197500.6608238 the8Ksmoke completed with exit0; its DONE SHA is
6737ec12b0588d2e94dbba6385d2315cf4885bbdbb15285f341246426b02ed59,
result SHA c4af7007efccde58e207ec9976d87a7e8900422a2ff1c6134624073914539923.
Root retrieved and recomputed its finite loss, frozen-state equality, residual
change and completion hash checks. Peak reserved memory across the four devices
was65.082GiB. Smoke state was discarded. Fresh training child2561031 then started;
at1791197659.1446412 it had completed7/128updates, all numeric metrics finite.
This is runtime evidence only; no quality claim. The last process snapshot is
remote-evidence/snapshots/neighbor-margin-status-1791197605.json and the completed
smoke transfer receipt is remote-evidence/neighbor-margin-v1-smoke-transfer-1791197659.json.
Heartbeat1791198457.0573866: the same supervisor2560854/worker2561031 remain
active,64/128updates complete, eventmtime1791198450.0474565, all numeric metrics
finite. The new margin was active in8updates so far. No train exit/DONE exists;
do not launch evaluation or competing audits. Unrelated GPU4–7jobs are unchanged.
Latest snapshot:remote-evidence/snapshots/neighbor-margin-status-1791198457.json.
Heartbeat1791199115.781443: same supervisor2560854/worker2561031 are healthy at
106/128updates, eventmtime1791199109.5179207; numeric metrics remain finite and
19updates have activated the margin. No train exit/DONE exists. Evaluation remains
unlaunched; do not duplicate or compete with training. Preserved GPU4–7jobs unchanged.
Latest snapshot:remote-evidence/snapshots/neighbor-margin-status-1791199115.json.
CPU preparation and its independent audit are complete; never rerun them.
Local combined53tests, Ruff/Pyright and independentreviewpass, evidence
remote-evidence/local-neighbor-margin-v1-validation.json. Training source is frozen;
any reversible runtime repair requires a new source/output version.
The only scientific change is a first-answer-token margin against the preceding
record's color, mined solely from TRAIN original/counterfactual contexts.
Fixed margin1.0, weight0.1; equal context weighting. The per-context hinge mean
normalizes by its own eligible questions, excluding first records and same colors;
refuse distinct-color token collisions/multiple answer tokens/zero eligible context.
Keep lowerLR3.75e-6, exact128 schedule, same V13step1024 fresh parent reload,
fresh AdamW, rank64 residual-only, frozen affine/stats, CE+.05MSE, all precisions,
placement, checkpoints0/32/64/96/128, selector and all79 gates unchanged.

Development analysis suggests preceding-record confusion:8/10 sparse main errors
and5/5 changed-answer wrong-source errors return the predecessor color. This is a
hypothesis, not proof; no dev identities enter training. Do not sweep margin/weight
against this dev set. Preserve any next rejection and reassess its hypothesis.

Native agents: mapper_drift_impl owns new objective/trainer/policy/tests;
qwen72_runtime owns supervisor+independent CPU prep auditor/tests;
v7_training_dynamics owns aggregate rationale and independent review.
Root owns deployment/admission, continuation, final validation and reporting.
NEW evaluate_neighbor_margin_v1.py and supervise_neighbor_margin_evaluation_v1.py
are reviewed and20tests pass; now deployed/launched as recorded above. Eight scientific
functions are AST-identical to frozen v3. Their new paths are
neighbor-margin-evaluation-src-v1 / neighbor-margin-evaluation-v1. Full CPU admission
against actualcompletedmetadata passed before the single launch. Evaluation
manifest deployment-manifest-neighbor-margin-evaluation-v1.json
is frozen SHA312c58ff407d93bf57694b8cff8cbfa6c3a3ff23fe62535aecd57d80653539d9;
this exact manifest is deployed. qwen72_runtime completed new post-timing CPUaudits:
run_completed_neighbor_margin_audits_v1.py SHA
42d2108a6a75b81392557dfbab52f74cb7c011ee7ed46a4149d150837841b5ff and
run_completed_neighbor_margin_decode_audit_v1.py SHA
a56b89f60b6bafe117b88e9d6eb188b4bd81b36304f8b3cc9d5a9e32c51538c2.
Independent review and19tests/Ruff/Pyright pass. Their local immutable manifest
deployment-manifest-completed-neighbor-margin-audits-v1.json has SHA
b500409d7cf07370bdc54b0fe27176221dc27ad691a10df742d5e86749779ecc.
These are local-only; CPU audits
must wait until paired GPU evaluation is terminal and hold the campaign lock.
The strict local validator is complete and independently reviewed:
validate_neighbor_margin_development_v1.py SHA
1e0e742cbea242a5118597d43e80dfc014f788ed5764f6f824ee565dd7dd8e8d;
its test SHA27ba2fc285bda3602cac32d50d691619f1d8d26ef6f82fb7fd9d27d6055b6611.
It pins the exact evaluation manifest, rejects impossible objective metrics and
recomputes all unchanged selection/pairing/quality/control/latency gates. Independent
review OKAY;13focusedtests pass. Root's combined evaluation/auditor/validator
integration check passed52tests, Ruff andPyright. Receipt:
remote-evidence/local-neighbor-margin-posteval-tooling-v1-validation.json.
These validation tools are not experimental results.
New local plot_neighbor_margin_development_v1.py SHA
cb24b56e09009e0adee3be15b549ac7461f925483df4cbeae42801800ba70156 is prepared;
compile/Ruff/Pyright and absent-audit refusal passed. Independent review pending.
It requires a complete independently recomputed audit before rendering real
development-neighbor-margin-v1 quality/latency PNG/PDF. No candidate figures yet.
Never modify immutable prior sources or outputs. Completed CPU preparation and independent
train-only negative/geometry audit gated the completed8Ksmoke and fresh training.
No final without full independent development acceptance. Evaluation is running;
retrieve/validate its completed results, then decide from unchanged gates.

## Live resource snapshot and guardrails

At1791196610.8218977 GPUs0–3 were empty,81080MiB free each. No campaign process
was live and the campaign lock was acquired for metadata staging then released.
Snapshot remote-evidence/snapshots/lower-lr-completion-status-1791196610.json.
Preserve unrelated PID2509666 onGPUs4–6 and PID2518292 onGPU7. Recheck live state
under h100-campaign.lock immediately before one new supervisor launch. No duplicates.

Source+mapperGPU0; Qwen80layers27/27/26 onGPUs1/2/3. BF16 frozen LMs/SDPA,
FP32 trainable mapper, folded BF16 dense/sparse chunk8 inference. No CPU/diskoffload.
Use the same selected checkpoint/config for quality and timing and retain native
receiver placement. Final remains a separate unused phase, forbidden before every
independent development gate passes. Any later final retry must be fresh/disclosed.

Preserve evaluation-v2 admission failure and all repaired-v3 evidence. Full source,
checkpoint/preparation/launch hashes and historical records are preserved in
history/CONTINUATION-before-neighbor-margin-v1.md and its linked prior continuations.
Earlier14B/32B campaigns are complete; never rerun. Existing heartbeat stays ACTIVE
until requested success and validated reporting; quiet while unchanged.
