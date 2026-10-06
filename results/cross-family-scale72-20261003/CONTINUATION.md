# 72B campaign: expanded-facts-v1 preparation complete; independent CPU audit active

## Current phase — 2026-10-06 04:26 UTC

expanded-facts-src-v1 was deployed ONCE at1791259198.9089074 and
expanded-facts-v1 launched ONCE at1791259208.9671335 (04:00:08UTC),
supervisorPID2655757. Do not redeploy or relaunch. Source manifest
2e81e7de48f46cd1b499b685cb3e27645bcde69fe276d73ac3e2c4b18409740d;
policy88a831a77866a538a1b5e6a242cf7ad0016e8c0984e44669773478a23a99ff03.
DeploymentreceiptSHAa079ade2c1635651b9171d464e0a7f6432f4d38b9da8b15b2a8dbb88dffdb2ba;
launchreceiptSHA16d36d4aee39fa836365a49dda06bfb6010aaaf948fd5e5cf73af111b2d8b36b;
launchreservationSHAbba6438fc4f867c81e19b04c9abfed38a74fe42ecdd2f023bb9d85deb79be825.
Local client receipts are remote-evidence/expanded-facts-v1-{deploy,launch}-client-receipt.json.

Initial safe snapshot at1791259217.549011: supervisor2655757 active inprepare,
worker2655759; registryworker2655758 completed first and registryexitSHA
 ecfb6d2f37ab91269f2f3a20cd445b4f2abefc8b2ba635b40072e6a4b3c129d0.
Snapshot remote-evidence/snapshots/expanded-facts-v1-status-1791259217549011000.json.
No failure marker or duplicate. No private data, arrays, tensors or logs retrieved.

Preparation completed at 04:14:10 UTC, exit 0. Its DONE SHA is
74b0b54341003c9663d697bbd6b5e2526aa9edf6b7baef784f49873557c89581;
prepare-exit SHA b0def0fde10ef3665572d107c4bdd6982cf0def66755f6f8d34a9b8173dd34c7.
512 unique bases (128 retained + 384 added), 128 per assigned length. Actual
target prefix ranges: 1024–1031, 2048–2055, 4096–4103 and 8192–8199 tokens.
The retained prefix is unchanged; preparation reports no model weights loaded,
no held-out example-file or final-file read, and no private export.
Actual config SHA 8500fad33f853f4480bc009a8cc34079d3a4e6c0e16cd2e21f9bb7d9abfcf1dd.
Full aggregate hashes and linked zero-exit receipt are preserved in
remote-evidence/snapshots/expanded-facts-preparation-completed-1791260799216837000.json.

Same supervisor 2655757 now runs independent CPU audit worker 2657073. At
04:26:39 UTC the worker was alive at 100% CPU, 12:29 CPU time, 742,472 KiB RSS.
The independent audit has not completed; GPU training has not started.
Status snapshot expanded-facts-v1-status-1791260730605394000.json under
remote-evidence/snapshots confirms no compute process on GPUs 0–3 and protected
jobs 2509666 on GPUs 4–6 and 2518292 on GPU 7 remain present.
The completed registry contains 1,428 exclusions (424 current + 1,004 historical),
SHA b2b7cb031e4647e5e821153d5bb7a8895bfc690acc438c75d352cda6c02fcf62,
and reports zero final-file bytes read. Its private contents remain on-host.

Use inspect_expanded_facts_v1.py (SHA
cc01c65bacbe0b9a897dd1837dd2510de04f92312572917cc9cd3103752f51f1)
for bounded read-only progress. DeployerSHA
62619206b524d08f9eaca484d895aa8e261b76b65c7c9516ba2289e788547b75.
CPUregistry→prepare→independent audit precedes automaticGPU0–3smoke→train.
Training is not claimed started until the supervisor reaches train. Expected
~5htraining plusCPU/smoke/evaluation; no quality-success guarantee.

LOCAL ONLY downstream preparation is complete. The evaluator draft is
evaluate_expanded_facts_v1.py, SHA
15265716d09ebd225d52579ebb157ca3d19b5dabac425fca5ff4e6e598ce8a01;
read EVALUATION-READINESS-expanded-facts-v1.md. All 17 unknown actual terminal
pins remain None; no policy freeze, deployment or remote evaluation. Root fresh
integrated verification: 93 tests (61 evaluator + 32 retriever), Ruff clean,
Pyright zero errors/warnings. Independent schema review found no mismatch.
Evidence: remote-evidence/expanded-facts-downstream-local-review-v1.json,
SHA 73115d9952818b369bcc2dc90bc47f601774a9e6093b94cdbac995779639d85a.
The nine frozen training source files still match the deployed manifest.
These local drafts are not deployed sources or completed-run evidence. All 79
development gates and the paired protocol stay fixed. Final remains UNUSED.

After terminal training, resolve pins from actual original-host artifacts, then
review/freeze a separate evaluation supervisor/operations bundle. It must inherit
EXPANDED_FACTS_LOCK_FD; do not patch predecessor module globals or rerun the
preparation auditor. The direct/CLI final entries deliberately refuse. Eventual
final admission needs a separate reviewed integration after every independent
development gate passes. The frozen preparer refuses final-attempt artifacts;
do not bypass that boundary through global mutation or dropping checks.

Additional downstream drafting is active locally as of 04:27 UTC. Existing
agents own disjoint NEW files only: hardest_evaluation_operations owns expanded
evaluation supervise/deploy/inspect tools and tests; validator_schema_review
owns the two completed expanded CPU audit/decode scripts and tests;
hybrid_diagnostic_review owns the strict local development validator and tests.
They must coordinate the CPU preparation-rehash proof schema. All actual terminal
and prospective source pins remain unresolved and fail closed. No deployment,
launch, result claim, predecessor-global mutation or final access is authorized
by these drafts; root owns live operations. Do not launch duplicate agents or
overwrite their in-flight files without checking their state.

The completed local-only retrieval draft is retrieve_expanded_facts_training_v1.py,
SHA 8942c4065d21c164b28e16b5f17dde1ef18bedd9dcbe0b36391cb3a2a6341e8d.
It admits exactly four completed aggregate files (events, coverage, public model
profiles, training policy), with strict privacy filters and 512-row pairing.
Root verified 32 tests, Ruff and Pyright. Actual config/DONE/checkpoint pins stay
None and refuse before SSH. This draft has not been invoked remotely.
Read CHECKPOINT-VALIDATION-READINESS-expanded-facts-v1.md (SHA
233fce482957167729a9eb9136551cc8e0b1297d1e7443be42eff00ef65eb35b) for
the subsequent original-host CPU checkpoint/decode proofs and local 79-gate audit.

The earlier records below remain evidence; this launched phase supersedes all
'not deployed' language. Continue existing ACTIVEheartbeat; no pause yet.

# 72B campaign: expanded-facts-v1 frozen for deployment

## Current phase — 2026-10-06 04:00 UTC

The prior early-layer diagnostic is complete, validated and delivered below.
Do not rerun it. Its native-first20 hybrid worsened quality (482/512 vs493/512
mapped); no partial-native path is justified. Hardest pure transfer remains
rejected at75/79development gates. Final remains UNUSED.

NEW candidate expanded-facts-v1, source expanded-facts-src-v1, is frozen locally
and ready for the once-only original-host deployment/launch. No remote source,
registry or candidate existed at preflight1791258833.9609385; GPUs0–3 had81080MiB
free each. Other jobs2509666 on4–6 and2518292 on7 remain protected. Preserve the
entire192.222.52.111host. h100-campaign.lock inode26062851 must remain held across
all phases; no service stop, reset, deletion or private payload transfer.

Read dev-next-iteration-analysis-v15.md and expanded-facts-policy-v1.json.
One fixed512-base/512update candidate retains128exact old schedule entries and
adds384new,128bases/length1K2K4K8K. Same rank64 residual-only mapper, frozen
language models, four-context CE+.05MSE+.1hardest-color hinge margin1, AdamW
lr3.75e-6, freshV13step1024parent, five checkpoints0/128/256/384/512.
Expected train duration roughly5hours plusCPUpreparation/smoke/evaluation.
Data diversity and optimization exposure both change; no causal-diversity claim.

Nine-file source manifest2e81e7de48f46cd1b499b685cb3e27645bcde69fe276d73ac3e2c4b18409740d
is deployment-manifest-expanded-facts-v1.json. Policy
88a831a77866a538a1b5e6a242cf7ad0016e8c0984e44669773478a23a99ff03.
Planf0ed226167b5effac6bc6849b0e72dbc137c9528842f58f9a7b29f1a645eaa29.
Root integrated195tests passed; Ruff/Pyright clean for eight production/operations
files. Independent trainer/plan/reconstruction/operations reviews completed.
See remote-evidence/expanded-facts-local-review-v1.json. Original-host CPU and GPU
validation remain necessary; no training success or accepted-candidate claim yet.

Supervisor phases: registry → prepare → independent audit → 8K smoke → train.
It must hold the same inherited descriptor as EXPANDED_FACTS_LOCK_FD and
SCALE72_IDENTITY_REGISTRY_LOCK_FD. Re-admit GPUs0–3 with74000MiBfree each before
smoke/train. No evaluation/final auto-launch. Each phase has exclusive artifacts;
inspect any recorded failure and create a new version, never rerun in place.

Registry training-identity-registry-v1 projects stored hashes from pinnedV10
train/dev/test/warmup and historical1004, covering the final pool via the test
identity superset without opening final.json. Its measured union must be1428.
Truthfully disclose private dev/test file bytes parsed for exclusion only.
Registry, additions, schedule, permutation and negative arrays stay on original
host. Source code and completed aggregate metadata only cross machines.

Operate only through deploy_expanded_facts_v1.py deploy/launch after its external
pins are resolved, and inspect_expanded_facts_v1.py. Remote root is
/home/ubuntu/cross-family-scale72-20261003 onubuntu@209.20.157.40. No duplicate
launch: inspect client and remote deployment/launch reservations/receipts first.
The supervisor does not embed its own manifest or policy hash (that would create
a hash cycle); the externally pinned deployer and full source/policy cross-binding
provide immutable admission. The completed early diagnostic audit is bundled as
source/independent-early-layer-validation.json; it does NOT exist at the remote
old output/independent-validation.json path. Bind actual original-host old rows,
DONE and provenance. Do not mutate old completed output to create that path.

After train completion, independently validate metadata and checkpoints on the
original host, then prepare the fixed expanded-facts-evaluation-v1 selector and
3840paired development rows/all79gates. No tuning on final outcomes; final
inference stays forbidden until every development gate independently passes.
Heartbeat remains ACTIVE because accepted72Bquality/final delivery are unresolved.

## Previous completion record (historical; launch updates above take precedence)

# 72B campaign: early-layer diagnostic rejected; data-diversity candidate in preparation

## Current phase — 2026-10-06 03:46 UTC

The early-layer-paired-v1 GPU diagnostic and original-host CPU decode audit are
COMPLETE, exit0, independently validated. Never rerun either phase.
Canonical validation: remote-evidence/early-layer-paired-v1/independent-validation.json,
SHA a86be4c7551b1fc1720ddeea10394ebecf304bbfc063af542ba6560915acfc11.
All2,816rows and1,024referenceanchors pass; observedEOS, decoding, controls,
placement, geometry, source/checkpoint/provenance and terminal receipts verified.

Across512original/swapped requests per arm: native506, mapped493, early20hybrid482;
the hybrid rescues1 mapped error and introduces12 regressions. Source-zero and
native-early-only controls each0/512. Changed source-onlyswaps64: original0,
swapped57, neither7; unchanged192: bothlabels183, neither9. At original8K:
hybrid59/64, mapped60/64, native64/64. Do not implement partial native prefill from
this negative diagnostic or turn the fixed20-layer probe into a cut sweep.
It used full native prefill; no serving-speed or accepted-candidate claim.
Final remains UNUSED; all original79development gates remain unchanged.

Saved DIAGNOSTIC-early-layer-paired-v1-RESULTS.md and four
 diagnostic-early-layer-paired-v1-{quality,source-dependence}.{png,pdf} figures.
Root reviewed PNGs; independent reviewer checked both PNGs and rendered PDFs,
all raw-row counts and figure hashes. Manifest SHA
5a8fe2238537e7a6461b77fa527d17e4bd80f850133cf763a9e6295531d6d187.
RESULTS.md now leads with this diagnostic and retains prior quality/time results;
SHA322338d8b637de0bee2be448ef34bad060c9259f7e106cd99860276b46797419.
Previous main report preserved in history/RESULTS-before-early-layer-paired-v1.md;
first rendering (legends later repositioned only) preserved in history/early-layer-paired-render-v1.
Delivery verification remote-evidence/early-layer-paired-v1-delivery-validation.json,
SHA061450bcf69f58a2fc11c661b2008a8fa43db1bd12dafd61e1a2896903ab4ffe.
Root fresh integrated116tests passed; Ruff/Pyright clean on five new production files.

GPU terminal DONE4c4c1050e07f2e74bcb55984597b179298a0335ebbf0654091b0a4a75e223829;
rows c68bd005502a8426f98d844399fa4a144c093b5c979964476fe5bbc0a757ca33.
CPU source early-layer-paired-audit-src-v1 manifest
8477324edae891ebafeb2ec51f61b0b12a3e190a2d9892483f59dd5c88e6db42;
auditor94919dabae8ec3690dc03948d8259d97016e6bfffce4912498e747d28c630e6e.
CPU wrapper2652498/child2652499 completed at1791257690.0033422 (03:34:50UTC).
CPU proof f9ef0d536ea953c3563d19a12393a48684b06567b15e0ee4b7dcb922c1e9cb9b;
auditDONE199fe7f4f661447a3acd472e84ef27bfa511c849bec2d9a5bf47c8412e7d3002;
wrapperEXITaf6e226f623cda715d529c1c278955ff28e9f3fbc89b287a52fdde42d8832c53;
wrapperDONEa2ab7acc370595a8051fea0f5e107872d02f9d7a9114d0215a7ee2facdb484d3.
Final strict local validator SHA8fd9b5de3b5225999dabe4715d0eb603aafe4c79823f7be61c578dc907fd78f3.
NineGPU andtenCPU allowlisted artifacts retrieved. No private payload/array transfer.

## Next candidate — LOCAL PREPARATION ONLY, not deployed or launched

Reviewing one512-unique-base long-context candidate (retain128existing+384new,
128basesperlength),512updates, same4-context recipe, mapper and hardest objective.
Earlier64→128data expansion improved quality; later '512rows' still meant only
128facts repeated at four lengths. This new proposal changes data diversity and
optimizer exposure; do not claim a causal diversity effect. Estimated training
~5hours from prior throughput, with no success guarantee. All gates remain fixed.

hybrid_diagnostic_review owns prospective dev-next-iteration-analysis-v15.md.
validator_schema_review independently reviews it and is preparing NEW
build_training_identity_registry_v1.py with tests, no remote actions. The intended
safe exclusion route projects ONLY storedidentity hashes from hash-bound
campaign-v10 train/dev/test/warmup files on the original host, plus historical1004.
Currentpool has424identities; final derives from test and is covered by excluding
alltestidentities. Do not open final.json. Truthfully disclose any dev/testfilebytes
read solelyfor identity exclusion; no text/outcome export, inference or training.
Root will review/freeze source before any new preparation/admission. No new GPU run
is active at this phase. No partial/final outcomes will inform the new plan.

GPUs0–3 on209.20.157.40 are released. Preserve unrelated2509666 on4–6 and2518292
on7, and the entire192.222.52.111 host. No services stopped/deleted. Keep the shared
h100-campaign.lock inode26062851 for all new work; checkpoints stay on209host.
Heartbeat remains ACTIVE: campaign quality unresolved, no accepted final result.

## Historical state (superseded; never repeat completed phases)

# 72B campaign: hardest-color rejected; early-layer diagnostic completed, auditing

## Current phase — 2026-10-06 03:31 UTC

The hardest-record-color-v1 training and hardest-record-color-evaluation-v1 evaluation
are COMPLETE and independently validated. Do not rerun any phase or CPU audit.
Canonical audit: remote-evidence/hardest-record-color-evaluation-v1/independent-development-validation.json,
SHA 47626d45e6eabca058f2c4ceeb00d4b234bd7cb6bb462483ed1bee6b0bd4c9da.
Protocol valid; scientific rejection, 75/79 gates. Final remains UNUSED.

At 1K/2K/4K/8K, sparse recall is 63/64, 64/64, 61/64, 60/64; native is
63/64, 63/64, 64/64, 64/64. At 8K sparse first-logit time is 517.02 ms vs
native 2178.44 ms; median paired savings 76.27%. Sparse outputs are identical
to record-order-v2 on all 768 observations and wrong_source on all 256 cases.
Dense alone fixes one 4K case, causing a new dense/sparse parity failure.
Other failed gates: 4K changed-answer wrong_source 14/16; 8K sparse accuracy;
8K native/sparse gap. No sparse quality improvement from the new margin loss.

All 20 evaluation artifacts and 15 original-host CPU proof/receipt artifacts
are retrieved. CPU wrapper 2647283 completed exit0 at 1791254534.7119322.
Both tokenizer/checkpoint and decode audits completed exit0. Independent raw
review SHA 559014779e4317363b9be98a1f0c6bb75951acdcaa2c3b345ac2cd1d0a5c3465;
completed-proof review SHA 4a786f928b3330d2238aacde319d563489db1f6e987e96bb3c5498f44fdd189f.
No private arrays, checkpoints or final data transferred.

Published RESULTS.md matches DEVELOPMENT-hardest-record-color-v1-RESULTS.md,
SHA 0e7822acfc90cc1da5ba4136a442e1f26fa3ec2a6c5b103a980648b72d4ae4ec.
Saved and visually checked development-hardest-record-color-v1-{quality,latency}.{png,pdf};
figure manifest SHA af45776d2175a8310bf79ccb1efd95a64843afedcab416bc421367235db7577b.
Previous report preserved as history/RESULTS-before-hardest-record-color-v1.md.
Root also visually checked both current PNGs. Plotter/tests: 30 tests, Ruff, Pyright passed.

## Current bounded diagnostic — COMPLETE; never redeploy or relaunch

Completed exit0 at 1791257276.1912196 (2026-10-06T03:27:56Z); all 2,816 requests.
Retrieved nine allowlisted result/receipt artifacts at 03:29 UTC. Terminal receipt
linkage verified; independent CPU/local decoding validation is still pending.
No quality conclusion has been made from this diagnostic yet.

Completed terminal pins:
- rows.jsonl: c68bd005502a8426f98d844399fa4a144c093b5c979964476fe5bbc0a757ca33
- DONE.json: 4c4c1050e07f2e74bcb55984597b179298a0335ebbf0654091b0a4a75e223829
- provenance.json: 3d612f7beff544acf3b566b12e055edcb995feeb6bcff93397584e51762e4e08
- terminal supervisor: a486b4b1de3618bdc0fcf09e1c0056f37b4872dbacb68f86ddfce6da5c5ca88b
- exit: dfa08888aaf7ea5837de59f794e46f6e6bdbd0c4b30ba963931aeebe030cf346

CPU audit source early-layer-paired-audit-src-v1 was deployed ONCE at1791257458.2588043;
wrapper early-layer-paired-cpu-audit-run-v1 launched ONCE at1791257467.3907983,
PID2652498. No duplicates. CUDA devices hidden; shared lock inode26062851 inherited.
Auditor SHA94919dabae8ec3690dc03948d8259d97016e6bfffce4912498e747d28c630e6e;
one-file manifest SHA8477324edae891ebafeb2ec51f61b0b12a3e190a2d9892483f59dd5c88e6db42.
Proof will be early-layer-paired-v1/audits-v1. Retrieve only completed aggregate
metadata using retrieve_early_layer_paired_audit_v1.py; no private inputs/payloads/logs.
Root and independent reviewer approved source/admission;56 auditor+operations tests,
60 validator tests and Ruff/Pyright passed. Only CPU completion pins remain unresolved
in strict local validator. Root owns canonical verification after CPU completion. Complete snapshot
remote-evidence/snapshots/early-layer-paired-v1-status-1791257343830937000.json
shows GPUs0–3 released and unrelated2509666/2518292 unchanged onGPUs4–7.
Historical running snapshots below are superseded by this completion.

Original host ubuntu@209.20.157.40, root /home/ubuntu/cross-family-scale72-20261003.
Source early-layer-paired-src-v1, output early-layer-paired-v1. Deployed once at
1791255507.255718 and launched once at1791255581.1056523 (2026-10-06T02:59:41Z),
supervisorPID2649322. Startup integration confirmed: supervisor2649322/worker2649418 running; at
1791255770.631969 (03:02:50UTC),145/2816 requests were recorded with no error.
Snapshot remote-evidence/snapshots/early-layer-paired-v1-status-1791255770631969000.json.
Latest03:14UTC check:1699/2816 requests, supervisor2649322/worker2649418
still running without error; snapshot early-layer-paired-v1-status-1791256449778466000.json.
No incomplete result rows were retrieved. Do not duplicate.
Local receipt: remote-evidence/early-layer-paired-v1-launch-client-receipt.json.

Read frozen dev-next-iteration-analysis-v14.md and early-layer-paired-policy-v1.json.
Policy SHA8a480c0423e3a7f244f47a9cbb08f36fa9a15f5c7ca6285801198d772c1a62d0;
manifest SHA4544867dbd4a48e381c89ceb6c9ed2521f90e373daa6b7a81ea61b828e957b42;
engine SHAded11f2cbb4bf9cd1e184c4f29addc1f54aee1992afcc579c62e5d99c038b588;
supervisor SHA0a81d0f7eb9c54026ebc1d1314ad7babefb4cca1653f51a1b0165cd0a5fff314;
deployer SHAcf1e61bcccb102679270496587105300fbe99fca2ce4af31b80c6f77e3e10f57;
inspector SHA6a9f16dc7b072a015be149223e3169437f573d51d0cef8b129e79ce1e03f1065.
Root local readiness SHA f0860cf3f0f3d364284f5c4ecc707809d51508d3bd0b7a154360d539e0e0b80c;
independent readiness SHA075c44d965bfca26715d4fd8a6bd81d39075e32de54fbc80220e1feac7a1b6e8.
55 integrated tests passed; final wrapper bytecode-suppression fix separately passed
18 affected tests. Ruff/Pyright passed. All5 source manifest files match exact bytes.
The independent review's publication-time root-check-pending field is resolved by
root's local readiness plus final affected-test rerun. No prelaunch GPU claim.

Use inspect_early_layer_paired_v1.py for safe status and complete-only retrieval
of9 allowlisted result/receipt artifacts. It saves timestamped snapshots and returns
only counts/status/log hashes/GPU inventory while incomplete. No raw logs or private
arrays transferred. If runtime fails, inspect evidence safely on the original host,
then repair only in a new immutable source/output version, preserving the failure.

This uses current selected hardest step96 checkpoint, fixed20 of80 native paired
K/V layers plus mapped remaining60. Full native prefill builds this quality diagnostic;
no partial-prefill or speed claim. All256 frozen cases, original/swapped contexts,
controls and one source-only swap yield2816 requests. Literal zero-source keeps
the native early context path. Never hide that path or reinterpret controls to
pass pure-transfer gates. No training, checkpoint selection or final data.

After completion: independently validate all2816 case/context/arm rows,1024
native/mapped baseline anchors, actual EOS IDs, geometry, original/swapped labels
and controls, immutable source/checkpoint/hash bindings. Prepare/run a new original-host
CPU decode audit as needed. Local postrun audit/validation code is now being prepared;
no CPU deployment or launch has occurred for this diagnostic.
Do not transfer private datasets/checkpoints. Report rescues AND regressions,
source-zero/native-early-only dependence and source-only swap behavior before
choosing a next step. Do not turn the fixed20-layer diagnostic into a layer sweep.

Postrun preparation owners: hybrid_diagnostic_review owns NEW audit_early_layer_paired_decode_v1.py
and tests; hardest_evaluation_operations owns NEW deploy/retrieve_early_layer_paired_audit_v1.py
and tests; validator_schema_review owns NEW validate_early_layer_paired_v1.py and tests.
Terminal/source pins remain unresolved until actual completion and code review. No partial
quality outcomes inspected. Root owns retrieval, final pinning/admission and integration.
Deployed GPU diagnostic sources remain immutable; no changes to its frozen plan or policy.

Launch admission found GPUs0–3 each81080MiB free and no compute processes.
Unrelated2509666 remains onGPUs4–6 and2518292 GPU7; preserve both and the entire
host192.222.52.111. No stops/deletions. No private checkpoint/tensor/training arrays/
frozen dataset transfer. Canonical aggregate audit alone was exclusively staged on
the original host. Shared h100-campaign.lock inode26062851 is held by supervisor/child;
child inherits EARLY_LAYER_PAIRED_LOCK_FD. Existing heartbeat stays ACTIVE. Candidate
quality still fails; no campaign acceptance or final result. Notify meaningful changes only.

## Historical provenance (completed phases; do not relaunch)

The sections below retain frozen input/source pins; past running-language is
historical. Latest actual state above supersedes it. Full prior continuation is
history/CONTINUATION-before-early-layer-preparation-20261006T024811Z.md.

## Completed training and payload proof

Training source hardest-record-color-src-v1/outputhardest-record-color-v1 is immutable.
Training supervisor2634597/worker2634878 finished exit0 at1791250515.025697,
2026-10-06T01:35:15Z, after128updates. All12 metadata artifacts retrieved once.
DONE aa1aac1c521f9eb0143d35d2b21115c95ce3c202b9dcd8faaa729408297b0c3c
terminal supervisor2b1339eba712007f407acf027cc81d33f5d1062666f82b4ee1f21415cff68c69
train exit b0de93b3a13b2a877e752ed97c18c31eca9e1fa30852732bdd0f71675b9278de
config b9e3a6afe77b6700e1ba3627502c22f1368e0c53cf67ee748c14f2205efae2e3
state proof efd434470e595e742eb04f1b0167161fb02401bcc17796f7ef5f5d6751b0a5e9
training manifest06565608728663d20a3c27aa3e07f6a679faa989eeee91b79dfa0d8e5b761184
policy427e252b2e1d77527b44b1e056800de646cada4a5066ced80ae1cfb943542bb8

Five checkpoint payload hashes (payloads remain original-host):
step-00000.pt00c606e5e845bc4a0260da5638284516e1fcea3f8d97881db5019c84cf0f3db8
step-00032.pt5bd31666f1cbcbb6ca0f635ed164ea1a0a27e95a08c29e866b543c1fbd12097c
step-00064.pt2a1f949badf237775434b429f11fc62b1799dd7f5e3c5e77737ad8b89d1669d7
step-00096.pte765e262ef457144df08233bb3392078d1f0aaf87f2a568b7f940ccd3bac4425
step-00128.pt5495bc4eacd2028bc75fca568210846bc7c0490305d29308bdd2b123b582f266

Root local metadata validation SHA fbb8922b2ed0ce4a11104e283f8571ebff5e031db949cac18919209074f42ec7;
independent review91d1866ec3e8826fec6e4613fc78b2df437d0fa3c2091a1322a75bb841b5689b.
Both verify128unique hashed bases/32perlength, fourcontexts/32questions/64labels,
finite objective and gradients, exact loss arithmetic, residual-only31,457,280parameters,
five frozen-state hashes, placement and terminal receipts. The separate original-host
CPU preflight verifies actual payloads and frozen inputs, not merely those metadata claims.
Preflight completed PID2641892; cuda_initializedfalse, CPU-only; private arrays stay in place.

## Frozen evaluation and CPU audit source

Evaluation source hardest-record-color-evaluation-src-v1, two-file manifest
2b2f9ef460d4079dba3d3e00022e81bbab71ee4ba6c2f453e19c7e9c199ed06f.
evaluate_hardest_record_color_v1.py0922941fc74e9e4af4b0099189bdfe4f567e53ec9c50971bdefeacca8d4ad608
supervise_hardest_record_color_evaluation_v1.py045ee57cc83ef03a39fcf37701ccb1cd2c80b99c6e3bfc657e5965c9c890eaf3
Local deployment-manifest-hardest-record-color-evaluation-v1.json and remote source
manifest have identical bytes. No invented failed-v1 history exists for this candidate.
Local receipts remote-evidence/hardest-record-color-evaluation-v1-{deploy,preflight,development}-receipt.json:
deploy0ecb00cddec8858da29b42206432e9396084fa40ed049f8fbdde818f13ee1f8c
preflight6cd8b0ea83c1530a4488c8ac2feab88c61ed84962610b85faee837638073ad6d
development launch95ef0949bc5e838074285b96ec5fa3f773d41da165b054182ce86b33ccf12bda

CPU sources are frozen and deployed; wrapper2647283 is running:
completed-hardest-record-color-audit-src-v1, two-file manifest
3c8838fb48ad7ac4060b31f51003bc8b67d4f3e175a88814053cc7786f561848.
run_completed_hardest_record_color_audits_v1.py283c9e98348a5b91a04b3d068e692c93f84c858bf25b9b0cac44e8db3f8f5716
run_completed_hardest_record_color_decode_audit_v1.py7b7592c70cf2538ed63ec208d15201cd0423c889554117a0710e8dbf4fc6b9a9
Manifest deployment-manifest-completed-hardest-record-color-audits-v1.json;
wrapper outputcompleted-hardest-record-color-cpu-audit-run-v1;
proof outputhardest-record-color-evaluation-v1/audits-v1.
All terminal pins populated in adapter, strict validator, eval/CPU utilities.

Final local pin readiness remote-evidence/hardest-record-color-terminal-pins-v1-local-readiness.json
SHA2b52d4037cc379d7e9e0e3e82a9e1aa46deeebe61ef50688ee481d6de51e25fe
binds10sources+8tests.223evaluator/supervisor +21evaloperations +248CPU/strict/utility
tests passed after actual pin filling; allchanged production sources Ruff/Pyright clean.
Earlier prospective readiness36595e0a5855ff7853cf639e93a0c9792a526c8dda4f52accc9b137a3073addf
remains preserved. Root edited terminal constants and missing-pin test fixtures only.
Independent final pin review remote-evidence/hardest-record-color-terminal-pin-readiness-review-v1.json
SHA1e4c7f0efeb24f3e4eb950403f068a72ecc9727507a6936d558a3b9946795052
passes73binding checks. It confirms unchanged supervisor/CPUdecoder bytes; because
no pre-pin source snapshot exists, it does not claim an independently proven full
AST delta for the other files. Sources were tested after pinning.
Owners for bounded follow-up:hybrid_diagnostic_review,evaluation/loader and CPUoperations;
validator_schema_review,CPUauditors/strictvalidator;hardest_evaluation_operations,evalops.
v7_training_dynamics is read-only critic. Root owns remote admission/integration.

## Science and safety boundaries

Prospective candidate plan dev-next-iteration-analysis-v13.md
SHA0f19c00835ab53d26e4f6a304542136be2396ab992e86c965afb0371b9907179.
Start fresh from originalV13step1024parent3129108a3321e101227efcaa7806a0ce9b7090ba60d7c34edb483ecb51a73fa5.
Change predecessor-only hinge to max over distinct non-gold active record-color logits.
Same128updates,32bases/length,four equalcontexts,32targetforwards,64labels/update;
rank64residual-only,LR3.75e-6,CE+.05MSE+.1hinge,margin1,oneclip/optimizerstep.
Same prior schedule/augmentation bytes and same five-step selection, all79gates.
No matched-compute causal claim; freshparent reloaded after smoke. All1K–8Klengths trained.

Preserve entire192.222.52.111. Preserve209host unrelated2509666onGPUs4–6 and2518292onGPU7.
Approved service release is already complete; no more stops/deletes needed.
Hold h100-campaign.lock and require freeGPUs0–3 before any future GPU admission.
Source+mapperGPU0;Qwen80layers27/27/26onGPUs1/2/3,BF16SDPA. Native uses3H100s,
transfer4, same receiver placement. No private checkpoint/tensor/frozen dataset/
schedule/augmentation/negative-array transfer; prior automatic rejection remains binding.

Timing counts coldmetadata+freshsourceprefill→firstanswerlogit, excluding model load
and full answerdecode. Same selectedcheckpoint/configuration for quality+timing.
Synthetic eight-record recall,8shared development factsets/length with dependentquestions.
No general-language or beyond-training-length claim. Saved generatedIDs omit terminalEOS;
audit savedtokens, termination and geometry and disclose limitation. Selector products
omit per-row checkpoint/stage; bind them using verified file/terminal provenance.
Final remains UNUSED. Keep every rejection/failure and frozen evaluation protocol.
