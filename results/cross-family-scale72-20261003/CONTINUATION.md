# COMPLETE — context extension validated and delivered

The user-requested frozen-mapper 8K/16K/32K extension is complete. Do not launch
another measurement, training run, retry or CPU audit. Protocol validity passed;
54/60 scientific gates passed, so the 16K/32K quality acceptance criteria were
NOT met. Low-quality outcomes are retained, with no tuning or outcome-based retry.

Deliverables:
- CONTEXT-EXTENSION-RESULTS.md — final extension report with both figures.
- context-extension-v1-raw.json — all 2880 measured and 45 smoke rows, exact
  original byte representations, summaries, provenance, safe generation projection,
  CPU proof, canonical validation and 29-artifact hash index.
- context-extension-v1-layout-v2-quality.png/.pdf and latency.png/.pdf — final
  visually checked figures. V1 renders are preserved; v2 only fixes footer layout.
- context-extension-v1-layout-v2-visual-review.json and independent layout review.
- remote-evidence/completed-context-extension-delivery-v1.json — completion receipt.

Native scores 64/64 at all three budgets. Dense and sparse score 61/64 (95.31%),
60/64 (93.75%), 58/64 (90.63%). Sparse first-answer-logit medians are 512.18,
1051.89 and 2439.53 ms; native 2170.43, 4910.33 and 11864.24 ms. Median paired
savings are 76.38%, 78.58% and 79.43%. Six failed gates cover sparse accuracy
and the native gap at 16K/32K, plus both wrong-source thresholds at 32K (57/64).
All timings include fresh source prefill and cold metadata. Transfer uses four
H100s versus three for native, with identical Qwen receiver placement. This is
synthetic eight-record recall with repeated filler and 64 shared bases. The mapper
was trained through 8K; 16K/32K are context extrapolation, not general-language proof.

Supervisor 2758895 completed at 1791340713.9499125 (2026-10-07 02:38:33 UTC).
All four stages exited zero under continuously inherited lock 26062851. Its last
CPU worker was 2781714. Both are absent in the completed snapshot:
remote-evidence/snapshots/context-extension-v1-status-1791341012634748000.json.
GPU 0–3 campaign workers are absent; unrelated GPU 4–7 jobs 2509666 and 2518292
remain. Entire protected host 192.222.52.111 was untouched. No service changes.

The complete-only retriever verified all 28 artifacts. Independent local validation
and a second agent reproduced the canonical result, hashes, 2196-identity exclusion
union with zero overlap, exact decoded output/terminal EOS, control/cache geometry,
placement and paired arithmetic. All pre-outcome scientific function fingerprints
remain unchanged; only the canonical figure digest was bound. The new layout v2
changes output names and footnote presentation only. Root verified every raw byte
roundtrip, every report link, canonical plot data, both PNGs and rendered PDFs;
29 focused plotter tests, Ruff and Pyright passed.

Canonical validation c67986965acd053dc6749fd98811393107a5a3ce10b50114d8726243265f5ed5.
Raw JSON b34513e454d8a0ff7e85e5d8e824fdf5d8578e1b84f806a9d7617cd1c9cf658b.
Report 0bf1aaa231f8ba409593e0777dc1eb06a9a8e8b173608caf4823decfff264bb0.
Completion receipt 3eae49cb57b8fcc9c03e787dbb7355485f3d953627636b07ab4b578a9875a89e.

The original completed 1K–8K final and its artifacts remain byte-for-byte unchanged.
The existing finish-llama-to-qwen-scaling-runs follow-up is PAUSED after delivery,
verified in remote-evidence/completed-context-extension-follow-up-paused-v1.json.
Do not rerun this consumed dataset.

## Historical context-extension status (preserved; do not execute pending steps)

# Context extension measuring — checked 2026-10-06 23:55:46 UTC

The user requested “what were the reuslts, also increase the context size” after
completion. A NEW frozen-mapper context-extension-v1 run is active on the original
host 209.20.157.40. Supervisor 2758895 launched ONCE at 1791330261.456575
(23:44:21 UTC). Preparation and all 45 smoke requests across 8K/16K/32K
completed successfully. Measurement began at 23:53:08 UTC with worker 2759925.
The 23:55:46 UTC snapshot confirms both processes alive, 11/2880 measured rows,
no runtime error, shared lock 26062851 and other GPU 4–7 jobs preserved.
Snapshot: remote-evidence/snapshots/context-extension-v1-status-1791330946252301000.json.
Use the inspector for current progress; NEVER repeat deploy/launch.

Source namespacecontext-extension-src-v1 has immutablemanifest
 af8dea922885e04a458917f6b35c88ec7b98a52a166d2b8b578726b5fe80972f.
The four frozen source files are listed in deployment-manifest-context-extension-v1.json.
Root integrated109focused tests plus Ruff/Pyright; independent reviews closed
an actual decorated-EOS helper bug and smoke output/EOS equivalence omissions
before deployment. No extension outcomes have been retrieved or used for tuning.

Read CONTEXT-EXTENSION-PLAN-v1.md. Same frozenstep512 mapper, freshseed202610067,
64newbases repeated3totalbudgets8K/16K/32K with fixedqueries/placements,
3pairedrepeats and allcontrols; separate1base smoke. 32768budget includesquestion
and8decodepositions, actualQwenlimit32768/noRoPEchange. 2196prioridentitiesexcluded,
includingconsumedoldfinal; privatecases/tokens stayremote. CPU-onlyprepare → GPU
smoke → GPUmeasured → CPU-onlyaudit run sequentiallyunderoneinheritedlock.
Measuredevaluation retainsquality/outputdivergence ratherthanqualitytuning.

Use research/kv-transfer/.venv/bin/python
 results/cross-family-scale72-20261003/inspect_context_extension_v1.py
for safeaggregateprogress. The independent validator, complete-only retriever and plotter are now reviewed.
See remote-evidence/context-extension-postrun-readiness-v1.json for source/function
fingerprints frozen before any outcomes were exposed. The59 additional validator,
retriever and operations tests pass. The local validator SHA is
beb23eace4a3bf0730d9aeab1a8313e39240f9b6e9b13396e0daec97296c4084.
After the complete four-stage chain, retrieve_context_extension_v1.py verifies
all28 allowlisted artifacts before export and local writes; no private cases or
tensors. Run validate_context_extension_v1.py --output
remote-evidence/context-extension-v1/independent-context-extension-validation.json.
The plotter is bound to the validator and remains fail closed until its sole
CANONICAL_AUDIT_SHA256 constant is filled from real completed validation. Preserve
all function/normalized AST fingerprints; then render and visually verify figures.
Do not change scientific logic based on extension outcomes.

On completion retrieve exactallowlist and independentlyrecompute all60quality
predicates and fullprotocolvalidity from2880measuredrows/192cases, with independent
CPUproof covering2925smoke+measuredoutputs/exactterminalEOS. Keep protocolvalidity
separatefromscientificacceptance. Deliverseparateextensionreport, completerawJSON,
realPNG/PDFquality/timefigures; preserveoriginalRESULTS.md andfigures. If runtime
fails, preserveattemptandfixonlyruntime innewsource/outputversion; no duplicate,
no checkpointtuning, no droppedlonglength/controlarm. GPU0–3only; preserveGPU4–7
andentire192.222.52.111. No service stop orprivatecheckpointtransfer.

Existing follow-up finish-llama-to-qwen-scaling-runs is ACTIVE with a rewritten
extension-only prompt (not the obsolete originalcampaign instructions). Pauseonly
after extensionvalidatedresultsaredelivered. Reportactualprefixlengths,synthetic
recall,16K/32Kextrapolation,shared64bases, and4transfer-vs3nativeH100placement.

## Completed original campaign (preserved below)

# COMPLETE — validated fresh final delivered — 2026-10-06 22:21 UTC

The requested Llama3.1-8B → Qwen2.5-72B campaign is complete. Its first fresh final
passes all79 unchanged gates under strict independent validation. Do not launch
another campaign, final evaluation or CPU audit. All earlier attempts, failures,
inputs, outputs and service data remain preserved. The completion follow-up is now PAUSED under the user's explicit completion
condition; see remote-evidence/completed-follow-up-paused-v1.json.

Deliverables in this directory:
- RESULTS.md — final results, protocol, controls, limitations and prior outcomes.
- fresh-final-expanded-facts-v1-raw.json — all3840raw rows plus real summary,
  provenance, canonical validation, CPU proofs, selection and source hashes.
- fresh-final-expanded-facts-v1-quality.png/.pdf and latency.png/.pdf.
- fresh-final-expanded-facts-v1-visual-review.json — real PNG/PDF render checks.
- remote-evidence/completed-expanded-facts-delivery-v1.json — complete delivery receipt.

Native scores256/256; dense=sparse249/256 (97.27%). At1K/2K/4K/8K sparse scores
63/63/62/61 outof64, versus64/64native at every length. Median sparse first-answer
logit times130.60/179.32/286.04/518.47ms; native252.65/513.75/1039.33/2181.84ms.
Paired time savings48.30%/65.11%/72.46%/76.23%. All controls pass: wrongsource
250/256changed answers, wrongnative256/256, source/targetzero0/256, no-context44/256.
All256counterfactual labels changed. Dense/sparse exact saved outputs and recorded
termination agree; native/split-native agree. Same frozenstep512 mapper forquality
andtiming, SHA6862f4c1a5b83dfe325a73ba066155d4b8ba02c0af4d4667dcfe47124f03cad2.

Final supervisor2746995/worker2747142 finished1791324788.3797128, exit0.
CPU wrapper2751240/auditor2751241 finished1791324918.9346337, exit0, CUDAfalse,
continuously inherited campaign lock26062851. All14final and12CPU artifacts
independently rehashed. No private final input cases, token arrays or tensors
were exported. Finalproof verifies64bases/128original+counterfactual identities,
zero train/dev/warmup/historical overlap,512answer-plus-EOS supervision pairs,
3840decoded outputs and native/split/control forward/cache geometry. Independent
review reproduces canonical validation and verifies all5source ASTs/61functions
unchanged outside disclosed digest binding since pre-result review. All79focused
tests pass; Ruff/Pyright clean. All4realfigures rendered and visually inspected.

Canonical final validation:
remote-evidence/expanded-facts-fresh-final-v1/independent-final-validation.json
SHA95ed1757972c13601fe4544726913eb216619ad412a553c92d5b09138a243ca9.
Final validatorbe5ee0037018ee12b050e398e06d5055eaa6ebf1af190ae17e3cc716f6e5640e.
Independent reviewf2a87f0ea200d2f3fb24d53f45e1202e59a2e5292b3358b2047b716e56311e67.
RawJSONb907da15aeba8036cc7acb34a7fff569c4a032a8ef59172cba85d30f712c8f29.
RESULTS2dc865391588a060f6b5926f15221d374046b746dd621b28ae3eecb3ae01412b.
CPUproof5f2ad433d05cadc13b12e245eb9f4987ce1c503c45300719d1260e25d9901a5e.
Figuremanifestc6fd0c82b13ea0b6da122b2c2f465c2712dd56b52e39714e0fa2462e875aca27.
Visualreviewaef602d604b813249a26f98f04f5517ce3581ce5dd0ee79c938a3df5f52a8e69.

This is synthetic eight-record recall on64held-out bases shared across four trained
lengths, not general-language capability or context extrapolation. Transfer uses
4H100 versus native3 with identical receiver placement; timing includes freshsource
prefill/coldmetadata/cache construction throughfirstanswerlogit, excludingmodelload
andfulldecode. Terminal EOS IDs were omitted from saved outputs and remain
unobservable; exact supervision EOS and recorded termination were checked separately.
Training diversity,4xcompute andselectioncadence are confounded. Report all these
limits. No more tuning/testing on this final; any future final needs fresh discloseddata.

All campaign and CPU process PIDs are absent. GPUs0–3 are idle with81080MiB freeeach.
Protectedjobs2509666(GPUs4–6),2518292(GPU7)remainpresent; entire192.222.52.111
untouched. No more service stops are needed; restore recorded units onlyifrequested.

## Previous phases (historical; do not execute their pending actions)

# Fresh final running; independent validation ready — 2026-10-06 21:57 UTC

The FIRST fresh final is running on the original host209.20.157.40, using only
GPUs0–3. Supervisor2746995 and worker2747142 are active. The safe snapshot at
1791323874.0059106 reports207/256 cases complete, no error. It is saved at
remote-evidence/snapshots/expanded-facts-fresh-final-v1-status-1791323874072593000.json.
No final outputs or private final input cases have been retrieved locally.
Never repeat deployment, preflight or final launch. Original launch21:27:43UTC;
keep heartbeatACTIVE until the requested final and validated results are delivered.

All post-final audit, retrieval and graph logic is now independently reviewed.
Three science-proof findings (source retrieval aliases, native/split/no-context
prefill geometry, frozen tokenizer/exclusion inputs) and a plotter canonical-hash
race were fixed before observing final results. Root's integrated79focused tests
passed; Ruff/Pyright clean. No remaining source blocker was found. Draft digest
pins intentionally remainNone until their actual completed artifacts exist.

Pre-result review receipt:
remote-evidence/expanded-facts-post-final-validation-source-review-v1.json
SHAa1cf8b42f76be569935e03486d2a03e0bb4bd1fa7103b18fd3b026ed2db7c610.
It records full source hashes, function ASTs, and a reproducible normalized AST
that permits only the listed digest constant substitutions after completion.
Do not alter scientific logic based on final results.

Reviewed post-final files:
- run_completed_expanded_facts_fresh_final_audit_v1.py
  f52b4faad3ffdba1e61140c63534bc8096bc2de1bec8ed25e89b750d53ff4661
- validate_expanded_facts_fresh_final_v1.py
  23c934f00b8a4eddbd624b87775ce5534944c20ba2b675c5c6e9471fa0d4a731
- deploy_completed_expanded_facts_fresh_final_audit_v1.py
  f9586dec3ac67f3038325c9ec92c4d0ebbbd3107dad7790660748ca3f2f49f60
- retrieve_completed_expanded_facts_fresh_final_audit_v1.py
  388f1dd10282138dc6a57b33983bb2f4061c75d8b1d15803245940e8fb9ab91d
- plot_expanded_facts_fresh_final_v1.py
  488e25efc02cfaf4fa226c0a67c2af8b163ff147b24bbbd0b8a2fbb423659cda

Next steps, in order:
1. Run the existing safe final inspector. If still running, preserve it and stay
   quiet. On completion, it retrieves exactly14 allowlisted artifacts, never cases,
   checkpoint/tensor payloads or logs. Independently rehash all returned bytes.
2. Bind the seven FINAL_ARTIFACT_SHA256 entries in CPU auditor, local validator and
   CPU deployer from actual completed files. Preserve the pre-result function and
   normalized AST hashes. Freeze the one-file auditor manifest in
   deployment-manifest-completed-expanded-facts-fresh-final-audit-v1.json using
   version completed-expanded-facts-fresh-final-audit-src-v1. Then bind its script
   and manifest hashes in CPU deployer. Run the focused/static checks.
3. Deploy and launch CPU audit ONCE via the reviewed deployer deploy|launch.
   Namespace completed-expanded-facts-fresh-final-cpu-audit-run-v1, original
   machine/runtime, inherited campaign lock, CUDA hidden. The auditor exclusively
   creates expanded-facts-fresh-final-v1/audits-v1; wrapper must not precreate it.
4. Inspect/retrieve through the reviewed CPU retriever, exactly12 completed files.
   Independently verify digests, sizes, wrapper chain, projection privacy and proof.
   Bind the five CPU_AUDIT_SHA256 entries in the local validator; same AST checks.
5. Run strict canonical independent final validation to
   remote-evidence/expanded-facts-fresh-final-v1/independent-final-validation.json.
   It reproduces all79unchanged gates from3840rows/256cases and separately reports
   protocol validity and scientific acceptance. Retain failed quality outcomes.
6. Bind final validator SHA in the plotter, run it, visually inspect real PNGs and
   Poppler-rendered PDFs, write a separate visual-review receipt. Export all raw
   final rows/summary/provenance/canonical evidence as rawJSON, preserve the current
   RESULTS report before rewriting it around the actual final result. If quality
   fails, any further iteration uses development evidence and any later final must
   use a fresh disclosed set. No tuning on this final.

Development figures/rawJSON/RESULTS remain delivered and validated. The fixed
step512 checkpoint is6862f4c1a5b83dfe325a73ba066155d4b8ba02c0af4d4667dcfe47124f03cad2.
Do not claim general-language capability, context extrapolation, equal-GPU
throughput or a causal diversity benefit. Final256questions share64bases across
trained1K–8K; saved terminal EOS IDs remain unobserved. Preserve all prior outputs,
GPU4–7 jobs and entire192.222.52.111. No new service stop or approval is needed.

## Previous phase (historical)

# Fresh final launched once — 2026-10-06 21:27:43 UTC

The accepted expanded-facts candidate is now in its FIRST fresh final attempt.
Supervisor PID2746995 launched at1791322063.1033652; output
expanded-facts-fresh-final-v1 on originalhost209.20.157.40, GPU0–3only.
CPUpreflight completed1791321975.9991767 (21:26:15UTC), CUDAuninitialized,
final_data_read=false; finaladmission exactlymatchedpreflight. All4selected
H100s idle81080MiBfree; sharedlock26062851 heldcontinuously. No duplicate launch.
This run will open campaign-v13/data/final.json ONLY after accepteddevelopment
and CPUproof admission, test256freshquestions/64bases across1K–8K with3paired
repeats/controls, same frozenstep512 checkpoint/config/placement. No finaltuning.
Use inspect_expanded_facts_fresh_final_v1.py forsafeprogress/completed14artifact
retrieval; NEVER invoke deploy/preflight/final commands again. Allreceipt/reservation
and failure records immutable. Estimated45–60min tothiscandidate's verifiedfinal,
not a guaranteeofqualitysuccess.

Source manifest3c8daec236fba00a8ee661e6a5e9f62519698650d600307348e8a5e009f4075d
and canonicaldevelopment6f9dcd8ffad1b918bc0eb6a63e4bd72582c6496094b60ea625874796de96352b
are frozen. Deployer e601808554b95e9487bc316bf58ec2bbe8e25932e3f6ab87a5271124a0725b6a.
Launchreservation8b86d22c7c62f5d452906b734905ef7ea7d025820633baf680eb87c7b9644b93;
preflightreceipt063da4cfe23746258fa85d433a098f96b421543bf77284d7c1b440d59d103883.
ROOTownsremoteoperations. Post-finalCPUscience/localvalidator stillunderindependent
review; postfinalCPUoperationsdrafting. Rootalsoadded guardedfinalplotter with
VALIDATOR_SHA256=None; do not renderbeforecanonicalfinalaudit. See liveagentmessages.
Developmentreport+rawJSON+PNG/PDF aredeliveredvalidated; finalresultspending.
KeepheartbeatACTIVE. PreserveprotectedGPU4–7 andentire192.222.52.111.

## Previous phase (historical)

# Development accepted and delivered; fresh-final CPU preflight active

## Current phase — 2026-10-06 21:26 UTC

All79 independent development gates PASS. Canonical validation:
remote-evidence/expanded-facts-evaluation-v1/independent-development-validation.json
SHA6f9dcd8ffad1b918bc0eb6a63e4bd72582c6496094b60ea625874796de96352b.
Validator7d083e0865b4da9fad9e306d3cc2d216a9ceb4e1b73ebae425e6c689730b85f4.
Both CPUphases completed at1791321481.3339956, exit0; all15proofs retrieved.
Use retrieve_completed_expanded_facts_audits_v2.py if rereading: v1 falsely
rejected the schedule digest metadata. v1anddiagnostic retained; v2 permits
only exact artifact_sha256.schedule lowercase64hex;9tests pass, no privatepayload.
RESULTS.md, development-expanded-facts-v1-raw.json and quality/latency PNG/PDF
are saved; figures and PopplerPDF renders visuallychecked. All100validator/plot
tests and65finalcore/operation tests pass, staticclean. PriorRESULTSpreserved.
Deliveryreview remote-evidence/expanded-facts-independent-development-delivery-review-v1.json.

Fresh-final source deployed ONCE at1791321895.2168627 (21:24:55UTC), including
only the canonical aggregate audit. Source expanded-facts-fresh-final-src-v1,
manifest3c8daec236fba00a8ee661e6a5e9f62519698650d600307348e8a5e009f4075d;
evaluatora7c397c4c8cb6b104e527a3bedeb89147c47f8ad8627d01f2fffbd5e58579cf2,
supervisorc20d8261ff82d4db58ab64ad5bd108c3070c56dd09929f1d04a05881945e9d66.
Deployer e601808554b95e9487bc316bf58ec2bbe8e25932e3f6ab87a5271124a0725b6a;
inspector1d4627426468b4f437d79f62c17e23fe8473fde44edc9703248cf825454a03a4.
CPUpreflight is currently running; do not duplicate it. Final has not launched.
After successful receipt, launch final ONCE using deploy_expanded_facts_fresh_final_v1.py final.
The fixed step512/checkpoint6862f4c1… is used at identical BF16placement and numericalpolicy.
Finalsource/supervisor/proofs are rechecked postrun. Original preparation firewall
is unmodified; successor output expanded-facts-fresh-final-v1 is separate.

Finalscience CPU proof/localvalidator and CPUoperations are drafted/inindependent
review. Their unknown actual finalresult pins stayNone. Rootownsallremoteactions;
no duplicateGPUorCPU launches. Final inputcases/checkpoints/privatearrays stayonhost.
No final tuning or retry; anylaterfinalneedsfreshdiscloseddata. KeepheartbeatACTIVE.
ProtectedGPUs4–7/entire192.222.52.111 untouched. No more service stops needed.

## Previous phase (historical)

# Expanded-facts development complete; CPU validation active

## Current phase — 2026-10-06 21:14 UTC

expanded-facts-evaluation-v1 completed at21:04:16UTC, exit0. Producer verdict
ACCEPTED; independent local raw recomputation confirms all79 gates, selected
step512 checkpoint6862f4c1a5b83dfe325a73ba066155d4b8ba02c0af4d4667dcfe47124f03cad2.
Sparse/dense1K–8K accuracy64/64,63/64,62/64,61/64 vs native63/64,63/64,64/64,64/64.
Paired sparse median savings48.525%,64.960%,72.444%,76.210%.
All20 allowed evaluation files retrieved and independently rehashed. Snapshot:
remote-evidence/snapshots/expanded-facts-evaluation-v1-status-1791320922551245000.json.
Supervisor2739647 and worker2739866 finished. DO NOT rerun development.

The original-host CPU audit was launched ONCE at1791321234.2464066 (21:13:54UTC),
wrapper PID2745510, run completed-expanded-facts-cpu-audit-run-v1. It retains
campaign lock inode26062851 through sequential tokenizer/checkpoint and decode
phases. CUDA hidden; no GPU/model execution, no private input/checkpoint export.
Source completed-expanded-facts-audit-src-v1 manifest
089c19556dc6d3d7705ee4154183c0b70791927a5610df9fb0a97bed070635f5,
adapter12f56af4a5b5849d35cdeb8c2f977f1b59b6f81ba04174519f0d32c4154f6da7,
decoderddbbc0ed458a732e654b16d3e7d8c87babdd5e813b153ba20d13fa15bbbd14f7.
Deployer8910de2df55869b475ac998a01ec6c2ac9aa62df2a919187259eb0e264f9dec0;
retriever62bdd3cda04bb1c996a72d304c600e0fc8cc6820a79383f8eb480c750e334ec0.
Fresh52 CPUproof tests and62 operations tests pass, static checks clean.
Inspect with retrieve_completed_expanded_facts_audits_v1.py; never relaunch.

Next: retrieve allowed15 completed CPU proof/receipt files, bind12remaining
localvalidator pins, run canonical independent audit, generate validated
quality/latency PNG/PDF and raw JSON, update RESULTS preserving all prior outcomes.
Canonical acceptance is still pending CPU proofs, despite79/79 raw recomputation.

Fresh final remains UNUSED. Its separately reviewed integration is being drafted
in new expanded-facts-fresh-final-src-v1 / expanded-facts-fresh-final-v1 namespaces.
Do not edit frozen evaluator/preparer or relax original final firewall. No final
bytes may be opened until completed independent acceptance+CPU proofs are bound.
Same selectedstep512/config/science, original lock, once-only final attempt;
no selection/tuning on final. Draft source pins remain unknown until verified.
Root owns all remote operations; agents own finalcore, finalops and localvalidator/plots.

GPUs0–3 became idle at development completion. Preserve jobs2509666 onGPUs4–6,
2518292 onGPU7 and entire192.222.52.111. Service release already approved/completed;
no new service stops or approval needed. Keep existing heartbeatACTIVE.
This is adaptive synthetic8record recall at trained1K–8K; no context extrapolation
or general-language capability claim. Expanded diversity and4×trainingcompute/
changedcadence are confounded. Saved terminal EOS IDs remain omitted/unobservable.

## Previous phase (historical)

# 72B campaign: expanded-facts development evaluation active

## Current phase — 2026-10-06 20:57 UTC

The existing successor is expanded-facts-evaluation-v1 on ubuntu@209.20.157.40,
root /home/ubuntu/cross-family-scale72-20261003. It was launched ONCE at
1791317434.861729 (20:10:34 UTC), supervisor2739647, worker2739866.
The latest safe snapshot at1791320244.032187 (20:57:24 UTC) reports running,
phase development_paired, 234/256 paired cases complete, no error. Worker2739866
occupies GPUs0–3; protected GPU jobs remain present. Do not launch another evaluation or training run.
Evidence: remote-evidence/snapshots/expanded-facts-evaluation-v1-status-1791320244321424000.json.

CPU preflight passed at20:06:37 UTC: all five actual checkpoint hashes/payloads,
frozen state and residual updates, full training/preparation/lineage proofs.
CUDA stayed uninitialized. Launch repeated that admission and matched its
verified_training object exactly; GPUs0–3 were idle with81080MiB free each.
Campaign lock inode26062851 is inherited by supervisor and worker. Protected
jobs2509666 onGPUs4–6 and2518292 onGPU7 remain present. Preserve the entire
192.222.52.111 host. No service stop, deletion or private transfer is needed.

Frozen evaluation source expanded-facts-evaluation-src-v1:
manifest d9a79e658128c45d30eb6d66d928b7465dd17eb163ea62a422ffa983e26d2128.
Evaluator eb7d24f62c372b61dca9267aa5aeaa068c2746225474bb791b0e0b3b94c523a2.
Supervisor b5e52683191d912384219a88bb2fd6163e84c1ce7a4098981fda4747f060caa8.
Deployer6840ebb3109ba0c6c8b4d33594582cea1ecdbaa7f75f6e1dc9308269ccd581ce
uses pinned runtime-v2/bin/python and180/900/900second phase timeouts.
No more deployment/preflight/development command invocations: all have already
succeeded and exclusive receipts/reservations must remain intact.

Local receipt names under remote-evidence/:
- expanded-facts-evaluation-v1-deploy-client-receipt.json
  SHA995091e9380439340d0302536b340942e46109d9759aa8659b8fd01a6d6e1172.
- expanded-facts-evaluation-v1-preflight-client-receipt.json
  SHA096903f8b314b9cc0866fa51dbf913a8e848e8c9f28b22a2931c08a7e307b251.
- expanded-facts-evaluation-v1-development-client-receipt.json
  SHA82b53018b27505cd31c0244d1366713c6208776db30851718e654914030dbe9e.
Launch reservation SHA48c313bfab0f49e1ba888f6a5d82cf36f9d3fb7d328e18a6868b643dc5e49ae1.

Use inspect_expanded_facts_evaluation_v1.py for bounded status and terminal
20-file allowed result retrieval; SHA6d9d0b7523fefa925dfed1033a3d6122c3c1c1e20e8823240753ee063d7ec732.
Incomplete runs expose safe aggregate progress/hashes only. Private paired-case
inputs, training arrays, checkpoint payloads and raw logs stay on the original host.
The fixed selector is512questions ×5checkpoints (0/128/256/384/512), followed by
256paired cases/3840rows, three repeats, all79unchanged gates. Count fresh source
prefill and cold metadata through first answer logit; native uses3targetH100,
transfer4total with identical target placement. No accepted result exists yet.
Historical development took51.74minutes; allow roughly one hour for this
candidate's development+checks, contingent on completion without a runtime issue.

Training expanded-facts-v1 finished all512updates at09:17:44UTC, exit0,
287.91minutes; training supervisor2655757 and worker2658519 are finished.
Frozen training9file manifest2e81e7de48f46cd1b499b685cb3e27645bcde69fe276d73ac3e2c4b18409740d
remains unchanged. Actual terminal metadata and four aggregate files are local.
Training DONE67788263f74a529f0074b7763c1c5d168695da89095c649603ecdaaf020da524.
Independent metadata review passed:512unique hashed bases,128/length,
2048contexts,16384questions,32768labels,68960negatives, exact loss arithmetic,
smokeupdate11,1428exclusions and truthful held-out byte ledger; finalbytes0.
Review remote-evidence/expanded-facts-independent-training-metadata-review-v1.json
SHAbb880c063f236a3f079e215ab605dd433fe77df580d0bda988679d34509f7cc1;
it also matches all55returned CPUpreflight provenance fields independently.

Local downstream work is prepared. Evaluation/retriever93tests; operations28;
CPUproofs51; CPUoperations62; localvalidator65; Ruff/Pyright clean. See
remote-evidence/expanded-facts-actual-training-binding-review-v1.json
SHA25d7b93c69f22d1e23644bfa91696edd5dc0afec09b67334fa8d6501bff54cb5 and
remote-evidence/expanded-facts-postrun-known-pin-review-v1.json
SHA53658a557b2b09d75618ee323d0ffa9d56d3a0678377da638d1ba811e3065219.
All delegated work is complete. CPUaudit adapter now binds actual training/eval
pins (SHAcb09d492f42bb7e776d24143f115c518be7135776c18c84541650476c1a6b372);
its5development-result pins remain None. Decoder unchangedddbbc0ed… .
Localvalidator808f5f2100363f549f9f05efea28eb333654a1981298a7bb4296c0210480c8e5
has29unknown CPU/result pins. CPUoperations bind knowntraining/evaluation,
but CPUmanifest/twofiles remain None. No postrun CPUsourcefreeze or audit yet.

After development terminates, preserve accepted/rejected outcomes, retrieve
allowed20files, fillactual5result pins in CPUadapter, review/freeze the2file
completed-expanded-facts-audit-src-v1 manifest, bind CPUoperations and run
once-only sequential original-host CPUaudits under the same inherited lock.
Retrieve their allowed15metadatafiles, bind all29remaining localvalidator pins,
and independently recompute selector, allrows/EOS/control/pairedlatency and79gates.
Generate validated PNG/PDF/rawJSON/RESULTS from real outcomes. If development
fails scientifically, retain results and iterate only from development evidence.
Final remains unused and disabled until independent development acceptance and
separately reviewed fresh-final integration. No general-language or extrapolation
claim: this is adaptive synthetic recall trained at all1K–8K lengths, changing
diversity, compute and checkpoint cadence together. Keep heartbeat ACTIVE.

Earlier status records below are historical and must not trigger duplicates.

# 72B campaign: training complete; evaluation admission in progress

All 512 expanded-facts-v1 updates completed successfully on 2026-10-06 at
09:17:44 UTC (287.91 minutes of training). Supervisor 2655757 reports
training_complete_evaluation_pending; all five phases exited zero. GPUs 0–3
were free at the completion snapshot; protected jobs 2509666 and 2518292
remained on GPUs 4–7. Never relaunch training or touch 192.222.52.111.

Completion evidence is remote-evidence/snapshots/expanded-facts-v1-status-1791280327461351000.json.
Training DONE SHA: 67788263f74a529f0074b7763c1c5d168695da89095c649603ecdaaf020da524.
Terminal supervisor SHA: 71c3edabebf98ef0cdebcf97f7fec282112796717ff9be578063df1836fa5845.
Five checkpoints (0/128/256/384/512) remain on the original host. Completed
aggregate events, coverage, public model profiles and training policy were
retrieved under remote-evidence/expanded-facts-v1-training-aggregates-transfer.json;
no private inputs, arrays, checkpoint payloads or raw logs were transferred.

Root has bound actual training pins in evaluate_expanded_facts_v1.py and
retrieve_expanded_facts_training_v1.py. Their 93 tests pass, Ruff/Pyright clean.
Evaluation source is NOT yet frozen or deployed. Independent training-metadata
review, operations admission binding and local-validator binding are in progress.
The operations owner is addressing the inherited 90-second SSH timeout before
CPU preflight. No new remote job has been launched. Next: finish independent
review, freeze exact evaluation bundle, once-only original-host CPU preflight,
then fixed development on GPUs 0–3 under the campaign lock. Final remains
unused and disabled; all 79 development gates are unchanged.

Earlier status records below are history.

# 72B campaign: expanded-facts-v1 training active

## Current phase — 2026-10-06 09:02 UTC

The single existing expanded-facts-v1 run is training on the original host
ubuntu@209.20.157.40 under /home/ubuntu/cross-family-scale72-20261003.
Supervisor 2655757; training worker 2658519. It was launched ONCE at
1791259208.9671335 (04:00:08 UTC). Training admission was at
1791260989.9313123 (04:29:49 UTC), after registry, preparation, independent
CPU audit and the largest-8K smoke test. Do not redeploy or relaunch.

The last safe snapshot at 1791277345.949842 (09:02:25 UTC) reports 481/512
updates, status running, stage train, no error or failure marker. Worker 2658519
occupies GPUs 0–3; protected jobs 2509666 on GPUs 4–6 and 2518292 on GPU 7
remain present. Evidence:
remote-evidence/snapshots/expanded-facts-v1-status-1791277346328727000.json.
No private inputs, tensors, checkpoints or raw logs were retrieved. Preserve the
entire 192.222.52.111 host; no inspection or changes there are needed.

Source expanded-facts-src-v1 manifest:
2e81e7de48f46cd1b499b685cb3e27645bcde69fe276d73ac3e2c4b18409740d.
Policy: 88a831a77866a538a1b5e6a242cf7ad0016e8c0984e44669773478a23a99ff03.
Deployment receipt: a079ade2c1635651b9171d464e0a7f6432f4d38b9da8b15b2a8dbb88dffdb2ba.
Launch receipt: 16d36d4aee39fa836365a49dda06bfb6010aaaf948fd5e5cf73af111b2d8b36b.
Launch reservation: bba6438fc4f867c81e19b04c9abfed38a74fe42ecdd2f023bb9d85deb79be825.
Local client receipts: remote-evidence/expanded-facts-v1-{deploy,launch}-client-receipt.json.
The nine frozen source files were rehashed locally and still match exactly.
Shared h100-campaign.lock inode 26062851 remains inherited across phases.
No further service stop, cleanup, private transfer or duplicate run is needed.

Preparation finished 04:14:10 UTC, exit 0: 512 unique bases, 128 retained plus
384 added, 128 per 1K/2K/4K/8K. Target prefix ranges are 1024–1031,
2048–2055, 4096–4103 and 8192–8199. The original 128 prefixes are unchanged.
Actual config SHA: 8500fad33f853f4480bc009a8cc34079d3a4e6c0e16cd2e21f9bb7d9abfcf1dd.
Prepare DONE: 74b0b54341003c9663d697bbd6b5e2526aa9edf6b7baef784f49873557c89581.
Prepare exit: b0def0fde10ef3665572d107c4bdd6982cf0def66755f6f8d34a9b8173dd34c7.
Evidence: remote-evidence/snapshots/expanded-facts-preparation-completed-1791260799216837000.json.

Independent CPU preparation audit finished 04:27:41 UTC, exit 0. It confirms
2,048 contexts, 16,384 eligible questions, 68,960 negative candidates (2–6 per
question), retained-prefix, deterministic reconstruction and exclusion checks.
Audit SHA: 732dc13731405c1d97351c24e56ca963d6c430505f8f3c70be9ea4b526d26195.
Audit exit: 07df5f42d0bd12bc01aec9106caf6f2359a1a6fed8b23e706a5dc33e81f48589.
Evidence: remote-evidence/snapshots/expanded-facts-audit-completed-1791260993729215000.json.
Registry: 1,428 exclusions (424 current + 1,004 historical), private SHA
b2b7cb031e4647e5e821153d5bb7a8895bfc690acc438c75d352cda6c02fcf62;
registry DONE 8be4c834cb8673314864dc25d866c0c4dfb070545639c28b2825ce2d158318bf.
The truthful exclusion ledger discloses JSON-parser text materialization of
940,966 development and 3,757,134 test bytes; text-field inspection/ranking,
held-out training, outcome access and final-file access are false. Final bytes 0.
Smoke worker 2658267 completed before training admission; its exit hash is
80b4bfa2095234f930cba4f6696f789d67d3b5c5d7a546cecd072bb87c435893.
Training admission enforces the smoke hard gate and fresh-parent reload.

Use the frozen inspect_expanded_facts_v1.py (SHA
cc01c65bacbe0b9a897dd1837dd2510de04f92312572917cc9cd3103752f51f1)
for bounded read-only progress. It already retrieves all registry/preparation/
audit reservations and DONE/proof metadata, source manifest, config, smoke,
train DONE/state proof and five stage exits on full completion. The separate
retrieve_expanded_facts_training_v1.py draft adds only events, coverage, models
and training-policy. Do not transfer private arrays or checkpoints.

The 128-update predecessor trained in 73.57 minutes and development took
51.74 minutes. Current 512-update training is estimated around five hours from
04:30 UTC, followed by roughly one hour of development and validation. This is
an estimate to this candidate's results, not a promise that quality gates pass.
Do not fabricate an accepted 72B result or infer completion from elapsed time.

LOCAL downstream drafts are now complete and integration-checked, but unfrozen
and undeployed. Unknown actual completion/result/source pins remain None and
refuse before remote work. All 79 development gates remain unchanged. Final
entrypoints are deliberately disabled. No source freeze, new remote launch,
postrun CPU audit or scientific acceptance is implied by local tests.

Root fresh integrated checks: 198 tests pass (23 evaluation operations, 50 CPU
proofs, 62 CPU utilities, 63 local validator); Ruff clean; Pyright zero errors
and warnings. Cross-module review matched exact artifact contracts, selection
products and four CPU preparation proof objects. The same lock descriptor stays
held across the CPU wrapper and both phases. The CPU deployer checks the pinned
original host before any lock, source or reservation mutation. Tests use local
synthetic fixtures and historical completed scientific rows only.
Evidence: remote-evidence/expanded-facts-downstream-integration-review-v1.json,
SHA 0d1aafc052c5839fafa6cebfb1a107d80252914c94bf7eab710ff6d270c61a68.
It records all 17 new draft/readiness hashes. The preceding evaluator/retriever
review remains remote-evidence/expanded-facts-downstream-local-review-v1.json,
SHA 73115d9952818b369bcc2dc90bc47f601774a9e6093b94cdbac995779639d85a,
with 93 earlier passing tests. All delegated work is complete; check agent
status before any new delegation rather than duplicating their work.

Read EVALUATION-READINESS-expanded-facts-v1.md,
OPERATIONS-READINESS-expanded-facts-evaluation-v1.md,
CPU-AUDITS-READINESS-expanded-facts-v1.md,
CPU-OPERATIONS-READINESS-expanded-facts-v1.md,
LOCAL-VALIDATION-READINESS-expanded-facts-v1.md and
CHECKPOINT-VALIDATION-READINESS-expanded-facts-v1.md for the precise contracts.
After terminal training, retrieve completed metadata and bind actual hashes in
the evaluator first; review/freeze its separate evaluator/supervisor bundle,
then bind external operations and run CPU preflight. Run fixed development once
under the lock. Only after development completes, resolve actual result pins
and freeze/run the original-host CPU audit bundle. Retrieve allowed outputs,
then bind and run the independent local 79-gate validator. Preserve every
failure; a recovery uses a new immutable version and output directory.

Final admission needs a separately reviewed integration after every independent
development gate passes. Do not patch predecessor globals, rerun completed
preparation/audits, drop checks or use final outcomes for tuning. This candidate
trains at all four lengths; diversity, training compute and checkpoint cadence
changed together. Claims remain synthetic recall, not general-language ability
or isolated evidence for a diversity effect. Prior validated diagnostic and
rejected-candidate plots/results remain saved in the repo. Keep the existing
heartbeat ACTIVE; no pause until the requested validated results are delivered.

The earlier records below are preserved history; the current training phase
supersedes their earlier active-phase and not-deployed language.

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
