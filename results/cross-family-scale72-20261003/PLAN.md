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


# Historical plans

# Active run — 2026-10-06 20:57 UTC

expanded-facts-evaluation-v1 was launched ONCE at20:10:34UTC on the original
host; supervisor2739647, worker2739866. Snapshot20:57:24 reports running,
paired evaluation234/256, workeronGPUs0–3, noerror. Completed CPUpreflight rehashed all five
checkpoints and verified their tensors; launch rechecked identical evidence.
GPUs0–3 admitted idle; sharedlock26062851 inherited; otherjobs4–7 preserved.
Do not rerun completed training, deployment, preflight or development launch.

Next: bounded inspect_expanded_facts_evaluation_v1.py; on terminal result retrieve
20allowed files, finishactualresult pins and freeze/run original-host CPUaudits,
retrieveproofs and run independent local79gatevalidator, then savevalidated
plots/rawJSON/RESULTS. CPUdrafts now bindknowntraining/evaluation, with5result
pins unresolved; localvalidator has29unknownCPU/result pins. Final staysunused
and disabled pendingaccepted independentdevelopment and reviewedfreshfinal.
See current CONTINUATION.md for exact hashes, evidence, command boundaries and
full counts. Expected development+checks roughlyonehour, scientificsuccessunknown.
Keep heartbeatACTIVE and stayquiet on unchanged/non-actionable progress.

# Active phase — expanded-facts training complete

Training finished all 512 updates at 2026-10-06 09:17:44 UTC, exit zero.
Actual terminal and aggregate evidence is retrieved. Complete independent
metadata/source checks, freeze the evaluator/supervisor bundle, run CPU
preflight, then launch fixed development once on original-host GPUs 0–3.
No development launch or accepted result exists yet. Final stays unused and
disabled; keep all 79 gates, preserve failed attempts and protected jobs/host.
See the current CONTINUATION.md entry for exact evidence and ownership.

# Active run — 2026-10-06 09:02 UTC

expanded-facts-v1 is training on original-host GPUs 0–3. Supervisor 2655757,
worker 2658519; training admitted 04:29:49 UTC after registry, preparation,
independent CPU audit and 8K smoke passed. Latest 09:02:25 snapshot: 481/512
updates, no failure. Other GPU jobs are preserved. Do not launch a duplicate.

The 512-base product retains 128 old bases, adds 384, and balances 128 per
length. The independent audit confirms 2,048 contexts, 16,384 questions and
68,960 negative candidates. Shared lock remains inherited across phases.
Training estimate is approximately five hours from 04:30 UTC, then roughly
one hour for development and validation; quality acceptance remains uncertain.

Downstream evaluator/retriever drafts previously passed 93 tests. New evaluation
operations, CPU proofs/utilities and local validator now pass 198 integrated
tests plus Ruff/Pyright. Exact contracts and proof fields agree across modules.
All remain local, unfrozen and undeployed; completion-dependent pins are None.
The frozen training source still matches all nine manifest entries. Evidence:
remote-evidence/expanded-facts-downstream-integration-review-v1.json.

After completed training, bind actual metadata and checkpoint hashes, review and
freeze evaluation sources, run CPU preflight and fixed development once, then
freeze/run the actual-result-bound original-host CPU proofs and independent
local 79-gate validator. Final is UNUSED and disabled pending independent
acceptance and separately reviewed integration. Never weaken gates or rerun
completed phases. See CONTINUATION.md for exact receipts, hashes and readiness
notes. This candidate covers trained 1K–8K synthetic recall; no general-language
or isolated diversity-effect claim. Continue the existing active heartbeat.

# Current continuation — 2026-10-06 04:00 UTC

expanded-facts-v1 is frozen locally for original-host once-only deployment.
Read CONTINUATION.md and dev-next-iteration-analysis-v15.md. The new pool has
512distinctbases,512updates; source expanded-facts-src-v1 manifest2e81e7de…
and policy88a831a7… . Supervisor runs registry/preparation/independentCPUaudit/
8Ksmoke/train only; later evaluation remains separate.195localchecks and static
analysis pass. FinalUNUSED; all79acceptancegates unchanged. No duplicate or
private payload transfer. Earlier campaign phases below are historical.

# Current continuation — 2026-10-06 03:46 UTC

The fixed early20native-cache diagnostic is complete and independently validated:
482/512correct versus493/512mapped and506/512native;1rescue/12regressions.
Its source controls and source-only swaps establish continued source dependence,
but the intervention worsens quality. No partial-native-prefill serving candidate
is justified. Diagnostic PNG/PDF figures, raw rows, canonical audit and RESULTS.md
are saved. Final remains unused and the original79gates remain unchanged.

One larger training-data candidate is in LOCAL planning/preparation only:
512unique bases (128old+384new), same mapper/loss/4contexts,512updates. Read
CONTINUATION.md and forthcoming dev-next-iteration-analysis-v15.md for exact
admission and ownership. No new GPU job or preparation is launched yet. Never
rerun any completed GPU diagnostic, evaluation, training or CPU audit.

# Llama 3.1 8B → Qwen2.5 72B: GPU scaling campaign

**Current continuation:** hardest-record-color-v1 training, evaluation and CPU
verification are complete. Independent validation confirms 75/79 gates pass and
the candidate is rejected. Sparse 1K/2K/4K/8K recall remains 63/64, 64/64, 61/64,
60/64; all sparse outputs match the previous record-order candidate. At 8K,
first-logit latency is 517.02 ms vs native 2178.44 ms (76.27% paired saving).
Real validated PNG/PDF figures, raw rows and RESULTS.md are saved. Final UNUSED.

The next fixed diagnostic is specified in dev-next-iteration-analysis-v14.md
and early-layer-paired-policy-v1.json: use current selected step96 checkpoint,
replace both K/V for the first20 target layers with full-native-cache values,
retain mapped remaining60, and test all2816 frozen original/swapped/control
requests. This is diagnostic only, not a speed experiment or accepted pure-transfer
candidate. Native information remains present in literal zero-source controls.
No further training or final evaluation is admitted. Local source passed review,55 integrated tests and static checks. It was deployed
and launched once at2026-10-06T02:59:41Z, supervisor2649322. It completed all2,816 requests exit0 at03:27:56UTC. Independent postrun decoding/quality validation is pending. Do not duplicate.
Read CONTINUATION.md for live phase, owners, pins and eventual launch receipts.
Never repeat a completed phase or weaken any original development gate.

User requested reclaiming GPUs without current experiments, completing this model
pair, and saving result graphs in the repository. Following the initial automatic
approval rejection and downtime disclosure, the user said "start it bro". The
subsequent named service-manager stops were approved and completed, preserving
files and the active experiment host. See downtime-approval.json and
service-release-completed.json. The campaign is launched once on GPUs0–3;
inspect its supervisor before any action. No downtime approval remains pending.

## Resources

Recheck live processes before every stop. Reclaim DeepSeek serving on
209.20.157.40 (8 H100s), the four serving units on 68.209.74.213 (2 H100s), and
Lingbot on 192.222.58.253 (GH200). Record restartable container/unit identities.
Use graceful service-manager stops. Preserve files, containers and checkpoints.
Leave all of 192.222.52.111 untouched: an OLMo–Granite capture uses GPU1 and its
Ultravox service spans both GPUs. Never reset a GPU or stop an unknown process.

Run the new campaign on 209.20.157.40 using GPUs 0–3 initially: Llama and mapper
on GPU0, Qwen's 80 layers on GPUs1–3 in contiguous 27/27/26 groups. Native Qwen
uses the same receiver placement and precision. Keep GPUs4–7 available. Create
a persistent campaign lock, hold it throughout children, and verify no unrelated
compute process on selected GPUs before admission. Do not transfer the previous
private 32B mapper or any previously denied tensor payload to this host.

## Method and evaluation

Download public pinned Llama3.1-8B-Instruct (same NousResearch mirror revision as
prior work) and official Qwen2.5-72B-Instruct. Train a new pair-specific mapper;
both language models stay frozen. Start with the proven normalized ridge +
rank-64 SiLU residual and answer/EOS CE + 0.05 normalized cache MSE recipe.
BF16 frozen models with SDPA; FP32 trainable mapper, optimized folded BF16 mapper
for final speed measurement. Apply inverse source RoPE, sparse character overlap,
mapping and target RoPE. Add explicit Qwen2 runtime validation, not blanket model
type acceptance. No CPU/disk weight offload. Use eight-layer cache chunks.

First perform native/split-native and RoPE-roundtrip checks, short/1K backward
smoke, and an 8K inference memory check. Start training with 64 unique facts at
128/256/512/1024 tokens and 512 updates. Select checkpoints on disjoint development
accuracy, then answer likelihood and earliest tie. Keep the full development
length curve (1K/2K/4K/8K) separate from final outcomes.

Development success requires valid controls, at least 95% mapped accuracy and
no more than 5 percentage points below native at each length, and positive
paired end-to-end savings at 8K. If this fails, inspect development errors and
run a recorded new training version; candidate changes must be justified from
development evidence. Do not repeatedly probe a final set to make it pass.

Freeze a fresh final set before GPU evaluation: 64 new fact sets reused at
1K/2K/4K/8K, excluding original and swapped train/dev/warmup identities and prior
campaign final identities. Compare native, dense BF16 and sparse BF16, with
three balanced repetitions and the six existing positive/negative/counterfactual
controls. Use exactly one selected checkpoint/configuration for both quality
and timing. Count cold metadata and a fresh Llama prefill every request; report
first-logit latency and paired case-cluster uncertainty. No model-load time.

Preserve every failed attempt and immutable deployed source/output version.
If final quality fails, report it honestly; any subsequent candidate requires
new final facts and a disclosed experiment history. Runtime validity alone is
not model quality success. These initial experiments test synthetic recall;
lengths beyond training are extrapolation, not general-language capability.

## Delivery

Retrieve result JSON/raw rows and independently recompute complete pairing,
exact tokens/EOS, controls, identities/hashes, quality and latency. Save PNG/PDF
quality-versus-length and latency-versus-length plots plus RESULTS.md and raw
metadata under this directory. Continue via the existing follow-up when a
remote phase outlasts a turn, quiet unless meaningful progress/failure/completion.
Pause the follow-up only when requested work and validated reporting are done.

## Current next step: V10 residual-only training

V9 completed and independently failed development (all3,840 rows protocol-valid).
Sparse accuracy60/64 at every length;8K total first-logit517.42ms versus native
2179.98ms, but quality/control/token-parity gates fail. Final remains unused.
Preserve report and four development-v9 figures. See dev-next-iteration-analysis-v5.md.

New immutable src-v9/campaign-v10 branches scientifically from V7 rank64, LR7.5e-6.
Only trainability changes: freeze fitted weight+bias after fresh FP64 ridge and
train down+up. Keep data,512updates,loss,selection,precision,placement,and every
quality/control/latency gate fixed. Fresh captures/ridge/AdamW; no checkpoints
or stages inherited. Smoke exercises the same trainability policy. An original-host
CPU proof before development checks every initial state tensor equals V7 step0,
all affine/static tensors remain bit-identical at allfivecheckpoints, and both
residual tensors train. Source remains onGPU0 and72B receiver onGPUs1–3.

CPU preparation and GPU phases hold the shared nonblocking h100-campaign.lock;
children inherit its descriptor. Validate all1104frozen rows+512derivedswaps,
exclude1004historical identities, and bind exact rejected V7/V9/drift evidence.
No dataset/checkpoint transfer. Local existing data may be reused only after
matching remote hashes. Preserve every immutable attempt and protectedhost.
Run smoke→train→checkpointproof→development→final only on development acceptance.

## Historical V9 runtime repair of rank-128 preparation

V8 CPU preparation failed before any campaign output or GPU launch because the
completed parent tokenizer audit was omitted from the launch package. Preserve
src-v7 and prepare-v8 evidence. Replacement src-v8/campaign-v9 stages that exact
existing audit and binds all failed CPU receipts. No scientific fields change;
the intended capacity test below remains fixed. See PREPARATION-v8-FAILURE.md.

### Intended rank-128 capacity test (V8 design, V9 execution)

The complete V7 precision diagnostic independently validated all 1,280 rows.
Every mode retains identical 8K original-context errors (60/64 correct) and
swapped-context errors (57/64; changed14/16, unchanged43/48). Higher precision
does not rescue the model. CPU token decoding and geometry verification also
passed. See PRECISION-v2-RESULTS.md and its bound raw evidence.

Follow the predeclared capacity test in dev-next-iteration-analysis-v4.md:
immutable src-v8/campaign-v9 changes only residual rank64→128. Keep learning
rate7.5e-6,512 updates, full affine trainability, FP64 ridge,128 training
identities, paired contexts, initialization seed/order, loss, checkpoint
selection, placement, BF16 inference and every evaluation gate fixed. Fit
fresh captures/ridge/AdamW; no checkpoint warm-start. All data JSON remains
byte-identical, including unused final facts.

Before development, a CPU guard must prove that V9 step0's fitted affine and
normalization tensors are bit-identical to V7 step0, both residual up matrices
are zero, and the production mapper returns identical outputs on fixed
synthetic features. Read checkpoints in place on the original host only.
Preserve the four main stage receipts and bind this separate guard receipt.
Rank128 doubles residual parameters but adds only31,457,280 parameters to the
whole mapper. It still requires a new memory smoke and paired timing; no speed
or quality improvement is assumed. Residual-only training is a separate later
hypothesis and is not combined with this candidate.

## Completed discriminator: precision diagnostic after V7 rejection

V7 completed with a protocol-valid development rejection. Its sparse recall was
60/62/61/60 of 64 at 1K/2K/4K/8K. Dense was 61/62/61/60: one 1K question
changes its generated answer between dense and sparse BF16 (all three repeats).
The 8K changed and unchanged wrong-source groups also fail. Final remains unused.

Before another training change, deploy immutable `diagnostics-v2` and write only
to new `precision-diagnostic-v2` on the original host under `h100-campaign.lock`.
Use the same frozen V7 step384 checkpoint, all 64 development questions at both
1K and 8K, and both mapped and wrong-source arms. Compare the five existing
reference FP32, optimized dense TF32, optimized sparse TF32, folded BF16 dense
chunk8 and folded BF16 sparse chunk8 paths: 1,280 diagnostic requests. Preserve
the development policy permitting unchanged counterfactual answers, recording
16 changed and 48 unchanged questions separately. Bind all source, checkpoint,
configuration and data hashes and record exact generated tokens/EOS. No final
text or outcome access, no retraining, no fair serving-time claim. FP32 versus
folded FP32/BF16 prediction-error measurements at one prefix per length are
numerical diagnostics; they are not a full folded-FP32 quality comparison.

This diagnostic tests whether changing numerical execution can recover the
remaining errors. A promising FP32/TF32 candidate must clear the existing primary
95% and all pooled/changed/unchanged wrong-source 90% gates at both lengths,
with finite logits and exact dense/sparse outputs. It then still requires a new
immutable, full four-length paired development run with every original control,
fresh source prefill, cold metadata and positive 8K paired savings before final.
Diagnostic timings cannot establish that speed criterion. Keep V7 rejected.
If higher precision retains the substantive errors, select a single new training
factor from the evidence; do not weaken thresholds or rerun the same candidate.

Also collect a CPU-only analytical mapper-drift report on V6/V7 steps0/384/512,
using original-host checkpoints in place. Report affine/residual parameter drift,
fixed normalization buffers and BF16 folded-parameter quantization error.
No models, captures or evaluation are loaded by that analysis. It may inform
later trainability/capacity choices, but parameter drift alone cannot establish
the cause of answer errors. Preserve its immutable script and output directory.

## Completed candidate v7: lower learning rate after validated v6 rejection

Use immutable `src-v6` / `campaign-v7`. Change only the learning rate from
`1e-5` to `7.5e-6`, retaining the corrected FP64 ridge initialization and all
production source bytes from src-v5. Refit ridge and train fresh AdamW; inherit
no checkpoint or GPU stage. Keep the same 128 training identities, original and
swapped contexts, 128/256/512/1024 buckets, 512 updates, seed and order, rank64,
loss, precision, checkpoint schedule, placement, selection rule and every gate.
All five data JSON files, including untouched final facts, remain byte-identical.

V6 repaired the numerical failure: all dense/sparse tokens and EOS agree. Its
primary sparse counts were 61/59/60/59 of64 at1K/2K/4K/8K, however, and seven
quality/control gates failed. The selected step384 scored486/512 on short-context
selection; step512 fell to480/512 and its NLL rose from0.197 to0.318. The last128
updates covered a balanced mix of lengths and accuracy/NLL worsened in every
bucket. Training makes one shuffled pass over512 rows, so the earlier checkpoint
omitted128 rows; 304/512 updates clipped gradients. A smaller learning rate tests
whether the full pass retains earlier accuracy. The nominal products
512×7.5e-6 and384×1e-5 match; this motivates a test, not an equivalence claim for
AdamW or a guarantee of improvement.

Longer training is a separate possible later experiment. Current eager captures
and GPU ridge fitting cannot safely support an immediate1K–8K training expansion:
capture storage grows from226.75GB to roughly1.81TB and the ridge fit materializes
all rows onGPU0. Do not combine that change with this optimizer experiment.

Require the independently validated v6 rejection and all parent artifact hashes
before CPU preparation. Recheck the existing lock and free selected GPUs before
one new supervisor launch. Run smoke, training, development and conditional final
fresh. If development fails, preserve all outcomes and design the next candidate
from development only. Never weaken gates or tune against final outcomes.

## Evaluation repair, 2026-10-03

The v2 development guard rejected unchanged-answer questions introduced by full
question coverage. The immutable v3 recovery inherits the same trained weights
and frozen data. It explicitly permits unchanged counterfactual answers only in
development controls, keeps all pooled gates, and additionally requires the
changed/unchanged groups separately to meet 90% wrong-source and 95% wrong-native
accuracy. Per length there must be 16 changed and 48 unchanged development cases.
All six controls and every primary timing row remain required. Final controls
retain the original requirement that every counterfactual changes the answer.
This fixes evaluation validity without weakening model quality or latency gates.

## Second training candidate: 128 training identities

The validated v3 development run passed runtime/equivalence and the 8K speed
gate, but achieved only 60/64, 58/64, 58/64 and 59/64 sparse recall across
1K/2K/4K/8K. Training CE was already near zero on most original cases. Test
broader coverage at the same update budget: retain all original 64 training
identities and append 64 deterministic, disjoint identities using seed
`202620030` (original seed plus 10,000). Exclude all historical and current
original/counterfactual identities. Keep the frozen evaluation JSON byte-identical.

Freshly fit ridge using all 512 training cases (128 identities × four lengths),
then train a fresh AdamW optimizer for 512 updates. Keep rank, learning rate,
loss, precision, placement, checkpoint schedule and every acceptance gate fixed.
Record this as `src-v3` / `campaign-v4`; smoke and all later GPU stages run fresh.
Independently audit the prepared token geometry and identity exclusions before
GPU launch. If development rejects again, preserve this candidate and design
the next from development evidence. Final remains forbidden before acceptance.

## Third training candidate: paired factual interventions

The independently validated v4 run passed primary recall at all four lengths
(61/61/61/62 of64), but its 8K unchanged wrong-source control was43/48, one answer
below the unchanged90% gate. Four of the five errors also occur at shorter lengths.
The evidence and exact errors are recorded in dev-next-iteration-analysis-v2.md.

Use src-v4/campaign-v5, a fresh ridge fit and fresh AdamW. Keep all five data JSON
files byte-identical to v4, including unused final facts. For each existing training
case capture both its original prefix and its already-reserved swapped prefix.
Fit ridge using both contexts. Each of the same512 optimizer updates accumulates
half of each context's existing answer/EOS CE+0.05 normalized cache MSE objective,
then clips once and updates once. Ask all eight questions under each actual context.
This supervises six unchanged answers and two changed answers per intervention.

This doubles captures and supervised examples (1,024 contexts;16 questions and32
supervised tokens per update), so training compute is not held constant. Inference
architecture, rank, precision, learning rate, placement,512-update checkpoint
schedule, development selection, all acceptance thresholds and final data remain
unchanged. Run fresh smoke/train/development/final stages under the existing lock.
Preserve all failures; no final stage without full development acceptance.


## Development-only precision diagnostic after v5 rejection

V5 paired training was protocol-valid but scientifically rejected: primary sparse
recall54/33/41/1 of64 across1K/2K/4K/8K and84 dense/sparse token-EOS
mismatches across768 paired comparisons. Final remains untouched. Before selecting
a new training change, compare the frozen v4step512 and v5step384 checkpoints on
the first development fact set, all eight questions, at1K and8K. Test reference
FP32, optimized dense/sparse TF32 and folded dense/sparse BF16 (160 diagnostic requests). Record
finite logits, generated tokens/EOS, actual token geometry and mapper scaling
statistics. Timings are descriptive diagnostics, not acceptance benchmarks.

Use immutable diagnostics-v1 source and precision-diagnostic-v1 output on the
original host under h100-campaign.lock after selected-GPU admission. Preserve
all campaign sources, checkpoint bytes, data, controls and acceptance thresholds.
The diagnostic may justify a later recorded candidate; it cannot promote v5 or
access final outcomes.

## Training-only ridge numerical diagnostic

The precision diagnostic is complete and independently validated. On the fixed
eight-question8K subset, the v5 mapper gets3/8 in FP32/TF32 and0/8 in foldedBF16,
versus8/8 forv4 in all variants. Precision amplifies a regression already present
in FP32. The normalized v5 coefficients also exceed the exact ridge norm bound.

Before selecting new hyperparameters, run ridge-diagnostic-v1 on GPU0 under the
same campaign lock. Use the v5 step0 checkpoint and its frozen training captures
only. Choose its worst-coefficient layer deterministically; compare the existing
FP32 Gram/RHS accumulation followed by FP64 solve against chunked FP64 Gram/RHS
and solve, with unchanged regularization0.01. Bind captures and checkpoint hashes,
record the true-system residual, PSD/eigenvalue/condition evidence and coefficient
norm bound. This is a numerical diagnosis, not development/final evaluation or
a serving benchmark. No receiver model or new quality outcomes are needed.

If this confirms numerical error, a later candidate may correct accumulation
precision while retaining the mathematical objective and frozen protocol. Any
new training/development/final run must use a new immutable source/output and
pass all existing gates.

## Conditional fourth training candidate: stable ridge accumulation

If the independently validated training-only ridge diagnostic confirms the
FP32 sufficient-statistic defect and the FP64 repair, run src-v5/campaign-v6.
Keep all five data files, derived swaps, rank64,512 updates, learning rate1e-5,
loss, inference precision, GPU placement, checkpoint selection and all gates
unchanged. Recompute fresh captures and fresh ridge/AdamW. Preserve FP32
normalization and FP32 trainable state; accumulate X.T@X/n and X.T@Y/n in FP64
chunks of8192 rows, add the same ridge0.01 and solve by FP64 Cholesky. Record
all80 layer residuals, finite/positive-definite checks and coefficient bounds
in train/ridge-fit.json, bound by train/DONE.json. This changes numerical
implementation, not the intended regression objective.

Add the previously deployment-bound cross_family_prefill.py hash to the
campaign config as explicit provenance. No other inference source changes
are allowed. CPU preparation and supervisor refuse launch without the pinned
parent rejection and completed independently audited numerical diagnostic.
Final remains forbidden until every frozen development gate passes.

## Current next step: V11 bounded second training pass

V10 completed and independently failed eight of79development gates. Preserve its
validated rawrows, report andPNG/PDFfigures. Finalremainsunused. Follow
dev-next-iteration-analysis-v6.md: freshsrc-v10/campaign-v11 changes only steps
512→1024 fromV10, atunchanged128checkpointcadence andselectionrule. Thisproduces
ninecandidates andtwovisitspertrainingcase; disclose thelargertraining/selectionbudget.
Keep allfrozendata, residual-onlyrank64, LR7.5e-6, FP64ridge, loss, precision,
placement, controls, latencyaccounting andacceptancegates. CPUproofonoriginalhost
bindsallninecheckpoints andprovesstep0+512mapperstateexactlyequalsV10, frozenfields
unchanged, finiteupdatedresiduals anddeterministictwopasscaseorder. No inherited
captures, weights oroptimizer. No finalwithoutfullunchangeddevelopmentacceptance.
Do not extendthisaxisbeyond1024updates iftheendpointfails orselectionremainsearlier.

## V11 pre-evaluation reproducibility failure diagnostic

The completed1,024-update training passed its runtime stage but failed the exact
V10 step512 mapper-state reproduction requirement. Preserve the failed run and
do not evaluate or retroactively weaken that proof. First-update forward metrics
are exact while gradient norm differs, with the same case order, captures, ridge
fit and step0 state. Quantify this discrepancy before deciding on a successor.

Run one CPU-only, original-host diagnostic under h100-campaign.lock using new
reproducibility-diagnostic-src-v1 source and reproducibility-diagnostic-v1 output.
Hash and mmap-compare V10/V11 shared checkpoints0/128/256/384/512; report frozen
field exactness, residual finite/absolute/relative errors and differences relative
to learned updates. Bind unchanged configuration except budget/source provenance,
data/capture hashes, ridge reports, source manifests and first512 ordered events.
No language model, capture tensors, development/final outcomes or GPU runtime are
needed; checkpoint payloads stay in place. This diagnosis confers no acceptance.

The validated CPU diagnosis found exact initial/frozen state but finite residual
drift beginning with the first backward pass. Before any new training or proof
policy, run four fresh-process, first-update diagnostic replicas: two under
historical V10 source/config, two under V11 source/config. Use identical shared
V10 step0 and the first original/counterfactual capture pair. Keep historical
numerical settings, precision, loss, AdamW and clipping unchanged. Hash/compare
raw gradients before clipping, optimizer moments and the single updated mapper
in original-host scratch output; bind input/checkpoint/source/config/runtime
metadata. Run sequentially under the campaign lock after live GPU admission.
No development/final evaluation, full training, deterministic-policy change, or
scientific gate relaxation is authorized by this diagnostic itself. Within-arm
variation distinguishes runtime nondeterminism from a between-version change;
preserve V11 as failed regardless of its outcome.


## V12: prospective evaluation of an inherited training trajectory

The independently validated four-replay diagnostic demonstrates same-source
backward/update nondeterminism under the historical CUDA policy: all pre-update
state and forward losses match, but both same-source pairs have different `up`
gradients and AdamW updates. This supports an adaptive evaluation-only successor.
It does not rehabilitate V11, estimate a randomness distribution, or establish a
causal benefit from the second pass. V11 remains failed and unevaluated.

Freeze `src-v11`/`campaign-v12` before any new development output. Preserve the
V11 config, data, smoke, preparation and nine checkpoint bytes as explicit,
individually hash-bound links on the original host. The unchanged production
selection/development/final evaluator is imported from immutable `src-v10`.
New wrapper source admits only CPU adoption preparation and GPU evaluation;
it never captures, fits ridge, trains or updates an optimizer. Under the shared
lock, a CPU proof establishes exact initial/frozen fields, finite residual
states, all nine hashes and the two-pass training order. Replace the failed
cross-run bit-identity clause with this disclosed lineage policy, without
inventing a numeric tolerance from the observed drift.

Select among all nine checkpoints using the original rule; retain every quality,
control, token/EOS parity and paired latency gate. Count fresh source prefill and
cold metadata and retain native receiver placement. Final remains unused and
forbidden until every development gate passes. Rehash inherited artifacts before
and after GPU stages. Report candidate performance on synthetic recall and
length extrapolation only, without attributing V10/V12 differences to training
budget alone. `adoption-v12-template.json` defines the exact artifact bindings.


## V13: supervisor admission repair before any inherited-candidate evaluation

Preserve successful CPU-only `src-v11/campaign-v12` preparation as superseded;
no V12 development/final ran. Use new `src-v12/campaign-v13` with the same V11
trajectory and prospective adoption policy, adding explicit final-verdict/content
and stale-log/exit admission guards. Re-run the CPU proof in the new output,
then run unchanged src-v10 development and conditional final under the same lock.
See ADOPTION-v12-GUARD-REPAIR.md. This adds no scientific change or outcome-based
tuning and does not alter the failed V11 requirement or any evaluation gate.
