# Current status: COMPLETE — validated results delivered 2026-10-02

comparison-v1 completed at1790974295.99 (2026-10-02 20:51:35 UTC), exit0.
All requested sparse-alignment experiments are handled. Do not rerun or launch
successors. Read RESULTS.md and independent-final-validation.json. The existing
heartbeat is PAUSED after delivering validated results.

# Authorized sparse alignment long-context experiment

New user request: "can you try sparse alignment for long ocntexts, use gpus for
experimentation". Execute a fixed comparison of optimized BF16 dense versus
optimized BF16 sparse alignment, alongside native Qwen. Do not ask again for
routine reversible execution. Keep user updates concise.

Original scaling/speed campaigns are complete; do not rerun them. Their
records remain under results/cross-family-{scale-20261001,speed-20261002}.
New local/remote root: cross-family-sparse-20261002. Read PLAN.md.

Use ubuntu@192.222.52.111 only (2 H10080GB); original checkpoint remains there.
Preserve service68068 and every unrelated GPU job. Strict-known-host SSH needs
sandbox require_escalated. Do not copy the private checkpoint to GH200; the
prior automatic approval rejection still applies. No new packages needed.
Runtime: /home/ubuntu/model-mesh-20260926/runtime/bin/python (torch2.7/HF4.57.3).
Source GPU0 and target GPU1; BF16 base models, BF16 folded mapper. Same pinned
NousResearch Llama3.1-8B mirror and officialQwen3-14B snapshots as original run.
Checkpoint /home/ubuntu/cross-family-scale-20261001/campaign-v2/14b-full/best.pt,
step256 SHAe1d56d4d36e15c9e5b1d7c11dbda4606bc6610747048e00274b04cfad132e0c5.

CPU-only prepare_final_v1.py launched PID423678 at1790969381.1102 on original
host, using previous immutable src-v5 imports and CUDA_VISIBLE_DEVICES empty.
Fresh64factsets×1024/2048/4096/8192=256cases, seed20261002270, excludes all
original train/dev/test/warmup AND previous speed final original/swapped facts.
Inspect prepare-final-v1.log, final-cases.json and final-manifest.json; those
files are created exclusively. Freeze/independently check before any GPU result.

Implementation agent scale_runtime owns new cross_family_sparse_experiment.py,
its tests, and minimal optimized_sparse_bf16 config registration. Root owns
preparedata, supervisor, deployment and final evidence integration. Independent
agent mesh_history provides review. Its initial validator prototype is not
sufficient for final certification; root must harden against actual runner.
No GPU experiment has launched yet. Prior heartbeat remains paused until the
new run is ready; resume with the new scope after safe launch if long running.

Required proof: same fixedcheckpoint/config for quality and paired cold-source
first-logit latency; all64freshfacts at eachlength,3balancednative/dense/sparse
repetitions; six sparse controls; raw rows streamed; separate dev numerical/
instrumented diagnostics and timing; exact output/EOS dev gate beforefinal.
No final-driven tuning; fail-stop and new source/output on reversible repairs.
Report synthetic recall and >1K extrapolation limitations. Pause follow-up only
after completed/raw-validated results are delivered. Preserve all existing work.

CPU preparation completed at1790969440.1451; inputs retrieved and independently
validated (independent-manifest-validation.json). Fresh final has256cases,
64basefacts×4lengths and128original/swapped identities, disjoint from680historic
identities. FrozenSHA80ce0f6860030c9c8550485086e466bcbf264e264c16aad3237309fb86ccd7b1.
Supervisor sourceprepared as supervise_v1.py, with shared prior h100.lock,
input/sourcehashguards and GPUadmission. Not launched until runner/testsready.

GPU comparison-v1 LAUNCHED: supervisor424420, worker424425,
start1790972981.4039 (H100host192.222.52.111). Active source src-v1,
output comparison-v1, supervisor-v1-status.json/log, comparison-v1.log,
comparison-v1/progress.json. Shared prior h100.lockheld. Admissionfree40435/
62599MiB, no unexpectedGPUprocesses; service68068 preserved.
Deploy-v1 contains40files; SHA43de70f3983d1b0f0be238e0a97a728a83513a6191920950924b8bcf5178354b.
DeploymentmanifestSHAa5cc778312719b075ff7a09a087e0cde062777d2f76960fb33ce9ff22bfcf7b5.
Dependencies reused byte-for-byte from archivedspeeddeploy-v5; onlyoptimized
config/tests +newrunner/tests changed. Localfocused18tests passed; agent76
adjacentpassed/1CUDA-onlyskip; pyright0/ruffclean. Remote pytestnotinstalled;
no packagesadded. RemoteCPUimports/configassertions/entrypoint passed on
actualtorch2.7/HF4.57.3. Model loadcompleted, 8Kpreflight started.

Root owns independent validate_final.py and must finish fixturechecks/rawaudit
before certifyingresults. EOS is intentionally omittedfrom generated_ids;
nonterminatednegativecontrols arevalidobservations. Six controls runonce/case,
core3arms×3reps. Source_tokens=0 for native/no-contextarms. split_native trace
starts withprefix thenquestion. Validator requiresDONE, input/deploy/checkpoint
hashes, complete orderedrows, frozenmetadata, correctanswers+EOS, tracegeometry,
summaryreconciliation, controlgates, per-lengthcase-cluster pairedlatencyCIs.
No final-based tuning/selection. Outputnegativefindingswithoutchangingthresholds.

Milestone at2026-10-02T20:33Z: 8KpreflightPASSED finite+exactanswer/EOS.
All64expandeddevelopmentcases×3reps dense/sparse generatedtoken+EOSexact;
finalstage started,5/256cases then. 8Kdiagnostic inverseRoPE+pooling186.78ms
 dense vs29.31ms sparse; these are instrumented singlecase diagnostics, NOT
finalpairedlatency. 8Kalignedfeaturesmaxdiff1.9e-6,cachemaxdiff0.125,
firstlogitsmaxdiff0.25 (BF16roundingpropagation); actualdevanswersidentical.
Memoryfitpassed: botharms processpeak~29.1GBGPU0/36.3GBGPU1, identicalbaseline
liveallocationsafterrequest; do notclaim wholepipelinepeakmemoryimprovement.
Follow-up IDfinish-llama-to-qwen-scaling-runs reactivated with new sparse-only
scope and same10mininterval; pauseaftervalidatedfinalresultdelivery.
Independentvalidatorfixturetests6passed; partialdev117rawrowsvalidated; final
fullauditpending. Run:
 research/kv-transfer/.venv/bin/python results/cross-family-sparse-20261002/validate_final.py results/cross-family-sparse-20261002/remote-evidence/comparison-v1 --output results/cross-family-sparse-20261002/independent-final-validation.json
Fetch complete comparison-v1 (JSON/JSONL only; no checkpoints) and supervisor
status/exitjson first. Validator stdoutconcise; fullmetricsinoutput. If audit
finds validatorsemanticbug, inspectsource/rawevidenceandfixtheauditor/testit;
do notsilentlyrerun the GPUexperiment orrelax frozenqualitythresholds.
Qualityacceptancefalsemay bevalidnegativeexperiment, distinctfrombadauditdata.


FINAL AUDIT / RESULT (2026-10-02): complete evidence retrieved under
remote-evidence/comparison-v1, with supervisor-v1-status.json andexitrecord
onelevelup. Independent rawdata/metadata/hash validation PASSED and frozen
quality/controlacceptance PASSED. Final3840rows =2304core +1536controls;
development576rows. Additional read-only peer recomputation matched rawhash,
coverage, exactoutputs, controls, per-length quality and paired savings.
RawfinalSHA2efe1262da7f83d0cf80c85c55495edd05c8d7bf83910d9876e8fd35828d3ad8.
Dense/sparse exactgeneratedtokens+EOS768/768pairedobservations. Quality:
Native256/256; dense=sparse248/256 (96.875%); 1K62/64,2K63/64,4K62/64,8K61/64.
Wrongsource/wrongnative counterfactual256/256; native/splitnativeexact256/256;
sourcezero/targetzero0correct, no-context28/256correct. All6controlgatespass.
Native/dense/sparse medianfirstlogitms:
1K66.146/84.529/82.416, 2K122.037/130.836/121.235,
4K243.690/249.158/207.283, 8K517.595/573.426/411.651.
Paired sparse%timesavedvsnative: -24.6441,+0.6485,+14.9348,+20.4570.
Vs dense:+2.4434,+7.2230,+16.8736,+28.2456. 64basefactsreused4lengths,
3balancedreps/case; freshsourceprefill+coldmetadata included. 2H100transfer,
1H100native receiver; syntheticrecallonly; >1Kistraininglengthextrapolation.
Results.md, PNG/PDF researchfigure created; PNGvisuallycheckedaftercorrecting
labelcrowding. Plot requires headlessAgg backend; reproduciblecommand:
 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/kv-sparse-mplconfig XDG_CACHE_HOME=/tmp/kv-sparse-xdg-cache research/kv-transfer/.venv/bin/python results/cross-family-sparse-20261002/plot_results.py
Initial nativeMacplotlibbackendabortwaslocalplottingonly; GPUexperiment
andresultsunaffected. No GPUretry, nofinaltuning, nounrelatedjobsstopped.

Final GPUcheck: only preservedservice68068remains (40636MiBGPU0/18472MiBGPU1). Ourworker andsupervisorcompleted; no activeexperimentallocationsremain. AutomationPAUSEDconfirmedbytool.
