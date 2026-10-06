# Current status: COMPLETE; results independently validated; follow-up PAUSED

Authoritative closeout: comparison-v2 completed successfully at
2026-10-03 02:09:51 UTC, exit 0. Final artifacts and research figures are local;
see RESULTS.md. Validation passed, but the frozen quality acceptance failed at
2K and 4K. This is a valid negative quality result, not a runtime failure to
repair. Do not rerun, retrain, or tune on these final outcomes. Earlier entries
below are historical. No further GPU experiment is queued.

User authorized larger cross-model KV-transfer GPU scaling experiments on
2026-10-02. Start with Llama3.1-8B → Qwen3-32B, extending the successful14B
BF16/sparse alignment implementation. An optional user question about a still
larger model pair was sent; no answer yet. Do not assume permission to stop
services or current experiments. Read PLAN.md.

Current scope isolates model-size scaling using the existing trained32B mapper.
No learned-layer-mixture/logit-loss/new-data training has been done in this turn.
Prior14B sparse, original14B/32B, and speed studies are COMPLETE; do not rerun.

## Resources

Host ubuntu@192.222.52.111, runtime
/home/ubuntu/model-mesh-20260926/runtime/bin/python (torch2.7/HF4.57.3).
New remote root /home/ubuntu/cross-family-sparse-scale32-20261002.
Strict known-host SSH requires sandbox require_escalated.
The original private32B checkpoint stays on this host. Prior transfer rejection
still applies: do not copy it to GH200 or any other host.

GPU0 free40435MiB; GPU1 free32637MiB during inspection. Protected Ultravox68068
uses40636/18472MiB. Unrelated OLMo source capture430923/monitor430922 occupies
~30GiB GPU1 and MUST be preserved. The eight-H100 host and other two-H100 host
are occupied by services/experiments. GH200 free~52707MiB, insufficient for this
unquantized32B target+source; no job started there.

Share BOTH existing locks, without replacing/unlinking:
- /home/ubuntu/cross-family-speed-20261002/h100.lock
- /home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock
  identity device64769/inode30718008.
Supervisor acquires both nonblocking, releases partial locks, checks no GPU
compute PID except68068 and free GPU0>=39GiB/GPU1>=60GiB; waits up to24h.
Child inherits both locks. Never launch a duplicate or stop another job.

## Fixed model/data/source

Selected step512 checkpoint:
/home/ubuntu/cross-family-scale-20261001/campaign-32b-recovery-v1/32b-full-expandable-l6/best.pt
SHA b54d4d31709c269c5e4c6b2c03ff05a6acbf4cadf50b3c7bbb84311dcaf65174.
Source revisiond10aef7999a2b5ba950ab3974312feeedbfe0b77;
Qwen3-32B revision9216db5781bf21249d130ec9da846c4624c16137.
Source+mapperGPU0; receiver embeddings/first6layersGPU0, remaining58/norm/headGPU1.
BF16 models/SDPA, foldedBF16 mapper, expandable_segments:True, no offload.

Final256cases =64freshfacts×1K/2K/4K/8K; seed20261002320.
Final SHA64738fda41937e4da531f4a1c16e27027fe3ea6fb56f4a289fd35cf0177a8136.
Independent manifest audit passed all876 historical original/swapped identity
exclusions across14B/32B train/dev/test/warmup and prior speed/sparse finals.
Data frozen onCPU on originalhost, retrieved; no GPU outcome used.

Immutable src-v1 deployed (40files). BundleSHA
385ab18fcc7a7b07d340dd4921a87697781b83b70ca71ef764f20ceaed43c47a.
BindingsSHA225e91959d46cd06d604a923d81b8ac4b7004654a3f59084f2124fda3f7518ca
is hardcoded in supervisor; hashes rechecked after admission before launch.
No inference math change: only model/placement configuration and validation.
All dependencies copied byte-identically from completed14B sparse archive.
Local35 driver/pipeline tests pass,6 independent-validator tests pass,
Ruff/Pyright pass; dual-lock regression checks pass.

Known8K memory risk: cache builder batches all58 GPU1 target layers;
FP32 block3.625GiB and1.8125GiB rotation temporaries may exceed freeheadroom.
8K development preflight runs before final. If OOM occurs, preserve FAILED and
source/output. Repair with bounded cache construction in a NEW immutable
version/output, samecheckpoint, data, placement and precision; validate numerical
and behavioral parity before final. Do not reduce lengths or tune on finals.

## Completion

Compare fixed native/dense/sparse,3balancedrepetitions percase,6controls;
64expanded devquestions. Samecheckpoint/config for quality+firstlogit timing,
count freshsourceprefill+coldmetadata. Keep profiletimings separate.
Independent auditor: validate_final.py,6tests pass. It binds32B step512,
placement6, allfrozeninputs/deployhashes, completeorderedrows, exactoutputs/EOS,
controlgates and pairedlatency. Quality gate may validly fail (original32B did).
Retrieve only JSON/JSONL/log metadata, not checkpoint/capturetensors.
Generate clear research quality/latency plots and report syntheticrecall and
>1K extrapolation limitations. Native32 andtransfer both span2H100 in this
placement; do not claim direct timingcomparison with separatelyrun14B.

No GPU worker/supervisor launched as of this record. Update after serverCPU
preflight and finalreview, then queue one supervisor and reactivate existing
finish-llama-to-qwen-scaling-runs heartbeat for this new scope. Pause only after
validated results delivered or an explicit userstop. Preserve optional larger
pair preference if the user replies.

## Verified launch (2026-10-03 01:26 UTC)

Server CPU preflight PASSED:40source hashes, frozen checkpoint/step512,
32/64layers,2048/2048width,6-layer placement,256frozen cases, CUDAuninitialized.
Independent peer reviewed actualremoteproof and supervisor/validator; no blocker.

Supervisor440839 launched at1790990778.967; comparison-v1 child440846 started
at1790990784.668. Both existinglocks acquired; prior capture430923 exited
naturally. Admission had no unexpectedGPU PID and40435/62599MiBfree.
Ultravox68068 preserved. Read supervisor-v1-status.json, comparison-v1.log,
comparison-v1/progress.json and DONE/FAILED; do notduplicate.

Existing follow-up updated to ACTIVE for this32B scope with10minute interval
and quiet-unless-meaningful behavior. No largerpair beyond32B launched; optional
user preference pending. New architecture/loss training not part of this fixed
size-scaling comparison. Finalquality/timing not yet available.

Plot/report generators prepared (32B labels and two-GPU native placement); run only after independent-final-validation passes. Inspect plot footer for accurate hardware labels before rendering.

## v1 memory failure and required successor

comparison-v1 FAILED at1790990905.336 during8K development preflight. GPU0
FoldedCacheTranslator.features torch.cat requested8.01GiB with6.66GiBfree;
process32.82GiB inclnonPyTorch, protected68068 still39.68GiB. Nofinal outcomes.
Supervisor440839 exitedfailed; child440846 exits1. Preserve allv1artifacts.
Root retrieved FAILED/config/progress/exit. REPAIR-v2.md freezes eight-layer
chunking in both foldedmapper andbatchedcachebuilder, retaining checkpoint,
dtypes, placement andalloutputs. Nativebaseline unchanged. Agent scale32_driver
implements opt-inchunk8 andtests; root ownsnewimmutablebundle/supervisor/auditor.
No v2GPUrun launched yet. Follow-up remainsACTIVE; readlatestrecordbeforeacting.

## Authoritative v2 successor launched

Chunk8 repair complete, fixed source src-v2 / output comparison-v2. Mapper
chunks before gather/concat and preallocates one fullBF16 output; cachebuilder
chunks within eachdevicegroup and reusesoneRoPE cos/sin perdevice. Dense/sparse
variants optimized_bf16_chunk8 / optimized_sparse_bf16_chunk8, onlyalignment
differs.8GiB avoidableFP32featuretemporary becomes1GiB;58-layerFP32cacheblock
3.625GiB becomes0.5GiB. All64 outputlayers retained, sameweights/dtypes.

53 implementationtests passed,1twoGPU-onlyskip;Ruff/Pyrightclean. Parent reviewed
math/order/memorybound; independentpeer approved v2supervisor+auditorbinding.
Auditor12tests pass inclwrongplacement/chunk/checkpoint/configdifferences.
V2 remoteCPUproof PASS40sourcehashes, step512/32Bgeometry/placement6/chunk8,
256frozencases, CUDAuninitialized. No newlibraryinstalled.
BundleSHAd0da1fdf58bddcfb3cb664221b2aae127579a59f04f3772d5b16ca1818e5f9cf
ManifestSHA7f7f6218672a61a8a7a7d113c15409e04f314aaba0e769f9540962fc4d4d271f
BindingsSHAca4f12ef0cf9599b4a3e3cd730957ce86f8b742b3472bb23e74880d8940d5c9b
SupervisorSHA208ea2dfee8768ae33dda15100af064e8aaae3568f6d7d76ed64646b3a9c7036

Supervisor441782 launched at1790991172.435. Inspectsupervisor-v2-status.json,
comparison-v2.log, comparison-v2/progress.json andDONE/FAILED. It checks pinned
v1failure/exit1, bothlocks, service-onlyadmission andallinputsagainafterwait.
Do notduplicate, relaunchv1, orchangefinaldata. Follow-upACTIVEalreadycovers
explicitlyrecordedsuccessors. Need actual8KGPUpreflight/dev/finalevidence.

Authoritative auditor validate_final.py nowbindsv2deployment+chunk8 andalso
originalmodelconfig fingerprints. validate_final_v1.py preserved. Plot/report
generators prepared;write_results.py nowlinkscomparison-v2 anddescribeschunk8.
AfterDONEretrieveJSON/JSONLmetadata andrun:
 research/kv-transfer/.venv/bin/python results/cross-family-sparse-scale32-20261002/validate_final.py results/cross-family-sparse-scale32-20261002/remote-evidence/comparison-v2 --output results/cross-family-sparse-scale32-20261002/independent-final-validation.json
Thenwrite_results.py andplot_results.py; renderinspectfiguresbeforereporting.
Qualitygatefailureisvalidnegative, do nottuneonfinal.8K failure mayneedanother
reviewedmemoryrepair;keep source/outputversionsimmutable.

V2 admitted at1790991176.321, worker441787, no unexpectedGPU PIDs,40435/62599MiBfree. Bothlocksheld and68068preserved. Do not start another attempt while441787 runs.

## v2 actual GPU preflight PASSED

Observed at1790991266: comparison-v2 development17/64cases, worker441787 active,
noFAILED.8K native/dense/sparse allfinite andcorrect, dense/sparse generated
tokens[1151] andEOSexact. PeakPyTorchallocated dense/sparse35,524,207,104bytes
onGPU0 and62,222,777,344bytes onGPU1; bothreturnto28,001,591,808 and
58,150,825,984 livebytes afterrequest. Chunking fixed the observed8Kmemoryfail.
Preflight/configretrieved underremote-evidence/comparison-v2. Singlecase
diagnosticlatencies areNOTfinalpairedperformanceevidence; do notpublishas
speedup. Full64devcases then256freshfinal withallcontrols remainrequired.
Usernotified experimentrunning and8Kcheckpassed; results/plotswillfollowwhen
rawdataindependentlyvalidated. Follow-upACTIVE; preservecurrentrun.

## Heartbeat2026-10-03 01:45UTC

comparison-v2 remainshealthy: supervisor441782/worker441787 active;
fresh_final101/256 at1790991927.505; noDONE/noFAILED. Onlyour441787 and
protected68068 useGPUs. No duplicate, intervention or final-scoreinspection.
Completeddevelopment retrievedand independentlyaudited:576rows/64cases,
192/192dense/sparsegeneratedtokens+EOSexact, completeorderedpairing, finite
logits, originaldevelopmentidentities andreportedsummaryreconciliationPASS.
Proof:remote-evidence/comparison-v2/development/independent-development-validation.json.
Fullfinal stillpending; keepfollow-upACTIVE andquiet untilmeaningfulcompletion.

## Heartbeat2026-10-03 01:56UTC

comparison-v2 fresh_final195/256 at1790992577.640; supervisor441782 and
worker441787 remainactive, noDONE/noFAILED. GPUcompute PIDs exactly441787
andprotected68068. No finaloutcomes inspected, nointerventionornewjob.
Completeddevelopmentalreadyvalidated; awaitDONEbeforeretrievingfinalrows.
Follow-upremainsACTIVE, no usernotificationforunchangedhealthyprogress.

## Final completion and delivery (2026-10-03)

Retrieved all final JSON/JSONL metadata and raw rows; 14 remote file sizes and
SHA256 hashes match their local copies. The private checkpoint stayed on its
original host. DONE and exit 0 are recorded; no v2 FAILED artifact exists.
The failed v1 source/output and successful immutable v2 source/output remain
preserved. No checkpoint, precision, placement, or frozen evaluation change.

Independent audit passed 3,840 final rows and 576 development rows, including
complete pairing/order, exact tokens/EOS, controls, hashes, exclusions, placement,
and raw-summary reconciliation. A separate raw-row calculation reproduced the
quality and paired latency results. Evidence: independent-final-validation.json,
independent-secondary-check.json, and remote-evidence/remote-final-receipt.json.
Final raw-row SHA256:
1eb4c7efe2ceab6ba49cc67a8e13c0a71ff82620c4f41a2c0025020d5f9fc13c.

Native quality is 64/64 at every length. Dense and sparse quality is 64/64,
59/64, 60/64, and 61/64 at 1K/2K/4K/8K respectively. Dense/sparse generated
tokens and EOS match in all 768 paired trials. All six control gates pass;
the allowed five-percentage-point sparse/native quality gap fails at 2K and 4K.
Overall transfer quality is 244/256, but overall aggregation does not override
the failed per-length quality criterion.

Median native/dense/sparse first-logit latency in ms:
- 1K: 146.90 / 129.45 / 127.29; paired sparse/native savings 13.34%.
- 2K: 278.37 / 177.91 / 167.82; paired sparse/native savings 39.72%.
- 4K: 550.81 / 299.78 / 257.52; paired sparse/native savings 53.26%.
- 8K: 1216.53 / 633.06 / 471.05; paired sparse/native savings 61.26%.

Fresh source prefill and cold metadata are counted. Quality and timing use the
same frozen step-512 checkpoint/configuration. These are synthetic box-color
recall results; training was through 1K and 2K–8K is length extrapolation.
They do not establish general-language quality or generation throughput.

RESULTS.md and both sparse-alignment-quality and sparse-alignment-results
PNG/PDF figures were generated from the independently audited metrics and
visually checked. Final process inspection confirms supervisor 441782 and
worker 441787 exited; only protected service 68068 uses either GPU, with its
40,636/18,472 MiB allocation preserved. No other job was stopped.

The existing finish-llama-to-qwen-scaling-runs heartbeat was updated through the
app tool to PAUSED, preserving its prompt, name, schedule and target task.
Deliver the local results and graphs in this task. Any still larger pair needs
a new concrete selection; no additional pair was launched from the unanswered
optional preference question.
