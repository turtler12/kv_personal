# Additional model images — execution state

User request: package the previously successful additional prefill models as
Docker images suitable for a Baseten engineering handoff, benchmark them, and
verify operation. Work is active; do not call this complete merely because the
images build.

## Scope

1. Llama3.1-8B → Qwen3-14B mapped KV, accepted mapper
   e1d56d4d36e15c9e5b1d7c11dbda4606bc6610747048e00274b04cfad132e0c5.
2. Llama3.1-8B → Qwen2.5-72B mapped KV, expanded-facts step512 mapper
   6862f4c1a5b83dfe325a73ba066155d4b8ba02c0af4d4667dcfe47124f03cad2.
3. Llama3.1-8B-guided Llama3.3-70B NF4 sparse context, a separate complete runtime.

Code is under demos/onetriangle-transfer/provider and sparse_context.
Saved plan: docs/onetriangle-model-images-plan-20261010.md.

## Verified

- Shared profile-aware exchange, cross-tokenizer source-only worker, Qwen2/Qwen3
  receiver, rank-local CUDA IPC for TP2/4, model-specific image defaults, Docker
  compose references and a Baseten single-server template are implemented.
- Local provider: 50 tests pass, 8 decoder-only tests skip locally. Seven local
  socket tests pass when granted loopback access. Sparse runtime has its own
  agent-managed CPU tests.
- 72B initial GPU run: qwen72b-ipc-v1, on 209.20.157.40 GPUs0–2, one source and
  TP2 decoder. Peer-access matrix all true; eight real vLLM connector tests pass.
  All 72 measured requests + two warmups return correct synthetic answers, all
  stop normally. Four factsets × three lengths × three repetitions × two modes.
- Initial median full HTTP ms native/mapped: 512=126.46/165.88,
  2048=332.77/238.44, 7500=1054.46/581.45. Long-context ratio1.81×; short is slower.
  These are serial synthetic endpoint results, not general quality or savings.
- Initial evidence retrieved as qwen72b-ipc-v1, with independent-audit.json.
- Four final mapped image IDs in model-images-final.json; stored only on209,
  not published to a registry. Model weights/checkpoints are not inside images.

## Live/remaining

- Final72 tagged-image validation active through exec session13829, remote
  /home/ubuntu/onetriangle-model-images-20261010/mapped-v2/qwen72b-final-v1.
  Includes new rank1-only nonfinite cache and replay checks after benchmark.
  Its wrapper automatically restores the original endpoint and records
  mapped-v2/restore-final-v1.json. Inspect logs and failures; do not assume pass.
- Original endpoint was initially restored incorrectly without mapper env;
  repaired and verified ready via server-model-images-restore-v2. The current
  final validation wrapper preserves that mapper environment. Final restoration
  must be checked again. Original server is port8780, Qwen8→32; GPUs0–2 only.
- Agent /root/llama_sparse_container builds the sparse image on209 and prepares
  public70B model assets; no GPU use authorized to that agent until parent
  explicitly hands over a freed window. It added --trust-provider-ingress with
  default-deny direct-listener behavior. Root owns sparse_context/baseten files;
  avoid conflicting edits.
- Agent /root/endpoint_architecture_review is inspecting vLLM TP failure
  aggregation. Agent /root/baseten_model_packaging completed official-doc lookup.
- 14B CPU-only public tokenizer download/preparation runs via exec35186 on209;
  remote output /home/ubuntu/onetriangle-model-images-20261010/qwen14b-cpu.

## Authorization blockers

- Accepted14 mapper last known only on protected192.222.52.111. Do not access
  that host pending the structured question asking permission for checkpoint-only
  copy to68.209.74.213. No alternate private checkpoint copy found.
- A private source bundle upload to68.209.74.213 was rejected by automatic
  approval review. User was asked to explicitly approve the917KB bundle and
  subsequent endpoint fixes there. No retry or bypass was made. Read-only68
  checks and a public vLLM base-image pull succeeded earlier; both GPUs idle.
- Private source/fixes to209.20.157.40 are explicitly approved earlier in thread.
  Agent is using that independently approved host as the alternative for70B.
- Never touch unrelated209 GPUs3–7. GPU3 PID3208482 is dense-latent work;
  GPUs4–6 PID2509666, GPU7 PID2518292. Use /tmp/onetriangle-gpu-N.lock leases,
  idle admission and the campaign lock where applicable.

## Provider boundary

No live Baseten endpoint, registry publication, confirmed external-KV receiver
contract, customer-quality gate or cost reduction. Baseten issue37274 remains
the prior inquiry. Do not contact provider, buy capacity or deploy as a side
effect. The two-image CUDA IPC topology is not documented as available in
Baseten-managed deployments. Llama sparse is a complete custom-server template;
its deployment still requires image registry access, model mounts and capacity.

Finish fresh GPU validations or report the specific blockers honestly; retrieve
raw evidence, write FINAL.md/STATUS.md, package source/runbooks and preserve all
unrelated working-tree edits. Current user has not requested a new commit/push.

## Update after final72 validation

Final72 tagged-image run qwen72b-final-v1 PASSED:74HTTPqualityrequests, allcorrect,
allmeasuredanswersfinishstop. Medians native/mapped:512=126.16/172.00ms,
2048=332.91/242.16ms,7500=1058.08/581.14ms (1.82x). Rank1-onlynonfiniteand
replayrequestsHTTP500;health200andnextnative200,bothranksreleased.
Evidence retrieved and independently audited. Originalendpointrestoredready
via server-model-images-final-restore-v1, PID3376030. Modelenv savedin remote
mapped-v2/restore-model-config.json.

14BpublictokenizerCPUpreparation completed; evidenceqwen14b-cpu/prepared.
70Bimagebuiltand10actualcontainerCPUtestspassed,public70weights132Gdownloaded
on209. Agent's attemptedstopfor70wasrejectedbyautoreviewcitingearlierreport-only
heartbeat. Noactionoccurred. RootfreshcheckprovedPID3376030matchesoursaved
commandandbindsonly127.0.0.1:8780. RootaskedagenttopreparecompleteGPUtest+restore
scriptforoneadditionalapprovalreviewwithcurrenttaskscopeandnewread-onlyproof.
DoNOTretrythedeniedactionwithoutthisaddedreviewcontextoruserapproval.
AgentalsofixingphaseGPUtimerstosyncbothdevicesbeforefinal70benchmark.

## Llama70 execution window approved and started

The additional review accepted the concrete runner after fresh proof that PID3376030
is our loopback-only development endpoint, under the current user build-and-benchmark
request. SSH session81513 runs sparse-build-v1/run_gpu_validation_209.sh (SHA
da80be26b4fab706676307be30d3f228cbd5273decb27bac536ece7fcd26c09d). Final Llama
image88114e31caadab09635fd4ee84c4cd277234f07cccda5e94e39fb24993ff1c59
has14 actual-container CPU tests passing. The runner temporarily stopped the
original endpoint, leases GPUs0–2, exposes only0–1 to its container, and restores
the original mapper environment and command in an EXIT trap. Read the completed
run and restored-health.json before claiming either benchmark pass or restoration.
This supersedes the earlier Llama70 approval blocker; the14B mapper remains blocked.

## First Llama70 GPU startup failure and recovery

The approved v1 runner failed before readiness because Triton/bitsandbytes
required a C compiler absent from the image. Evidence is preserved locally in
llama70b/gpu-validation-v1. The EXIT trap restored the original endpoint and
verified ready. Current PID3382883, receipt server-llama70-restore-v1/launched.json.
Agent llama_sparse_container owns the Docker compiler/header fix and CPU rebuild;
root owns run_gpu_validation_209_v2.sh with new evidence/restore paths and currentPID.
The v2 image ID must be updated from the agent before executing. No fresh70B
latency or answer-quality result exists yet.

## Corrected Llama70 v2 runner active

Compiler/Python-header dependency added in a separate cached Docker layer.
Image1e0007e6fc39f8557f307b67111b47a88ad29dc2ad4fd92e6647f75c1842d7b3
passes14 containerCPU tests plus cc/Python.h compile and CUDA shared-library
load checks. The optionalCPU bitsandbytes backend warning is not aCUDA dependency
failure. GPU rerun v2 was approved and runs via SSH session49927; remote
sparse-build-v1/gpu-validation-v2, runner SHA
c8238cea2f6618896560527eafe3ca483113e077c08673e570917496d8ba88fd.
It will restore server-llama70-restore-v2 on exit. Check benchmark evidence and
restored-health before reporting success.

## Llama70 v2 passed; final export needs image tag reconciliation

36/36 measured +12/12 warmups correct, all finishstop, no truncation. At3913–3915
tokens native2389.66ms vsoptimized1617.33ms (1.48x); at15613–15615 tokens
native9560.76ms vsoptimized4256.91ms (2.25x). Raw evidence retrieved and audited.
Original endpoint restoredready, PID3391547, server-llama70-restore-v2 receipt.
SSH49927 exited0. No GPU test currently running.

Source-only handoff archive built and217 file hashes verified against current
files; archiveSHA82b0a44c52fafd1091c4803dfe7dfa2575096d083fa210da7dbb9ed79c54537f.
Export_images.py uploaded with image-manifest.json to209 task root. Export
SSH75479 exited1 BEFORE creating handoff directory because Llama tag drifted
from tested1e0007... to ac377675.... Agent confirmed an earlier interrupted SSH
build continued in BuildKit and completed late, replacing the tag. Actual
v2/container-inspect.json proves the successful test ran image1e0007... . That
image manifest is no longer accessible locally after container cleanup.
Agent now owns ONE cached rebuild of current separate-layer Dockerfile to NEW
unique tag onetriangle-llama-sparse-context:20261010-recovered, comparing complete
RootFS.Layers/Config/OS/architecture against v2/image-inspect.json. No GPU jobs
or retagging authorized to agent. If exact recovery or byte-identical runtime
proof fails, root will rerun final recovered image on GPUs0–1 with the same
stop/test/restore safeguards and new PID/paths. Do not export ac377675 as tested.
Then export fiveimages+accepted72mapper privately on209, retrieve manifest,
writeFINAL/STATUS and finaluserreport.14B still blocked on protectedcheckpoint.

## Recovery verified; final private export active

Recovered imagee35eb95b64c633ff4846df2a040e997bfdf501a64fc80ce8230fcd16583551c6
has EXACT same complete16-layerRootFS andConfig/platform as tested1e0007. Root
independently verified JSON equality. Oldac377 tag preserved as discarded-combined-layer;
canonical20261010 now points toe35. Image manifest records both tested/archiveIDs
and evidence. No GPU rerun needed for identical runtime content.

Finalprivateimageexport SSHsession9645 active: export_images.py writes
/home/ubuntu/onetriangle-model-images-20261010/handoff/onetriangle-model-images-20261010.tar
plus accepted72mapper (2,814,780,726bytes). It verifies allimageIDs/checksum before
export; directory private0700/files0600. Lastprogress4.6G.tar.partial. Finish
export, retrieveexport-manifest.json, verify archive containsallfiveexpectedtags
andconfig/layer identities, uploadsourcekit tosameprivatehandoff, appendartifact
locationstoFINAL.md andwriteSTATUS.md. FINAL.md already containsverifiedGPU results
and blockers; imagearchiveparagraph stilltoadd. Final sourcekit hashes match
currentfiles. No activeGPUjob; originalendpointready.14Bpermissionpending.

## Final delivery state

Private image export and accepted72 mapper copy completed successfully; SSH9645
exited0. Archiveverification SSH32463 exited0; allfive archiveentries have complete
runtimeConfig, RootFSlayers and platform equal to intendedimages. Export manifest
andarchiveverification retrieved locally. Sourcekit isalso inprivatehandoff.
FINAL.md and STATUS.md now link allartifacts, benchmarks and remainingblockers.
No active GPU benchmark, build or image export remains. Originalendpointready
was independentlyverified afterlastGPUwindow. No Baseten deployment/publication.
Only pending requestedGPUwork is14B, awaitingacceptedcheckpointaccess permission.
