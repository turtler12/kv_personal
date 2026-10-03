# Four-model communication: current continuation

The user requests autonomous research until four different model families communicate through cache/latent channels with preserved quality, including latency optimization. **The task remains incomplete: 0 of 48 paths are qualified** (12 direct, 24 two-hop, 12 round-trip). Transport, native-cache references, smoke tests and training loss are not quality certification. Preserve all failed evidence and frozen gates.

**Latest state (September 29, user approval after 23:27 UTC status):** the user replied "i approve everything" directly to the pending 3.99 GB private-derived tensor upload and queued experiments. The exact payload is now authorized and uploading to GH200 in exec session 21352. Do not request that approval again or start a duplicate transfer. Next: finish upload, verify archive/member hashes, stage inputs, complete remote preflight and independent launch review, then run the prepared 64-update pilot. No GPU training or new quality result yet; 0/48 paths remain qualified.

## Explicit authorization

The user explicitly approved uploading this task's experiment code, configuration and evaluation files to `ubuntu@192.222.58.253` and `ubuntu@192.222.52.111`, under `/home/ubuntu/model-mesh-20260926/`, and executing the experiments. This supersedes every historical pending-upload restriction. The exact statement is in `user-upload-authorization-20260928.json`; the heartbeat prompt was updated. **Do not ask for this approval again.** Both verified archives were uploaded and checked on both hosts. Existing services must remain intact: GH200 PID25085 and H100 PID68068.

## Local MPS compatibility benchmark: completed and independently accepted

The compatibility benchmark finished all10,240rows with exit0. PIDs4878/4879/4880 are verified absent; the local GPU lane is released. Independent review `../cache-alignment-optimization-20260928/compat-dense-benchmark-v1/independent-review-mps-v1.json` SHAf4a45b1ff1846fd37a2e378dad4997fbc0b6dfddff2c53e95ead2cf2e7ec9b03 verifies all87unchangedbindings, all10,240savedlogithashes, all8,192optimizedcomparisons (maxabs0/KL0), exactoutputs/traces/history, sourcezero/targetzero andmatrixstorageguards. `experiment-release-mps-v1.json` releases the completed local lane. Keep its persistent .mps-benchmark.lock inode; neverunlink.

Sparse overlap construction plus original denseGEMM and overlappingCPUpreparation passed pairedmedianlatency ratios0.9227494/0.9423271/0.7809061 at256/512/1024 (n16each; frozenratio<0.95). Quadraticdensematrixmemoryremains. This preserves existing TinyLlama->Qwenaccuracy: short187/192versusnative192/192; long11/16versusnative16/16 at256/512/1024. It does not qualify longcontext or anymeshroute. Figure `../cache-alignment-optimization-20260928/compat-dense-benchmark-v1/optimization-results-v1.png` derives the accepted results.

## GH200 CUDA diagnostic: completed and independently validated

Remote root: `/home/ubuntu/model-mesh-20260926/research-evidence-v2-6ed321c2/cuda-native-parity-plan-v1/`. Local folder: `cuda-native-parity-plan-v1/`. Successful output `cuda-v4` completed24forwards/768layertraces/16saved-logitfiles/56vocabularyvectors with exit0 in42.926seconds. PID241924 and supervisor241923 exited; the preserved service25085 remains the only GPU process. All output, launch/exit and logs have been retrieved locally.

The frozen current scientific code is `runner-v3.py` SHA3d2a0c7a2bf9feb3681933a382386edb9a7427951b1eda63c7f7a6743e6e22d7; protocol `protocol-v3.json` SHAf7b3d5c859d4b33b834f3a0af2e5ecf1827cbb4f50df82864854567b223008e2, internal532926b8e3b29b0b533045687ecab98457aef20df955c78e2d8af6bdbaad44cf. `implementation-review-v3.json` SHA7de08342f1f79327cd00bdae61080fe612b05f75f1be08987b6055e01b819d5e independently verifies22CPUtests, Ruff, Pyright, CLI validation and unchanged numerical code/schedule/gates. Launch review `launch-review-v4.json` SHA256bf2929dd831e46d049c713d17c851bf3bf8fe5add8531a2ac77656b0a377b. Raw result SHA1563459ad9e25738a0922d89cb17fdd5c91c5926def6e41aca6696b5de77cb88.

This diagnostic uses ONE post-selected failing case, native Phi full-prefill versus live-prefix-cache continuation, FP16 versus FP32 execution of the SAME FP16-converted coefficients. No learned translator, source model, generation or speed benchmark is involved. `reviewed-completion-summary-cuda-v4.json` records FP16 max selected-token logp drift0.2087516785/preference drift0.0319347326, versus FP32 0.0004005432/0.0000347650. Repeats are bitwise equal within each arm. Original0.01/0.02 parity thresholds are descriptive overlays here. Independent review `independent-review-cuda-v4.json` SHA b07a646b84991747ca243ef39a4d2e9d4adb5016e1489956c0d956325b25f013 validates every inventory, all768traces, immutable live B prefixes, equal195-tensor coefficient manifests and exact saved-score replay on localCPU. The A/B prefix K/V themselves already differ onCUDA (max0.2001953125FP16,0.0003304481506347656FP32), so the discrepancy cannot be localized solely after identical caches. `experiment-release-cuda-v4.json` releases this completed lane for a separately reviewed next experiment. No route quality, prevalence, training benefit or general precision claim follows from one case.

Two failures are preserved: `cuda-v2` stopped before model forward due inherited old Pillow lacking Image.Resampling; `startup-failure-v2.json` records task-only Pillow12.3.0 repair and CPU import/config smoke. `cuda-v3` wrote8FP16logitfiles then failed strict allocation cleanup beforeFP32; `runtime-failure-v3.json` retains its unscored partial evidence. A small separate probe (`cuda-workspace-probe-v1-result.json`) showed32MiB retained after deleting tensors/gc/empty_cache, then0 after process-local cuBLAS workspace clearing. The v3 scientific runner includes this explicit documented cleanup and durable stage/cleanup records, retaining strict allocated_after==0. Both successful dtype stages record32MiB beforeclear and0allocated/0reserved after. Frozen v2 files and all failed attempts are untouched.

## Remote environments and next research step

GH200192.222.58.253: GPU UUID GPU-6921986c-762e-7cca-b03f-abc354e13109, driver580.105.08, about69.8GiBfree when idle. Runtime `/home/ubuntu/model-mesh-20260926/runtime/bin/python`, Torch2.7.0/CUDA12.8, Transformers4.57.3, Pillow12.3.0. Use USE_TF=0/USE_FLAX=0; runner installs the frozen CUDA precision controls before model work. Keep persistent `/home/ubuntu/model-mesh-20260926/.cuda-native-parity.lock`, inode19190450; never unlink. Recheck capacities, UUID/driver and absence of conflicting GPUjobs before new work. All public model revisions were previously staged; future runs must verify their model manifests.

H100192.222.52.111 now has an isolated task runtime (Torch2.7.0/Transformers4.57.3/Pillow12.3.0) and the exact10Phi files/revision2fe192450127e6a83f7441aef6e3ca586c338b77 staged and SHA-verified. Read `h100-staging-v1.json` SHA f181cbf4590e74c77adceaac6632796dabfdde383de0734e9a2d15442decb737. No H100 experiment is running. Existing PID68068 spans both GPUs, leaving40435/62599MiB free; do not disturb it. The current GH200 protocol requires64GiBfree and cannot be launched unchanged on the H100s. No additional rental is needed now.

The following paragraph described the now-completed prerequisite step; see the current CUDA32 result below. It proposed an additive CUDA version of the SAME frozen32-case counterfactual diagnostic, with recipient FP32 execution over FP16-valued coefficients and source FP16, without changing gates or cases. `migration-notes-cuda.md` maps exact dependency closure, MPS-specific boundaries, separate target dtype/load path and artifact sizes. Preserve source-process exit before recipient load; source-only receiver zero prefix forwarding; protocol-v2 sourcezero BEFORE adapter and separate targetzero controls; immutableprefix/freshcache checks; original384rows/32cases/scorer. Do not launch a new full training run based on one numerical case. Start with a small execution check, then run the unchanged required evaluation when warranted. Private task uploads within the approved scope are authorized.

## Prior quality evidence and history

The original sparse alignment optimization completed10240rows but failed216numerical checks and256/512latencygates; all optimized outputs/history were preserved. The selected4-case kernel probe found direct-sparse-construction+dense-GEMM exact, motivating the now-completed and independently accepted full compatibility benchmark. Long-context TinyLlama->Qwen remains11/16 versus native16/16; short pilot187/192 versus native192/192. These do not qualify the requested four-model mesh.

Qwen->Phi memory4 training finished6144updates; all5developmentcheckpoints failed. Best step4608 is21/128 mapped versus122/128 native with101regressions, so unqualified. Original32-case counterfactual diagnostic was ambiguous-insufficient:31/32native FP16 parityfailures left1eligible versus24required and4/category. Its source-only proof and sourcezero controls remain intact. MPS native-only probe proved live/copied/config-aware caches yielded identical logits while full versus split shape differed on one selectedcase; it did not establish translatorquality. Other11directedges remainuntrained.

Complete historical notes, hashes and earlier provenance are preserved verbatim in `CONTINUATION-history-through-20260928T2310Z.md`; `status.json` retains detailed research records. Continue the existing heartbeat quietly unless a meaningful result, failure, required user action or verified completion occurs. Stop it only after all requested routes are qualified or the user cancels.

## Current CUDA 32-case diagnostic: v4 complete, independently audited

The run finished at Unix1790644903.3918192 with exit0, 384rows/32cases/64sourcecaptures. Monitor243817, supervisor243818, source243831 and recipient244200 were all absent at the fresh 01:30Z observation. Protected service25085 remained the only GH200 GPU process; H100 service68068 remained intact. No local research process was active. The GPU lane is released for a separately reviewed next experiment; do not rerun this diagnostic.

Local evidence: `counterfactual-logit-diagnostic/cuda-fp32-v1/retrieved-completion-v4/`. Remote original: `/home/ubuntu/model-mesh-20260926/counterfactual-cuda-fp32-v1/cuda-v4/`. All160 small files and fresh64 remote source tensor hash records are preserved in the completion archive SHA `5521977743e81ff1db84df45a5a5b76083ecd935aadc3de54490e9d406008e72`; inventory SHA `d2a0d3d7ea3d4c948c7c76310e907477ee7acca5612bdfbe866137c6e933e16e`. All108 overlapping source snapshot files remain byte-identical. Large source tensors remain remote; temporary mapped tensors were removed after runtime checks, with metadata/hash crosslinks retained.

Independent review `independent-review-cuda-v4.json` SHA `8aeeb8f2f26c8521df21be60ece3d06fa2cad7a14593a55888c0f27ac259330d` is OKAY. Release `experiment-release-cuda-v4.json` SHA `b9ad53ab5901e4cd835322375cae18e89b18aae59d26393bc141bb02d1ea3d71`. Root and independent reviewer replayed the unchanged frozen scorer exactly. Raw rows SHA `b9a1dd3c603f84dbbbd5fdd9d6817149ce6dc73ae95de4f30f849471cb34b095`, score SHA `930af7d8566cd2ef1864f177dfdec3df1614f1d78bab200d6ced12b02eecd8f0`.

Native full/split FP32 parity now passes all32 cases: max selected-token logp difference0.0004000664, max preference difference0.0000852744, identical generation/stop. Thirty cases are eligible (comparison6, lookup8, prose8, relation8); two fail native answer validity. Every eligible R is weak; every E is retained. Median R=-0.0000536026, median E=1.02547535. Frozen classification remains **ambiguous**, because tiny category R medians have mixed signs; do not relabel or alter thresholds. Mapped exact+EOS is11/64 overall (4/32original,7/32counterfactual), native62/64. Mapped outputs remain unchanged across original/counterfactual in27/32 cases; native changes in32/32. These are diagnostic development cases, not qualification.

All384 runtime rows,32case records,96norm blocks and128recipient content-record crosslinks passed. All64source-zero interventions were physically FP32zero BEFORE the adapter;64target-zero controls were separate. All384source-only executions forwarded zero prefix tokens;768cached executions retained immutable prefixes;1152instance/fresh-cache IDs,1216trace IDs and256artifact IDs were unique. Actual recipient caches/logits are CUDAFP32 over195 FP16-valued coefficient tensors, adapterFP32 over13 tensors. Source exited before recipient load. Both stages have finalallocated/reserved0. No quality/promotion claim.

The first CUDA attempt (`cuda-v3`) remains preserved: Jinja2=3.0.3 failed before any source captures or recipient rows; task-only Jinja2=3.1.6 repaired startup. Frozen v4 plan file SHA `094a4a5d36037afbabcef4d821f6899c39dde99da5943c3ee66cfd576c19fdda`, internal `a40275d148cc6b275260c31ae0e1b23c9fa53076639ed460eb1814908d711367`; source manifest SHA `ed6c266eea8c2ca87a8cf4d71e49c1d248fd71cf69e74044b13ab2f80742ddba`. Persistent `.counterfactual-cuda-fp32.lock` inode19190451 must never be unlinked.

## K/V hybrid oracle probe: complete, independently audited; original failure preserved

The GH200 run `kv-hybrid-probe-v1/cuda-v1` completed all 80 rows / 8 cases / 240 scored executions and 16 native captures, then exited 1 at Unix1790648447.008753 because the driver rejected the producer's four-key case record as a three-key binding. Scientific code was not changed. Original FAILED/noDONE are preserved. Monitor245053 and driver245054 are verified absent; protected service25085 remains. No explicit final cleanup ran, so `final_cleanup_verified=false`; process exit releases the lane.

The separately reviewed CPU auditor accepted only this predeclared metadata error and replayed the unchanged scorer. All48 repeated native/mapped/source-zero baselines are bitwise equal in log probabilities/preferences and exact in generation/stop. Native exact+EOS15/16; mapped3/16; source-zero0/16; nativeK+mappedV2/16; mappedK+nativeV1/16. Seven eligible cases contribute to fixed bootstrap summaries. Frozen classification is ambiguous. Neither isolated oracle replacement rescued answers; this small posthoc study does not establish a causal defect or qualify any source-only transfer.

Local `kv-hybrid-probe-v1/retrieved-completion-v1/` has 38 SHA/size-verified files; archive SHA40e291e7b617ce9798a256f75f8c309a08c4c2ab92bea4e5d549225f6232917a. Raw rows SHA6624e57a280a92cdd47008cb468e5fc1bfa095cc17e5aa8a1ce72dbbec39bd88. Audit result SHA cc249ee35cf97187a7e09cc453984c442bf51db658f4c87aacdba9f481499bcb; independent measurement review SHAbb31840db77295b9a91b88f0159897c2631c3400c73d8d0e6d4489f55bcf56b0; release SHA8417d47d73f6d3ff34d1d184310dcb5f12131a4f8b30b24989644be60525a586. Original probe protocol and source-zero/source-only evidence remain unchanged. The review verifies 240 unique execution/cache/trace IDs, 16 physical source-zero interventions, 32 exact hybrid parent links, FP32 recipient execution, 409 memory records and immutable suffix-only prefixes. Peak allocated15,974,806,016bytes; own-process maximum16,647,192,576bytes.

## Next bounded step: CUDA training execution pilot; data upload approval pending

Local `cuda-training-pilot-v1/` is preparing a 64-update execution-only pilot. No GPU job or data transfer has started. The original failed step4608 adapter is a warm start with fresh AdamW and a separately restarted seed20260926 schedule, not an optimizer/epoch continuation. The unchanged frozen13-file scientific core uses online Phi supervision, FP16-valued Phi coefficients executed in FP32, FP32 adapter, MSE.02/KL1/CE1 and LR3e-5. First64 scheduled cases give exactly218 mapped gradient queries plus218 native teachers: comparison and natural cases each use one query, the other exact tasks up to8. Step0/64 each evaluate a fixed8-case smoke subset only. No quality or objective comparison inference is allowed. All original full training/development metadata are retained; only required source tensors are selected.

The implementation and protocol are independently accepted for CPU readiness:30tests pass, Ruff clean, Pyright0. Initial/endpoint checkpoints, all16smoke rows, physical artifact crosslinks, exact85-file/65train/8dev source inventory, truthful runtime metadata and inherited configuration are checked. Protocol `protocol-candidate-v3.json` SHA7febece665339491019c42629012bfea9265da4d396e0a9e11d47911b6889028; independent review SHAd46bc87c739aed0ede8a187f7d63f2cbc903fe2aaa9335184911761240cd57a2. Final code/protocol archive `code-protocol-v1.tar.gz` SHA705494dd0eb51b01658d02a9d57d4d4bdb0dee9c0cfff447c1d60d3bafcb60c5 was uploaded to the GH200 within the explicit code/config authorization, extracted with SHA and per-file verification, and Python-compiled. The 12-file bundle contains no training examples or cache tensors; `code-staging-receipt-gh200-v1.json` records this. The prior v1/v2 candidates are superseded; executable hashes are identical, only PLAN wording was corrected. No remote preflight or launch review exists yet. Original frozen campaign naturally writes best.pt and selection.json byproducts; neither is eligible for reuse or selection from this pilot. A future loss-weight experiment needs a separate frozen plan and full development/qualification protocol; it has not been launched.

**New authorization blocker:** automatic approval review rejected the attempted `inputs-v1.tar` upload before execution because it contains training/cache tensors beyond the earlier expressly named code/config/evaluation payload. An async question asks approval for exactly65training and8evaluation Qwen KV tensor files plus metadata (~4GB), to `ubuntu@192.222.58.253:/home/ubuntu/model-mesh-20260926/cuda-training-pilot-v1/inputs/`. Do not retry, regenerate remotely, repackage, or use another transport to bypass this denial while the question is pending. Original code/config/evaluation authorization remains valid for unaffected work. `upload-rejection-v1.json` preserves the reason. The code/config-only archive is staged in the remote pilot root. No input archive/cache tensors transferred and no remote GPU launched.

Prepared input archive SHA f9e71e350723ce1bc7b6bdc3cbe90798d46fe4687410540fb7d593c354244406,3,987,968,000bytes; upload inventory SHA5882f657ef6103e130a328b9e7e9e71a66c0aac908b07079b18c3ece9760991d; source inventory SHA6ad855ade1e8e026378eac317c58d5123d92a515ff745bb727aeb2dca6149679. It includes65train tensors (64scheduled plus dimension sample),8dev tensors, full original metadata and13 canonical frozen core files. Exact filenames and hashes are in the local manifest. Preserve the archive while approval is pending.

After explicit tensor approval: freeze code/protocol, verify fresh capacity and shared persistent `.counterfactual-cuda-fp32.lock`; safely upload/hash/extract into the new pilot directory, CPU-preflight all bindings and runtime, and launch once. Keep GH200 service25085 and H100 service68068 intact. The current64GiBfree protocol cannot run unchanged on H100. On completion inspect actual64/218 schedule, finite gradients, frozen target, checkpoint evidence, all16smoke rows, memory/strict cleanup and exit before any larger training proposal. Do not count this as route qualification. The full old continuation is preserved in `CONTINUATION-history-through-20260929T0258Z.md`.

## Opt-in mesh alignment construction integration

While CUDA evaluation runs, normal mesh sender/campaign/evaluator entrypoints now accept `--alignment-backend sparse`, selecting existing `mesh_alignment_fast.sparse_alignment_plan` while retaining existing `map_content`. Defaultreference behavior remains unchanged. Sparse transport is research-only and cannot reuse reference-route certificates. Source-zero ordering and source-only forwarding remain intact. Independent review passed83CPUtests, Ruff, Pyright anddiffcheck; artifact `../cache-alignment-optimization-20260928/mesh-integration-v1/independent-review-v1.json` and reviewed-file archive preserve evidence. This is notGPU speed/quality qualification, and CPU preparation overlap was not added to the mesh. The accepted cross-family compatibility benchmark and activeCUDAfrozeninputs remain unchanged.

Future protocol/bundle freezing must explicitly include/hash transitive `mesh_alignment_fast.py`; campaign training snapshots already globallmesh_*.py. Cache-message fixedschema remainsbackend-neutral, so retain sender/evaluator sidecars. Avoid assigning TinyLlama/Qwen benchmark latency percentages to this newmeshoption. Next research priority is completing the reviewed CUDA training execution pilot after the newly requested tensor-upload authorization, then choosing a separately frozen quality experiment from the evidence.


## Local long-context curriculum: initial memory pilot failed at1024 (2026-09-29 03:37 UTC)

`../cross-family-20260925/long-context-curriculum-v1/` is an independent local lane while cache-tensor upload authorization remains pending. No data leaves this machine. `data-v2` has128training/32development prefixes from32/8distinct underlying fact sets at nominal90/256/512/1024Qwen tokens. All80original+swapped factual identities are split-disjoint and excluded from3,674prior identities (52SHA-bound artifacts). Token counts use the exact offline tokenizers. Train/dev bytes match preserved data-v1; v2 adds complete exclusion provenance. This is development augmentation, not qualification.

Protocol-v2 SHAad06d63aa1c0bc987662fda8e42836578fd56a6f3faf10e9c0c462befc355b63 binds18model files, the frozen v8 checkpoint, the accepted length-sweep helper and four heldout-v3 archived implementations, and existing MPSlock inode175999365. The heldout-v3 train method is byte-identical to v8; the full files differ through later transport instrumentation. Independent CPUreview596cd32d9b24a39153cc9d69dbab58ed55491a00a20953bc046f816bc05b6273 approves execution readiness; root24tests/Ruff/Pyright0/validate-only pass. Protocol-v1 is an unused predecessor differing only in type-annotation code binding.

Completed local supervisor99706/driver99707; allfourchildren verifiedexited. Execsession19213 returnedexit1. Output `memory-mps-v1`, log `memory-mps-v1.log`, durable launch record and later supervisor exit record are in that directory's parent. The original run is terminal; release is recorded in memory-mps-v1-process-release.json. Each of four fresh children resets v8, captures its deterministic longest training case, runs one eight-query update, records finite gradients/nonzero FP32 adapter change/cache-forward and MPS sample evidence, and exits. Childtimeout600s, allocatorfraction.75, admission70percentRAMfree/30GiBdisk. Shared lock is inherited by the child and never unlinked. These are memory/execution checks only. Native prefix captures are training supervision. Checkpoint/evaluation byproducts cannot be selected or used for quality claims. On completion inspect every child's exit/DONE and runtime observations; failures abort later buckets.

Full length-training has not started. A disk-backed capture Sequence would avoid retaining approximately9.524GiB of all128BF16captures in unified memory; CPU helpers are being prepared under `training-v1/`. A separately frozen development experiment is required after memory feasibility. The requested mesh remains0/48qualified.

### Memory failure and bounded repair

Initial memory pilot passed94/259/515targettokens with finite gradients, cached-continuation forwardchecks and nonzero FP32adapter updates. Bucket1024 (actual1027target/1544source) failed within batch8 targetforward:18.15GiBallocated+590.05MiBother versus18.72GiBcap. OriginalFAILED/exit1 and all successful observations remain unchanged. `memory-mps-v1-failure-audit.json` independently reviews execution evidence; sampled allocations are nothardwarepeaks. Larger512step training has NOTstarted and the draft train_runner is NOTready.

The separately planned `microbatch-probe-v1/` will repeat only the same1027-token case fromv8, with8sequentialone-questionforward/backwardmicrobatches andoneAdamWupdate atsame.75cap. CE is summed over validlabels then divided bytotalcount; MSEcoefficient totals.05. Originaltraincode remains immutable; newone-stepimplementation changes execution and makes no bitwisegradientclaim. CPUtoy equivalence includesunequallabelcounts. Newwrapper/protocol/review are stillbeingprepared; nosecondGPUjobstarted. `training-v1/` hasCPUhelpers for9.524GiBdisk-backedcaptures andfreshperquerywrong-prefixcontrols; `expanded-dev-v1.json` SHA4aa1ac663d00960bf43dd0ec2c49b156ded8db5f814971bc03af502d3316a248 has256questions/64perbucket/8independentfactsets, allqueryanswerschangedundercontrol, bothmodeltokenlengthspreserved,0overlapwithtraining/prioridentities. These remain developmentdata.

### Microbatch repair succeeded; full curriculum preparation remains

`microbatch-probe-v1/mps-v1` completed exit0: supervisor3893/driver3895/child3905 all verifiedexited. Protocol-v2 SHA2e170d91fa0646879e2d2584589aad85a813705ca161da52c2502645406f524a; runner6646145ca56ab20602710c04f1fd274a0923fa2b011eadb9279e626bce548d07; one-step helperb64accab227a1b8792b21dcb88735f6d0d5466986a04bd73e87f3263292d9462. Initialprotocol-v1 was unused (wrongplan-path binding) and remainspreserved. Independentcompletion reviewf40fc521fd50e05ec3e0a078d8dd23fd387a028f6434f4340c517a5287a32971 verifies30events,9targetcalls (oneexactnativeprefixcapture plus8exactB1teacherforcinginputs/cache1027), frozenbaseweights, finitegradnorm65.5200,82,646,163changedfiniteFP32adapterelements,maxdelta9.99961e-6. Observationcdd99c81f9eb9d7acdcee4981e6b6cebd9838bacea014c8c2cb8db6b37070cc2. Maxsampleallocated13,852,760,576B/maxsampledriver16,968,204,288B atunchanged.75cap; samplesnotpeaks. Checkpoint2732bad7... isexecution-only andmustnotbeusedfortraining/selection.

Full512-update training hasnotstarted. `training-v1/PLAN-draft.md` specifiesfourpermutationepochs, one-questiongradientaccumulation, disk-backedcaptures, separatefreshcapture/trainingprocesses andmapped-devselectionbeforefour-armcausalcontrols. Rootowns newscore_development.py/tests (6CPUtestspass); runnerauthor isupdatingtrain_runner.py/tests, which remainunreviewed/unready untilfrozen. `expanded-dev-v2.json` SHAad8d5e5e253fd55fd66cfb1bb0688c8aa15007c8ac0f0e4b72e514badf2ac321 corrects144inheritedsuffixlengthmetadata values; everyotherfieldmatchespreservedv1. Auditb8d1cea7f5c292d5079d7609c7ce9e7a0a15c20b3d2a3b44bf87d39ea52c71fa; helper21744aa62f1151d09769387cbcd60911cf7e31fa01f05ae804b2d438a40d41f4. All256queriedcounterfactualschangeanswer,preservebothprefixlengths, andremainfact-disjointfromtraining/priorbenchmarks.


## Active local length curriculum: full run launched (2026-09-29 04:05 UTC)

`../cross-family-20260925/long-context-curriculum-v1/training-v1/` now has the reviewed full512-update development experiment. Protocol-v1 SHAb9791007a573ce23048a1da2a2527b517302befbbf940f23dc2755cdfa0bef09; runner99a753c575237992b29ccfd7cb11bc4308d89941811fbd9d880c2e8554e5d359; supervisor04b4ec92652f70ac95be3a7aabf55f3a2f4dc343886778aa1c8095eb155c19eb. Independent CPUreview66ca95592ab3f0f42512c03b765d23bdbe37bba20f7cccc8cfdd50c66c8753b3 passes44tests/Ruff/Pyright0/validate-only; root34tests also pass. No quality claim follows.

Active supervisor9342/driver9348, execsession89420, launchedUnix1790654733.527148. Parent retains canonical MPSlockinode175999365; never unlink or duplicate. Launch record mps-v1-launch.json; logs mps-v1.log; output mps-v1/. Stage RUN.json files give childPIDs. Each child inherits the lock; parent closes without unlocking if child survives. Capture writes128SHA-bound diskshards and exits before fresh trainingchild starts. Both stage admissions require70%memoryfree/30GiBdisk; .75allocatorfraction remains. Capture timeout3600s, training+evaluation43200s. Fresh prelaunch RAM88%free/disk66,821,103,616bytes and no localresearchGPUjobs. GH20025085/H10068068 remain the onlyremoteGPUprocesses, unchanged; no newremoteGPUjobs.

Training resets originalv8step512, NOT executionpilotcheckpoints. Fourpermutationepochs of128prefixes,8sequentialB1queries perupdate,oneAdamWstep,4096totalquestions. LR1e-5/MSE.05/clip1/frozenbasecoefficients. Train data-v2 andexpandeddev-v2 are hash-bound; expandeddevSHAad8d5e5e253fd55fd66cfb1bb0688c8aa15007c8ac0f0e4b72e514badf2ac321 corrects only144inheritedsuffixlengths in preservedv1. 256devquestions are correlated variants from8independentfactsets. Selection uses mapped accuracy thenNLL atsteps0/128/256/384/512 beforecontrols. Baseline and selected controls native/mapped/wrong-source/sourcezero physically beforemapper then feed score_development.py. Read PLAN.md for exact countgates. Passing only advances to separatelyfrozenheldout; it does notqualify any48meshpaths.

Next continuation: inspect existingprocesses andstagefiles/logs first; never launchduplicate. On capturecompletion verify128hash/geometrymanifest andexit; on fullcompletion evaluate frozen development report, source-only/sourcezero evidence, exact512/4096coverage, selection identity and allstageexits; preserve failures. RemoteCUDA64step/218query executionpilot still awaits explicit65training+8evaluation cachetensorupload approval after automaticreview rejection. Code/config-only12filebundle is staged; no tensorarchivewasuploaded and no bypass is allowed.


## Full local run failed; capture reuse and memory repair underway (2026-09-29 05:10 UTC)

The preceding active-run entry is superseded: supervisor9342/driver9348/capture9356/training10010 are all exited; execsession89420 returnedexit1. Original training-v1/mps-v1 remains immutable. Its128capture shards completed and independently passed hash/size/CPU BF16/geometry/token counts/order/identity audits (10,226,461,312bytes; manifestSHA3c8887f55a7a124c295dad8bf35f905546cfeb75f90826966560abb9751bf664). Fullfailure/capture review is training-v1/failure-capture-review-v1.json; release process-release-v1.json.

Training durably completed89finiteupdates/712questions with8B1calls/oneAdamWstep each. Scheduledstep90 train-20261001-009-t1024 failed during backward:19.07GiBallocated versus18.72GiBcap, requested288.84MiB. No step128checkpoint,selection,controls oradvancementresult exists. Baseline-only mapped205/256exact+EOS hasno nativecomparison/control and is notqualityevidence. The allocation-growth mechanism is unproven because the oldfullrunner didnotpersist memorysamples.

Root is preparing ADDITIVE train_runner_v2.py/test_train_runner_v2.py + PLAN-v2.md. New microbatch_training_v2.py SHA bef84b9b7b50bf229f5f90f758af1a1734685dcd16b623b3a19c73749ef2c0d8 explicitly deletes query tensors, synchronizes/releases unoccupiedMPSallocatorcache perquery, collectsPythonGC atupdateboundary, preserves accumulatedgrads and oneclip/step. Exact3-updateCPUcomparison to oldhelper passes. New capture_reuse.py SHA3cc82a0fe522f0757a0b10d2a0e2d24f9ac5fdc514a9b4410c546f9f4d09bbf9 verifiesoldprotocol/manifest/DONE/exit andall128shards withoutcopying/writingtensors. Rootrunner persists all memory/forward/sourcezero events immediately, clears afterevaluations and reusesoldcaptures. Same originalv8reset/freshAdamW/512schedule/qualitygates; no partialstep89resume. InstalledTorch2.9.1empty_cache isnotclaimed toclearMPSGraphcache orfixcause.

Independent v2review provisionallyclean; finalrootowned protocol/hashfreeze and mandatoryupdate129executionguard stillpending. Agent length_memory_probe authors NEW sustained_execution.py/tests: at129verifyall128trainshapes plus post-step128-evalupdate,1032queries,finitechangedstep128checkpoint,completebaseline+128mappedrows andmemory-eventmatrix. Rootwillpersist guardbefore130 thencontinue sameplanned512 in sameprocess; no discardedduplicatepilot. No newGPUjobhasstarted asofthisentry. LocalRAM87percentfree/~50GiBdisk; remoteGH20025085/H10068068only andpreserved. Cachetensoruploadapprovalstillpending.


## ACTIVE: local memory-repaired curriculum mps-v2 (2026-09-29 05:16 UTC)

The v2 implementation is now frozen and LAUNCHED once. Read training-v1/protocol-v4.json SHA8c734e2a88b96a4b90d37882586c9d7bf79b969999a96a743c3b53baa3bf25d1; runner train_runner_v2.py SHA1a8d5c3885d911c63fff4b3dc16beeed6096dc3b11763d6986adf5eacd9b3179. Independent review independent-cpu-review-v4.json SHA68dabbda4e1035e9752577b4fc3b2109a1ed9e7f276908d7f2e56bb4e965141d approves62CPUtests/Ruff/Pyright0/exactCLIvalidate; root52tests also pass. Old protocol-v2/v3 are UNUSED predecessors: sustainedhelper fieldcontract and final129coveragechecks were corrected before launch. All earlier runs/artifacts remain unchanged.

Active supervisor18792/driver18795; execsession67891; launchedUnix1790658997.249656. Launch mps-v2-launch.json,log mps-v2.log,output mps-v2/. CanonicalMPSlock stillinode175999365,neverunlink/duplicate. Newcapturestage performsCPU-only verification/reuse ofall128oldshards andrecordsreceipt; no recapture/copy. Freshtrainingchild thenloadsoriginalv8/freshAdamW, same512updates4096questions, same.75cap/data/gates. Admission88percentRAMfree/56,519,024,640Bdisk. Sourceonly/sourcezero controls preserved. Remote25085/68068services unchanged; no remotetraininglaunched, tensoruploadapprovalstillpending.

Newhelper microbatch_training_v2.py bef84b9b7b50bf229f5f90f758af1a1734685dcd16b623b3a19c73749ef2c0d8 preserves math/gradientaccumulation andreleasesperquerytensorreferences+synchronizes/emptiesunoccupiedMPSallocatorcache; GC atupdate/evaluationboundaries. No MPSGraph-cache or causalfixclaim. Runnerpersistseverymemory,target/sourceforward,andzero-source eventimmediately. Logs perquerybeforeforward/beforebackward/beforecleanup/aftercleanup plus2perupdate; actualfields *_bytes.

Mandatory sustained_execution.py SHA58e4238f9c38e43d3043bd787ad1e1d6499f341bedc4d216ccf4c5a181f53022 checks129updates/1032questions,all128trainshapes pluspost-step128-evalupdate,finitechangedstep128checkpoint,256baseline+128mappedrows,34memoryevents/update+6evalboundaryevents. Receipt sustained-execution-129.json iswrittenBEFORE130; it includesprogress/candidates snapshots andbyte-countedappend-onlygradient/memoryprefixbindings. Then sameprocesscontinues predetermined512. This isexecutionevidenceonly. All controls/gatesstillrequired, noquality/speedcertification. Instrumented evaluationtimings areNOTspeedbenchmarks.

Nextcontinuationmust inspectprocesses,mps-v2/stageRUN/exit/DONE/FAILED,training-progress.json,memory-events.jsonl and129guardbeforeanything. Do not launchduplicate ifanyownedprocessalive/lockheld. Onfailurepreserveall,readexactperqueryphase+memorysamples; oncompletionauditfull512coverage,selectionandunchangeddevelopmentgates. Old89updateswerenotresumedandneverproducedcheckpoint. 0/48meshpathsremainqualified.


### 05:38 UTC heartbeat:129-updateguard passed, run stillactive

Supervisor18792/driver18795/training18827 remainactive; CPUreusechild18804exited. No newjoblaunched. Atoperationalobservation traininghad245completedupdates/1960questions. `training-v1/observation-20260929T053828Z.json` records a byte-countedmemoryprefix andfreshremotechecks:GH20025085/H10068068only,preserved.

`independent-update129-review-v1.json` verifies exactprotocol/sourcebindings, allguardprefix/snapshot/immutableinputhashes, and fullCPUguardreplay:129finiteupdates,1032questions,4392memorysamples,4changedtrainabletensors in step128. GuardSHA1b043593b03420b5840a570b067524a5dad53586a26be22fb605500e87c897c9. Maxsamplecurrent13,889,950,976B/driver19,515,457,536B,notpeaks orcausalityproof.

Interim step128mappeddevelopment improved205/256to245/256exact+EOS. Per64questionsat90/256/512/1024tokens:63/53/42/47 baseline to63/62/61/59. All8underlyingfactsets havenetgain, butquestions/lengthvariantsarecorrelated. `interim-development-step128-v1.json` SHA49a046aff78255d1a6e4d452b8daa29061fd246986d838837735f346559ab134 records pairedrescues/regressions andmetadataaudit. This isnotfinalselection/nativecomparison/swappedfact/sourcezeroqualification; controlsarepending. Keeptrainingthroughfrozen512schedule andevaluatecompletepredeclaredgates afterward.0/48routesqualified. Remote trainingcacheuploadapproval remains pending; do notbypass.


### 06:15 UTC heartbeat: training complete; selected checkpoint frozen; controls active

The local repaired run completed all 512 updates and 4,096 supervised questions without another OOM. Independent CPU review `training-v1/independent-training-selection-review-v1.json` (SHA 8d6d8a7e36f3c8c6eab6da934f95c4147e32a0bdfbaf9ff645bed6b702a8adc9) verifies finite gradients, exactly four permutation epochs over 128 prefixes, all 4,096 suffix/cache training forwards, five complete mapped selection evaluations, all checkpoint hashes/finite FP32 adapter tensors, and preserved model identities/provenance. This audits execution and selection only.

The frozen selection rule picked step256, checkpoint SHA 0d5282333850621e12a6d628925738feb6e28dab4d4fb890e7c5b308092b0bf6, BEFORE controls. Mapped exact-answer-plus-EOS scores at baseline/128/256/384/512 are 205/245/246/244/245 out of256. The selected candidate's per64-question scores at nominal90/256/512/1024 tokens are64/63/60/59, versus baseline63/53/42/47. Both long buckets contain one regression as well as improvements; all eight underlying factual documents have a net gain across their correlated queries/lengths. `interim-development-step256-v1.json` SHA59fe01080c97e88575379bd456fa2832781f903cefeee5dbd74084231e4b4f87 records paired counts and exact bindings. These are selection-development results, not held-out qualification.

At the fresh operational snapshot `training-v1/observation-20260929T061529Z.json` (SHA478a7e26afb61970a6b4c927e90b3efdc2cf405c0f865f543bce968ba39b83c8), supervisor18792/driver18795/training18827 remained alive with no FAILED files. The baseline native control had256 rows; baseline mapped had58 rows; other arms were still pending. Do not duplicate or interrupt this run. Next inspect complete baseline/selected native, mapped, wrong_source and sourcezero rows (256 each; 2,048 control rows total), frozen development-advancement.json and final exit/cleanup, then independently replay the unchanged gates. Partial arms do not establish advancement. The instrumentation timings are not speed benchmarks.

Fresh remote checks show only protected GH200 PID25085 (71,494MiB free) and H100 PID68068 (40,435/62,599MiB free); no task GPU job there. The separate training-cache payload approval remains pending. Original code/config authorization remains valid; do not bypass the denied tensor upload. The four-model task remains incomplete at0/48 qualified routes; existing continuation stays active.


### 06:41 UTC heartbeat: baseline controls audited; selected controls still running

No new GPU job launched. Fresh local checks confirmed supervisor18792/driver18795/training18827 active; no FAILED or final DONE/advancement file. `training-v1/observation-20260929T064129Z.json` SHA9760d02195d51f5535bf4822a91f660b1f15febd5e1e335e16497ee304440290 records all1,024 baseline-control rows and157 selected-native rows at its later row snapshot. Remote hosts still had only protected services25085/68068 and unchanged capacity. Frozen protocol, runner, microbatch helper, scorer, execution guard and selection hashes remain unchanged.

Independent baseline-only control audit `independent-baseline-controls-review-v1.json` SHA944ea2241cac17cb844ff29ae4554bbe46ba37da84914fdb66642559659e34ce has no findings. Native exact+EOS is256/256; original baseline mapped205/256 repeats its earlier selection outputs/scores exactly excluding timings; wrong-source follows the swapped answer192/256; physical source-zero answers0/256. The audit checks all raw/combined rows, arm relabeling, forward-hook prefixes and256 physically zeroed source-feature inputs before the adapter. These baseline figures are not selected-candidate results or final advancement gates.

Keep waiting for the already running selected native/mapped/wrong_source/sourcezero controls and then replay the frozen development scorer on both complete matrices. Selected step256 remains immutable; no checkpoint reselection based on controls. Task remains0/48 qualified, no speed or quality certification. Upload restriction for the separate remote training-cache payload remains pending as previously recorded.


### 07:04 UTC heartbeat: curriculum experiment complete and independently accepted for development advancement

The mps-v2 run finished at Unix1790665595.8520792 with capture/training/parent/supervisor exit0. Owned PIDs18792/18795/18804/18827 are verified absent; `training-v1/process-release-v2.json` SHAb5e5245af700d1d8ef740b375ee9ba086f0008e63e5bb370039f4df2897a7e1b verified the permanent MPS lock can be acquired and closed without unlinking. The process exit releases its allocations; no strict final allocator-zero sample is claimed.

`independent-completion-review-v2.json` SHAd6dbea4862827c0f8ff13fa0512bf273d2a520aefc61bd31248bc1f6c1b1eef4 validates all2,048 control rows, exact frozen scorer replay, complete forward journals, all512 physical pre-mapper source-zero samples, and unchanged selection/training receipt chain. Memory has17,436 samples (512×34 update events plus28 cleanup events), not hardware peaks. All predeclared development count gates passed; quality_certified/route_qualification remain false.

Selected mapped exact+EOS at90/256/512/1024 is64/63/60/59 out of64; native is64 each. Wrong-source follows the swapped answer64/59/61/58, retaining the original0/0/1/1. Physical source-zero is0 each. Long-context correct answers rose89/128 to119/128, with net long-context gains in7/8 underlying factual documents. These are development counts, not generalization evidence.

The next local experiment is `long-context-curriculum-v1/heldout-v1/`, currently CPU preparation, NOT launched. PLAN.md fixes the same selected step256 for192 fresh independent factual documents×4lengths (768 cases) and8 arms (6,144 rows), one query per document, orthogonal position/color/filler balancing and all prior original/swapped exclusions. Per-length empirical gates retain the prior narrow heldout-v3 thresholds plus source-zero; descriptive perbucket Wilson intervals do not establish population noninferiority. Root owns plan/scorer/protocol, length_curriculum_data owns data preparer/tests and corrected data-v2 (preserve provisional data-v1), length_memory_probe owns runner/launcher/tests; local_probe_review is reviewing plan/scorer before exact-protocol review. No GPU launch until all inputs are frozen, tests/static checks and independent review pass. All remote protected services remain unchanged; separate training-cache upload authorization still pending.0/48 mesh routes qualified.

### Fresh heldout preflight and preserved startup failure

`heldout-v1/data-v2/` is now frozen: 192 independent factual documents, one balanced query each, four prefix lengths (768 cases), eight arms (6,144 rows). Cases SHA6a300608aece3303f47537bc7501d0f17d78548708341616cc3bda9bf4974d8c; manifest SHA3e9d6ca73b1aef88c50b3f7566598cd42911a5218695cdce3ed0f38bf0a2e4e6. All 384 original/swapped fact identities are disjoint from 3,802 prior identities across 67 exclusion inputs. Plan/scorer were independently accepted (review f92d2438f5553fa201673d1fba13e89df76f0aadbfe4bbeff7b26e8d799f0fd9); no test-output-driven changes to cases/checkpoint/gates are allowed.

Protocol-v1 was rejected before GPU execution for two subprocess-reaping gaps; its exact sources/review remain in `rejected-protocol-v1-sources/` and `independent-runner-review-v1.json`. Protocol-v2 (SHAbcf98f8623ad9bea1a0799a159ba39d53b66c3876be5e28077cbad6827330c64) fixed them and passed 47 tests, static checks and independent CPU review3cc3bb5d85bb05bfb5f6de392dc8d160f9520e3f6a70f4542c83fef4484b3fd3.

The first actual attempt `heldout-v1/mps-v1` exited1 at Unix1790666915.7252321 while importing `curriculum_data` because the dynamic loader did not register the module in sys.modules before its dataclass decorator ran. It failed before Experiment/model construction, checkpoint load, any model forward, or any evaluation answer. All original failure/lifecycle records remain unchanged; independent startup audit e57d3d7108cb7b87dbad9f2c4fdc76d6e278e3d43b82299cd9427d681d558092 confirms no outcome exposure and unchanged cases/manifest/checkpoint/selection. PIDs57318/57321/57333 exited, execsession22717 closedexit1, and `process-release-failed-mps-v1.json` verifies the permanent canonical lock available without unlinking. Failed protocol-v2 sources are preserved separately. No GPU allocator-zero sample is claimed.

Protocol-v3 SHA05151c6fa1a750b1ae4d464645109f638346eb4e85b5621f20b5be7151982ce4 repairs only dynamic module registration, adds real CPU startup import regression coverage, and assigns exclusive `mps-v2` output. Root full49tests pass; author reports Ruff/Pyright clean. Runner SHAc55f74f510b768a4e471d08802f10731931fc21be5f40b9db189888187827234; launcher unchanged f945fee60a36380be50b069ac6928bb967659c826b31b4350806a937ab126c28; test_run SHA301457b84f3f2189775e491187a58926f24af69df614718e10d4501f0ceb7758. Scientific dependencies, models, selected step256, cases and gates are unchanged. Await final exact-protocol review before single relaunch. Fresh 07:26UTC remote inspection still found only protected services25085/68068 and free71,494/40,435/62,599MiB; no remote task job. Separate training-cache upload authorization remains pending.

### Current active run: heldout-v1/mps-v2, successfully executing

Exact protocol-v3 was independently approved by `heldout-v1/independent-cpu-review-v3.json` SHA8aa99628a97b0fb12cce69c9b35194a740c853dc4fbedf64e08635c74b257b24 after 49 tests, Ruff, Pyright0 and exact offline validate-only. The single corrected launch began at Unix1790667136.6748211 (07:32:16UTC), execsession18107. Supervisor59037, driver59040, evaluation child59052 are verified alive. Admission:86%free memory and56,944,439,296diskbytes free. Model construction and selected step256 checkpoint load succeeded; native-reference inference is producing rows. At startup observation07:33:28UTC there were37complete raw-native rows, no FAILED, and no final DONE. `startup-observation-mps-v2.json` SHA7676b8ec10869fe18cbb5cdf287b92f098ea33e627972acc6f0713fc33208294 preserves the exact row prefix hash and bindings. These are partial operational counts only.

**Do not duplicate or edit the active run.** Output is `results/cross-family-20260925/long-context-curriculum-v1/heldout-v1/mps-v2/`; supervisor log/launch/exit use `mps-v2-` in its parent. The eight arm-major groups each have768rows: native, split_native, mapped, wrong_source, wrong_native, targetzero, no_context, sourcezero. Check raw logs for progress; combined rows are appended only after each complete arm passes its source/target/cache/token/zero audit. Final `evaluation/heldout-score.json` must be replayed against the frozen scorer and independently audited together with all6,144rows and lifecycle completion. Check fresh processes before any further GPU action and never unlink the persistent lock. Fixed data/gates/candidate cannot be reselected after outcomes; a failed scientific test remains failed evidence.

This is a narrow TinyLlama-to-Qwen color-recall generalization test, not a speed benchmark or four-family mesh qualification. Mapped answers have not yet been measured in this run. The previous development result remains64/63/60/59 of64 at90/256/512/1024 versus native64each. Mesh remains0/48qualified. Keep existing heartbeat active; stay quiet while progressing without actionable change. Separate remote training-cache upload approval remains pending; both authorized remote hosts are otherwise idle for this task with protected services intact.

### 07:54 UTC heartbeat: existing heldout evaluation progressing; native arm audited

No new GPU job or upload. Supervisor59037/driver59040/child59052 remain active with no FAILED. Snapshot `heldout-v1/observation-20260929T075429Z.json` SHAf74c2466e43942dc5cd257ed2f4d015d5ba22d12b6d8d9362828d25bd0e4cf84 records768complete native rows and407split-native rows (1,175 raw rows total), with exact file-prefix hashes. Combined rows are still768 because only native has completed its per-arm execution audit. Protocol/runner/launcher/scorer/cases/manifest/selection bindings remain unchanged. The mapped and ablation groups remain pending; there is no final score, DONE or qualification result. Do not duplicate or modify this run.

Independent completed-native-only review `independent-native-arm-review-v1.json` SHA121cc3f016a921d928d34ec4e30c4fbc8bb6402848152ee35d916de2fab72903 validates all768ordered raw/semantic rows and exact transform, native-DONE,1,536target hooks with actual input-ID hashes and decode/cache growth, and zero source forwards. Strict native exact-answer+EOS counts at90/256/512/1024 are192/191/191/192 outof192, all terminated. Reviewed native target-journal prefix345,984bytes SHA574c97daa93aeb4e8a97ffe392323e2f17ad8693ab0bb47da217b4470237343 and combined prefix430,480bytes SHA9c0706a78e6ab10c3b545dbf6f5c518a17ecaae03ac0d8115ccce215bcb6c803 are immutable completed evidence. This reference-only audit does not certify transfer quality or final lifecycle; complete the remaining frozen arms.

Fresh remote checks (`capacity-20260929T075429Z.json`) find only protected GH20025085/H10068068, free71,494/40,435/62,599MiB and0%utilization. The final pgrep exit1 on each read-only SSH command means no matching task research process, not a failed GPU query. Separate cache-tensor payload authorization remains pending; no bypass.0/48mesh routesqualified; heartbeat remains active.

### 08:17 UTC heartbeat: heldout mapped/reference groups complete; predeclared quality failures

The same local job59037/59040/59052 remains active; no duplicate launch/upload. Native, split-native and mapped completed768rows each. The later observation `heldout-v1/observation-20260929T081729Z.json` SHA337b06ed3231b8fb18b885e37f491268fcdd4d7b0c5f9e6b6fa393c3fbb937a3 records2,304combined rows and153wrong-source rows, noFAILED/finalDONE. Other controls remain pending. Remote inspection finds only protected25085/68068 with unchanged GPU capacity; `capacity-20260929T081729Z.json` preserves raw evidence. Protocol/candidate/data/gates remain unchanged.

Mapped strict exact-answer+EOS at90/256/512/1024 is189/177/176/168 outof192 (98.4375%,92.1875%,91.6667%,87.5%), versus native192/191/191/192. Native-minus-mapped gaps3/14/15/24 mean the frozen gap<=9 gate fails at256/512/1024; mapped>=173 also fails1024. Split-native generation/termination exactly matches native in all768cases. These complete groups already establish the corresponding empirical gate failures; the full eight-arm score and lifecycle audit are still pending. Do not stop required controls, tune on the test, loosen thresholds, or select another checkpoint from this heldout result.

Root `interim-mapped-reference-v1.json` SHAf48eaba7119bec1ec8f2dfeeb282309ca4a15a703731a4afb63333d9d7e00b48 and independent `independent-mapped-reference-review-v1.json` SHA6248235e9593aa5a7f0233eb9bd57a452f9a4a390233dbf70571e7309fa51692 agree exactly. The independent review verifies raw/semantic transforms and all per-row frozen checks, split parity, actual source-token hashes and mapped suffix-only target cache/decode geometry, plus immutable completed source/target/combined byte ranges despite later appends. Mapped raw SHA c545113b3125c4e5ea3d9741b8a5601867b427ce46c860a8d28a6c1635506ccd; split-native raw SHA8d702007cbd5c914e02a7398c9ecd931fee0884d3661a34dcb8ff70a458964e7. No speed or quality certification; mesh0/48.

A bounded conditional next proposal is `long-context-curriculum-v1/NEXT-CURRICULUM-CANDIDATE.md` SHA8b5eecbba7aed89614c9abaebd184487d9634e21f81d8343bc28d0e04f8b1f53. It suggests64new training and32new development factual documents, unchanged architecture/loss/optimizer, fresh originalv8 reset and512updates (two epochs over256prefixes), to test increased factual diversity at fixed training-update budget. This is a proposal, NOT a frozen protocol or launched run. First finish and audit wrong-source/zero/source-only controls; if they reveal mechanism failure, diagnose that before a diversity experiment. All current heldout original/swapped identities must be excluded from new train/dev; eventual evaluation needs fresh heldout cases. Exact storage feasibility remains unresolved: projected20.45GBcaptures plus checkpoints/journals and retained30GiBreserve must fit measured free space; current~53GiBfree is below the proposal's conservative55GiB estimate. Do not lower the existing reserve or delete frozen evidence to force it. Remote cache-tensor authorization remains separately pending.

### 08:41 UTC heartbeat: wrong-source control passes; remaining controls continue

Same local supervisor59037/driver59040/child59052 active, noFAILED or newGPUjob. `heldout-v1/observation-20260929T084129Z.json` SHA55b0d384d82a3c73dfd857dfca85fc3dafffbd0fe2d2f89c6330aba1888ac471 records3,072complete combined rows and619wrong-native rows. Four groups complete: native, split-native, mapped, wrong-source. Zero/no-context/sourcezero groups and final scorer/lifecycle remain pending. Fresh remote capacity evidence `capacity-20260929T084129Z.json` still has only protected25085/68068, free71,494/40,435/62,599MiB. All checked small scientific/data bindings unchanged; no private uploads.

`independent-wrong-source-review-v1.json` SHA9e01692125e81fcf51972dc37016c597730a6bd49fde59520063804f68024f02 audits all768raw/semantic rows in exact case order, scorer row invariants,768source forwards with actual swapped-token hashes and1,536suffix-only target/cache/decode hooks. Swapped exact+EOS at90/256/512/1024 is188/181/176/169 outof192; original answer retention0/0/5/3. All corresponding frozen thresholds (swapped>=154,original<=67) pass. This confirms this control group, not overall quality: the earlier mapped quality-gap failures at256/512/1024 remain fixed. Do not stop remaining controls or reselect the candidate.

The next-iteration storage audit `long-context-curriculum-v1/storage-feasibility-v1.json` SHAddff1b0741f82552701a193cc458b7fe535d275bd84de7e03142fe7141c0491f measured50.052GiBfree. Prospective uncompressed256captures+fivecheckpoints+journals estimate20.496–20.885GiB; with retained30GiBreserve and1GiBheadroom the deficit is1.444–1.833GiB. This is readiness, not missing local user permission: the audit's field `training_or_capture_authorized:false` meant execution gates not yet met. Existing local work authorization persists. Preserve the receipt as written and use this clarification.

A metadata-only lossless-storage feasibility probe was attempted without modifying existing files or persisting compressed caches. `lossless-storage-probe-v1.json` SHA25c1572caf4f2dde3251b59cdac0e1c9ef942ed8b7021a174fe8359cdbdd1fa0 deferred before reading shards after incorrectly applying GPU-model-launch70%free admission to this tiny CPU stream; no measurements/savings were claimed. Root clarified that GPU admission does not prohibit a bounded tens-of-MiB CPU operation with~11GiBfree. The single-shard follow-up `lossless-storage-probe-v2.json` SHAd322db2bcbc4666c4f64ee5083bc49958dc05708cadae23a668535190d7c2a01 succeeded: one prior1024-token shard174,575,317bytes compressed in-memory with standard-libraryzlib1 to143,329,314bytes (17.898% saving), then simultaneously decompressed to identical SHA/length/EOF. Single niced CPU process,512KiBboundedpieces, wall7.57s/CPU7.56s, RSSdelta27.6MB; no torch/models/GPU/network/sourcechanges/compressedfiles. Sample-only extrapolation is not a dataset-fit guarantee. No codec is integrated or approved for training. Future implementation, after current controls/audit, may explore losslessly compressed NEW captures with raw+compressed hashes/shape checks, exact roundtrip tests and full artifact/spool/checkpoint headroom; do not compress/delete current evidence or lower30GiBreserve. Existing research and remote pending tensor restriction remain intact.

### 09:07 UTC heartbeat: final sourcezero arm active; additive storage helper under review

Same local59037/59040/59052 active, noFAILED/newGPUjob/upload. Snapshot `heldout-v1/observation-20260929T090759Z.json` SHA40788b210c0a6d451ed089cb6da5ccdfa11b18bc6161ec3c4fd7e093820480fa records5,376combined rows (seven completed groups) plus37sourcezero rows. Final sourcezero group and fullscore/lifecycle audit remain pending. Frozen protocol, runner, launcher, scorer, cases, manifest and selection bindings unchanged. `capacity-20260929T090759Z.json` preserves fresh remote checks: only protected25085/68068, unchanged free71,494/40,435/62,599MiB, no remote task process. Separate training-cache payload approval remains pending.

New independent completed-group audit `independent-wrong-native-targetzero-review-v1.json` SHAa7a865f70b3531513fae1fa31caadc6111bb2d60d240ad604d06994dd42925a9 verifies all768rows per group, exact transforms/order/scorer invariants, actual swapped-full token IDs for wrong-native, and source hashes/suffix-only target geometry for targetzero. Wrong-native follows swapped answers192/192 in eachbucket and original0; targetzero original/swapped exact+EOS0eachbucket. All768targetzero physical pre-cache samples have content_abs_max exactly0. Those control gates pass; known mapped failures remain. No-context has completed but awaits final audit, as does sourcezero and the full run.

While the GPU run continues, a separate infrastructure-only helper is being prepared in `long-context-curriculum-v1/lossless-captures-v1/`. Root `CONTRACT.md` keeps existing artifacts immutable, requires byte-exact restoration with dual SHA/lengths, bounded streaming, exclusive publication, verified local spool cleanup, and caller-owned30GiBreserve/phase-peak admission. It does not change any active runner, data, loss, checkpoint or quality threshold. Source writer owns `capture_codec.py` and tests; independent reviewer owns its review. Initial source SHAe59ceed2a0305de2027405507f1758e793171d71079f097b0ac5253f9e1668f9, test SHA6d431521f46afbbcfa62fa77a55c08f520912c0d00c547cda627546812b1ce43 passed18CPUtests/Ruff/Pyright0 at root and author. Review is pending; do not integrate or use on real new captures yet. Root flagged bounded flush and failure-cleanup edges for review.

`lossless-captures-v1/INTEGRATION-NOTES.md` SHA19b4fb8501a82de1a57ef4b81351578230594b33a6a3ce8d34546b4ed1319b5b maps future additive capture publication and verified loader contexts without editing frozen modules. A new schema must bind raw+compressed metadata and existing scientific geometry; decoded mmap spool must live through the entire microbatch step and close before checkpoint publication. Actual compressed sizes or a conservative bound must cover rawspool/currentpartial/checkpoints/journals/concurrency headroom and30GiBreserve. No dataset/capture/training has begun for the proposed64-document candidate; final current controls and an independent completion audit remain prerequisites.

### 09:22 UTC continuation: lossless helper independently accepted for CPU readiness only

Final helper `lossless-captures-v1/capture_codec.py` SHAc911eccad4030874a3ad449ad24bf3d63aba5bdd0fcd7603d70fa42716d7b0e1 and tests SHA3423810eabb4fbf873dd88f5c286452d58652d33577e428622c695c45d5c4c01 pass23CPUtests, Ruff and Pyright0 at root and independent reviewer. `independent-codec-review-v3.json` SHAd8198f0fafc23e56c2409fe15847ba5328d16c760bca60002f6e8c5fd2bfe326 verdict APPROVE_CPU_CODEC_READINESS; `root-cpu-verification-v3.json` SHAa4fbc61a7abafd095bd283502d936b8b9b32f178a445ca434564fe308459ef7a preserves root commands/results. This is not integrated into any experiment and proves no real-corpus fit, GPU quality, or latency improvement.

Rejected sources/reviews remain under `rejected-v1-sources` and `rejected-v2-sources`, plus independent-codec-review-v1/v2.json. First review found an unbounded decompressor.flush output, pre-context descriptor leak, and publication cleanup failure. Second review (SHA7e76d70c10c1e16c6be60ef91e04f6e445b84c7b21970fb63ef947d2f2f0a96c) found the attempted inode-check/path-unlink rollback remained TOCTOU. Final implementation uses only bounded decompress output, explicit descriptor ownership, and an irrevocable successful hard-link commit: no destination stat/delete after commit. If owned-temp cleanup fails, `CommittedCaptureCleanupError` carries committed=True, metadata, destination and temp; future caller must record and reconcile that outcome without retrying or rolling back the destination. Current destination bytes must be verified before accepting because concurrent replacement is possible. Contract SHAd329b0086a4565471802942d29975fda413e85b1fe1b50fe640bf11ee4e2bcf0 and notes SHAc3445b9f2482e3ae17558a90b949a01c38ddb538b4552887152fad4ed19f67cd document these semantics. Cleanup failure can leave its reported owned temporary; account for it until confirmed removed.

Fresh `heldout-v1/observation-20260929T092212Z.json` SHAe94824c787d37d314616958b08a1ac47701e7098625c913f841d74bc7710f719 confirms same59037/59040/59052 alive,5,376combined rows plus442/768rawsourcezero, noFAILED/finalDONE, and all checked frozen small bindings unchanged. No new GPU job/upload/candidate data/capture/training. Finish current sourcezero arm and independently replay/audit all6,144rows, physical zeros, actual token/cache/source-only hooks, score, selection/data immutability, exit and lock release before advancing the conditional next candidate. Known mapped gate failures remain;0/48mesh paths qualified. Remote capacity and separate pending tensor-payload approval remain as recorded at09:08UTC. Heartbeat remains active.

### 09:51 UTC heartbeat: heldout finished; valid scientific failure, next candidate in CPU preparation

`heldout-v1/mps-v2` completed all6,144rows at Unix1790674283.3794692 with evaluation/driver/supervisor exit0. Root execsession18107 closedexit0. `process-release-mps-v2.json` SHAb220e5c1123b596ce40afb0ad55974baf183100e6c93d1ce47d72095bc9d6313 verifies59037/59040/59052absent and canonical lock available, unchanged device/inode, no unlink. No allocator-zero sample is claimed.

Independent completion review `independent-completion-review-v1.json` SHAaac21ee44f740981e15ed99247797cb6c7d2d8138f00804ac0e34f4031aa09eb verdict PASS_EXECUTION_VALID_SCIENTIFIC_FAILURE verifies exact transforms/order for8arms, all22,312target hooks and3,072source hooks, actual token hashes and source-only suffix/cache geometry,768physicalsourcezero-before-mapper and768targetzero-before-cache samples (allabsmax0), immutable candidate/provenance, final score/DONE/exit chain and16memorysamples (not hardwarepeak). Frozen combined SHAfc0e11c65b009cd9311b41baaf6efb55b02fd505ab5805673f6380a1da63249d; score SHAdd1d51264ba24a5d009b028ca7093466988b222f1f12736ce6f03709b7152089. Root independently replayed exact scorer; `root-score-replay-v1.json` SHA6493eb378f88d60f752fff13285f20827f88ad37e248025c7ea8d3499486d35c.

Native/mapped exact+EOS at90/256/512/1024:192/189,191/177,191/176,192/168 outof192. Gap gates fail256/512/1024, mapped minimum alsofails1024. Allcontrols pass: sourcezero0,targetzero0,no_context13perbucket, splitnative192exactmatches, wrongnative192swapped; wrongsource188/181/176/169swapped and0/0/5/3original. Failure is preserved; no checkpoint reselection, threshold change, broad-quality or speed claim.0/48mesh paths qualified.

This validates the conditional direction in NEXT-CURRICULUM-CANDIDATE.md; it does not itself launch another job. New `results/cross-family-20260925/long-context-diversity-v1/PLAN.md` fixes64train/32devfreshfacts, identicalloss/models/512updates, twoepochs, originalv8reset and losslessnewcapturestorage. First executable phase is capture-only; futuretraining is separately reviewed/frozen aftercompletecapturemanifest. Data agent owns prepare_data.py/tests and exclusive data-v1 after completedcontrolaudit; writerowns capture_storage.py/tests then capture_run.py/launch/tests; rootowns plan/protocol/capacity andfinalverification; independentreviewer reviews CPU artifacts. Storage initialreview found an ordinary exception aftercommittedmetadata mismatch; preserved under rejected-storage-v1 and independent-storage-review-v1.json SHAc83ad027becfeab69eca122ea6d453b220c6a1c7e076d87cf1275db944d46ed3, repairpending. Do notlaunchuntilallCPUreviews/admission pass. Exacttokengeometry budgetmustretain30GiBreserve, allremainingworstcasecompressedcaptures, spool/partial, fourfuturecheckpoints,1GiBheadroom andlogs; never assume samplecompressionratio.

Fresh remoteinspection at09:52UTC (`capacity-20260929T095130Z.json`) finds onlyprotected25085/68068, free71,494/40,435/62,599MiB,0%utilization, no taskjob. Separate tensorpayloadupload approval remains pending; no upload attempted. Localmemory85%free anddisk55,751,954,432B atobservation; exactnextphasebudgetpending. Keep heartbeatactive.

### Current active run: long-context-diversity-v1/capture-mps-v1

The new single capture-only MPS experiment launched at Unix1790676513.193852 (10:08:33UTC), execsession64317. Supervisor12788, driver12791, GPUchild12816; driverandchildshareownedprocessgroup12791. All3wereverifiedactive atstartup. **Do not duplicate, modify frozen inputs, or unlink the permanent MPS lock.** Newoutput `results/cross-family-20260925/long-context-diversity-v1/capture-mps-v1/`; stageoutput `capture/`. Supervisorfiles are `capture-mps-v1-{supervisor.log,launch.json,supervisor-exit.json}`. Childtimebound3600s, supervisor3900s; isolatedownedprocessgroupcleanup handles errors/timeouts. No training has run.

Exact `capture-protocol-v2.json` SHAcfb3ba60d6f9020c76f257c268448b4b66068ef69c00ea956ce080d84c8b69b5 was independently approved: `independent-capture-cpu-review-v2.json` SHAbe2dc941847494e01b6734e571de214e8857cf0629907c38b3205b41502f79a6. Independent33tests/Ruff/Pyright0/offlineCLIvalidation and134bindingoccurrences/124uniquefiles verified; rootfresh33capture/storagetests+unchanged5datatests andsamechecks in `root-cpu-validation-v2.json` SHA1a26fd2daeb86bf7ef9adb3ba84cf19c925bcdcbbff7264e8d41a3677648091a. Runner SHA758a94bc3893a2af3899372dbefa75b6b113d4b760d003837f0dffd6836b5a83, supervisor SHAbc8af807fa503d61fea280de231747b5f8567d02ed66cc78df425cde20efab39, tests SHA747531387b797e9043d7f7d2d976c261cd05923156c37463dc9aaaf99f6f772d. Storage SHAd9ca2035df50da6305583965ca735faff02f7617922fcae1603a65c6d42f902f independentlyapproved by receipt9346a230b8cfdcc6e5b2cb6c5f217797169ac6d9b08077b15c8ac0b7fa8e56f9. Approved codec sourcec911eccad4030874a3ad449ad24bf3d63aba5bdd0fcd7603d70fa42716d7b0e1 unchanged.

`data-v1` is fixed:64trainingfactsets/256prefixes,32developmentfactsets/128documents/1,024all-querycases, seeds20261005/20261006. Cases trainSHAcd6149c1ae5e7a49d255a60edb81f431de88b1523686ccf3ab6f819304c9fe7c; devSHAe1bdc3350fc0ca57b3befc2abb90b713525fb7189d295b80f42c0828587e25e8; manifestSHA6d7613c896e72b45fdf982dadcdece9839b67953969baf8281fb9be7c44c624e. Independentdatareview ddb44107e5406a22d4bdc8c4f495392c89a2d0f2cab6edc69f694e6663397c2e verified all69exclusioninputs/4,186prioridentities andbyte-exact fixedseed regeneration/tokenizer replay; originalandallqueryswapped variantsdisjointfromprior/train/dev. ExacttargetTsum120,220; rawtensors20,435,476,480B. GeneratorSHA8c9dd0c57bedc4557d3ffd452400e1c800fb96807bddd200deec1f8b9fe3bf33. Noheldoutcase outcomes were read tofilterdata. Original/factual/querymarginsarebalanced; wrong-answer distribution is inducedbyswaps andnotclaimeduniform.

Newphasebudget55,566,004,489B explicitly includes30GiBreserve,20,710,233,905Bworstcasecompressedcorpus (rawtensorgeometry+1MiBserializationallowancepershard thenzlibbound),175,622,144Brawspool, fourfuture331,760,758Bcheckpoints,1GiBheadroom,64MiBlog/metadataallowance. Currentpartialalreadycountswithincorpus; hardlinkpublishdoesnotduplicatethepayload. Noempiricalcompressionratioassumption. Actualadmissionfree56,793,772,032B/memory86%; checksrepeat aftermodelconstruction andbeforeeachprefix. Pre-savecompaction ensures logicaltensorbytes=backingstoragebytes; finite/geometry/dtype/token checks remain. Actualsource+targetB1/no-cacheprefixIDhashhooksrecordedfor everycapture. Finalmanifestpublicationfollowssharddecodeverify,cleanup,frozenparams/checkpointandprospectivemetadatabudgetchecks. Thesearecaptureproofs,notinferencesource-onlyprooforquality.

`capture-mps-v1-startup-observation.json` SHA1b50ebf93c1cb1b8421bb3c8816f0201ed1afa0124ae823b4da72734ca4e8c5d records3compressedshards,3progressrows,6source/targetforwards,noFAILED/noDONEatUnix1790676549.891448. LaunchreceiptSHA12b9e0417ea574618de4f9b942ddf81b2c5b8ba65352375f6960a161c78f0ed9. This is operationalstartup only; entirecorpus and lifecycle remainpending.

Preserve rejectedstorage-v1 and rejected-capture-protocol-v1 sources/reviews. Initialcaptureprotocol-v1SHA866829408e339d3eb9321b0fce8bf10dd0a0d6f69a2be31d7e1ed79b7bd4de0a was notlaunched: twoHIGHreviewfindings(post-commitfailureevidencemissing, finalmanifestpublishedbeforefinalinvariantchecks) werefixedbeforev2. Reviewv1SHAb474f785463fd622d7ac7a7ad23e9e2f345f1afb476e443b807eb67c95aa1b7d. `protocol-v2-builder-report-failure.json` preserves a harmlesspost-writeCLIreportfailure: relative --output couldnotbeformattedrelativetoabsoluteROOT afterthecompleteprotocolwasclosed. RuntimeartifactbindingsandCLIvalidationpassed; builderkeptfrozen, useabsolute --output onfuturecalls. NoGPU/dataoutcomeoccurredinthatreportingfailure.

Next: when this run finishes, independently verify every256shards' dualhash/byte restoration/geometry/caseidentity, all512source/targetcaptureforwards, manifest/DONE/exit/frozenbindings andownedPIDs/lockrelease. Preservefailedoutputifany. FuturetrainingisNOTyetimplemented/frozen/launched: follow PLAN.md originalv8reset/freshoptimizer,512updates=twoepochs over256prefixes with8questions each, samearchitecture/loss/kernels, milestones0/128/256/384/512 andunchangedselectionrule. Separatetrainingprotocolmustbindcompletedcapturemanifest andcontextmanagedloader lifetime (fullmicrobatch+MPSsync+dropcapturerefs insideopen_verified). PredeclareddevelopmentcountgatesinPLAN; total14,336unique measureddevrows withsharedfixedreferencesexplicit, nofakeindependentreplicates. Completecontrolsandfreshheldoutrequired; currentfailedheldoutremains excluded.0/48meshpathsqualified. Keepheartbeat active; remote separate4GBtensorpayloadapproval remainspending andbothprotectedservicesuntouched.


### 10:53 UTC heartbeat: diversity capture completed and audited

The capture-only run finished at Unix1790677952.788851 with256/256shards and driver/child/supervisor exit0. Independent completion review `../cross-family-20260925/long-context-diversity-v1/independent-capture-completion-review-v1.json` SHA2ab7fcc6f7d1f9df7a382e8de8bd187611beeea1da028657d2b0ee85daa8fcb9 accepts capture execution only: every compressed and restored raw digest/length, CPU BF16 geometry/finiteness, all512actual-token captureforwards,256progress rows,134bindingoccurrences/124uniquefiles and lifecycle pass. ManifestSHA057480920e2a0c5d83172c5974b9920be5165167e569c15366c7aa50acf9689c. Storedcompressedbytes16,794,142,680 versus serializedraw20,436,002,048; this is lossless storage savings, no model-quality or inference-speed claim. Allscratchremoved.

Root `capture-process-release-v1.json` SHA482df6b004e6e50fb22398733b496040ce0bce2171de4aa4885ab8df71773059 verifies PIDs12788/12791/12816 absent, permanentlocksameinode acquired/closed withoutunlink;exec64317completedexit0. Remote capacity snapshot105300Z still onlyprotected25085/68068, no taskjobs; no upload.

Nexttraining implementation is being prepared additively under diversity-v1/training-v1. Root owns builder/protocol/operationalcontract, length_memory_probe runner+launcher+tests, length_curriculum_data scorer+tests, local_probe_review independentaudit. No newGPU job yet. Admission retains30GiBreserve plus4x320MiBcheckpointlimits,174575621decodedspool,256MiBtrainingjournals,1GiBheadroom =35,071,184,901B. This separately accounts newcheckpointprovenance and evaluationjournals withoutalteringcapturebudget. Freeze/test/review exactprotocolbeforelaunch. Fulltask0/48qualified; previousheldoutfailuresandremote4GBtensoruploadrestriction remainunchanged.


### Current active run: diversity-v1/training-v1/mps-v1

A single reviewed MPS experiment launched at Unix1790680025.595113 (11:07:05UTC), execsession81472. Supervisor24201/driver24204/child24232 are active; driver+child processgroup24204. Output `../cross-family-20260925/long-context-diversity-v1/training-v1/mps-v1/training/`; supervisor log/launch/exit in its training-v1 parent. Never duplicate or modify frozen inputs. Childtimeout43,200seconds,supervisortimeout43,500. Admissionfree38,598,438,912B versus35,071,184,901required,85%memoryfree. CanonicalMPSlock preserved. Actual runtime.json verifies bothmodelsonmps:0, sourceBF16/SDPA, targetFP16/eager, FP32rank64mapper, unnormalizedoverlap, Torch2.9.1/Transformers4.57.3/Python3.11.4.

Protocol-v1 SHA7ce4dfe5d5517a0fa932f784b96434e7d8b2908cbd0871c2d88a8d93355028ba,40,409B; runnerfdbe3b66a2625f2dccd744463f1bbe031a9cff0ce039c3b4cf3a2850e8f294ed; launcherefe2df026e6c335891c93cea7065cd09e031496427f7b52527fea9487abbbbf5; scorer340a4cdd7835e017f36c825f221e2ada7ec3e78eb1a574741c5c5355acd121d1. Exact independent CPU review `independent-cpu-review-v1.json` SHAa9afcb099f6e4a697dec540412b974ec82d5324572925296e8320aa40fc1b10a approves155rehashedboundfiles,30tests,Ruff,Pyright0,exactofflineCLI,resource/lifecycle and execution invariants. RootvalidationSHA12262bb682d12a895d3b6a0351b4f590893c2975b6536df0ab72c09baa128e9f independentlyagrees. This is CPUreadiness, not qualitycertification.

Startup `startup-observation-mps-v1.json` SHAc02deb7c25abebf4790e0e5ae8cd4634e73c576845b9d8b87f1c056a142e926e records24completebaseline selectionrows,25sourcehooks/54targethooks, noFAILED/finalDONE, all3PIDsactive. These are partial operational counts only; no optimizerupdate/accuracyclaim at startup. Firstbaseline evaluation has1,024cases; then512updates/4,096questions over two full256prefixepochs. Five mapped selectionmilestones0/128/256/384/512; baseline originalv8referenced,4exclusivecheckpointsretained. Selectionaccuracy usesstrictanswer+EOS andmeanfirsttokenNLL fromsemanticrows (legacyrawnormalizationflags preservedonlyinrawfiles). Eachmeasurementimmediatelyundergoesfullevidencevalidation; invalidfirstarmfailsbeforefurthertraining. Actual4,096trainingtargetforwards are boundto8packedquestionID/cachepatterns perupdate; zero sourceforwards duringcachedtraining. Decodercontext staysopen throughmicrobatches/optimizer/MPSsync/refdeletion, thenspoolsremovedbeforecheckpoints. Runtime/basefrozen checks andoriginalv8rehashfinishbeforecompletion.

Prospective control-scope clarification in bound `EXECUTION-CONTRACT.md` was independently accepted BEFORE newtraining/developmentoutcomes: mapper-dependent wrong-source longswap>=208/original<=88 andsourcezerooriginal<=88 gate SELECTED mapper only; baselinecontrols remainmandatorycompleteaudited/descriptive. Closestpriorcurriculumscorerhasthesamecandidate-onlyinterpretation. This resolved ambiguity betweenmeasurementaccountingandadvancement withoutchanginganythreshold/data/selection. The originalcapture-boundPLAN remainsunchanged. Initialboth-modelscorer+tests preserved in rejected-scorer-v1; review independent-scorer-review-v1.json. Intermediate acceptedscorerpreserved in pre-provenance-scorer-v2 beforeaddingmeasurement-label crosslinkrequirements. IndependentrunnerHIGH postcommitfailureambiguity ispreservedin rejected-runner-v1 andindependent-runner-review-v1.json; repaired exceptions durablyrecord committedcheckpointdestination/temp/hash/bytes/step/reason/retryfalse, withno rollback/retry.

Final14,336unique measuredrows are5selectiongroupsx1,024 +5sharedreferencegroups(native/split_native/wrong_native/targetzero/no_context)x1,024 +baseline/selectedwrongsource+sourcezerox1,024. Reusebaseline+selectedmappedselectionrowsandsharedreferencesexplicitly; nofakeindependentreplicates. Frozen scorer `score_development(cases,measurements,selected_step=...,reuse=...)` consumes14complete measurement JSON files, eachwithsemanticrows/target/source/physicalzerojournals. Groupkeys `selection-step-00000-mapped`,00128,00256,00384,00512, `reference-native`, `reference-split_native`, `reference-wrong_native`, `reference-targetzero`, `reference-no_context`, `baseline-wrong_source`, `baseline-sourcezero`, `selected-wrong_source`, `selected-sourcezero`. Checkactualcode for exactfullnames. Baseline+selectedreportreuse is `measurement-reuse.json`; frozen winner is `selection-frozen.json`; finalscore `development-score.json`. Completeallcontrols/replays/provenance/CPUaudit/lifecycle before newfreshheldout. Currentfailedheldout remains excluded and unqualified. No servinglatency claim.

Remote taskGPUjobs remainabsent, protectedservices25085/68068unchanged. Separate4GBtraining-cacheuploadapproval stillpending; don'tbypassit. Originalcode/config/evaluploadauthorizationpersists. Four-modelmeshstill0/48qualified. Keepheartbeatactive andstayquietduringunchangedprogress.


### 11:29 UTC heartbeat: existing diversity run training; baseline audited

SamePIDs24201/24204/24232 active; noFAILED/finalDONE, no duplicatejob/upload. Rootobservation `diversity-v1/training-v1/observation-20260929T112930Z.json` SHAc704458c72d6868a53da78b32055ac1b7e07a625f9f3e05460a34a446c776594 verifies75completeupdates/600questions/600actualtargethooks in frozen firstepochorder, finitegradient/lossrecords, zero training-sourceforwards,134unchangedsmallbindings;memory2559samplesarenothardwarepeaks. Latestadmissionfree38,000,447,488B versus35,071,184,901required. Runcontinues; donotalterinputsortuneonpartialresults.

Independent baseline-only review `independent-baseline-review-v1.json` SHA546b88982a944aae727086a7e44422e015a2898dea71cdf10a947ac1be4f1075 verifies1024strictmappedselectionrows,2165targethooks/1024sourcehooks, exactraw/semantictransformandstrictstep0selectionmetrics, actualIDs/suffix-only/cache/decodegeometry,runtimebindings. Resetv8descriptivemappedcounts251/201/186/164of256 at90/256/512/1024,total802/1024,NLL1.161992546863408. Candidate/controls/advancementarepending;these are baseline developmentcounts only. MeasurementSHA2045949661d64353597dbe1db4132eb8f32fdcf891d5eaf49a304c7afce16c13. Allfullruncontrolsremainrequired.

Remoteinspection againfindsonlyprotectedservices25085/68068,71,494/40,435/62,599MiBfree,0%utilization,no taskGPUjob. Separatecache-tensoruploadapprovalstillpending; originalcode/configscopevalid.0/48qualifiedpaths. Quietcontinuationwhileprogressunchanged.


### 11:52 UTC heartbeat: first diversity checkpoint improved development accuracy; full run continues

The same MPS supervisor24201/driver24204/child24232 remain active, with no FAILED or final DONE. Completed step128 evaluation has1,024 mapped cases; total completed unique measurements2,048/14,336 including baseline. Current progress snapshot is202/512 updates (1616 supervised questions), continuing the frozen schedule. No job duplicated, code changed, upload attempted, or selection made. Observation `../cross-family-20260925/long-context-diversity-v1/training-v1/observation-20260929T115200Z.json` SHA24b59769eb76dc24948ba81e9f6bd122b82feae09182ea243544605b20978f85.

Independent reviewer receipt `independent-step128-review-v1.json` SHAca8763e55619d84b863f4854a436fa336f9d17163c2056b76b98d35de66cdc24 passes milestone execution only: exact1,024-case order, raw-to-strict semantic transformation,2,048 target hooks and1,024 source hooks, actual token/cache/decode evidence, source-only recipient suffix, runtime/protocol bindings and candidate/checkpoint metrics agree. At90/256/512/1024 tokens the strict exact+EOS counts are255/236/227/226 of256, versus baseline251/201/186/164. Total944/1,024 (92.1875%) versus802/1,024 (78.3203%); mean first-token NLL .23572804316464824 versus1.161992546863408. These are development results from the same32 base documents, not independent1,024-document evidence or quality certification. Final selected checkpoint, native references, wrong-source/source-zero controls and fresh heldout remain pending; no speed claim.

Root `root-first128-training-audit-v1.json` SHA4d10844f1258bb9ca223047d4ca97718ef21a4270213338ec332d1fe5586de8c independently replayed the first128 schedule entries and all1,024 training target input hashes by CPU tokenization of suffix+gold answer, verified B1/cache geometry/query order, finite gradients/losses, eight target forwards and one optimizer update per prefix, and zero source-model training calls. CPU-only checkpoint audit verifies step128/rank64/shape, finite tensor values with original v8 state geometry/dtypes, exact expanded seen-case/prefix provenance (3,852/2,688), unchanged original v8 bytes and134 small protocol bindings. Checkpoint331,969,187B SHA dc5f43816ad167e3ebe6d01a0afcc1aa50b0190b27a3a99a53d5e5cfb44b7051. No GPU/model/capture loads in this root audit.

Fresh remote capacity `capacity-20260929T115200Z.json` SHA1f4957279a5e537b09519d3afc159d1aa2e55d9a8504a119594a4f2f7c5dd481 still shows only protected25085/68068, free71,494/40,435/62,599MiB and no task jobs. Separate~4GB cache-tensor upload authorization remains pending; approved code/config scope remains valid. Preserve all failed heldout evidence and frozen current inputs. Next: continue scheduled checkpoints256/384/512, freeze selection before controls, then independently replay complete14-group scoring and lifecycle. Keep heartbeat active;0/48 mesh paths qualified.


### 12:18 UTC heartbeat: first full training epoch audited, step256 development milestone complete

Same supervisor24201/driver24204/child24232 are active with no FAILED or final DONE; no duplicate launch or upload. Snapshot284/512 updates (2272 supervised questions) is in epoch2. Three completed mapped milestones give3,072/14,336 unique measurements. Observation `../cross-family-20260925/long-context-diversity-v1/training-v1/observation-20260929T121830Z.json` SHAfdb108969e3fb228ae8775ff61e6d34f94cc1b1a5bc1252ea8875ac27ddb43b9.

Independent `independent-step256-review-v1.json` SHAcde7937d116cb4eb186427610df5570379b23b3bd297b491dc2359bf92533d46 passes milestone execution only. All1,024 cases, strict raw-to-semantic transform,2,048 actual-ID target/cache/decode hooks and1,024 source hooks, runtime/protocol and candidate bindings agree. Exact+EOS at90/256/512/1024 is255/245/238/236 of256; total974/1,024 (95.1172%), NLL .13390490410748457. Baseline total802; step128 total944. These repeated development cases derive from32 base documents and do not certify quality. No checkpoint selected yet; continue scheduled384/512 and then all controls.

Root `root-first256-training-audit-v1.json` SHA0123b92a0a466cb20ec16bc2f7cc3dae4f25190d5a7e8ed6d63e4e8c64c79518 verifies the complete first epoch: all256 prefixes exactly once,2,048 training target inputs independently retokenized on CPU, correct query/case/cache/order, finite gradients/losses, eight questions/one optimizer step per prefix, zero training source forwards. Prior128 journal prefixes remain unchanged. Step256 checkpoint331,969,187B SHA fe6b451e518895ca1470c9011b9b14dce70e95c26f78f00ddec089471f1bbaae has finite tensors, unchanged geometry/dtypes, exact expanded provenance, and unchanged original v8 hash;134 small bindings rehashed. This audit loaded no GPU model or capture.

Fresh remote inspection receipt `capacity-20260929T121830Z.json` SHA1bcac43af503f9486179dad07fd63517929a6b717f50c22abbce6b413f1cb782 shows only protected25085/68068 and free71,494/40,435/62,599MiB, no task process. Separate4GB training-cache tensor upload approval remains pending; no bypass. All recorded local resource admissions pass. Final controls, full scorer/lifecycle audit and fresh heldout remain necessary before advancement;0/48 mesh paths qualified. Heartbeat remains active.


### 12:41 UTC heartbeat: unchanged healthy run; first384 training updates audited

Same MPS supervisor24201/driver24204/child24232 active, no FAILED/final DONE, no duplicate launch or upload. Training snapshot384/512 updates (3072 supervised questions). Step384 raw evaluation1024/1,024; completed selection measurement files4, with step384 evaluation explicitly outside this heartbeat's audit. Do not infer quality from partial rows. Observation `../cross-family-20260925/long-context-diversity-v1/training-v1/observation-20260929T124130Z.json` SHAd9a2a5508306170e3c9bf5d876d89cf8aa3d6b1246bc7077ea6ea20b1a312598. Latest audited development result remains step256974/1,024; no final selection or advancement decision.

Independent `independent-first384-training-review-v1.json` SHA9061eddef8969084d2d79e219f96ab991948d6b637f6b9cb32c82f7b68f2e55b passes execution only: prior first256 gradient/target journal prefixes unchanged; newly audited updates257–384 follow exact epoch2 schedule with128 unique prefixes,1,024 independently retokenized B1 target inputs, exact case/query/input hashes/cache lengths, eight questions and one optimizer step per prefix, finite losses/gradients, zero source training forwards. Together with prior root audit,3,072 training target forwards across384 updates are checked. Step384 checkpoint331,969,187B SHA69bf07ece32adffcb24792aee00d1764913065f74791ed369623dadeca7e6be3 has finite CPU tensors, rank64/shape[22,512,36,2048], v8 geometry/dtypes and exact model/alignment/provenance (3,852 seen cases/2,688 prefixes). No model/capture/GPU execution in the audit. Root replayed journal-prefix and checkpoint hashes; `frozen-bindings-20260929T124130Z.json` SHA77048ac9f36b2831c6d7fe3e0f075dd7735bf981b9e230801e0637e1803fbaa3 verifies134 small bindings plus previous completed step128/256 evidence unchanged.

Capacity receipt `capacity-20260929T124130Z.json` SHA767874b897892f6186e61a9ffd3cf87af26bbbb1e8303af8c7adfed7087f5cdd still shows only protected25085/68068 on remote hosts, free71,494/40,435/62,599MiB and no task jobs. All local recorded resource admissions pass. Separate4GB training-cache tensor upload approval remains pending. Preserve current run and failed heldout evidence. Next: audit completed step384 mapped measurement when published, then complete512 updates, final selection, all controls and full scorer/lifecycle audit before fresh heldout. No route or speed certification;0/48 mesh paths qualified. Quiet continuation while the run progresses.

Step384 measurement was published before this heartbeat ended. Root immediately replayed the frozen full case/evidence scorer and exact raw-to-strict transform, candidate/checkpoint metrics, and actual source/target global journal segments. `root-step384-milestone-review-v1.json` SHAf79755c955d441d4da99530e9a9535c9ba76086194f658ae8125e04d9689201b passes root milestone execution only; independent final completion review still required. Strict exact+EOS255/243/236/234 of256 at90/256/512/1024; total968/1,024 (94.53125%), NLL .2112007872770756. This is six fewer correct development answers than step256974/1,024; preserve both, continue the predeclared schedule and do not tune, select early or infer heldout quality. Four mapped milestone measurements now complete (4,096/14,336 unique rows); snapshot403/512 training updates. Step512 and all controls still pending. Previous observation remains an immutable earlier snapshot; this addendum and status record subsequent completed-measurement audit.


### 13:07 UTC heartbeat: all training complete and audited; evaluation continues

Same supervisor24201/driver24204/child24232 active, no FAILED/final DONE, no duplicate launch/upload. All512 training updates and4,096 supervised questions complete; both256-prefix epochs covered with16 questions per prefix. Step512 raw mapped evaluation953/1,024, not yet audited in this observation; phaseselection-step-00512-mapped. Completed measurement files4 (4096/14,336 unique rows). Observation `../cross-family-20260925/long-context-diversity-v1/training-v1/observation-20260929T130700Z.json` SHA2b94dc8fb90441255e6f2635cc3e598b45295ef7f79d85d1fd53385a942a23e1. Training completion does not certify quality or complete the experiment.

Independent `independent-training-completion-review-v1.json` SHAfd4df5169516d11a933d3767f16a3e2ac0206c1151d8a98ea56d8aa97e8b4cb4 PASS_TRAINING_EXECUTION verifies final128 updates385–512: exact epoch2 order,1,024 independently retokenized B1 target input hashes/query/cache geometry,8questions/1optimizer step per prefix, finite gradients/losses, zero source-training calls. Previous384 prefixes are unchanged, so the audit chain covers all4,096 actual training target forwards and full two-epoch coverage. Final checkpoint331,969,187B SHA80d970f6490e3eb128d0da6677be88faef506f48f20fb657d6274a7495c00087 has finite CPU tensors, rank64/shape[22,512,36,2048], exact model/alignment/state geometry/dtypes and v8+train/dev provenance (3,852 cases/2,688 prefixes); original v8 hash unchanged. This CPU audit loaded no model/capture/GPU. Root rechecked complete gradient/target journal digests and checkpoint/progress hashes.

`frozen-bindings-20260929T130700Z.json` SHAd68623413970b20e193f07cabc76ed449ae702636abc5fe9c498162e9d272752 rehashes134 small bindings and prior completed0/128/256/384 candidate metric/checkpoint consistency. All local resource admissions pass; final checkpoint leaves0 remaining. Capacity receipt `capacity-20260929T130700Z.json` SHAd9056aa7cdebf27cde25ac0c7bdbec191982690e664a38e47d594cc4570508e4 shows only protected25085/68068, free71,494/40,435/62,599MiB and no remote task process. Separate4GB training-cache tensor upload approval remains pending. Next: audit completed step512 measurement and deterministic frozen selection, then all shared references and baseline/selectedwrongsource+sourcezero controls, full14-group score/reuse/provenance/lifecycle review. Fresh heldout only after passing final development gates. Preserve failed evidence;0/48 mesh paths qualified. Heartbeat remains active.


### 13:31 UTC heartbeat: checkpoint selection frozen; native reference complete

Same MPS supervisor24201/driver24204/child24232 active, no FAILED/final DONE. Step512 mapped evaluation completed; frozen rule selected step256 (974/1,024 exact+EOS,95.1172%, NLL .13390490410748457) before reference/control execution. All5 checkpoint selection groups and native reference complete:6,144/14,336 unique measurements. Split-native snapshot231/1,024 remains partial and unqualified. No duplicate launch/upload. Observation `../cross-family-20260925/long-context-diversity-v1/training-v1/observation-20260929T133130Z.json` SHA5f96b82bf7c364ce00088c438b168d148c3b862f0792be3ac962390e7aa46ec4.

Root `root-selection-review-v1.json` SHA9202bf3625fc30e650c7f8a548f58c825ddeb84911eb6fa778fb73324296f17b independently recomputes strict exact+EOS and NLL for all5 milestone candidates, verifies every checkpoint hash, and exactly replays accuracy/NLL/earliest tie ordering. Selection `mps-v1/training/selection-frozen.json` SHA550ce3135e8ba7802c32f1de5a75ba3684d89af81e4144f865bb0e6fcb200158 names step256 checkpointfe6b451e518895ca1470c9011b9b14dce70e95c26f78f00ddec089471f1bbaae. Hash-bound runner writes selection then loads checkpoint before references; filemtime1790687532.1491332 precedes first native-resultlog1790687532.859627 as corroboration. Selection is still unchanged; final post-control immutability check remains required. All134 small bindings and completed training journals unchanged.

Independent `independent-final-milestones-native-review-v1.json` SHAeaddfa43562e03da269099c88c9767ae3c54debc9311f511822f15e94e16c180 PASS_COMPLETED_MILESTONES_NATIVE_EXECUTION verifies step384,step512,native groups: each1,024 rows, exact raw-to-strict transform/order, actual-ID/cache/decode hooks and exact immutable global journal segments. Mapped groups each2,048 target/1,024 source hooks with suffix-only recipient; native2,048 target/0source with native full geometry. Step384 exact255/243/236/234,total968,NLL .2112007872770756; step512252/242/238/231,total963,NLL .27869474162862157. Native256/256 in everybucket,total1,024,NLL .0012272044280901007; native>=244perbucket gate passes. Selected step256255/245/238/236 leaves native gaps1/11/18/20 of256 (0.39/4.30/7.03/7.81 percentage points). This is development evidence, not preserved-quality certification or fresh-heldout proof. Keep earlier checkpoints/failed evidence unchanged.

Capacity `capacity-20260929T133130Z.json` SHA42a477bc3ca5559b5751513697358a8b84f43b59f92b376853bf039443b995f0 finds only protected25085/68068, free71,494/40,435/62,599MiB and no remote task job. Local admissions all pass. Separate4GB training-cache tensor upload authorization still pending, no bypass. Next: complete split-native,wrong-native,targetzero,no-context,baselinewrong-source/sourcezero and selectedwrong-source/sourcezero; independently replay all14 groups with explicit reuse and final gates/lifecycle before fresh heldout. Training remains complete but experiment/task incomplete;0/48 mesh paths qualified.


### 13:56 UTC heartbeat: split-native control passed; same run continues

Same24201/24204/24232 active with no FAILED/final DONE, duplicate launch or upload. Seven complete measurement groups give7,168/14,336 unique rows; wrong-native snapshot402/1,024 remains partial and excluded. Selectionstep256 SHA550ce3135e8ba7802c32f1de5a75ba3684d89af81e4144f865bb0e6fcb200158 unchanged. Observation `../cross-family-20260925/long-context-diversity-v1/training-v1/observation-20260929T135601Z.json` SHAdb5fcdc44337050bc80675465675a731c7adbb1d56497303128c57534d416cb6.

Independent `independent-split-native-review-v1.json` SHA53b41736e899de3b29940a7e6f0f7346d18e14fcfa9e3cf47c0edb83fd0039d6 PASS_SPLIT_NATIVE_CONTROL_EXECUTION verifies all1,024 cases, strict raw/semantic transform,3,072 actual-ID target hooks (native prefix prefill→suffix with cache→decode),0source hooks, exact global journal segment, and unchanged selection. Generated tokens plus termination match ordinary native1,024/1,024 (256/256 each length); the predeclared all-match reference gate passes. Exact+EOS also256/256 eachbucket. This is control validity only and does not demonstrate transfer quality or qualify any route. Mapped selected development remains974/1,024 versusnative1,024/1,024, including the known long-context gap.

Root `frozen-bindings-20260929T135601Z.json` SHA090457c0c1276398dbdc47d58f9f2b61c66a2eed308f4257ac4d931fc15e38fe rehashes134 small protocol bindings, all5 mapped measurements/native, immutable training journals and selection; unchanged. Root also rechecked split-native artifact/journal-prefix hashes. Capacity `capacity-20260929T135601Z.json` SHAcbed805e69d516457d1e658b47cfd03669810e2ba393fe4ffcaae96a7cd211fa again shows onlyprotected25085/68068, free71,494/40,435/62,599MiB and no task jobs; local recorded resource admissions allpass. Separate4GB tensor upload approval stillpending; no bypass. Next: finish/audit wrong-native, targetzero/no-context, baseline and selected wrong-source/sourcezero; full14-group scorer/reuse/selection-immutability/lifecycle review before fresh heldout. Keep heartbeat active and preserve all evidence;0/48 mesh paths qualified.


### 14:19 UTC heartbeat: wrong-native control passed; target-zero evaluation continues

The same supervisor24201/driver24204/child24232 remain active in the capacity snapshot, with no FAILED or final DONE. Eight measurement groups are complete (8,192/14,336 unique cases); target-zero has 622/1,024 raw rows at observation. No new job, upload or change to frozen experiment inputs. Observation `../cross-family-20260925/long-context-diversity-v1/training-v1/observation-20260929T141901Z.json` SHAc7861ebbfc86c9a17a943222945b702926f97229cf1b311f2fc93a10c1ed2d90.

Independent `independent-wrong-native-review-v1.json` SHA85ff57a9ccea1eda74b4dfa60acea1859abfe302fd77aea80bf7bfb3ae8f398c passes reference-control execution only: all1,024 cases exactly followed swapped facts and terminated (256/256 in every length bucket), with zero original-fact answers. All2,048 actual target input/cache/decode hooks agree; zero source hooks, exact strict transformation and global journal segment verified. The predeclared wrong-native threshold244/256 each passes. This establishes reference counterfactual validity, not transfer quality. Root rechecked receipt, measurement/raw/summary and journal hashes.

Root `frozen-bindings-20260929T141901Z.json` SHA0a854d727709e335b1f3e3a9322471d8ad0f257a25537c4bc6b64f845bcea813 verifies136 unique bindings below64MiB (including the larger train/development case files), unchanged frozen step256 selection and complete training journals. Physical target-zero partial journal has 623 complete entries, all actual target_content_abs_max0.0 with exact ordered case IDs and measurement labels. Partial accuracy is not scored; complete target-zero and all later controls still require full frozen scorer/audit. All recorded resource admissions pass; latest free34804793344B exceeds required33729007621B. Memory samples are not hardware peaks.

Capacity receipt `capacity-20260929T141901Z.json` SHAfc7dc0cbdf690ae6df53472daa1ce761bf1bbcadbbb3ea86bf2a2832205b1b47 again shows only protected remote services25085/68068, free71,494/40,435/62,599MiB and no task GPU jobs. Separate training-tensor upload authorization remains pending; no bypass. Complete target-zero/no-context and baseline/selected wrong-source/source-zero, then full development/reuse/provenance/lifecycle audit before new fresh heldout. Preserve all failed evidence and keep the heartbeat active;0/48 mesh paths qualified.


### 14:57 UTC heartbeat: disk admission stopped evaluation; additive recovery in preparation

The original diversity training run stopped at14:37UTC before reference-no_context: free33,723,490,304B was5,517,317B below its33,729,007,621B training-phase requirement. All512updates and nine complete groups (9,216/14,336rows) remain intact, including frozen step256 selection. Child, driver and supervisor all exit1; original FAILED/exit records are preserved. Owned PIDs24201/24204/24232 are absent and exec81472 completed exit1. Same permanent MPS lock inode acquired/released withoutunlink; no allocator-zero claim. `failed-process-release-v1.json` SHA507349239ad34945978a7480410fa5e1ded154587d6da97a83e683aebada537f and observation `observation-20260929T145731Z.json` SHA0559e78ff86abe4792490ed4f83268ae8db054b26d82c791a2535b895e757760.

Independent `independent-targetzero-failure-review-v1.json` SHAe16bd027332f733d1a0d0fd40444a54d778daed5b74fa4339880f379ace01037 validates all1,024 target-zero cases,8,192actual target and1,024source hooks, exact raw-to-strict rows and global journal segments, and1,024physical pre-cache zeros. Exact+EOS0/256 eachbucket; sharedtargetzero<=88 gate passes. Frozen selection unchanged. Root rechecked all artifact/failure/journal hashes. This is referencecontrol validity, not transfer quality. Remaining5groups/fullscore stillpending.

Separate `evaluation-recovery-v1` is being implemented/reviewed without changing frozen original code/data/results or scientific gates. It will reuse nine bound completed groups, run only remaining no_context/baselinewrongsource+sourcezero/selectedwrongsource+sourcezero, and use the unchanged scorer with explicit reuse. Eight separately accounted native parity probes must reproduce original tokens/termination and NLLwithin1e-6 before controls. Evaluation budget retains30GiB reserve+256MiB newjournals+1GiBheadroom; no decoded training spool or checkpoint writes. New output/process/lifecycle only after CPU validation and independent review. No recovery launched yet at this observation.

Remote capacity unchanged: only protected25085/68068, free71,494/40,435/62,599MiB, no taskGPUjob. Separate4GBtrainingtensoruploadpermission remainspending; no bypass. Fulltask0/48qualified; heartbeat staysactive.


### Recovery launched at 15:08 UTC; native startup parity passed

A separate reviewed evaluation-only continuation now runs at `../cross-family-20260925/long-context-diversity-v1/training-v1/evaluation-recovery-v1/mps-v1/evaluation/`. Supervisor4826/driver4829/child4867, driver+child PGID4829, execsession71679; start1790694480.4055622. Never duplicate it or modify frozen inputs. Original24201/24204/24232 are stopped and original FAILED/exit evidence remains unchanged. New childtimeout21,600seconds/supervisortimeout21,900; same permanentlock inode. Admissionfree36,916,740,096B vs33,554,432,000 required,87%memoryfree. Budget retains30GiBreserve+256MiBjournals+1GiBheadroom, credits only committed recovery-output bytes againstjournalallowance, creates no training spool/checkpoint. All startup admissions pass.

Frozen recovery `protocol-v2.json`47,159B SHAe469384d8d8298f125955dcb3cf4e1dd8e8311194e8ff05ff02a27557a6c1949 binds runner309cef1a8f4fb88e95f28dbbaf335e0f8ef5312b7176ac02da3d3a410e8d17e9, launcher8d0884ad801bf5c1a4f3ff80bf45e83b15cc27ca6db66a697aa5282a2563281b, tests5ef4cd2cd0f953fba208c4130962081e8b7745d5c5b6fcd0b4876551b258117f, original scorer340a4cdd7835e017f36c825f221e2ada7ec3e78eb1a574741c5c5355acd121d1. Independent `independent-cpu-review-v2.json` SHA9c79e9ce9a97913d0263973d6a88d2119e23e0f7378addd68340489f5bdabe2e APPROVE_CPU_READINESS:13focusedtests,Ruffclean,Pyright0,exactofflineprotocolvalidation. Root `root-cpu-validation-v2.json` SHAd4d58d8cb54e022aafe775656ce08d972191b560f6fdce654e6fb62e71d9f876 separately passes43combinedtests,Ruff/Pyright0,exactofflinepreflight. Prior two MEDIUM provenance findings (ambiguous canonical/filedigest and incomplete end-input recheck) repaired beforelaunch; rejected-v1 sources/protocol preserved under `rejected-provenance-v1`, review `independent-provenance-review-v1.json`. Fullmodelweightinventories hashedstartup, loadedbaseversions/gradient/frozeninvariants checkedend; all19directbindings,119preparations,4implementations,configs/tokenizers,9oldmeasurements/checkpoints andactualprotocolfile recheckedend.

Independent startup parity review `independent-startup-parity-review-v1.json` SHA1d5191d4b9b4c96afd974c791503eb8a16a8877b7ea0bdb83fda5e159d30210a verifies all8frozen firstbase q0/q7 cases over90/256/512/1024: generatedtokens andtermination exactly match originalnative; maxNLLdelta0.0 (limit1e-6),16actualtargetinput/cache/decodehooks and0sourcehooks. Runtime3,454B SHA654d1bfe923184287f282462a002addeb58c924c51211f5a8eb075031c40dafa matches old Python/Torch/Transformers,sourceBF16SDPA,targetFP16eager,FP32rank64mapper,mps:0,overlap/unnormalizedkeys. Exactprotocolfilehash andcanonicalobjectdigest are distinctnamedfields. Frozenstep256checkpoint unchanged. Parity8rows are bootstrapdiagnostics outside14,336uniquescoredrows. No quality/routecertification.

Startup observation `startup-observation-mps-v1.json` SHAe9893fe504d8174990dcd32dceb1a0c82d2f4bcb618e268d5eeed7e020c9fe92 records noFAILED/finalDONE and no-context snapshot430/1,024; partialaccuracy notscored. Planremainsfivegroups:reference-no_context(selected),baselinewrong_source/sourcezero(v8),selectedwrong_source/sourcezero(step256), with original source-only/physicalsourcezero hooks and unchanged strictscorer. Atend writeexplicit measurement-sources.json(9original+5new+separateparity), reuse map, development-score.json. Independentlyreloadall14groups and audit fullscore/provenance/lifecycle/processrelease beforefreshheldout. Originaltraining runremains failed, not retroactivelysuccessful. Remoteprotectedservicesunchanged; separatetrainingtensoruploadpermissionpending.0/48qualified,heartbeatACTIVE.


### 15:30 UTC heartbeat: two recovery controls audited; source-zero continues

The same supervisor 4826 / driver 4829 / child 4867 are active, with no FAILED or final DONE. Recovery has two complete scored groups (2,048 rows), plus nine original groups (9,216 rows): 11,264/14,336 unique scored measurements complete. The eight startup parity cases remain separately counted. Baseline source-zero has 123/1,024 raw rows in this observation; no partial accuracy is scored. No new job, code change or upload. Observation `evaluation-recovery-v1/observation-20260929T153031Z.json` SHA f4bd3c81c918d47194a8d599215e1a27162b929d34675b13db97610106a7b5dc.

Independent `independent-first-two-controls-review-v1.json` SHA feeb4b76c3edeb37fe676c2672ba22dcb76673c7e844abfc71c0154fcf9335ca passes execution only: exact 1,024-case order and raw-to-strict transformation per group, frozen scorer, actual token IDs/cache/decode geometry, source-only recipient inputs and exact global journal segments. No-context has 2,100 target hooks and no source hooks; original exact+EOS is 13/256 in every bucket (52/1,024), satisfying the unchanged <=88 gate. Baseline wrong-source has 2,151 target / 1,024 source hooks; swapped exact+EOS at 90/256/512/1024 is 250/199/175/156 of256, original exact+EOS 0/18/20/20. These baseline counts are mandatory descriptive evidence; selected-mapper thresholds do not apply to them. Runtime, frozen step256 selection and selected-to-v8 load routing verified. Root replayed artifact and journal-prefix hashes.

`frozen-bindings-20260929T153031Z.json` SHA 07a59fe358d753d27fdff9766b522151d4718e8f71f5c09e25c54aed41c43443 verifies 161 unique protocol bindings below64MiB, all nine original measurements/failure evidence, immutable training journals/runtime/selection. Observation verifies 124 complete actual baseline source-zero pre-mapper entries: every input absolute maximum is0.0 with exact ordered case IDs and measurement labels. Full source-zero audit awaits arm completion. All recorded disk admissions pass; latest free 36915154944B plus committed 5874704B exceeds33,554,432,000B.

Capacity `capacity-20260929T153031Z.json` SHA 73aaae3c01044fe217e880bafd17b6852e48e02407d082953608a1c43e575215 again shows only protected remote services25085/68068, free71,494/40,435/62,599MiB, and no task GPU jobs. Separate training-tensor upload authorization remains pending; no bypass. Next: finish baseline source-zero and both selected controls, then reload9original+5new files, replay the frozen scorer/reuse and audit source manifest/selection immutability/lifecycle/process release before fresh heldout. No quality or speed certification;0/48 mesh paths qualified. Heartbeat remains active.


### 15:54 UTC heartbeat: unchanged healthy recovery

Same PIDs4826/4829/4867 active; no FAILED/final DONE, new job, code change or upload. Baseline source-zero snapshot 970/1,024; 970 complete physical pre-mapper entries are exactly zero with correct ordered IDs/labels. No partial accuracy scored. Completed groups remain two new plus nine original (11,264/14,336 unique rows); separately counted parity8. Root rehashed161 protocol bindings below64MiB, old nine measurements/failure evidence, immutable training journals/runtime/selection, and every previous observation journal prefix. All unchanged. Observation `evaluation-recovery-v1/observation-20260929T155401Z.json` SHA f9746ba89e17e1f1c34c09c8b689a54a18d8a11fa06f3b6df251686a5d491f58.

Resource admissions pass; current disk free 34850750464B. Capacity receipt `capacity-20260929T155401Z.json` SHA 0375e1fc57c351eae2fb08a7ec1091f9be55d5bdd6dec6eb55fcbd1490fbc068 again shows protected services25085/68068 only, free71,494/40,435/62,599MiB, no remote task GPU process. Separate training-tensor upload authorization remains pending. Audit baseline source-zero once its complete measurement is published, then both selected controls and full14-group scorer/reuse/source-manifest/lifecycle before fresh heldout.0/48 paths qualified; heartbeat ACTIVE.


### 16:16 UTC heartbeat: selected source-swap gates pass; final control running

Same supervisor4826/driver4829/child4867 active, no FAILED/final DONE, new job, code change or upload. Four new groups plus nine original groups are complete:13,312/14,336 unique scored measurements, with eight parity probes separate. Selected source-zero snapshot 202/1,024 remains partial and excluded from accuracy/gates. Observation `evaluation-recovery-v1/observation-20260929T161601Z.json` SHA ccd850a9099757feb3ce814b91ddb9fd1d44d0941cd5653ec578a4b8d3cf7ee8.

Independent `independent-next-two-controls-review-v1.json` SHA a203b4e5771c9feb6e3d79175dc31844501ab39a27902ecf05da343a69eda6b9 verifies baseline source-zero and selected wrong-source: exact1,024-case order per group, strict semantic conversion, frozen scorer, actual source/target IDs/cache/decode/suffix-only evidence and global journal segments. Baseline source-zero has1,024physical pre-mapper zero entries,1,024source/8,192target hooks, exact+EOS0/256 per bucket; mandatory descriptive only. Selected wrong-source has1,024source/2,048target hooks and swapped exact+EOS253/241/234/238 of256 at90/256/512/1024, versus original0/3/3/4. Both selected long gates (swapped>=208,original<=88 at512and1024) pass. Runtime/protocol/frozen step256 and v8-to-selected load routing verified. Root rechecked artifact/journal-prefix hashes. This proves the specified development counterfactual control, not overall transfer quality or advancement.

Root `frozen-bindings-20260929T161601Z.json` SHA 4097d1343859437dec47e3ded68f198815854d73131f9a09490ee3e4bb497a3d verifies161 protocol bindings below64MiB, original measurements/failure evidence, training journals/runtime/selection and prior observed journal prefixes unchanged. Observation verifies 202 actual selected-sourcezero mapper inputs are zero in exact case order, but full arm still required. All resource admissions pass; current disk free 34812055552B. Capacity receipt `capacity-20260929T161601Z.json` SHA 73d81be3c9bedbc2d7f548ba1b05a07a5b32d96c92ece304d9550d1b401fe331 shows unchanged protected remote25085/68068, free71,494/40,435/62,599MiB, no task GPU jobs. Separate training-tensor upload authorization pending; no bypass.

A read-only conditional reuse map was prepared by length_curriculum_data and saved as `conditional-heldout-reuse-map-v1.md` SHA d9630dc2e0ceffc1a7f6a4651732adeed8b8b5be2a48ac2adf75d94461d62da4. No new heldout data/code/protocol/job generated. Only after the full14-group development score and lifecycle pass, reuse prior frozen heldout scorer and adapt bindings/exclusions for a fresh seeded192-base/768-case/6,144-row heldout; preserve all prior failed identities and unchanged gates. Next now: finish selected source-zero, independently reload all14groups and replay scorer/reuse/source-manifest/provenance, verify lifecycle/process release.0/48 mesh paths qualified; heartbeat ACTIVE.


### 17:03 UTC heartbeat: development recovery complete; fresh heldout preparation

Recovery finished at16:43UTC with child/driver/supervisor exit0 and no recovery FAILED. All5new groups+9original groups yield14,336 unique scored rows;8parity probes remain separate. Independent completion review `evaluation-recovery-v1/independent-completion-review-v1.json`6,662B SHA4f5a29623c0d9351308e33994acae03fa770bc71d8a42a4e22b4e4b411682bdf replays the unchanged scorer on all14groups and exactly matches development-score/reuse/source-manifest. Every predeclared advancement gate passes. Finalselected-sourcezero1,024physical pre-mapper inputs are zero with exact actualsource/targetinput/cache/decode journals; exactanswer+EOS0/256eachbucket. Selectedstep256/selection/checkpoints unchanged. Original training FAILED/exit1 evidence remains preserved.

Root `completed-process-release-v1.json`1,232B SHA6b40926f3dbaf6ecb1658eee7a310c5cb8c4b6065ca2acba9b9e5806bfaac726 verifies PIDs4826/4829/4867 absent, exec71679exit0, allsuccesslifecycle and permanentlock dev16777232inode175999365 acquired/releasedwithoutunlink. Root rechecks completed journals/scorer/source-manifest/reuse digests and159 small directprotocolbindings. Observation `observation-20260929T170301Z.json`1,337B SHA60a7f34b680eea2f3bfb5786908b3d7fe24d38a969707d50301e991c9b4f49da. Remoteonlyprotected25085/68068, free71,494/40,435/62,599MiB; no taskGPUjobs. Separatetrainingtensorupload stillpending, no bypass.

Development mapped accuracy remains255/245/238/236of256 at90/256/512/1024 versusnative256each. Passing advancement does not establish preservedquality. A separate `../cross-family-20260925/long-context-diversity-v1/heldout-v1` is now in CPUpreparation aftercompletionaudit. PLAN fixes seed20261007,192freshfactualbases×4lengths×8arms=6,144measurements, samearchivedevaluator/frozenscorer/gates, priorfailedcasesexcluded, no training/reselection. Agents ownpreparer/data andrun/launch; independentreviewrequired before launch. No newGPUjob yet. Fulltask0/48qualified; heartbeatACTIVE.


### Fresh heldout launched17:21UTC; next heartbeat must inspect this job first

Active directory `../cross-family-20260925/long-context-diversity-v1/heldout-v1/mps-v1/evaluation/`. Supervisor45497, driver45501, child45530; driver+childPGID45501; execsession23185. Started1790702466.76633. Never duplicate or alter frozeninputs. Same permanentMPSlock dev16777232inode175999365, .75memoryfraction,70%initialfreeRAM,21,600s child/21,900s supervisor. Admission34,716,856,320B vs33,554,432,000B required and88%freeRAM. Budget30GiBreserve+256MiBoutput+1GiBheadroom,committedoutputcreditonly,no captures/training/checkpointwrite.

Protocol-v2.json22,386B SHAcaae13fc130bd4eec2a98625e88d360f9d7ab8c2ee90e81e6500bcfc0061c97d. run.pySHA7f475719059112ef844bda94bbefaafc7aabdbfa32bacefaf81c6f22764aadd2; launch.pySHA58cbc75fecb4dc02c69e5021b524d64b44ee16b9cdf5e6853d5e7610b67160a0; test_run.pySHAf0a827897a106023761d0b44e8763fd9db7499f3f1a3f8cc31f60307730e793c. Independent CPUreview4,412B SHA217796bd0b3efaae146e2666a671ff71b792140346686de3fe24b7ecccc221c1 approvesexactprotocol:64tests6.88s,Ruff/Pyrightclean,exactoffline768case8armpreflight. Rootvalidation2,000B SHA fefe4e42f523d29b27a35e722fb3709ab3d9b827b5c493907194d4e673aef838 separately64tests7.01s/Ruff/Pyright/preflightpass. Rejectedprotocol-v1 andsourcespreserved in `rejected-protocol-v1-sources`; independent-cpu-findings-v1.json records repairedpre-importdriverhash,MPSdevice/runtimepin,anddurableinitialPopenfailurehandling. No GPU ran rejectedv1.

Final data-v2:768cases/192freshbases×4lengths,seed20261007. Cases7,074,209B SHAc69ea2bd80862c59db7a1925439d358331a6eb60d01718185990a8397b1dc1ba; manifest154,525B SHAb927175776ea96dbcc16f38a3f8c16441f515b10b0f930ecd6886151da6268f7. data-v1preservedUNAPPROVED withsamecasebytes butsupersededgeneratorbinding;v2bindsrepairedvalidator,notnewoutcome-filteredfacts. Independentdatareview5,266B SHAceda84bd2b2f77861fdc4dc5e4e38a2ee6a690b47a3d428c051649d57ab2b60b:85exclusioninputs/4,570prioridentities;192original+192swappednewidentitiesdisjoint;exactquery/color/placementjointbalance,orderedfacts/questionsstableacrosslengths,retokenizedactualIDs,boundary/tolerance/equalcounterfactualgeometry. Newpreparer b5dcda20a831dc253065f7f570b7c2b9093692406face5fd51a38efdb95b2ef5;tests2de790a8b9bbd788b135247f75addd72f0c40cb6b72283760c7711ac96506bfc.

Runtime1,729B SHAa586e34fdd3e0a0cdbf31afb890e740d969caa44c6e18add91da4d5aaad22648 verifies sourceBF16SDPA,targetFP16eager,mapperFP32rank64,allmps:0/frozen,nograds. Same archivedmps-heldout-v3implementationandoriginalalignment;selecteddiversitystep256fe6b451e...checkpoint remainsfrozen. ActualprotocolfilehashdistinctfromcanonicalobjectSHA d7c743f7a786d56d70f9f64a6431a2f67b97a18bc140381e04a366fe9b4ca1f6. Launch1,073B SHA14d6a699dfe4b04946d841bf36295ec86b05ebe99b68839e89612ff49b6b7027. Startup-observation2,586B SHAbc8a0561a350a9cb88fb4624bca973b8df84e4ed0771c6d48c5f15eda9ed9913 recordsnative57/768completeorderedrawrows,noFAILED/finalDONE,allrecordeddiskadmissionspass. Partialaccuracyexcluded;0completearms.

Eightarms in order:native,split_native,mapped,wrong_source,wrong_native,targetzero,no_context,sourcezero. Total6,144rows;allsource-onlyinputID/cache/decode andphysicalpre-mapper/pre-cachezerohooksretained. Frozenprior score_heldout.pySHA3b78bc020ddfc108c93e127e2efb1f58440ec3aff7ecbad52b0191ad432b25b2 unchanged. Per192/bucket gates:native>=183,mapped>=173,native-minus-mapped<=9,splitmatch192,wrongnative swapped>=183,wrongsource swapped>=154/original<=67,andall3absencecontrolsoriginal<=67. Audit completearms and thenindependentlyreplayall6,144rows/provenance/frozenstate/lifecycle/processrelease. Evenpassisnarrowauxiliarysyntheticrecallonly;0/48fourmodelpathsqualified. No remoteuploadperformed;separate4GBtensorpermissionstillpending. Heartbeat remainsACTIVE.


### 17:43 UTC heartbeat: native reference audited; same heldout run continues

Same supervisor45497/driver45501/child45530 active; no FAILED/finalDONE,newjob,codechange orupload. Native iscomplete/audited768rows;split_native snapshot499/768remains partial andexcludedfromaccuracy/gates. Observation `../cross-family-20260925/long-context-diversity-v1/heldout-v1/observation-20260929T174331Z.json`1,513B SHA7ed30c0389e98b22b79e756ae2a835bd83eb1dcc44c5d2804dd8fdba6d0cb0b3. Full6,144rowresult pending.

Independent `independent-native-review-v1.json`3,124B SHA9eab2e266d43642bf1466b7fb33e296088a3b8a53bcc558f88fe1dc7dd8e7a10 PASS_NATIVE_ARM_EXECUTION verifies exact768caseorder,raw-to-semantic conversion,frozenrow/scorer/runner validators,1,536actualtargetinput/cache/decodehooks,0sourcehooks,andnativeglobaljournalprefixes. Exactanswer+EOS at90/256/512/1024 is191/192,192/192,190/192,191/192;allnative>=183gatespass. Thisisreferencevalidityonly;transferqualityunmeasured. Rootrechecksreceipt/artifact/journalprefixhashes.

Root `frozen-bindings-20260929T174331Z.json`34,392B SHAa391e5b2cdda66b65775f2a2efa8d09e90969c05208eaeadbc513425140015df verifies143unique files covering smallprotocol/manifest/exclusions plusselectedcheckpoint/runtime; startuprawprefixunchanged. Allrecordedresourceadmissionspass,currentfree34,722,508,800B. Remoteonlyprotected25085/68068,free71,494/40,435/62,599MiB andnotaskGPUjobs;freshcapacityreceiptboundinobservation. Separate4GBtrainingtensorupload stillpending,no bypass. Nextauditsplit_nativeoncecomplete,thenmappedandallcausalcontrols;finalfrozenscorer/provenance/lifecycle/processreleaseaudit remainsrequired.0/48meshpathsqualified;heartbeatACTIVE.

### 18:25 UTC heartbeat: heldout stopped; gap gates fail; recovery reviewed

The original fresh heldout `heldout-v1/mps-v1` stopped at 18:05:31 UTC before wrong_source. Free disk (31,868,637,184 bytes) plus committed journals (3,982,212 bytes) fell below the unchanged 33,554,432,000-byte reserve requirement. Native, split_native and mapped completed 2,304 rows. The five controls did not start. Preserve all original FAILED/exit1/log records. Root `failed-process-release-v1.json` (SHA 0a9a063b59bc4bff2192f17f9c9fb8064c034d04b038d5ae1a8def257f3ef97f) verifies PIDs 45497/45501/45530 absent, exec session23185 exit1, and the permanent lock acquired/released without unlinking. The supervisor's original released=false reflects its failed lifecycle; do not overwrite it. No task GPU job is active.

Independent `independent-completed-arms-review-v1.json` (6,720 bytes, SHA df533d08ed263aab161acf0d13f6ba347cff39020c1ee480c274d7deea8c045a) verifies all completed rows, raw-to-semantic equality, exact case order and actual source/target/cache/decode journals. Split-native output IDs+EOS match native for all 768 cases. Mapped exact+EOS at 90/256/512/1024 is 192/184/173/178 of192; native is191/192/190/191. The native-minus-mapped gaps -1/8/17/13 fail the <=9 gate at512 and1024. The five causal controls and full scorer replay remain pending. Original final parameter-version checks were not reached. This is no quality, route or speed certification.

The additive recovery is CPU-ready at `../cross-family-20260925/long-context-diversity-v1/heldout-v1/evaluation-recovery-v1/`. It reuses the three audited arms and runs wrong_source, wrong_native, targetzero, no_context and sourcezero in order with the same checkpoint, cases, evaluator, scorer, alignment and gates. First, native+mapped parity covers the first two bases at all four lengths:16 diagnostic rows excluded from the6,144 scored rows. Require exact generated IDs/EOS, finite first-token NLL difference <=1e-6, and actual forward proof. Physical zeros and recipient suffix-only checks remain intact. No training, reselection, capture load or checkpoint write.

Recovery protocol-v2.json is31,942 bytes, SHA0999b739b1da6bf7ce6280f73d7cfc71fb8e5fe437ef83dea763693f2c71f0d3. Independent CPU review (3,404 bytes, SHAa1a70949fcbbaca6d3e6e21d80415530392ea66b2afd4fee6218725d7c2cda8f) approves this exact protocol; root separately passed68 combined tests, Ruff, Pyright and exact offline preflight. Root receipt SHA0390c3ce65af9436cf3222052d106149c74296a77ad0cfb5b63b510b481e4c59. Reviewed fixes cover NaN parity, foreign journal rows, parent/child scope, release PID proof and five-arm hook routing. The unlaunched protocol-v1 draft is explicitly UNAPPROVED because it was built during review edits; never launch it. Protocol-v2 binds the final sources.

Recovery has NOT launched. Keep the33,554,432,000-byte stage guard and the stronger launch requirement36,401,033,216 bytes (stage requirement plus the previously observed2,846,601,216-byte transient disk drop). Latest admission at18:39:53 UTC:36,153,315,328 free, short247,717,888 bytes,86% free RAM. Admission receipt SHA d6a97b269b26467dc8a1e17e423bfadce45608769d117e143c63f76320e8a8a5. Do not lower guards or delete artifacts to force a launch.

Next heartbeat:

1. Read status and inspect local/remote processes. Recheck hashes, permanent lock, disk and memory. Do not duplicate a job or rebuild frozen inputs.
2. Only when launch admission passes, run the exact reviewed command below. Record real PIDs/session, startup runtime and parity. If admission still fails, continue useful authorized CPU work.
3. Audit complete controls, then replay the full frozen scorer/provenance and verify lifecycle/process release. Remaining controls cannot reverse the already failed accuracy-gap gates.

```sh
research/kv-transfer/.venv/bin/python -u results/cross-family-20260925/long-context-diversity-v1/heldout-v1/evaluation-recovery-v1/launch.py --protocol results/cross-family-20260925/long-context-diversity-v1/heldout-v1/evaluation-recovery-v1/protocol-v2.json --review results/cross-family-20260925/long-context-diversity-v1/heldout-v1/evaluation-recovery-v1/independent-cpu-review-v2.json
```

The18:25 observation binds the original artifact audit, failed process release, remote capacity, recovery protocol and reviews. Remote protected services25085/68068 are unchanged; free GPU memory71,494/40,435/62,599 MiB, no task GPU jobs. Separate4GB training-tensor upload authorization is still pending; no upload or bypass occurred. Error strata show more failures with filler between records but do not identify a cause; development does not consistently outperform this heldout. Exclude these192 original and192 swapped identities from all future training/evaluation. A separate train/dev-only CPU alignment audit is in `long-context-diversity-v1/alignment-diagnostics-v1`; it does not affect the frozen recovery protocol. All48 mesh paths remain unqualified; heartbeat ACTIVE.

CPU alignment audit completed this turn. Use `alignment-diagnostics-v1/diagnostic-v2.json` (19,576 bytes, SHA2ae5e226e1781adc613bc4ab9df10c912250f310b071890c816bc2782257fd44); V1 is preserved. All8 tokenizer files are hash-checked before loading and actual bindings are recorded. Root rechecked all12 input bindings and exact equality of V1/V2 analysis;5 tests, Ruff and Pyright pass. Across256 unique train and128 unique dev prefixes, about26-27% of fact tokens pool multiple source tokens, roughly3% have source right-edge lookahead and none have lag. These rates remain nearly constant across lengths. This does not support a length-growing overlap-count explanation, but cannot exclude interactions with positional representations or the translator. The outside-fact metric counts whole weights on source tokens crossing fact boundaries; it is not a fraction of outside characters or latent information. No heldout fitting, model execution or quality certification occurred. Prioritize completing the fixed controls; subsequent candidate design should use fresh training/dev evidence about contextual or positional translation errors rather than assuming the overlap-count hypothesis is confirmed.


### 19:06 UTC continuation: storage preserved, startup repaired, recovery now running

The active run is `../cross-family-20260925/long-context-diversity-v1/heldout-v1/evaluation-recovery-v1/mps-v2`, launched at **19:33:53 UTC** (1790710433.096093), exec session **62131**, supervisor **79986**, driver/PGID **79989**, child **80004**. The child has entered evaluation, loaded both frozen models, completed the 8 native + 8 mapped startup parity cases, and started `wrong_source`. Do not duplicate this MPS job. Full control scoring and final frozen-state checks remain pending. All48 mesh paths remain unqualified; the completed 512/1024 accuracy-gap failures still stand.

Lossless storage recovery: `storage-preservation-v1/` contains the reviewed APFS compression transaction, failure-handling tests, plans and durable journals. First pass compressed57 completed task text artifacts and reclaimed254,001,152 allocated bytes. Second pass compressed53 smaller completed artifacts and reclaimed23,105,536 bytes;113 remaining candidates stayed unchanged. Total110 files/277,106,688 allocated bytes recovered. All paths, readable bytes/SHA, size, mode, uid/gid, mtime, original noncompression xattrs and empty ACLs were independently revalidated; only storage representation/inodes changed. No staging/backup residue remains. Current diversity artifacts, captures, binary checkpoints, model files, unrelated work and the canonical lock were excluded. Background disk-space fluctuations also occurred and are not attributed to compression.

First journal:173,634 bytes, SHAd1ec957ade24d7a54d4cc0327a68b957cf2a69ea0bba2be1c9296394203c1ed1. Small-pass journal:170,380 bytes, SHAdd3bcfd8e9093275258f647a6065ececd3e84799975cdaa7a36de512c88278c7. Independent execution receipts `independent-execution-review-v1.json` SHA3538bb588fcc3bc80487094fc8905e4dfcb88e778a99760270f2a0bd12876aa0 and `independent-small-execution-review-v1.json` SHA6c63a081fd2ed87c3e924619fc48ed401fb1503300513a20e252d2b833480468 preserve exact verification scope. The transaction had18 failure-handling tests; the second script differs only in its plan/journal filenames. Do not rerun either journal blindly or alter the recovered artifacts.

The first recovery launch using protocol-v2 stopped before any model load. Its child was sent `mps-v1/evaluation` but the validator expected the parent `mps-v1` path. Preserve the entire recovery `mps-v1` failed attempt, supervisor log/exit1, `startup-failure-review-v1.json` (SHAe426e4df9b127f291a3429fb6e0b9abbd16bf8f716ad0e80906db256687cfcb9), and `failed-process-release-recovery-v1.json` (SHA20361dabc16b4bbf9177d442029740b0810f30be95f7f0cf08c4928edf8f5d24). Exec1661 exited1; supervisor77739 and driver/group77742 are absent; the unchanged lock was acquired/released. No child evaluation directory, runtime, parity or control rows were produced by that failed launch. Its earlier CPU approval did not cover this actual child-routing defect; protocol-v2 is rejected for execution and must not be retried.

The additive repair is `run-v3.py`,37,387 bytes, SHAdfe370ad1c221d3cbecbafbd430f743a1628badbaa4a26c9bc184699528f5e7a. Parent run/validate-only must equal output_root; child must equal output_root/evaluation. Main forwards child mode explicitly. Original run.py, tests, protocol and failure evidence remain unchanged. New test_run_v3.py SHA0d52be88b46eba29ef45b30e6f34f614a3cd36818ca619e049698745334c0094 covers all three CLI modes. Root and independent reviewer passed19 tests, Ruff and Pyright; reviewer also validated the complete exact parent and child protocols and exercised both main-stage boundaries with a real inherited canonical lock and mocked stage bodies (no models/GPU).

**Current protocol-v3.json:**35,497 bytes, SHA4875f9b88e1283ad5a8740d62fc09422e8a208a35adeb161a307d109e306d420. Compared withv2, only runner, output_root(mps-v2), appended process-conflict patterns and preparation/failure bindings changed. All model/checkpoint/data/parity/scoring/zero-control settings and resource guards remain exact. `independent-cpu-review-v3.json`:3,022 bytes, SHAf61fa06fe679fccfd38a372d5f57d39f289cf854b48021b92649f770040e098c, APPROVE_CPU_READINESS. `root-cpu-validation-v3.json`:SHA511643d0a883ca6da9592360b2cf81f1c6bbdc7b379ee2cd474bb534e5d64677. Nonblocking future-validator note: it requires the child conflict pattern only, although this exact protocol contains both parent and child patterns; require both if building another protocol.

The unchanged launcher admitted37,483,585,536 free bytes against36,401,033,216 required and88% free RAM. Runtime records source BF16/SDPA, target FP16/eager, FP32 rank64 mapper, all frozen onmps:0, the exact selected step256 checkpoint SHAfe6b451e518895ca1470c9011b9b14dce70e95c26f78f00ddec089471f1bbaae and no training/reselection. Resource checks through before-wrong_source pass the unchanged33,554,432,000-byte stage budget; free space then37,474,951,168 bytes. Startup parity has passed inside the runner; independent startup audit is being recorded separately. No full-run final checkpoint/version proof is available yet.

Next heartbeat: inspect this existing run and its PIDs before any launch. Audit each complete control arm; do not score partial arms. On completion, independently replay6,144 unique rows (2,304 reused +3,840 new),16 excluded parity rows, provenance, actual forward hooks, physical sourcezero/targetzero controls, frozen final model/checkpoint state and process release. Keep all original failures. The five controls cannot reverse the already failed512/1024 accuracy-gap gates.

A read-only follow-up proposal is saved at `../cross-family-20260925/long-context-diversity-v1/alignment-diagnostics-v1/NEXT-DIAGNOSTIC-DRAFT.md`. It suggests a predeclared TRAIN-only hybrid cache intervention using existing captures to distinguish local fact-cache errors from distributed/contextual errors. It is NOT an approved protocol or implementation; oracle hybrids cannot certify communication. Before use, settle rotary reconstruction, native parity, deterministic case/control selection, NLL thresholds, dependencies and resource admission. Do not fit to the current heldout outcomes or reuse its192 original and192 swapped identities.

Remote read-only checks during this continuation still show only protected services25085(GH200) and68068(H100s), free71,494/40,435/62,599MiB. No remote task GPU job or upload was launched. The separate4GB training-tensor upload remains pending; no bypass. Heartbeat remainsACTIVE.

Independent startup audit now passes: `heldout-v1/evaluation-recovery-v1/independent-startup-review-mps-v2.json`,3,718 bytes, SHA f41ed4ec2eb93fce83ecacd714f2acc2a9fdd5b1f974a612f59fcd701bbc5c7f. Native and mapped each match8/8 original generated IDs andEOS, with zero maximum gold-NLL delta; the actual target first32 forwards and source first8 forwards exactly match the original execution. Root rechecked every cited artifact and journal-prefix hash. Runtime/checkpoint/model inventories match and all models remain frozen. At this snapshot wrong_source has99 complete raw rows, unscored; neither parent nor child has FAILED. Latest observed free disk36,396,318,720 bytes is below the historical launch snapshot but above the unchanged33,554,432,000-byte running-stage requirement. Keep checking stage admissions; do not weaken them. Full controls, final state checks and process release remain pending.

### 19:57 UTC continuation: two controls pass; next diagnostic metadata prepared

The same recovery job remains active at20:15:34UTC, with expected supervisor79986, driver/PGID79989 and child80004. No duplicate GPU job was started. Five of eight scored groups are complete, including the three reused groups:3,840 complete rows. `targetzero` has387/768partial rows and is unscored. Full6,144-row scoring, remaining zero/no-context controls, final frozen-state checks and process release remain pending. Free disk34,162,802,688B exceeds the unchanged33,554,432,000B stage guard; do not weaken it. Latest receipt is `evaluation-recovery-v1/observation-20260929T201534Z.json`.

`wrong_source` passes all four predeclared control gates: substituted facts exact+EOS189/186/180/172 out of192 at90/256/512/1024; original-fact answers0/1/0/6. Total727/768 follow the substituted source facts. Independent receipt SHA0dbf47c57237d50d7af2bc4b1eecdd521f1e6b6b058bcc88575f1643f8319c3d verifies768case order,1536actual target hooks,768source hooks and exact raw/semantic conversion. `wrong_native` also passes all four gates:192/191/192/192 substituted-fact answers and zero original answers. Its receipt SHA35c1fad15dd6025d26e8cfbb430d599cc394d428efef83aea074a945c3ab89be verifies1536target hooks and no source hooks. Root rechecked all complete-arm bindings and compact sorted-key journal segment hashes. These controls do not reverse mapped/native gaps17/192 and13/192 at512/1024. Quality certification remains false;0/48mesh paths qualify.

CPU-only next diagnostic preparation is now complete in `long-context-diversity-v1/mechanism-diagnostic-v1/`. `prepared-metadata-v1.json` is43,266B, SHA72d9f5d4314b7a07561910736db3b8af56310ef840f7915b84e055a13e2e7df9; root publication exactly matches the independent in-memory builder. It contains24 distinct TRAIN bases,2 per length/placement cell,3 per query index and answer color; deterministic ordered-ID SHAb319475aba0c9d6bf2423c6c73d41fda0b244f724f1b5f03867cccb4025ead6f. Selection is outcome-blind. Raw training/data/capture manifests, original-v8 capture identity and5local target tokenizer/config files are bound. Selected step256 remains a separate future GPU protocol binding.

The token masks replace6–7 whole rows in all K/V layers/heads. Explicit tokenizer all_special_ids151643..151656 are excluded: literal Qwen chat markers have nonzero offsets and special_tokens_mask0, so those mechanisms alone were insufficient. Controls are matched nonfact rows and can include instructions/headers; they are not called neutral filler. All six90-token cases have no inserted filler and ineffective placement labels. The helper strictly rejects invalid indices, dtype/device mismatch and invalid offsets, clones caches, and preserves unselected rows. Initial CPU review findings and repairs are recorded separately; no rejected helper ran a GPU experiment.

Independent review `independent-cpu-review-v1.json` is4,048B SHAc15a72335a587e18807da6bec0f366501adbb1655985d229e57f32cd483bd34e, APPROVE_CPU_METADATA_READINESS. Root receipt SHA d325a069794118a4d43efb77f72c2ad42a745bc898bd54fdf254d875dd05a458. Both passed31tests, Ruff and Pyright0. `prepare.py` SHA6677d005c1b92f1d5934ed0d459bfe91433e370be1d453d172f91fef9e72625b; builder SHAc802c6d5958eaecbbbc1a3f24366fc079ef79e90fede4f34edb5c0fc975b800e; PLAN SHA33085983d5adfc9b560daf3562fd6e93053f5b5b4ed165ddcbbfeecf80cb0d2b. The reviewer corrected a tests-hash transcription before receipt persistence; the corrected receipt matches its supplied SHA exactly.

Next: finish/audit/release the current recovery, then implement and freeze the planned target-only TRAIN intervention runner. Use live native post-RoPE donor caches; compare native, mapped, queried-fact hybrid, matched-nonfact hybrid and full-native clone, with predeclared native parity, NLL/answer metrics, schedules, bindings and lifecycle. CPU metadata approval is not GPU protocol approval. This oracle diagnostic cannot certify source-only transfer or speed. No model/checkpoint/cache tensors or GPU were accessed during preparation.

Process inspection must use direct PIDs or case-insensitive matching: macOS reports `Python`, and an earlier lowercase search missed the healthy job. The empty reserved supervisor-exit file is expected while running. Neither observation was a real failure; no duplicate was launched. Remote read-only capacity checks this heartbeat found only preserved services25085/68068 and no task GPU jobs. The separate4GB training-cache tensor upload question remains pending after automatic approval rejection; do not bypass it. Existing code/config/evaluation upload authorization remains valid. Heartbeat stays ACTIVE.


## September29 20:37UTC continuation: complete measurements, retained resource failure

Recovery `heldout-v1/evaluation-recovery-v1/mps-v2` finished all five remaining arms at
Unix1790715215.998307. Together with the three previously audited arms, this gives
8groups/6,144rows. Independent completed-measurement review
`independent-completed-measurements-review-mps-v2.json` (29,611B, SHA6595f105f9cf2b30c0ef352550b7f71429cb2498de2a9272c890fcd04f7fa185)
validates every row,16startup parity rows, forward journals, physical-zero controls,
provenance and exact frozen scorer replay. Its verdict is
PASS_COMPLETED_MEASUREMENTS_WITH_FINAL_RESOURCE_FAILURE: measurements_validated=true,
runtime_success=false, resource_admission_passed=false. Do not relabel this as a successful
runtime. Full score SHA5c9a1bb4d4ca9248af48c6db39b4ac3c9cda8c22acf6dd0fc25f0e22288b3ba1.

Mapped exact+EOS counts at90/256/512/1024 are192/184/173/178 of192; native counts are
191/192/190/191. Only the native-minus-mapped<=9 gates fail, at512(gap17) and1024(gap13).
Wrong-source and wrong-native swapped-answer controls pass every bucket. Sourcezero and
targetzero are0/192 exact+EOS in every bucket; no-context15/192. All other fixed gates pass.
This synthetic color-recall result does not establish general quality or any mesh route.
All192original and192swapped heldout identities remain permanently excluded from future
training/evaluation; do not retune or rerun this heldout set to claim qualification.

The child reached its final disk guard after scoring and provenance/frozen-state checks:
free31,540,572,160 + committed9,200,357 < required33,554,432,000 bytes. Child/parent
FAILED/noDONE and exit1, plus supervisor exit1, are intact. Root independently verified
all three processes absent and acquired/released the same lock inode175999365,
device16777232, without unlinking. `failed-process-release-mps-v2.json` (2,749B,
SHA032102739ddcc6c1774e5be3167623771f455c7cb737b9d78e6b465c23d46a2a) releases only the process
lane. No measurement rerun is needed. Local protected984, GH200 protected25085 and H100
protected68068 remain. Fresh remote GPUs show71,494MiB GH200 free and40,435/62,599MiB
H100 free,0%utilization and only the protected services. No research GPU job is running.

The next experiment is `../cross-family-20260925/long-context-diversity-v1/mechanism-diagnostic-v1/`.
It uses24preselected TRAIN bases, five cache arms (native,mapped,fact_hybrid,nonfact_hybrid,
native_clone), two repeats and240scored executions. Only Qwen target and step256 mapper
are loaded; one verified compressed source capture is read at a time. Live native target
prefix K/V is the oracle donor. Allheads/layers are replaced at fixed fact or nonfact rows.
Saved last-suffix FP32 logits drive first-gold-token NLL; exact+EOS is secondary. All
training cases and negative/zero effects are retained; repeats test numerical validity.
This diagnoses local versus distributed cache error and cannot qualify quality or speed.

`protocol-v1.json`15845B SHA8baf0e82b1d2bce9e1d49dcfe1ec13aa5427a3acfa9bea0999e3cf38a6017dd8
is frozen. Numerical core, coordinator, supervision, causal token boundaries, immutable
cache checks, dependency closure and final failure/review/release crosslinks have been
independently reviewed. `independent-mechanism-cpu-review-v1.json`6317B
SHAe9d2b61b68c2b02b39fbe77b3cf5c0ac73c95db02b9c2b039cb3805b2f4c7544 approves CPU readiness;
70CPUtests, Ruff and Pyright pass; actual full-binding offline validate-only passes without
loading model weights or GPU/capture tensors. No output directory or GPU run was launched.

**Current launch blocker:** resource floor33,674,481,669B plus the full observed preceding
free-disk decline5,943,013,376B gives39,617,495,045B required at launch. Current free disk
is about35.9GB, short about3.7GB. Keep this frozen guard; do not weaken it or alter any
prior run. Read-only storage review found at most59.2MB recoverable from37eligible
completed text artifacts, only1.59%of the shortage. No additional compression pass is
warranted. `storage-feasibility-v1.json` preserves this result.

On continuation, inspect current local/remote processes and capacity first; no duplicate
jobs. Reverify protocol/review/hash closure and use `launch.py --protocol protocol-v1.json
--review independent-mechanism-cpu-review-v1.json` only once fresh capacity passes. The
launcher selects the exclusive mps-v1 output. Preserve the permanent lock inode. Audit
complete outputs and predeclared parity/resource/provenance gates before interpreting.
The separate ~4GB CUDA training-tensor upload still awaits its pending explicit approval;
existing code/config/evaluation-file approval remains valid. Do not retry, repackage,
inline or regenerate that rejected tensor payload remotely. Keep automation active:
0/48requested mesh paths remain unqualified.


## September29 21:25UTC continuation: CPU reconstruction profile and bounded repair

Fresh local/remote inventory found no research GPU job. Local protected PID984 and remote
25085/68068 remain intact. GPU free memory is71,494MiB GH200 and40,435/62,599MiB H100s.
Local disk36,956,590,080B was below the unchanged39,617,495,045B mechanism launch floor.
Observation: `../cross-family-20260925/long-context-diversity-v1/mechanism-diagnostic-v1/observation-20260929T212502Z.json`, SHAe8a6068a9ee48a83f0fbc71bac8d9eb560c4e146f685b8093e4ac28afd92778a. No upload or GPU launch.

Separate authorized CPU work lives in `../cross-family-20260925/long-context-diversity-v1/cache-error-profile-v1/`.
It compares selectedstep256 predicted unrotated target K/V against stored BF16 native
TRAIN captures for the same24 outcome-blind cases used by the mechanism plan. All36layers,
all/fact/matched-nonfact regions and K/V produce5,184records. These are in-sample
reconstruction errors, not causal proof, answer quality, or route qualification. No LLM
weights, GPU, new training or heldout data are used. Fixed gates:3GiB peakRSS,
33,527,681,029B disk,70% free memory,64MiB output and1,200s timeout. GPU launch gates unchanged.

CPUv1 completed19cases/4,104rows before peakRSS3,686,531,072B exceeded3,221,225,472B.
The independent partial audit passes all completed measurements; retain FAILED/noDONE,exit1.
PIDs19978/19980 are absent. Review SHA f5b79b6e8aa62988cda7e895c2ff51208325f7e3678264692c48f788b63c72ff.
CPUv2 changed only mapper execution into64-token chunks and introduced fatal comparison
of all4,104 prior rows (raw sufficient statistics and per-element values; fixed
abs<=1e-6+1e-5*abs(old)). It failed before mapper execution or metric rows because
a source created under inference_mode lacks a version counter. PIDs21850/21853 absent;
FAILED/noDONE,exit1 and empty scratch preserved. Review SHA410a70c5cc90edc22ebae87e247665948ba9ebe155c741a2fac0674860ff28bb.

The additive run-v3.py creates its FP32 source copy inside torch.inference_mode(False),
then executes unchanged chunk math in outer inference mode. Mutation detection remains.
Two integration tests exercise the actual boundary/helper and intentional mutation.
Correct frozen protocol is protocol-v4.json SHA17bf87877010d7547603ca7fa94ce85b3b3fb8266b6e3e7641e1fcb4bf5b91dd;
protocol-v3.json is a retained rejected test-harness binding and MUST NOT launch.
The CLI default is v3, so always explicitly pass the ABSOLUTE v4 protocol path.
Actual v4 validate-only passed. Exact independent readiness review is pending; noCPUv3
launched. Once approved, run run-v3.py --run --protocol <absoluteprotocol-v4.json>
--review <absoluteindependent-cpu-review-v4.json>, never concurrently with another task job.
Then audit completion, all24/5,184coverage, prior4,104compatibility, resources, frozen
state and process release. Preserve all failures and do not relax tolerances or budgets.

The separate ~4GB training-tensor upload remains pending; code/config/evaluation
upload authorization remains valid. Do not bypass the rejected tensor upload.
Heartbeat stays active and0/48mesh paths remain unqualified.

### 21:54UTC addendum: CPUv3 successful, independent audit complete

`cache-error-profile-v1/cpu-v3` completed24cases/5,184rows with both exit0 and matchingDONE
records. Root exec12086 is complete; parent23441/child23444 verified absent. NoGPU/network
execution occurred. All4,104 prior completed rows match exactly across seven sufficient
statistics, both raw and per-element (every maxdifference0). The original v1RSSfailure
and v2zero-row startup failure remain unchanged. Correct run-v3.py/protocol-v4.json was
reviewed with64tests, Ruff/Pyright0 and exactvalidate-only. Readiness receipt7,062B
SHAc30df9d099afb91d2f514834215140eda48732849ee4b30d9b93752114dcf6a6.

Completion receipt `independent-completion-review-cpu-v3.json`,9,175B
SHA51dce276cd87e9f724c1f70e73534ac5177d022777f247f592e7da561ef27326,
verdictPASS_CPU_TRAIN_RECONSTRUCTION_EXECUTION, independently validates all rows,46,656
derivedvalues, exactsummaryreplay,24capture entries, frozenstate, admissions/exit/DONE
and every sourcebinding. PeakRSS3,201,253,376B<3,221,225,472B (margin19,972,096Bonly),
finaldisk38,122,061,824B,88%freememory,output5,033,717B,elapsed34.028s. Do not rerun
without need; this allocator margin is narrow. `process-release-cpu-v3.json`1,608B
SHAe0452394f79c99c3a11ca3d403bc30e2bcea981ea0b5685a2b94ee7d52d3727c
confirms process absence, empty scratch, unchangedavailable MPSlock inode175999365 and
protectedservice984. FullrowsSHAe3b63c96ceab5c6b157ab34d78cc8e02a3e72204cced38f0f593e29f2f1d5b73;
summarySHAe3ac020b2db782fa3d5da5741a610a809becdc65db28a25870575c77aa7fe65a.

Scientific readout is `scientific-readout-cpu-v3.json`. Equal-case all-row standardized
MSE(K/V) at90/256/512/1024 is0.0516/0.0702,1.2015/1.2695,1.5597/1.5366,1.7816/1.6592.
Fact-row MSE remains lower at longlengths:0.2295/0.2780,0.2243/0.2673,0.2674/0.3039.
Matched-nonfact errors are higher thanfact at256/512 and5of6cases at1024. All-row error
is spread across layers with consistentlayer19 maximum. K/V have no stable dominance.
These24TRAINcases use storedBF16targets, sixperbucket;90hasnofiller andcontrolrows can
includeheaders/instructions. The result does NOT show which errors harmanswers.

Next actionableGPUstep remains the already frozen5arm/240execution TRAIN mechanism
diagnostic, unchanged. Do not modify its arms or thresholds based on this profile.
A layer-band follow-up is only a later exploratory suggestion, not a scheduled or
authorized frozen experiment. Inspect capacity/processes first on nextheartbeat. Fresh
release disk38,116,999,168B is1,500,495,877Bbelowthe unchanged39,617,495,045Blaunchfloor.
No research CPU/GPU job is active; do not duplicate prior completedexperiments.
Separate training-tensor upload approval still pending; no rejectedpayload bypass.
Automation remainsACTIVE; taskincomplete0/48meshpathsqualified.

### September 29, 22:16 UTC heartbeat: gradient audit repair and remote CPU verification

No model experiment ran during this continuation. A read-only archive/duplicate/scratch
review found no supported way to recover the approximately 1.5 GB needed by the local
GPU diagnostic. `mechanism-diagnostic-v1/storage-feasibility-v2.json` records the result;
do not repeat that audit without changed inputs. At 22:32:05 UTC free disk was
38,096,871,424 bytes versus the unchanged 39,617,495,045-byte launch floor, a shortfall
of 1,520,623,621 bytes. Existing artifacts and permanent locks are preserved.

The CUDA pilot runtime v1 incorrectly OR'd cache `requires_grad` flags, allowing a
partially detached cache to pass the audit. Additive `pilot_runtime_v2.py` checks every
incoming K and V tensor at each layer for gradient-enabled cached calls; aggregate
counts cover every call, with bounded per-layer trace samples. Detached inference
caches remain allowed. `pilot_driver_v2.py` checks the new runtime schema and strict
positive/even/equal connected and total counts. `launch_remote_v2.py` dispatches only
the new code/plan locations. All frozen v1 files, protocols and failed evidence remain.
This repairs validation; it does not prove that the real pilot previously detached
its cache or that real adapter gradients will be nonzero. A detached leaf whose
`requires_grad` flag is reset remains a stated limitation of this flag audit.

All 47 local CPU tests pass, Ruff passes, and Pyright reports zero errors. Exact
independent implementation review is `cuda-training-pilot-v1/independent-implementation-review-v2.json`
SHA 2a136345930cb1c90baf8c27b1eb76174b18722c3f1b0e99f05fa604f1c33b98.
Current protocol is `protocol-candidate-v5.json`
SHA 6c2d877579b23b0128115b3330fe30b2b06cace555f64892bee36dd84887d32a.
The plan now calls the tiny backward test a synthetic fixture, not the production
adapter. Earlier protocol candidates are preserved. This review is CPU readiness,
not a GPU launch review or quality certification.

The authorized code-only bundle `code-protocol-v2.tar.gz` is 39,896 bytes,
SHA bed0e884b454f76b0c8dc1009c240e33fcf973d697526133442b41e6d268fc21.
It contains no cached tensors or training examples. All ten members were verified
and staged under the approved GH200 task directory in `cuda-training-pilot-v1/code-v2`,
`plan-v2`, and `launch_remote_v2.py`. Exact staging receipt SHA is
824952a18eb17c861426d54fb87b0a32c9f913953af1418bad3550898d0a9a56.
There is no `plan-v2/launch-review.json`, `inputs-v1.tar`, or `cuda-v1` output on the
remote pilot lane. The historical receipt formatting failure is preserved separately.

Remote pytest could not start because pytest is absent; preserve
`remote-cpu-regression-v2.json`. No dependency was installed. The standalone
`remote_gradient_smoke_v1.py` instead verifies the exact reviewed runtime using
stdlib and the existing Torch. Its code SHA is
bd8b38d73496bc7cbf2f7043971cecc8d0e3d6647c74418e23fe46e6033ec910.
It passed on remote Torch 2.7.0 with exit 0, CUDA uninitialized and no model loading:
all six individual K/V detachment negatives were rejected; a fully connected
three-layer cache, synthetic adapter backward, and detached inference passed; the
old any-connected blind spot was rejected. This is a small CPU smoke, not the full
47-test remote suite. Result `remote-gradient-smoke-v1.json` SHA is
eff4688f3ada35b2cd7bc19cd029fa25ab9e10c94ac30a5aa114cfb82fabce1b;
execution receipt SHA is 643d9d07e119730815880cb28ff67484349107d6124aa9a9f5597c0893558a55.

At the final GPU observation GH200 had 71,494 MiB free and 0% utilization; protected
PID 25085 was its only GPU process. No research GPU process was launched, and the
existing H100 service remains untouched. The continuation receipt is
`cuda-training-pilot-v1/continuation-observation-20260929T221632Z.json`
SHA 649450ebd5d5c0fe224e5cecb9b0022ea679d202cd86fbe60887e8067ce90659.

The separate upload question was reissued at 22:25 UTC and is unanswered. It covers
the 3,987,968,000-byte private-derived training/evaluation cache archive, SHA
f9e71e350723ce1bc7b6bdc3cbe90798d46fe4687410540fb7d593c354244406, to the approved
GH200 task directory. Automatic approval review rejected this payload; the existing
code/config/evaluation authorization remains valid. Do not bypass the tensor-upload
rejection by repackaging, regeneration, another transport, or inline code. After an
explicit answer authorizes this payload, verify its hash, fresh capacity and process
state, stage inputs, complete the real remote preflight and launch review, then run
the frozen 64-update execution pilot. Its outputs remain execution evidence only.

The local frozen five-arm TRAIN mechanism diagnostic may launch only after its
unchanged disk/process checks pass. The completed CPU profile need not be rerun.
There is no new answer-quality or latency result in this heartbeat. Both research
lanes have explicit blockers, all 48 mesh paths remain unqualified, and the heartbeat
stays active. Avoid repeatedly redoing completed readiness checks while awaiting
new authorization or resource state.

### September 29, 22:55 UTC heartbeat: blockers unchanged

At 22:56 UTC no local or remote research GPU job was active. Protected local PID 984,
GH200 PID 25085 and H100 PID 68068 remain intact. Local free disk is 38,091,292,672
bytes, 1,526,202,373 bytes below the unchanged GPU launch floor; the persistent MPS
lock is available with unchanged inode 175999365. GH200 runtime/protocol/smoke hashes
match the reviewed versions; its private tensor payload, launch review and pilot
output markers remain absent. No explicit answer to the pending tensor-upload
question has arrived. No job, upload, test rerun or storage cleanup was attempted.
Observation: `cuda-training-pilot-v1/continuation-observation-20260929T225532Z.json`.
Continue only when authorization or resource state changes; qualification remains 0/48.

### September 29, 23:17 UTC heartbeat: blockers unchanged

Fresh observations at 23:17:35 UTC show no research GPU jobs; protected PIDs 984,
25085 and 68068 remain. Local free disk is 38,094,802,944 bytes,
1,522,692,101 bytes below the unchanged launch floor; MPS lock inode 175999365 is
available. Remote private payload, launch review and pilot DONE/FAILED markers
remain absent. No explicit payload approval has arrived. No experiment or upload
was attempted and no completed test/storage audit was repeated. Detailed receipt:
`cuda-training-pilot-v1/continuation-observation-20260929T231702Z.json`.

### September 29: pending cache payload explicitly approved

The user answered "i approve everything" after the exact additional cache payload and
queued jobs were identified. Authorization is recorded in
`cuda-training-pilot-v1/user-cache-upload-authorization-20260929.json` and supersedes
the earlier rejection for this exact payload. SHA f9e71e350723ce1bc7b6bdc3cbe90798d46fe4687410540fb7d593c354244406
was reverified locally at 3,987,968,000 bytes. Transfer to the approved GH200 pilot
directory is in progress in exec session 21352. Preserve the earlier rejection
evidence; do not treat its pending-approval wording as current. Code/config/evaluation
authorization remains valid. Protected services, frozen protocols and quality gates
remain unchanged. The local disk gate still applies independently.
