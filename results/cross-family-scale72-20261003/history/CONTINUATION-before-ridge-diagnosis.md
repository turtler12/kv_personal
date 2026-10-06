# 72B campaign: v5 rejected; precision diagnostic active

**Current state — 2026-10-03 12:17 UTC.** Campaign-v5 completed and was **scientifically rejected** at development (exit2 at1791029050.8197212). Supervisor2294732 and development worker2299199 exited. The new diagnostic now uses GPUs0–3 on209.20.157.40; GPUs4–7 remain free. No final evaluation ran. Preserve source src-v4, runtime-v2 and every campaign-v5 output. Latest snapshot: remote-evidence/snapshots/campaign-v5-status-20261003T121158Z.json. The development-only precision diagnostic launched once at1791029835.6157694 under h100-campaign.lock: supervisor2305348, worker2305354. Admission verified all selected GPUs free; latest live snapshot shows only that worker on GPUs0–3. New source/output: diagnostics-v1 / precision-diagnostic-v1. Never manually rerun a campaign stage or substitute a checkpoint.

## Active diagnostic: inspect this before any next launch

- Remote supervisor command: python3 -u /home/ubuntu/cross-family-scale72-20261003/diagnostics-v1/supervise_precision_diagnostic_v1.py --script-sha256 a2ae48dbabccf199423906b9463439b472537b3b9c77e6226a7e7e3b0a8c0f7f
- Same original host and h100-campaign.lock. Do not duplicate or stop it. Supervisor2305348/worker2305354.
- Receipts/logs: precision-diagnostic-v1-launch.json, precision-diagnostic-v1-supervisor.json, precision-diagnostic-v1-exit.json, precision-diagnostic-v1.log and precision-diagnostic-v1-supervisor.log.
- Output: precision-diagnostic-v1/rows.jsonl, result.json, DONE.json, or ERROR.json on failure. Model loading was active at the last check; no early error.
- Latest snapshot: remote-evidence/snapshots/precision-diagnostic-v1-status-20261003T121731Z.json.
- Immutable diagnostic manifest SHA256954c935ec8f0825ddf9c21dede837bf2a3921cd38e50f918d52cb4ab3fdc0d6a; script SHA256a2ae48dbabccf199423906b9463439b472537b3b9c77e6226a7e7e3b0a8c0f7f; supervisor SHA256e0a5da9e60202370d6faa5236509423cc48df92e05d5bf24d4b681f4de1c8af9. Local manifest and deployment receipt are diagnostic-deployment-manifest-v1.json and remote-evidence/diagnostic-deployment-v1.json.
- Imports unchanged src-v4; verifies every source hash, exact checkpoint payload/config and fixed paired-case SHA. TF32 arms use the unfused mapper; only BF16 arms are folded. Same-feature foldedFP32 numerical comparison separately isolates folding error.
-160requests: v4step512 and v5step384 × first fixed dev fact set/all8questions ×1K/8K × referenceFP32, optimizedTF32dense, foldedBF16densechunk8, optimizedTF32sparse, foldedBF16sparsechunk8. No final data. No timing acceptance claim.
- Actual model/GPU placement, exact outputs/EOS, token geometry, mapper scales and prediction errors are recorded. Collect JSON/rawrows and independently validate the complete matrix and hashes before choosing a new campaign change.
- Syntax/Ruff/Pyright and tensor/case helper checks passed. Root reviewed code; mocked launcher checks passed for occupied GPUs, insufficient memory, duplicate output, success and zero exit without DONE.
- If diagnostic fails, preserve output/source and repair in a new version. If it succeeds, use its evidence to choose one justified development candidate; preserve frozen final and all acceptance gates.

## Validated failed v5 outcome

Strict independent audit passed protocol validity and reproduced the rejection: remote-evidence/independent-development-validation-v5.json SHA25638ebdab6e92188c5455542de44178d3acfdd2ada90d089052a00c2932aa54d86. All3,840 paired rows complete. Native/dense/sparse correct counts at1K/2K/4K/8K:63/54/54,63/33/33,64/41/41,64/1/1 (each/64). Wrong-source changed/unchanged counts:11/16+41/48,10/16+31/48,10/16+30/48,1/16+0/48. Dense/sparse exact token/EOS mismatches:3/24/0/57 across192 comparisons per length. All logits finite. Sparse total first-logit medians129.46/179.16/286.09/517.05ms; paired savings48.80/65.13/72.47/76.28%. These speed values do not establish a usable result because quality collapsed.

Selected step384 SHA2561c5251b00aaaea14b31e348fa5929395d1d5d894a49e1d229716918cd932ecc6 remains the fixed failed candidate. Its FP32 short-context selection486/512 contrasts with optimizedBF16 long-context collapse. BF16/folding sensitivity is a hypothesis, not established causality: v4 used the same optimized path successfully, and dense/sparse collapse similarly. The next bounded diagnostic compares v4step512 and v5step384 at1K/8K across referenceFP32, optimized dense/sparse TF32 and folded dense/sparse BF16 on one fixed development fact set ×8questions. No final data, no training or fair speed claim; preserve the frozen campaign and all thresholds.

Completed original-host audits: campaign-v5-development-tokenizer-audit.json SHA2569ba505c04e36b3cef147e3edf25100876b10aea74bc55153ab7633e422e66d5d (256cases), and campaign-v5-checkpoint-hash-validation-v1.json SHA2562b44a925786726203e974ce0393e9c60055520589ec5c8acac6ad345c9c0998e (all five checkpoint payloads independently rehashed in place, none transferred). REJECTED SHA256e36e164d44e5e261266ab9d66753c3ef34356507872de0b46768978cdd90bd15; raw paired rows SHA256c3bba8cebe63f9134a59994bec0f38bbf043cbd50c0bad50ba233628639765f6; supervisor SHA256196eaab9dee05d50082ccca48b62ef9c4b70347f73975d0203bbdcd55bb36f4c.

Completed training JSON, coverage and raw metric rows were retrieved. train/DONE.json SHA256c20f4af3c72d1f2c0d432408ee6339940a32c7927c74d5c71f177686991cfead; train/coverage.json6d65e83c53924f396ce5287ea31f632e58e52b72d2b5586bf531d5f7fd8efd00; events.jsonlbe1642bccde024078af1b6f9518ed5bef741fc0e103d6a1076a69cfae4c7e0f0; train-exit189bd5b0cd78b83de60ad1fadc75997e14be71216ccd9d0074104102f116d928. Five checkpoint hashes are in DONE; step384 is now selected. Step512bcec52930ed36fd99a1a503b5dce37c2e1109ca6828bb36b7dc1b6c606743857 remains a saved unselected candidate. Independent training audit passed: remote-evidence/campaign-v5-training-validation-v1.json SHA256aaf783c455130afcb669046b0f5bb68cdbf6c292a84cac2614354a3b33c3820e. It verifies strict paired lineage, all1,024 capture metadata entries,512 finite ordered16-question/32-token updates,512 coverage rows (8+8 questions), the five-checkpoint manifest, smoke binding, fresh exit0 receipts and frozen placement; it makes no development/final quality claim. All checkpoint payload hashes have now been independently verified in place after timing stopped; no tensor transfer.

Independent selection audit passed: remote-evidence/campaign-v5-selection-validation-v1.json SHA2565e47fd6776efb82d2ef1f7a1ce5048250fe9f07e91d35685887b3a4550e49d1e. All five512-row raw candidate files and summaries were retrieved; frozen dev questions/identities, train disjointness, candidate hash bindings and selection rule were checked. Correct counts for steps0/128/256/384/512:328/468/462/486/482 of512. Selected step384 has first-token NLL0.2570257935809006. Selection JSON SHA256cde65db86fc1e14e042663d5206c2f53bdcef2d19488d0facf693305f145d1dd. These are128–1024-token checkpoint-selection scores, not long-context acceptance or final results. Preserve step384 for paired quality and timing; do not substitute step512.

Completed v5 smoke JSON and native-preflight raw rows were retrieved, with train/models.json and the smoke exit receipt. Smoke DONE SHA256d62d65271922d94c196f8564cc00fd8a66777b922da66cfaf69c0fb09ccad606 records both128/1024 backward buckets, no native-preflight validation errors, and finite optimized8K output. Independent audit passed: remote-evidence/campaign-v5-smoke-validation-v1.json (SHA2563db101de39bcedd436efe3f26d71961be0883a0420cc75303985300e5d6c0c6b). It verifies all five recorded artifact hashes, paired16-question/32-token finite positive gradients,64 finite preflight rows with exact native/split token and EOS parity, RoPE roundtrips, model/GPU placement, and finite optimized8K output. Smoke success establishes runtime viability, not mapped quality or speed.

CPU preparation supervisor2294472 completed both preparation and independent tokenization audit with exit0 by1791022665.3550375. All1,104 frozen data rows and512 derived swaps passed; no CUDA initialization. JSON/text metadata retrieved; no tensors transferred. Independent local prelaunch audit also passed, at remote-evidence/campaign-v5-prelaunch-validation-v1.json (SHA25659c0ccb0798f4b2b40a8452d597477d63d23b6a9a435dc39409fb28c56e2b6e2), binding parent v4 rejection, both changed source modules, all data bytes, and all512 derived cases.

## Current paths and provenance

- Local: /Users/medha/Desktop/yc/kv_cache/results/cross-family-scale72-20261003
- Remote root: /home/ubuntu/cross-family-scale72-20261003 on ubuntu@209.20.157.40
- Successor source/output: src-v4 / campaign-v5; runtime-v2; exclusive h100-campaign.lock.
- CPU preparation: src-v4/prepare_paired_training_v1.py, then src-v4/validate_prepared_v3.py, CUDA_VISIBLE_DEVICES empty. Launch/exit/log: prepare-v5-launch.json, prepare-v5-exit.json, prepare-v5.log.
- Active GPU supervisor command: python3 -u <root>/src-v4/supervise_v5.py. Receipt is campaign-v5-supervisor.json; logs/exit records have campaign-v5 prefixes. Launch receipt is campaign-v5-launch.json.
- deploy-v4.tar.gz SHA256: d4eb1c63d9f039cf64ac5b3f19562a22e72a29e1f8be96207f65fd76d1926119
- deployment-manifest-v4.json SHA256: 6063a8eab51beb6a4513edc797087cd2bded156e60defb47738262fb2d01c338
- All58 archive members verified locally and remotely;57 source/provenance files plus manifest. No checkpoint/tensor transfer.
- v5 config SHA256: 5bf843cecfec6c13f3755f652e95b8b742d06d39d849ca7291a0a343f8bd9dd6
- v5 prepare DONE SHA256: b8aa69f1d984e4d71687af275d8c2635b710b77aa41b445d44d7fe9d8e8d712c
- v5 iteration SHA256: cf7e503037dad9bdefdf3b510678ea5fa14b8aaf3a3c9faeb35a4dea057e661a
- v5 derived counterpart file SHA256: 7ad4859da6636530ceef3ef6ed1c5751e1692999a9c0bc33e4ed5a5caf60b513
- v5 independent CPU audit SHA256: 3ca89801ef15ec9b3f9988d960e525ceb1b78caf1e20cfa58896ced9cc099366

Source changes are limited to cross_family_scale.py and cross_family_scale72.py plus CPU tests. Paired helper and integrated driver passed31 targeted tests, Ruff and Pyright. Independent read-only review found no deployment blocker; supervisor now validates the exact paired iteration declaration, manifest version and all CPU-audit counts. It checks300GiB available host RAM and disk before GPU admission. Recorded admission capacity:1744GiB host RAM,25247GiB disk, no GPU jobs before this campaign launched. Preserve the entire protected host192.222.52.111.

## Scientific change: paired original/swapped training

V5 preserves all five train/dev/test/warmup/final JSON files byte-for-byte from v4. Same128 training bases × four128/256/512/1024-token buckets,512 optimizer updates, rank64, lr1e-5, ridge0.01, CE(answer+EOS)+0.05 normalized cache MSE, checkpoint schedule0/128/256/384/512.

For each training row, capture the original context and its already-reserved swapped-fact context. Fit a fresh ridge on both. Each optimizer update sequentially accumulates half of each context objective, asks all8 questions under each actual prefix, clips once and updates once. Thus16 questions/32 supervised tokens per update and1,024 capture files; training compute doubles while optimizer steps and inference stay fixed. Fresh AdamW and ridge; no checkpoint warm-start or inherited GPU stages.

The CPU audit writes prepare/derived-counterfactual-cases.json (512 ordered swaps), verifies all actual tokenization/labels/identities, and hashes it in prepare/independent-tokenizer-audit.json. Smoke/train load that frozen file. Captures are indexed0000.pt and0000-counterfactual.pt etc. train/paired-capture-contexts.json binds the1,024 original/counterfactual rows; events are completed1..1024. Coverage512 rows must each show questions16, original_questions8, counterfactual_questions8. GPU graphs remain sequential; expected host capture memory/disk~211GiB.

Completed capture metadata was retrieved and independently validated: remote-evidence/campaign-v5-capture-metadata-validation-v1.json SHA2569430eb62a1eaa0b6b5cb44c8502e2a5c89e6bad8a98efd15c8f4698b8ab6a9d4. It confirms1,024 unique manifest files, exact ordered original/swapped pairs bound to all512 frozen training cases, actual prefix identities/token hashes, and matching completed1..1024 events. Input hashes: capture-manifest.json3b2d420c0cac14470112728557321c47f98dee392915f3b3df4ef7ca01bbe3f8; paired-capture-contexts.json992842169fdd84b8c83b211b752561a5a12f3f04a40af3763efa91eae44b9585; capture-events-extract.json8f25e6876312e8bf2ae8a76c21fc87f56683b4a3b5ca0f3ccb286f095fa05253. This was a capture metadata audit only: tensor payloads remain remote and were not independently rehashed. Training was incomplete when that capture-only audit was written; its later completion is independently audited above.

See PLAN.md and dev-next-iteration-analysis-v2.md. Four of v4's five remaining8K control errors also occurred at shorter lengths, so this change targets swapped-context supervision rather than8K-specific tuning. No final outcomes have been evaluated.

## Validated parent v4 outcome

V4 supervisor2285565 / development worker2288190 finished at1791021654.975222 with exit2, status development_rejected. No final directory exists. Its selected step512 SHA256 is f0ef2e3d25d13a61e2fe7dc1fe186d90552eb3423e5c5346ad208073c67d6e8e.

All3,840 paired development rows passed independent protocol validation. Primary native/dense/sparse recall at1K/2K/4K/8K:63/61/61,63/61/61,64/61/61,64/62/62 (each /64). Sparse latency medians129.189,178.847,285.557,517.108ms; paired native savings48.925%,65.177%,72.525%,76.265%. Dense/sparse generated tokens and EOS matched exactly. All primary quality/gap/runtime/speed gates passed.

The sole failed gate:8K unchanged wrong-source control43/48=89.58%, below90% (44/48 required). Changed subgroup15/16 and pooled58/64 passed. Do not weaken the failing threshold or advance v4 to final.

- Strict audit: remote-evidence/independent-development-validation-v4.json SHA25610582f592659d868910695e8233af6573a860b0e7fe4c2b082678783eabf1ca3.
- REJECTED SHA25688a40cb7a302e9bdd66db50785d5a3b31a30c35660050f14c816211306abc09f.
- Supervisor SHA256ea1cfce93418b26337e7968a9929b93097b14170ab580832ccc7f9d7c082867c.
- Fresh CPU token audit: campaign-v4-development-tokenizer-audit.json SHA256a299e9d4280260712af08b62635f6dc9d71f80f91d9c1e650238e15df512b5c5.
- Five checkpoint payloads independently rehashed in place: campaign-v4-checkpoint-hash-validation-v1.json SHA25670df2a3e48fff6b03789d3af4f481be53d210eeeee2d8262d9771b6e6563b7dc. Tensors remain remote.
- Development-only real PNG/PDF figures: development-v4-quality and development-v4-latency. DEVELOPMENT-v4-RESULTS.md explains rejection; plot_development_v4.py reproduces them. No final success claim.

## Frozen evaluation and runtime

Source NousResearch/Meta-Llama-3.1-8B-Instruct revision d10aef7999a2b5ba950ab3974312feeedbfe0b77 (32layers); target Qwen/Qwen2.5-72B-Instruct revision1793d8dc84ca3da170f80213bdb82b082f9a65c0 (80layers). All54 public files staged; no redownload. Source/mapper GPU0; BF16 Qwen layers27/27/26 on GPUs1/2/3, no offload. Native uses the identical three receiver GPUs; transfer adds one source H100. FP32 mapper training, folded BF16 dense/sparse evaluation with eight-layer chunks.

Count fresh source prefill and cold metadata on every request. Use the same selected checkpoint/configuration for quality and first-logit latency. Three balanced repetitions. Selection rule: highest development exact accuracy, then lower first-token NLL, then earliest checkpoint. Require native/sparse≥95% per length, gap≤5pp, finite logits, dense/sparse and native/split exact generated tokens/EOS, six controls including unchanged/changed subgroup gates, and positive paired8K savings. No final without full development acceptance. Final has64 fresh fact sets reused at four lengths; if it ever fails, later candidates need a disclosed fresh final set.

These experiments test synthetic eight-record recall.2K–8K extrapolate beyond1K training; no general-language capability claim. Development has8 shared fact sets ×8questions per length, not64 independent facts; do not use independent-question confidence intervals.

Frozen exclusions SHA256405afc5dfd4b4fd265725df1b7787c3d6a08bc77ad082e38af2e622255c85f5b (1,004 historical identities). Data hashes:
- train.json81895b15a43d7ab86b35f4481ab68c0ef997263927502900dbbd586d8e994856
- dev.json0c806a4250870c3581b17b45514d98fc4c0d87b704102d7759349e90063cdd91
- test.jsonf6a463750e86d046ef26911a99892f30de88e7a5d40ab57062d95101424fbe4a
- warmup.json97d26a6349050249e01a41f795f8f1cbc2fbb4cd379d55faec43919da54de832
- final.json97f8b615d45791e67a40ee88943d4314c6b2feedd3b017c7f502f7fcb5ab57eb

## Validation / follow-through

validate_results.py and validate_development.py support strict v5 lineage, including CPU-audited derived cases, ordered1024 capture map/events, finite16-question/32-token updates and512paired coverage rows. V3/v4 regressions pass and all published audit bytes are preserved. Full v5 validation waits for real runtime artifacts. Do not overwrite the original independent-development-validation-v1.json or the v4 audit; pass a new --output for v5.

Actual development verdict files are ACCEPTED.json or REJECTED.json. Development audit can run while accepted final is executing. Final audit requires a stable completed supervisor receipt with all four new stages exited0. Collect JSON/raw rows only, validate hashes/identities/pairing/exact outputs/EOS/controls/placement/total timing, and save final real PNG/PDF and RESULTS.md from validated outcomes.

Development paired cases have stale inherited source-token metadata unused by runtime. After paired timing stops, run audit_development_tokens_v1.py CPU-only for v5 and save campaign-v5-development-tokenizer-audit.json. Use actual token counts from that audit; do not mutate frozen cases. If development rejects, preserve all evidence and design the next version from development data. Keep the existing heartbeat active until requested work and validated delivery are complete.

## Authorization and protected resources

The user approved disclosed service downtime with “start it bro”. All named unit stops completed; no approval is pending and no additional stops are needed. See downtime-approval.json, service-release-completed.json, SERVICE-RELEASE.md. Preserve all disk files, services and failed attempts. Never touch192.222.52.111 or its OLMo–Granite/Ultravox workloads; never transfer previously denied checkpoints/tensors. All72B checkpoints stay on209.20.157.40.

Prior detailed records are preserved in history/CONTINUATION-before-campaign-v5.md and earlier history. Current approval and v5 state supersede historical pending-approval/running-v2/v3/v4 notes.


V5 development-only report/graphs saved and visually verified: DEVELOPMENT-v5-RESULTS.md, development-v5-quality.png/.pdf, development-v5-latency.png/.pdf; plot_development_v5.py reproduces them. They explicitly show rejected quality/parity, synthetic recall/extrapolation and the extra-source-GPU latency caveat. They are not final results.
