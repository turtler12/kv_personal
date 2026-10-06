# 72B campaign: v4 rejected; next training iteration being prepared

**Current state — 2026-10-03 10:12 UTC.** Campaign-v4 completed all256 paired development case groups and was scientifically rejected at1791021654.975222 (development worker2288190 exit2; supervisor2285565 status development_rejected). The 10:08 live check found no GPU compute processes on209.20.157.40 and no final directory. All primary sparse quality gates now pass (61/64 at1K,2K,4K and62/64 at8K), as do timing, equivalence and all but one control gate. The unchanged wrong-source control at8K scored43/48=89.58%, below90% (44/48 required). Do not weaken this gate or run final. Read-only terminal evidence: remote-evidence/snapshots/campaign-v4-status-20261003T100825Z.json. Next iteration is being designed from development errors; **no successor has launched yet.**

Full v4 audit passed protocol validity over3,840 rows and confirmed exactly that one scientific failure: remote-evidence/independent-development-validation-v4.json, SHA25610582f592659d868910695e8233af6573a860b0e7fe4c2b082678783eabf1ca3. Native/dense/sparse counts at1K/2K/4K/8K are63/61/61,63/61/61,64/61/61,64/62/62 (each /64). Sparse median first-logit times are129.189,178.847,285.557,517.108ms; paired native savings48.925%,65.177%,72.525%,76.265%. Dense/sparse generated-token/EOS equality and all timing finiteness passed. These are synthetic development results, not fresh final success.

CPU tokenizer audit completed after GPU evaluation stopped: remote-evidence/campaign-v4-development-tokenizer-audit.json, SHA256a299e9d4280260712af08b62635f6dc9d71f80f91d9c1e650238e15df512b5c5. All256 actual prefix geometries passed. The five checkpoint payload files were independently rehashed in place on their original host; all match train DONE. Hash-only receipt: remote-evidence/campaign-v4-checkpoint-hash-validation-v1.json, SHA25670df2a3e48fff6b03789d3af4f481be53d210eeeee2d8262d9771b6e6563b7dc. No tensors left the host.

This candidate doubles training identities from64 to128 at the same512-update budget. It preserves the original256 training rows and appends256 rows from64 deterministic disjoint identities (seed202620030). Fresh ridge fit and fresh AdamW; no checkpoint warm-start. All four GPU stages run fresh. Development/test/warmup/final JSON stays byte-identical. **The final test has never run.**

## Current paths and immutable provenance

- Local root: /Users/medha/Desktop/yc/kv_cache/results/cross-family-scale72-20261003
- Remote root: /home/ubuntu/cross-family-scale72-20261003 on ubuntu@209.20.157.40
- Launch command: python3 -u <root>/src-v3/supervise_v4.py
- Receipts/logs: campaign-v4-launch.json, campaign-v4-supervisor.json, campaign-v4-supervisor.log, plus per-stage logs/exit records.
- Exclusive lock: <root>/h100-campaign.lock, held across children.
- Archive deploy-v3.tar.gz SHA256: 6229258d09d16ebed64c80f1aca4c142fea2235c188bf2fa576428edfbab41d1
- Manifest deployment-manifest-v3.json SHA256: 5f0a1c19ea667e56c5c8661bfc21e0508eddf061f3ac79398139e4440cbe1612
- Config SHA256: 2a489fab38bfe312fa7d1a137a2f967f12862fc0e211f48fd0cd0c757d87f399
- Iteration provenance SHA256: 80fdc5d05f2b7eb8f0eebbdb494d03950191c8c814e9a94de9c5793fa94dd251
- Prepare DONE SHA256: 470f517e3dd5f050ee40a969e5112803a1aaf7f680ce2af0200bdf8848841da3
- Independent CPU audit SHA256: 476ff7f36ffc8cbf3c2495eb130ce12deecea92ef623e44b226747b6aefcce95

CPU preparation PID2285398 completed at1791016908.8900604. The immutable validate_prepared_v2.py passed1,104 rows: train512, dev64, test256, warmup16, final256. It independently verified424 original/counterfactual identities,1,004 historical exclusions, actual tokenization, original training retention and evaluation bytes. Retrieved metadata is under remote-evidence/campaign-v4; no checkpoint/tensor files were retrieved. The driver passed22 tests, Ruff and Pyright. A separate read-only review found no blocker in the new preparation, audit and supervisor scripts.

The supervisor verifies source hashes before each stage, refuses an existing receipt, stops on development exit2, and forbids final without development/ACCEPTED.json. Do not manually run another stage. All v4 GPU stages are new: never present inherited v3 training as v4 evidence. Preserve all old source/output directories and all disk data.

## Completed prior candidate: v3 development rejected

Campaign-v2 completed512 training updates and then hit the unchanged-counterfactual guard bug during development. Its evaluation-only recovery src-v2/campaign-v3 inherited the same weights, explicitly allowed valid unchanged-answer development controls, retained all six controls and added stricter changed/unchanged group gates. Final controls remain strict.

V3 supervisor2279854 / worker2279860 finished at1791016628.8650963 with exit2 (development_rejected). Selected original step512 SHA256: 35013d2a831027cb0ec41e800d0f5323c01b2d5fe018ec462fe52104bd7100da. Selection scores at steps0/128/256/384/512 were394/512,442/512,442/512,451/512,455/512, all independently recomputed.

Full paired development:3,840 rows;64 questions per length from8 shared fact sets ×8 questions. Native/sparse correct counts at1K/2K/4K/8K:63/60,63/58,64/58,64/59, each out of64. Median native/sparse first-logit times:252.92/130.00,513.58/179.54,1039.64/286.25,2180.04/517.64ms. Paired8K savings76.25%. Dense/sparse generated tokens/EOS matched exactly.

Failed gates: sparse quality at every length, native gap at2K/4K/8K, unchanged wrong-source recall at8K. Runtime validity and speed passed, quality did not meet95%. No final test ran. This motivated the preregistered broader-training candidate in PLAN.md; dev-next-iteration-analysis-v1.md records the evidence.

Independent development audit: remote-evidence/independent-development-validation-v1.json, SHA256 1daec8809dfb6d2f3a6aa682f859851cb6607afc3061ea08109fbbd91bb17967. It separates valid execution from scientific rejection. Saved diagnostic cases inherit stale short source-token counts; actual runtime counts were checked against a fresh CPU tokenizer audit without changing case JSON: remote-evidence/campaign-v3-development-tokenizer-audit.json, SHA256 8cbfb29769ccfc1ccd19a0030947d8e8e383acaf1c654f818dff04b34cfe59d4.

Validated development-only figures: development-v3-quality.{png,pdf}, development-v3-latency.{png,pdf}. See DEVELOPMENT-v3-RESULTS.md and plot_development_v1.py. These graphs do not establish final success.

## Frozen scientific contract

- Source: NousResearch/Meta-Llama-3.1-8B-Instruct revision d10aef7999a2b5ba950ab3974312feeedbfe0b77,32 layers.
- Target: Qwen/Qwen2.5-72B-Instruct revision1793d8dc84ca3da170f80213bdb82b082f9a65c0,80 layers.
- All54 public model files already staged; exact paths/hashes in remote-evidence/public-model-manifest.json and staging-DONE.json. Do not redownload.
- Source/mapper GPU0; Qwen layers27/27/26 on GPUs1/2/3; no offload. Native uses the same three receiver GPUs. Transfer additionally consumes one H100.
- BF16 frozen models, FP32 rank64 SiLU mapper, normalized ridge, lr1e-5, answer/EOS CE+0.05 normalized cache MSE,512 updates.
- Train through1K; compare folded-BF16 dense/sparse with eight-layer chunks at1K/2K/4K/8K. Count fresh source prefill and cold metadata. Measure first-logit latency, not model loading or equal-total-GPU throughput.
- Selection: maximum development exact accuracy, then lower first-token NLL, then earliest checkpoint. Use the same selected checkpoint/configuration for quality and timing.
- Require native/sparse accuracy≥95% per length, gap≤5pp, finite logits, exact dense/sparse and native/split behavior, six controls, stratified counterfactual gates and positive paired8K savings.
- Final has64 fresh fact sets reused at four lengths with three balanced timing repetitions. It remains unused until development passes. Never tune on final outcomes; any later candidate after a final failure needs a disclosed fresh final.
- This is synthetic eight-record recall.2K–8K extrapolate beyond1K training; no general-language capability claim.

## Validation and delivery follow-through

Strict v4 support is complete in validate_results.py and validate_development.py. It binds iteration.json, the src-v3 manifest,128-base data with preserved evaluation hashes, fresh stages and the newly selected checkpoint. The real v3 development regression still passes as a protocol-valid scientific rejection; v4 CPU iteration provenance passes. Original published v3 audit bytes remain unchanged. Full v4 validation correctly waits for completed runtime artifacts. Fresh v4 smoke JSON, all train metadata, 512-update events, successful train-exit receipt and the current supervisor receipt have been retrieved. All five completed selection raw files and summaries, selection.json, frozen paired-cases.json and warmup-8k.json were retrieved at 09:23 UTC. Complete paired rows/verdict are still pending. No checkpoint or tensor files were retrieved.

Training DONE SHA256 is e60b30ed87f1cef2d121fcf55a747e5e86c299d9be1e979a8e4250f22b179bca. It binds smoke SHA256 a909f8a6e1cecc000b00109fca5021d974ec94a7945ccd74980e0fc13fc13197 and the fresh step0/128/256/384/512 checkpoint hashes. Selected step512 SHA256 is f0ef2e3d25d13a61e2fe7dc1fe186d90552eb3423e5c5346ad208073c67d6e8e. Selection.json SHA256 is b5a133ebc8826d5639eea2b9cec7e2f32ff30053d0e9b8d56027b536ee202492. Its short-development accuracy is 483/512 (94.34%); this is checkpoint selection, not the required 1K–8K paired acceptance test or fresh final.

Independent selection audit PASSED: remote-evidence/campaign-v4-selection-validation-v1.json, SHA256 dd7c9f0848ea15bfd6cb35efb416b4b45ceeaa8f5410c1326af309569f4ddf76. It recomputed all five 512-row files against the frozen expanded development cases, checked exact case coverage, gold answers, finite logits, EOS, summaries and training checkpoint hashes. Correct counts at steps0/128/256/384/512 are 418/445/467/455/483 of512. Step512 NLL is 0.2869769291972357 and the frozen selection rule chooses it. This audit does not assess the still-running paired acceptance test or final results.

Independent local training audit PASSED: remote-evidence/campaign-v4-training-validation-v1.json, SHA256 781c794f2edc6c6d41cf8af53cc8622ea79a44bdaecc9a64d61a6871c6c423fc. It verified 512 ordered finite updates, 512 distinct cases across 128 bases, eight questions/16 supervised tokens per update, full coverage and capture manifests, five checkpoint hash entries, smoke hashes/binding, and fresh successful stage receipts. Capture/checkpoint payload bytes intentionally remain remote; this audit validates their recorded manifests, not their tensor contents. Development and final quality are not yet assessed.

Development diagnostic source-count metadata remains stale and unused by the runtime. The v4 paired-cases.json now exists and was retrieved (SHA256 1f3d307234328bbae1c896b86d05c44cd1a1a0bc590e2d1a74e61a9c794c80e1). Re-run the read-only CPU audit_development_tokens_v1.py for v4 and save campaign-v4-development-tokenizer-audit.json; preferably do this after the active paired timing stages to avoid adding tokenization load during latency measurement. Validate actual raw-row counts against that audit. Do not mutate frozen cases.

Retrieve JSON/raw rows only. Independently verify hashes, exclusions, complete pairs, exact outputs/EOS, controls, GPU placement and total latency. Save final PNG/PDF graphs and RESULTS.md only from audited real outcomes. If v4 rejects, preserve it and continue from development evidence in another immutable version. Keep the existing follow-up active until requested experiments and validated reporting are delivered.

A separate read-only validator review at09:57 found no blocker: exact3,840-row products, EOS/controls, selected checkpoint, cold total timing and frozen final identities are enforced. Development validation supports an accepted development child while final is running; final validation correctly waits for a stable supervisor status complete with all four fresh stages exited0. Actual verdict files are development/ACCEPTED.json or REJECTED.json (there is no verdict.json). Retrieve the final stable receipt after the child has been recorded before final auditing.

## Authorization and protected hosts

The user approved disclosed downtime with “start it bro”; all named systemd stops completed and no approval is pending. See downtime-approval.json, service-release-completed.json and SERVICE-RELEASE.md. No additional stops are needed. Preserve all files and service definitions.

Never touch192.222.52.111 or its OLMo–Granite/Ultravox workloads, and never transfer previously denied private checkpoints/tensors off that host. All current72B checkpoints remain on their original209.20.157.40 host.

Complete earlier records are archived under history/, including CONTINUATION-before-v4-launch.md. Current approval and active v4 state supersede historical pending-approval and v2/v3-running notes.
