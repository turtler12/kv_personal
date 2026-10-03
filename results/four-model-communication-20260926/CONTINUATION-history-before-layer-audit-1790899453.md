# Four-model KV communication — current continuation

Read this file and status.json first. The task is **incomplete: 0/48 paths qualified** (12 direct, 24 two-hop, 12 round-trip). Qwen→Phi and Phi→Granite have trained adapters; the other 10 direct edges are untrained. Preserve the source-only receiver proof, physical pre-adapter source-zero, shuffled/default controls, native parity, frozen quality gates, and all failed evidence. Training fit, relative pilot improvement, transport, native/oracle references, and smoke tests do not certify quality.

## Two remote GPU experiments are running — never duplicate

**H100 Phi→Granite coverage**
- Local: `phi-granite-pure-kl-coverage-v1`.
- Remote: `/home/ubuntu/model-mesh-20260926/phi-granite-pure-kl-coverage-v1-preflight-retry-v2`.
- Code: code-v1. Output: attempt-v1/h100/run-v1.
- Monitor364244, driver364245, started1790893179.6759813. Last observation1790896730.2134624: all1984 new source captures finished; training1250/2048, no DEV evaluation yet; research PID on GPU1 alongside protected68068.
- Protocol `8ca4715897d4c876ff36a9c5b58e9b9746324f1d2bfa843b6b80da2cbd42ef2c`; archive `0b65e4644537c255c1eddb6461863579e4896d5aa70857d6f6f7a757977b7add`; manifest `10f95e9c3c7987077ffedd4a6bde641bf347b751912117aa199033e5e973efee`;26 files.
- Independent launch-readiness-v2:11324B SHA `2a0ad6f8b5ed2b83c6adfc69d9ea690f52f324f6b36c14cb124adb1cda9d26ef`. 61 CPU tests, static checks, actual remote CPU validation/import/admission passed. Driver d36184f0, core84a5b573, prepare dc752052; cases225adbd6, PLANad3c5da6, plan/data readiness980861bf, reuse217f1fa0.
- 2048 new updates: one epoch over2048 unique TRAIN (original128 captures+1920 fresh), fresh AdamW, same original ead60c… checkpoint. First128 updates replay exact prior training_order; capture_reuse_ids is original CASE order and differs from training order. New64 DEV excludes4628 historical articles,32/bucket and8/original Granite quartile.
- Candidates starting_checkpoint, narrow_endpoint(previous128x16 endpoint6644ea7f…), coverage_endpoint; freeze all three before192 DEV measurements. Primary coverage-vs-narrow; secondary coverage-vs-start reported separately. Endpoint step-02048.pt/json; inherited128+2048=2176 lineage. Source4500/train3900/eval1800/inner12000/outer12060 seconds. Raw new captures700280733696B,1TiB disk floor. All qualification flags false.

**GH200 Qwen→Phi coverage**
- Local: `natural-pure-kl-coverage-v1`.
- Remote: `/home/ubuntu/model-mesh-20260926/natural-pure-kl-coverage-v1-publication-retry-v2`.
- Code: code-v1. Output: attempt-v1/gh200/run-v1.
- Monitor367015, driver367016, started1790896717.7597535. Last observation1790896730.2721195: CUDA process initialized (548MiB) alongside protected25085; no source progress rows/training/evaluation yet. Initial validation and hashing reused captures may take minutes before source capture. Do not infer completion from dispatch.
- Protocol `32f8cdc3ef3f35867e98c0d1e60ae4cec005beeb5410ac676371b8ed03a6f491`; archive `31fa1bb7c1fdee37bfe13d54c14a24a7938bd879e46895273dd8a6a8a5090872`; manifest `fdfee941efb5992eb46c93aa2e4d6207e215a14fc8cffe31fef1e34171e28da4`;28 files.
- Driver `f1ddf1e489fc28a2b9fa07fa2ba891c488011ab64f0c061d4d895fe6a9a34360`; core7c450a5b; comparator `c2017156ad23866501114dbddccbf9c4e2528c13bb4c41c6a2d2b64de9bfae15`.
- Independent launch-readiness-v2:6148B SHA `4812e96475fb28e73d97288d2d8286e798686d010b675eaf582365ecc6656fa0`, APPROVE_GENERALIZATION_EXECUTION. 73 top-level tests passed (including real rebound driver validation, actual writer/comparator, metadata flag mutation and remote AST tests), Ruff clean, Pyright0, exact28-file archive replay. Actual server validate/import/admission passed, CUDA uninitialized at preflight, original lock free/output absent, protected25085 only, GPU free68069359616B, disk free3556690243584B. Runtime rechecks admission under lock.
- 8192 new updates: one epoch8192 unique TRAIN (reuse original2048 physical captures+6144 fresh), fresh AdamW, ORIGINAL natural-scale2048 checkpoint0bbb5ecb…,392225017B. First2048 replay accepted duration epoch1, then fixed shuffled new cases. Runtime seed2026100112; selection seed2026100114. New64 DEV and all new TRAIN exclude6612 historical articles, including H coverage1984;32/bucket,8/original Phi quartile.
- Three candidates starting_checkpoint, duration_endpoint(previous2048x4), coverage_endpoint. Frozen prior duration endpoint392225209B SHA `59f56641b851e654d4cbf627401fab6848f244fc8cc9eaa7fe176138c280ac3b`. Primary coverage-vs-duration; secondary coverage-vs-start separate. Freeze all3 before192 DEV measurements. Sole new endpoint endpoint-08192.pt/json. New lineage is2048 inherited+8192=10240; prior duration journal cumulative_step meant NEW-study1..8192. Compact replay reference preserves old values; comparator checks current cumulative=old+2048 explicitly, never rewrites historical counters.
- Cases75255924B SHA `164b48098a2328c7501e7bb36d81e417f9a54e5cea64bd06e797a24398669b0a`; PLANb7716525; prepare85f6b854; authoritative reuse392043B/04bddced (ordered reused2048/required6208 IDs); construction52163afb; independent plan/data6816B/0eea6a59; duration-prefix581144B/6105339c, based on full old8192 updates57946399B/17c71ac5. Payload schedule b68ba8d7; transformed runtime schedule includes lineage offset and therefore has a different hash.
- New source captures6208, raw projected749044629504B; calculated with spool/publication/output/reserve798837145600B; enforced1TiB floor. Source4500/train7800/eval1800/inner15600/outer15660/SSH15750 seconds. Empirical prior GH0.6791s/update suggests~93min training; source projection~24min, plus loads/hashes/evaluation. Estimates are for this experiment only, not full-task completion.

Both dispatchers use a bounded detached monitor; SSH closure alone does not indicate experiment failure. Preserve the original lock and unrelated processes. Never invoke dispatch run twice.

## Frozen interpretation and completion procedure

Per bucket, primary relative gates remain meanKL gain≥.10,≥20/32 paired strict KL improvements, mean NLL degradation≤.05,≤8/32 NLL degradations>.10,≥20 same cases strictly beating all3 source controls on both KL and NLL, and all32 native parity passes for compared candidates. Both buckets must pass. Secondary baseline comparison cannot substitute for primary. Absolute .02 KL/NLL references are separate/descriptive; pilot success never qualifies a route. Coverage and repeat frequency co-vary, so do not claim diversity alone is causal.

On finish: inspect_remote.py → collect_results.py (metadata only) → verify_remote_completion.py (successful runs only) → compare_generalization.py with exact protocol/hash and retrieved-v1/h100 or gh200/run-v1 → independent actual evidence audit. Preserve failures, do not rerun training to recover metadata. Physical source hashing can take minutes; if foreground SSH resets, use a bounded detached READ-ONLY verifier as previously done in natural-pure-kl-duration-v1/physical-verification-v3. Verify no duplicate verifier first. Do not upload local historical tensors.

## Preserved earlier candidates and completed studies

GH coverage original remote natural-pure-kl-coverage-v1/code-v1 was uploaded and CPU validated but NEVER launched. Independent review found insufficient checks rejecting drift of all5 nonqualification publication flags. Preserved local uploaded-review-rejection-v1 (protocolfca0534/archive0f183860/manifest73695), old server untouched. Retry fixes only validation/metadata checks and isolated remote paths; same data/PLAN/optimizer/scientific gates. Tests now reject true/missing/null flags in readiness, training rows, summary, ARM-COMPLETE, freeze, eval, result/work and physical closure. Do not launch original candidate.

H coverage original remote phi-granite-pure-kl-coverage-v1/code-v1 NEVER ran GPU: standalone validation rejected mismatched case order vs original training order. Preserved uploaded-preflight-failure-v1, protocol56ff6d7e/archive344642d5; old conditional readiness76a8fff withdrawn. Corrected retry standalone validation plus actual regression pass; frozen data/PLAN unchanged. First unuploaded readiness-binding candidate also preserved.

GH natural-pure-kl-duration-v1 COMPLETE valid negative:8192 updates+128 DEV,6338.25s, exit0, no active old job. DURATION_GENERALIZATION_NOT_SUPPORTED: short/longKL gains .049962/.069349 (<.10), short10 large NLL degradations (>8). Endpoint KL .549060/.648932 and NLL gaps .410545/.515490 fail .02 references. All source controls/native parity pass. Training meanKL by epoch .504269,.380961,.300508,.248827 is not quality. Physical completionec410bf0 and independent acceptance9523B/309585f5a3d1de4c2d768d81bd09a1438363198bbd3c6ddda674cda81d45238c verified39 metadata files,8192 ordered updates,128 eval,2112 source files, lock/PIDs/protected25085. Detached read-only verifier366326 finished successfully. SSH transport errors preserved; no training rerun.

H phi-granite-pure-kl-generalization-v1 COMPLETE valid RELATIVE positive:128 TRAINx16=2048 new updates,64 fresh DEV,3498.07s. Acceptance7390B/48d23ee64a26ac84ea9f36843aff1c71ab7e619df791309bf4e67b79406e6a56. Short/longKL gains .174542/.213306; endpoint NLL gaps .488516/.600457 fail .02. All relative gates pass;0 paths qualified. Endpoint616454265B/6644ea7f7cf1a90202f0bfe04abe77c3fc64762af453fd6e9ad0701261785020. Physical proof/41 metadata files/lock/PIDs/protected68068 verified. Historical SSH error after success preserved.

A conditional architecture hypothesis is saved in architecture-hypothesis-after-coverage-v1.md. It is NOT a frozen or launched experiment and assumes no current outcome. If coverage fails, consider a matched test of learned source-layer mixing while keeping all other variables fixed; do not keep adding epochs without evidence.

## Authorization and operational rules

User approved task code/config/evaluation uploads/runs to ubuntu@192.222.58.253 and ubuntu@192.222.52.111 under /home/ubuntu/model-mesh-20260926/. This supersedes earlier code-upload block. **Separate historical35-file9.97GB local derived tensor payload remains denied; no bypass.** Remote-produced tensors may be reused in place, metadata retrieved. Current bundles contain no model/cache tensor files.

GH UUID GPU-6921986c-762e-7cca-b03f-abc354e13109; protected25085~25260MiB. H GPU1 UUID GPU-884d201e-f9b6-7c1f-7dce-0fed92e25b2e; protected68068 spans GPU0~40636MiB andGPU1~18472MiB. Persistent /home/ubuntu/model-mesh-20260926/.counterfactual-cuda-fp32.lock: GHdev64769/inode19190451, Hdev64769/inode30718008. NEVERunlink. Remote runtime/bin/python Py3.10/Torch2.7/CUDA12.8/Transformers4.57.3/tokenizers0.22.2. SSH BatchModeyes,ConnectTimeout8,StrictHostKeyCheckingyes,ServerAliveInterval15/CountMax2.

Local venv research/kv-transfer/.venv/bin/{python,pytest,ruff,pyright}; pyright --pythonpath research/kv-transfer/.venv/bin/python --pythonversion3.10. No local MPS job. Native agents: rank4 data+readonly architecture, scale producer, local_probe_review independent reviews; all currently completed. Reactivate with followup_task. Root owns operators/comparators/state/launch. Do not edit a running frozen bundle. Automation continue-four-model-cache-communication stays ACTIVE until verified48-path completion or user cancellation; quiet while healthy progress is unchanged.

Older decisions and artifacts remain in status.json, CONTINUATION-history-before-GHcoverage-launch-1790896816.md and earlier history archives.
