# Qwen3 KV-transfer POC requirement traceability

**Date:** 2026-08-09  
**Plan:** [`qwen3-linear-kv-transfer-poc-plan.md`](../qwen3-linear-kv-transfer-poc-plan.md)  
**Run:** `qwen3-0p6b-to-1p7b-h100-20260809T084345Z`  
**Pair:** `Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca` to `Qwen/Qwen3-1.7B@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`  
**Final harness commit:** `b527f6d`  
**Decision:** **NO-GO. The current 50-sequence linear mapper reached 61% next-token agreement versus the required 80%.**

This record maps every plan requirement and changed public output to an observed check.
The real public H100 workflow, not a mock or copied harness, produced the verdict. H100
is a hardware deviation from the requested L40S, so no L40S latency claim is made.

## Status definitions

- **PASS-REAL:** passed with pinned real checkpoints or datasets.
- **PASS-PUBLIC:** passed through the checked-in public CLI.
- **PASS-TEST:** passed automated regression coverage.
- **FAIL-QUALITY:** real acceptance metric failed.
- **NOT-RUN-BY-GATE:** prohibited by an earlier declared gate.
- **DEVIATION:** execution differed from the plan and is not presented as equivalent.

## Whole-result public-interface recheck

This recheck was run after all H100-discovered fixes, over the final retained run.

| Public interface | Observed behavior | Result |
|---|---|---|
| `bootstrap.sh` on the supplied host | Detected H100 80 GB, 26 vCPU, 221 GiB RAM, and 2.7 TiB free local disk; installed locked Torch 2.9.1+cu128; Torch reported CUDA 12.8 and BF16 support. | PASS-PUBLIC |
| Fresh `... real_kv_transfer ... doctor` | Exit 0, `passed=true`; Ubuntu 22.04 x86-64, driver 580.105.08, CUDA and BF16 green; warned that H100 latency is an L40S deviation. | PASS-PUBLIC |
| Doctor with an old default run directory | Exit 2, `run directory already belongs to a different config`; immutable manifest reuse was rejected. | PASS-PUBLIC |
| `pilot` on a clean real run | Public stages 0, smoke, controls, capture, and fit passed. Held-out evaluate emitted `passed=false` at 61% top-1. | PASS-PUBLIC / FAIL-QUALITY |
| `latency` after failed evaluate | Exit 2, `required prior stage 'evaluate' did not pass`; quality could not be bypassed. | PASS-PUBLIC |
| `report` over the retained hot-storage run | Exit 1 with machine-readable `outcome=quality_failure`; all implementation checks passed and mapped top-1 was the deciding failure. | PASS-PUBLIC |
| `report` over the persistent NFS copy | Exit 1 with the same `quality_failure` and 0.61 top-1 observation after the 7.1 GiB run left hot storage. | PASS-PUBLIC |
| `latency` over the persistent NFS copy | Exit 2 with the same failed-evaluate prerequisite; persisted artifacts cannot bypass the quality gate. | PASS-PUBLIC |
| Missing-prerequisite and changed-config CLI regressions | Public subprocess tests reject missing prior stages and changed config before model work or artifact reuse. | PASS-TEST |
| Complete isolated KV suite on H100 | 91 passed. | PASS-REAL |
| Complete root TrustRouter suite | 362 passed, 23 existing hardware or optional-integration skips. | PASS-TEST |
| Ruff, formatting, strict Pyright, shell syntax | Passed; Pyright reported 0 errors and 0 warnings. | PASS-TEST |
| Downloaded artifact sidecars | All 16 retained SHA-256 sidecars matched. | PASS-REAL |
| Persistent artifact copy | Local and NFS copies each contained 176 files with identical relative paths and sizes; `rsync` exited 0. Five key run/evaluation/verdict/stage files then matched byte-for-byte by SHA-256, and the public report plus latency gate replayed directly from NFS. | PASS-REAL / PASS-PUBLIC |

## Resource and environment requirements

| ID | Plan requirement | Concrete check and observed result | Status |
|---|---|---|---|
| R-01 | One L40S with 48 GB | User supplied one H100 SXM5 with 81,559 MiB. Doctor passed the >=45,000 MiB capacity gate and emitted the required L40S-deviation warning. Quality evidence is valid; L40S latency acceptance is not established. | DEVIATION |
| R-02 | Reserve 24 hours; second allocation only if eligible | The H100 pilot completed well inside the reservation. Confirmation was not eligible after the 19-point top-1 miss. | PASS-REAL |
| R-03 | 16 vCPU, 128 GB RAM, 200 GB local NVMe | Doctor observed 26 vCPU, 221 GiB RAM, and about 2.7 TiB free local disk. Hot work used `/home/ubuntu/kv-transfer-local` on `/dev/vda1`. | PASS-PUBLIC |
| R-04 | Ubuntu 22.04/24.04 x86-64 and CUDA 12.x-compatible driver | Observed Ubuntu 22.04 x86-64, driver 580.105.08, Torch CUDA 12.8, and BF16 support. | PASS-PUBLIC |
| R-05 | Outbound HTTPS and optional read-only HF token | Both pinned models and all four pinned datasets downloaded without a token. | PASS-REAL |
| R-06 | Single GPU; do not provision multiple GPUs or H100 for first run | Exactly one GPU was used, but it was an H100 supplied by the user rather than the planned L40S. | DEVIATION |
| R-07 | 24 GB undersized path is non-acceptance | Not used. Normal resource gates passed without `ALLOW_UNDERSIZED`. | PASS-PUBLIC |
| R-08 | M2 is controls-only | The acceptance workflow ran on Linux CUDA; the M2 was used only for earlier CPU diagnostics and local checks. | PASS-REAL |
| R-09 | Keep hot fitting data on local NVMe; upload final artifacts | The 7.1 GiB run executed on local disk and was copied afterward to mounted persistent NFS. | PASS-REAL |
| R-10 | Stop if projected pilot >=12 h or peak VRAM >=36 GB | Smoke projected 0.0587 h. Smoke peak was 3.29 GiB, capture peak 3.71 GiB, and observed evaluation residency was about 6.96 GiB. | PASS-REAL |

## Success criteria

| ID | Requirement | Concrete check and observed result | Status |
|---|---|---|---|
| S-01 | Mapped cache approximates target-prefill behavior | Mapped KL was 1.2606 versus direct 7.9755; mapped perplexity was 17.3496 versus oracle 15.2157 and direct 44.2169; mapped attention cosine was 0.7935 versus direct 0.1157. | PASS-REAL |
| S-02 | At least 80% next-token top-1 | Mapped `k=1` reached **61%** on 100 held-out WikiText prefixes. | **FAIL-QUALITY** |
| S-03 | Perplexity no more than 1.25x oracle | Ratio was **1.14025**. | PASS-REAL |
| S-04 | Mapped beats direct on KL, perplexity, and attention cosine | Improvements were 6.7149 KL, 26.8673 perplexity, and 0.67785 cosine. | PASS-REAL |
| S-05 | At least 80% floor-normalized task retention | Mean retention was **0.85107** across 500 HellaSwag and 500 PIQA rows. | PASS-REAL |
| S-06 | 8K p50 <=250 ms and p95 <=400 ms | Formal latency was prohibited after S-02 failed. Verdict values of `1e12` are missing-data sentinels, not timings. | NOT-RUN-BY-GATE |
| S-07 | 8K p50 and p95 each >=2x target prefill | Same quality gate prohibition; no speedup claim is made. | NOT-RUN-BY-GATE |
| S-08 | Quality failure is a no-go even if latency could pass | Public latency refused to run and public report emitted `quality_failure`. | PASS-PUBLIC |

## Model and compatibility requirements

| ID | Requirement | Concrete check and observed result | Status |
|---|---|---|---|
| M-01 | Exact immutable Qwen3 revisions | Run manifest and compatibility manifest contain both required 40-character revisions; local snapshot artifacts were hashed. | PASS-REAL |
| M-02 | 28 layers, 8 KV heads, head dimension 128 | Both real model caches had 28 layers and `[1, 8, sequence, 128]` geometry. | PASS-REAL |
| M-03 | Identical tokenizer and vocabulary behavior | Compatibility reasons were empty and tokenizer probe IDs matched. | PASS-REAL |
| M-04 | Dense attention, RoPE 1,000,000, no sliding window, context 40,960 | Compatibility manifest read and matched these fields from both pinned model configs. | PASS-REAL |
| M-05 | Post-trained, plain completion, non-quantized | Exact post-trained IDs were loaded without chat transformation or quantization settings. | PASS-REAL |

## Mapper and fitting requirements

| ID | Requirement | Concrete check and observed result | Status |
|---|---|---|---|
| F-01 | Score every source layer for every target layer | Real Stage fit produced the complete finite layer-score matrix and heatmap. | PASS-REAL |
| F-02 | Average R-squared over heads and RoPE-stripped K/V | Real scores were finite; unit recovery and nonfinite rejection tests passed. | PASS-REAL / PASS-TEST |
| F-03 | Select top-k source layers per target | Real selection lists are retained in `fit/layer_scores.json` and mapper metadata. | PASS-REAL |
| F-04 | Concatenate all eight heads from selected layers | Production mapper and regression tests use all eight source KV heads. | PASS-TEST |
| F-05 | Independent centered ridge maps for target layer, head, K/V | Fit, save, load, per-head broadcast, and remap tests passed; real artifacts were produced. | PASS-REAL / PASS-TEST |
| F-06 | Lambda 0.01, float32 solve, no explicit inverse | Config and artifact metadata record 0.01 and float32; implementation uses linear solves. | PASS-REAL / PASS-TEST |
| F-07 | Strip source RoPE, reapply target RoPE, map values directly | FP32 max round-trip error was `6.10e-5`; BF16 NRMSE was `4.53e-4` under the `1e-3` bound. | PASS-REAL |
| F-08 | Fit k={1,2,4}; k=8 only if eligible | All three widths fit. Official selector chose k=1; k=2 and k=4 had worse NLL/cosine, so k=8 was not eligible. | PASS-REAL |
| F-09 | 50 FineWeb train, 25 disjoint selection, 1,024 tokens, stride 4 | Retained manifest has exactly 50 train and 25 selection IDs and hashes; capture artifacts report those counts. | PASS-REAL |
| F-10 | Select using NLL, cosine, then map time | Real candidates were evaluated through the public fit stage. k=1 had NLL 3.9653, cosine 0.8286, and 14.73 ms mean selection map time and was frozen. | PASS-REAL |
| F-11 | Deterministic mapper serialization | Repeated byte hashes matched for k=1,2,4 after canonical single-entry metadata; regression and real fit gates passed. | PASS-REAL |
| F-12 | Process target layers serially and release workspaces | Real fit completed with low VRAM and no OOM; code releases artifacts and CUDA workspaces per iteration. | PASS-REAL |

## Runtime handoff protocol

| ID | Requirement | Concrete check and observed result | Status |
|---|---|---|---|
| H-01 | Transcript and token IDs remain canonical | All four evaluation variants used identical retained token IDs; exact IDs and hashes are committed. Gateway transcript code was unchanged. | PASS-REAL |
| H-02 | Map cache for `input_ids[:-1]` | Public boundary path splits prefix and boundary exactly this way; real evaluation exercised it. | PASS-REAL |
| H-03 | Insert cache at exact original positions | Real cached decode passed position IDs and `cache_position`; shifted-position negative control produced 34.75 max logit error. | PASS-REAL |
| H-04 | Run target on final prefix token for first logits | Saved target cache reproduced live cached decode with 0.0 max logit error; reinjection achieved 99% agreement with full-prefill oracle. | PASS-REAL |
| H-05 | Append target-native boundary KV and continue decoding | Real WikiText continuation scoring and 50x128 mapped rollouts consumed returned target caches. Mapped rollout collapse was 98%, a negative behavioral observation. | PASS-REAL |
| H-06 | Source cache includes all tokens before switch | Real source prefix was fully prefilled before mapping; shape and length mismatch tests reject invalid cache inputs. | PASS-REAL / PASS-TEST |

## Staged workflow and acceptance behavior

| Stage | Required behavior | Observed result | Status |
|---|---|---|---|
| 0 | Preserve deterministic controls | `passed=true`; mapped agreement 0.9792 versus direct 0.7917. | PASS-PUBLIC |
| 1 | Pinned compatibility and 8x128 smoke | Compatibility passed; source 2,147 tokens/s, target 4,894 tokens/s, 899 MiB/s shard write, 0.0659 s k=1 solve, 0.0587 h projection. | PASS-PUBLIC |
| 2 | Self-cache, boundary, RoPE, and corruption controls | Exact save/reload error 0.0; BF16 cached-decode NRMSE 0.0126; all three corruptions detected. | PASS-PUBLIC |
| 3 | Real capture, heatmap, k sweep, frozen selection | 50 train and 25 selection rows captured; all widths fit deterministically; k=1 selected. The plan places mapped-versus-direct superiority in the Stage 3 gate, while the implementation measures it in the frozen Stage 4 evaluator; the final comparison passed, but the stage boundary differs. | PASS-PUBLIC / DEVIATION |
| 4 | WikiText, 500 HellaSwag, 500 PIQA, 100 next-token, 50x128 rollout | Exact retained counts were 100 WikiText IDs, 500 HellaSwag, 500 PIQA, and 50 rollouts. Every requested metric and CI artifact was emitted. Top-1 failed at 61%. | PASS-PUBLIC / FAIL-QUALITY |
| 5 | Synchronized 128/512/2048/8192 latency | Public latency refused because Stage 4 did not pass. | NOT-RUN-BY-GATE |
| 6 | 200-sequence confirmation only if eligible | Not eligible after a 19-point quality miss and severe rollout collapse. | NOT-RUN-BY-GATE |

## Changed public outputs and regression evidence

| Change | Requirement represented | Concrete check and observed result |
|---|---|---|
| Bootstrap uses official HTTPS `curl` installer | GPU host setup must work | Original Python `urllib` received HTTP 403 on the H100. Corrected bootstrap installed uv 0.12.3 and completed locked CUDA validation. |
| `PYTORCH_ALLOC_CONF` replaces deprecated name | Clean supported runtime configuration | Corrected bootstrap and final stage commands ran without the prior deprecation warning. |
| `_decode_boundary` moves loaded cache to model device | CPU safetensor to CUDA integration boundary | Original public controls failed with CPU/CUDA concatenation. Regression test asserts movement; real controls then passed with exact save/reload logits. |
| Separate `same_model_cache_nrmse` | BF16 full-prefill and incremental paths must not be conflated with serialization | H100 diagnostic showed 0.375 max full-vs-cached difference, 0.0126 NRMSE, unchanged top-1, and 0.0 live-vs-reloaded error. Public control records all four facts. |
| Canonical single metadata entry | Mapper files must be byte-deterministic | Original k=2/k=4 repeat hashes differed while tensors matched. Corrected H100 repeat hashes and public fit gate passed for all widths. |
| Cosine roundoff clamp with 1e-6 tolerance | Valid measured cosine must serialize while real overflow still fails | H100 returned `1.000000119` for identical vectors. Regression accepts tiny roundoff, rejects 1.01, and the full real evaluation emitted bounded metrics. |
| Report emits quality failure without latency | Fail-fast acceptance behavior | Public report returned `quality_failure`; public latency returned prerequisite error. Sentinel latency values are documented as missing, not measured. |

## Artifact requirements

| Required artifact | Retained evidence | Status |
|---|---|---|
| Compatibility manifest and hashes | `results/kv_transfer_h100_20260809T084345Z/compatibility_manifest.json` plus sidecar | PASS-REAL |
| Exact calibration and held-out IDs | `sample_ids.json` and `evaluation_sample_ids.json`; counts verified above | PASS-REAL |
| Environment, GPU, driver, package metadata | `run_manifest.json` and `stages/doctor.json` | PASS-REAL |
| Layer heatmap and selected layers | `fit/layer_scores.png`, JSON, and `fit/selection.json` | PASS-REAL |
| Mapper checksums, sizes, and fit settings | `stages/fit.json`; full safetensors retained on NFS, not committed | PASS-REAL |
| Quality metrics, CIs, tasks, rollout | `evaluation.json` and `stages/evaluate.json` | PASS-REAL |
| Latency samples and plot | Not produced because the quality gate prohibited Stage 5 | NOT-RUN-BY-GATE |
| Resource measurements | Doctor, smoke, capture, and live evaluation observations retained in stage artifacts/report | PASS-REAL |
| Final machine and human verdict | `verdict.json`, `verdict.md`, and `stages/report.json` | PASS-PUBLIC |
| Complete reproducibility run | 7.1 GiB, 176 files at persistent NFS path `/home/ubuntu/kv-transfer/artifacts/qwen3-0p6b-to-1p7b-h100-20260809T084345Z`; `nfs_public_replay.json` records matching key hashes and public report/gate replay. | PASS-REAL / PASS-PUBLIC |

## Packaging, failure modes, and safety

| Boundary | Check and observed result |
|---|---|
| Separate heavy environment | `research/kv-transfer` lock installed CUDA dependencies without adding them to the default gateway package. |
| Custom task evaluator | The plan listed `lm-evaluation-harness` as a possible dependency. The implementation directly scores four custom cache states on the same target boundary, so it does not install that package. The real 500-row HellaSwag and PIQA paths ran, but this packaging choice is a recorded deviation. |
| Platform resolution | Lock selects CPU Torch on macOS arm64 and CUDA 12.8 Torch on Linux x86-64. Both environments were exercised. |
| Immutable manifests | Changed/default stale config reuse returned exit 2 before artifact reuse. |
| Missing prerequisites | Public CLI tests and final latency commands against both hot storage and the NFS copy refused out-of-order execution. |
| Persistent storage replay | The public report reconstructed the same `quality_failure` from NFS, the latency command preserved the fail-fast gate, and five key artifacts matched their hot-storage SHA-256 hashes. |
| Cache corruption | Layer, head, and position corruptions were all detected on the real target. |
| Nonfinite and shape errors | Unit and public boundary tests reject nonfinite solves, cache shape mismatches, and unsupported configs. |
| Production isolation | No gateway path consumes learned cache maps. Full target prefill remains the required fallback. |
| Secrets and heavy binaries | No token was needed. Checkpoint files, cache shards, and mapper tensors were not committed. |

## Final requirement-level conclusion

The final H100 run is measurably better than direct cache injection: it improved KL,
perplexity, attention cosine, HellaSwag, and PIQA, while exact target-cache reinjection
proved the cache handoff machinery itself is sound. It still does **not** satisfy the
user's accuracy goal. Mapped next-token agreement was 61%, below 80%, and 98% of
mapped rollouts met the collapse rule. The public acceptance workflow therefore
returned `quality_failure`, blocked latency on both hot and persistent NFS storage, and made the current mapper a no-go.

The feedback loop is closed for this POC decision, not for the broader research goal
of accurate transfer. Advancing that goal requires a materially different mapper or
training design, followed by the same frozen held-out workflow. More timing of the
current rejected mapper or a 200-sequence confirmation is not justified by the plan.
