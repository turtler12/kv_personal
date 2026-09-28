# Memory2 launcher, probe verifier, and scorer review

## Verdict

The cloned paths and experiment roles are correct. The probe uses the new union training capture and the existing eight-case development capture; the full run returns to the frozen scale-v1 train/development captures. Both modes restart from `mps-qwen-phi-train-v2/best.pt`, preserve the original scientific schedule and objective, and write to new memory2 output directories. Probe quality is explicitly excluded from promotion.

The provenance blocker found in the initial review is fully repaired across the launcher, probe verifier, and final scorer. The launcher binds the reviewed adapter source and unchanged scientific hypothesis before spawning either process. The probe verifier binds the launch, amendment, copied adapter, and run config, then records the amendment and adapter hashes. The final scorer enforces the same chain before any development selection or promotion.

The completed selection plan also passes independent replay: nine unique cases, four visits each, 36 optimizer updates, and 148 query losses. The failed maximum-prefix case is also the maximum target-total-length and mapped-attention-proxy case, so the union of the prior eight cases and three declared extrema deduplicates to nine cases rather than eleven. No code, path, scientific-gate, or quality-promotion blocker remains. The launcher correctly remains fail-closed until the final prelaunch readiness file is assembled after this review, allowing that file to bind the finalized review hash without a circular write.

## Amendment and implementation binding

[`run-multiquery-memory2-v1.py`](run-multiquery-memory2-v1.py) records `memory_amendment_sha256` in both launch modes and refuses to start unless the live adapter SHA equals the amendment's `frozen_adapter_sha256` and the scientific hypothesis SHA is unchanged. [`verify-multiquery-memory2-probe-v1.py`](verify-multiquery-memory2-probe-v1.py) checks the launch amendment/hypothesis bindings, requires the run config's adapter execution-source hash to equal the amendment, verifies every copied execution source, and records both hashes in its result.

[`score-multiquery-memory2-run.py`](score-multiquery-memory2-run.py) now reads `multiquery-memory2-amendment.json` and fails closed unless its schema and uncertified status are correct, its scientific hypothesis filename and SHA match the current hypothesis, and it contains a valid lowercase SHA256 `frozen_adapter_sha256`. It then requires the training launch amendment hash, config execution-source hash, and copied `execution-mesh_adapter.py` bytes to form one consistent chain. The scoring result records `memory_amendment_sha256` and `mesh_adapter_sha256`.

The final binding values are:

- scientific hypothesis SHA256 `5dbb75c950a883a9e2fac635f606597cdfc9447f1f7825ed945a548ee0848b01`;
- memory amendment SHA256 `800468cd76c4051da9ad312e96831b1345f34f074f2ec16e36f39dfa6ca20da4`;
- reviewed adapter SHA256 `35accbea3d1d27eba1dd5c710c60a5de76845d5a06688e2846e4c0ebec674070`;
- launcher SHA256 `357ee92317ab74474e105c10eabc139d7d3596cd944eac1e371205b9b193e49b`;
- probe verifier SHA256 `3ecb378fa0fbed7d553e005548ae2f99521d6f940e5f60915697e545f4e942c3`;
- final scorer SHA256 `600a9262c086422836c2a77824271d094d78c99d3b8d1356861497b5c5fc0c04`.

The scorer test suite now covers launch-amendment drift, amendment-to-hypothesis drift, config adapter-hash drift, copied adapter-byte tampering, and successful result hash reporting, in addition to its prior schedule, finite-value, inventory, trace, and provenance cases.

These are provenance checks only. They do not change the scientific hypothesis, optimizer, data, schedule, objective, or promotion thresholds.

## Final selection-plan verification

The final selection plan SHA256 is `08b4e41b9cc4ebc3fad45008f7abcbd30f9c6facc45966123430fcf1eb9f9a43`. Independent CPU replay against `training_queries` and the actual seed-20260926 list-shuffle/`order.pop()` scheduler reproduced every `expected_steps` entry, visit number, query count, and query key exactly.

- The selected IDs are exactly the prior eight stress IDs plus `mesh-relation-32-d7f7bca41690130e492545e4`.
- That added case is the failed case, maximum Phi prefix at 1,321 tokens, maximum prefix-plus-query total at 1,361, and maximum attention proxy at 54,440.
- Each of the nine cases appears exactly four times.
- Every lookup, prose, and relation visit contains eight planned query keys; comparison and natural visits contain one.
- `steps == len(expected_steps) == 36`, and the summed query counts equal `query_loss_items == 148`.
- The derived capture cases preserve the plan's exact case order, and its index contains the same nine unique IDs.
- The preparation script SHA256 is `9dd1beef187f419e7afde3d59fe24d0e5c3160375de4e1c682d4431dc7b62d8b`.

The derived train-capture hashes are config `579924c44703d208462b1ab0a98f67afcf68a78076cee69261e3efc019ec8a2d`, cases `84ae2c604fb47ecbfaa3008b0d2d492e7078ef7639bf18ce3fb720de2fcc3556`, index `eee7928f84ec73c2c7b8af25fc1a9fd1e8aa935f70d590e3dc6b52faa79f927e`, and DONE `75b9e8f69735ce01fd075726ba949f445b1d9a067d94c7bbe0eab662b53149a7`. The unchanged eight-case development capture hashes are config `f6db7cc6f589eba7278a862d1f3fd6a451ca133b38417e130bbeb3287481ca90`, cases `13bccc594e1d99f4addf1aa54a02a526b884dfd3781f8f3098c8c353196e729a`, index `42b96d4c24eafa9fc88bffcfe510180d88d242ee1d4ca480fb41d00895c6a210`, and DONE `65279c9092a26ab98d8877752ddf19cba1b72c3de2bec59a91f0d72978018ba8`.

The verifier checks actual step/case/query order against the plan, total query count, finite losses and gradients, online-teacher count, source-only mapped traces, execution-only status, and immutable evidence hashes. The final 36-step plan is a suitable stress gate for this amendment.

## Correct path and quality behavior

- Probe output: `mps-qwen-phi-multiquery-memory2-probe-v1`.
- Full output: `mps-qwen-phi-train-multiquery-v1-memory2`.
- Probe train capture: `mps-capture-qwen3-train-multiquery-memory2-probe-v1`.
- Probe development capture: unchanged `mps-capture-qwen3-dev-memory-probe-v1`.
- Full train/development captures: unchanged scale-v1 captures.
- Probe and full run both use original V2 `best.pt`; neither uses the failed 499-step run or a probe checkpoint.
- Probe result sets `quality_certified=false` and `checkpoint_promotion_allowed=false`, and quality outcomes do not contribute to `execution_passed`.
- Full scorer rejects `FAILED.json`, requires the complete scheduled evaluation sequence before promotion, keeps active-run promotion null, and preserves the original development gates.

The launcher's check for the preserved prior exit code is directionally correct. The readiness artifact should also freeze `multiquery-v1-execution-failure.json` and its referenced evidence hashes so the exit-code check cannot become the only binding to the failed run.

## Non-blocking validation observations

The probe verifier uses Python `assert` statements. The launcher invokes the normal interpreter without `-O`, so the checks are active in this workflow. Explicit exceptions would be more robust for standalone use but are not a blocker for the frozen command.

The MPS telemetry is correctly labeled as non-peak memory. Probe success proves that the bound workload completed under the configured cap; it does not measure the eliminated transient directly and does not certify quality. External swap monitoring should remain part of the execution record because the verifier cannot infer sustained system swapping from MPS allocator counters alone.

## Launch decision

The launcher, verifier, scorer, amendment, selection plan, and captures are mutually consistent and suitable for the memory2 probe. The final readiness assembly step must freeze the hypothesis, amendment, reviewed adapter, launcher/verifier/scorer, selection script and plan, these finalized reviews, all train/development capture metadata, and immutable prior-failure evidence in one launcher-enforced map. The readiness file is intentionally created after this review so it can bind the review hash; its absence at review completion is the one remaining assembly step and is not an unresolved code blocker.
