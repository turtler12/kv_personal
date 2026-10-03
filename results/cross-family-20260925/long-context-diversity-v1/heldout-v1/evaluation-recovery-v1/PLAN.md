# Complete the frozen diversity heldout controls

The original heldout stopped before wrong_source at the disk reserve check, after native, split_native, and mapped completed. Keep the original failed run and every artifact immutable. This recovery completes the five missing controls for the same selected step-256 checkpoint, same 768 heldout cases, same frozen evaluator and scorer, and same quality gates. No training, reselection, new cases, threshold changes, or speed claim is permitted.

The completed mapped/native accuracy-gap gates already fail at 512 and 1024 tokens. Remaining controls characterize the mechanism; they cannot reverse those failures. Full task and all 48 four-model paths remain unqualified.

## Reuse and recovery boundary

Bind and independently validate original protocol-v2, runner/launcher/tests, raw rows and arm DONE records for native/split_native/mapped, combined semantic rows, source/target journals, runtime, memory/admission records, all failure/exit records, launch/supervisor records, completed-arms audit and process release. Replay the original arm validators and raw-to-semantic conversion. Require exactly 2,304 reused rows and no later-arm rows. Original end-of-evaluation parameter-version checks were not reached; do not imply otherwise.

Load the same source BF16 SDPA, target FP16 eager and FP32 rank-64 mapper on mps:0, frozen/eval/no-grad. Before the five controls, run native and mapped on eight fixed parity cases: the first two factual bases, each at all four lengths, in original case order. Require generated IDs and termination to match originals, absolute first-token NLL difference <=1e-6, and exact forward IDs/cache/suffix proofs. These 16 diagnostic rows do not enter the quality score.

Run wrong_source, wrong_native, targetzero, no_context, sourcezero in that order. Keep actual source/target forward hooks, recipient suffix-only checks, cache growth and decode IDs, physical zero before the mapper and physical zero before target cache creation. Validate each full 768-row arm before marking it complete.

Combine 2,304 reused rows and 3,840 new rows in the original eight-arm order, record exact per-arm provenance, and run the unchanged score_heldout.py on exactly 6,144 rows. Preserve raw evaluator flags; strict exact answer plus EOS from the frozen scorer defines quality. Rehash frozen input and checkpoint bindings, check model/mapper no-grad/version/runtime invariants, and require durable child/driver/supervisor exit records. A failed run remains failed even if some arms completed. Independent review and root process/lock release verification precede any completion claim.

## Resources and admission

Use a separate exclusive output, inherited canonical lock inode 175999365 (device 16777232), existing conflict detection, child timeout 21,600 seconds and supervisor timeout 21,900 seconds. Never unlink the lock or touch unrelated processes. No captures, training tensors, checkpoints or network uploads are created.

Keep the existing per-stage storage requirement 33,554,432,000 bytes: 30 GiB reserve +256 MiB journal allowance +1 GiB headroom. Credit only committed files inside the new recovery output against that allowance. Check after model load, before parity, before each control, and at completion. Original files are not credited.

The failed run lost 2,846,601,216 bytes between its post-load and failed admission snapshots. Add that observed transient as a launch-only margin: require at least 36,401,033,216 free bytes and the unchanged >=70% free-memory admission before launch. This is an empirical margin, not a guarantee against unrelated disk use. Do not lower a guard to make launch pass, delete research artifacts or repeat a launch automatically after failure.

## Validation before launch

Test immutable binding failures before dynamic imports; exact reused coverage/semantics/journals; missing/extra/wrong arm rejection; parity IDs/termination/NLL and hooks; physical zero and source-only proofs; unchanged stage budget and stronger launch margin; exclusive outputs, lock and owned-process lifecycle; spawn/wait failures and durable nonzero exits. Run targeted tests, Ruff, Pyright and full offline CPU protocol validation, followed by an independent review of the exact protocol and source hashes. Root owns protocol construction and the launch decision.
