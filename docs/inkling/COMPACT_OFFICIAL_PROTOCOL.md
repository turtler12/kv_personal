# Compact-prefix evaluation protocol

This is a separate candidate from the running full-position, half-capped 1,024-token-tail baseline. It keeps the original benchmark question, gold, generation budget, and native Mini/Small controls, but gives the receiver a **physically shorter deterministic prefix**. It must not be described as full-position KV translation.

## Routes and denominators

The proposed uncapped policy keeps the opening, the final 1,024 document tokens, and the question. Older document positions use the last eight positions of each fixed 64-token block. If at most 56 older document tokens remain, run native Small on the entire original prompt, without cache injection.

The frozen 1,300-question membership gives **733 true compact-transfer rows and 567 native-full rows**. Two of the native rows are additional to the 565 native rows under uncapped full-position maps: one ContractNLI document has 49 older tokens; one DevEval document has 53. Their complete UIDs and reasons are recorded in `hillclimb-official/compact-contract/uncapped-route-manifest.json` in the external results directory. No score-dependent routing is permitted.

The capped development policy remains separate. A capped prompt with no grid document slot is rejected; no undeclared fallback is introduced. A compressed Small-only control has its own `compact_native_control` route and denominator. A distilled embedding-only candidate is rejected by this version until its distinct route is implemented.

## Evidence and identity

Each row preserves:

- The original full input IDs/hash, original prefix length, and exact retained original positions.
- The actual receiver input IDs/hash and physical prefix length, with an unchanged native suffix and generation settings.
- The frozen mapper source, weight index and weight bytes; common candidate identity excludes per-job plan hashes but includes routing and both model revisions.
- For learned transfer, actual eight-rank Mini capture depth/token receipts, projected feature references, compressed native Small capture receipts, and the resulting eight target rank hashes. Official compact captures require Mini6 on the full prefix and no full-original Small prefill. Development can explicitly retain an actual Mini48 reference capture.
- Every generated response or forced-choice likelihood, actual load receipts, raw output tokens/text, score and official scorer evidence.

Projected Mini features may be reused by another fitted mapper only with `inkling_projection_equivalence.evidence(source_index, target_index)`: both actual weight files and indices are pinned, and projection shape, dtype and contiguous bytes must be identical. The capture retains its original checkpoint identity. The separate receipt is validated and archived; approximate projection matches are rejected.

The existing full-position collector remains unchanged and rejects shortened input identities. The compact collector validates physical inputs separately, then joins native controls on the original full identity. Native-only cached answers are reused only when their declared route and original generation batch peers are also native. All 100 DevEval rows are decoded freshly to preserve mixed native/compact batch peers.

## Execution

`inkling_official_compact_queue` stages immutable plans and verified target files on CPU. It uses the existing shared GPU lock and a configuration-bound host lease. The receiver model argument must match the captured deployment identity exactly (currently `/models/Small`); mount the pinned weights there rather than substituting the host download path. A CPU smoke check in the actual pinned image validates the engine arguments before a GPU lease. One pinned Small receiver can process successive plans: generation preserves original groups of eight; forced-choice scoring restores state for every forced token. Partial or changed outputs are rejected, and a completed answer is never silently rerun.

```sh
python -m scripts.inkling_official_compact_queue stage --config CONFIG.json --output RUN
python -m scripts.inkling_official_compact_queue validate --output RUN
python -m scripts.inkling_official_compact_queue run --output RUN
python -m scripts.inkling_official_compact_collect score --root RUN
python -m scripts.inkling_official_compact_collect archive --root RUN
python -m scripts.inkling_official_compact_collect collect --run RUN --membership MEMBERSHIP.json --native NATIVE.jsonl --output RESULTS --candidate NAME
python -m scripts.inkling_official_compact_report --paired RESULTS/paired.jsonl --output FIGURE_STEM
```

Scoring runs in the pinned benchmark environment, including executable Math/DevEval harnesses. Archive publication requires Cloudflare byte read-back. The report shows separate compact-transfer, compressed-native-control, and native-full panels with matched native controls and document-cluster bootstrap intervals. Quality replay timings are not serving latency. For a predeclared secondary panel, pass `--requested-task quality_chat@off` to the collector; it still validates all 1,300 native controls but requires all 100 frozen QuALITY IDs for panel completion. The panel denominator and the full 1,300-question suite are separate. `inkling_official_compact_publish` refreshes only read-back-verified rows and generates the three-arm figure for the declared tasks; pending rows never become zero scores.

## Current validation boundary

CPU tests cover deterministic position/suffix preservation, native fallback/no injection, actual target bytes, frozen generation groups, lease/resume behavior, donor depth and compressed capture receipts, dual input identity, native-control pairing, and separate graph denominators. **The full-160 V-only checkpoint is nominated for QuALITY100. Its real source captures, target tensors, projection-equivalence proof, and model-path preflights are complete; GPU batch1/batch2 continuation validation and the actual official answers remain pending.** The two freshly remapped development prompts match the historical V-only states in all 4,608 tensors. Existing full-position official jobs and frozen remote runtimes are unaffected.
