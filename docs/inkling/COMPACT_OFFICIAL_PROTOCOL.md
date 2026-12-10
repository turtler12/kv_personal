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

CPU tests cover deterministic position/suffix preservation, native fallback/no injection, actual target bytes, frozen generation groups, lease/resume behavior, donor depth and compressed capture receipts, dual input identity, native-control pairing, and separate graph denominators. Two freshly remapped development prompts matched the historical V-only states in all 4,608 tensors. Actual batch1/batch2 runs verified every receiver load, but one continuation changed from 1,075 to 1,908 tokens; the other seven-token continuation was identical. Both schedules scored 1/2. They are not treated as output-equivalent, and their scores are not substituted for the independently measured official batch8 population.

**The predeclared full-160 V-only QuALITY100 panel is complete and Cloudflare read-back verified.** Native Mini scored 86/100, native Small 82/100, and transfer 57/100. All 100 rows genuinely use the compact-transfer route; none are native-full fallbacks. Relative to Small, transfer won three questions and lost 28. Twenty-five transferred outputs reached the unchanged 2,048-token cap. Median output lengths were 779 transfer tokens versus 327.5 native Small tokens. This does not establish near-native retention. The separate same-token compressed-native control100 has not been run.

The [three-arm graph](figures/compact-value-quality100.html) reports document-cluster uncertainty and the exact denominator. Full questions, contexts, raw/parsed answers, output IDs and flags are at `/Users/medha/Desktop/yc/inkling-results/2026-12-10/hillclimb-official/candidates/compact-value-quality100/paired.jsonl`, SHA `f923c6ec1962a57772c2dcaec4dfe824eba16956ccaf1bba922135d2729e7998`. The completed candidate digest is `9c4a210a49143366efd789a00e9720f95f5835093c51c7af29d76c333ff51b3e`; weight index `72412f99919bd610d1e2ad0d932de7076c72f04d131a27617b92747e1fe7f4a5`. Serving-speed evidence must match that identity and the demonstrated target state. The full-position 1,300-question primary remains a separate unchanged experiment.
