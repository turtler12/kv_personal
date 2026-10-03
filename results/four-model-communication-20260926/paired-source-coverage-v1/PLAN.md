# Matched-update and category training coverage study

This is a failure-directed Qwen3-4B → Phi3.5-mini experiment. The preceding paired-source study completed valid execution but failed seven prospective development criteria: parent, control, and sensitivity scored 11, 12, and 10 exact answers with EOS out of 64, versus 62 for native Phi. Both trained arms had 32/32 positive TRAIN margins, but no margins reached 1. No checkpoint or route was qualified. The previous study prescribed broader training coverage when positive TRAIN fit does not transfer to development data.

This plan is defined before new preparation, capture, or training. It does not change any earlier gate or evidence. The formal comparison is between the two new endpoints described below; previous 64-update endpoints are descriptive context only.

## Data and treatment

Use all 29 `eligible: true` TRAIN candidates in the already frozen `../cuda-training-pilot-v1/training-pair-geometry-v1.json` (SHA256 `bac7e09f28982c7462e92111143031fe2e7dc72e9be7ecbb3fa7a07c5c557350`). Use the original 16 selected IDs from the previous prepared file (SHA256 `227203a8ade2e533e0ae2a1c2043cf94d77b94265824c6ce442966079f3e50eb`) as the repetition subset. Assert exact subset membership, no diagnostic DEV or heldout IDs in TRAIN, and no outcome-based selection.

Order the 29 cases by the frozen category order (comparison, lookup, prose, relation), then case ID. There are 7 comparison, 4 lookup, 7 prose, and 11 relation cases. Recapture all 58 original/counterfactual variants in one bound CUDA Qwen runtime. Both arms must consume the identical captured tensors for overlapping cases. Retain the original frozen rendered IDs, spans, masks, suffixes, distinct gold strings, and same-token-geometry checks.

- **Broad:** Four full passes over the 29 cases, giving exactly 116 updates.
- **Repetition:** At each broad step, select the next original case round-robin within that step's category. Each category has four original cases; counters begin at zero and continue across passes. This gives exactly 116 updates with the identical category at every step: 28 comparison, 16 lookup, 28 prose, and 44 relation updates.

The prepared artifact must hash-bind both explicit schedules. Identity diversity and per-case repetition are the intended treatment. This matches update counts and category order, not FLOPs or wall time: prefix lengths differ. Do not infer a pure duration effect from the old 64-update run.

## Training

Both arms start from the original step4608 parent, SHA256 `222d0a6d00551bb3e32d612b12a8a146b919e7f7ce93fc3a6911add78d96c137`, with fresh AdamW, learning rate 3e-5, epsilon 1e-6, foreach disabled, and the unchanged clipping rule. Retain the prior objective exactly: CE 1, KL 1, normalized cache MSE .02, symmetric paired-source ranking coefficient 1 and margin 1 nat per supervised token including EOS. Average original and counterfactual directions; backpropagate one variant at a time. Both source and recipient models remain frozen; only the translator is trained. Preserve connected-cache and source-only receiver auditing.

Each arm executes 232 teacher and 464 mapped training forwards. After update 116, measure both matching/crossed directions for all 29 cases in the shared inventory: 116 additional mapped forwards, including cases untrained by the repetition arm. Label that distinction explicitly. The expected connected-gradient-cache count is 29,696 tensors (64 K/V tensors × 464 mapped training calls). Save one endpoint per arm with exact step 116 and actual arm identity; no intermediate checkpoint selection, optimizer reuse, or endpoint promotion.

## Development decision

Evaluate both endpoints on the unchanged reused 32 DEV pairs, all six arms and two variants: 384 rows per endpoint. Retain the fixed 30 native-valid IDs and every frozen source-only, physical pre-adapter source-zero, target-zero, no-context, full/split-native parity, finite-cache, immutable-cache, and frozen-model check. Existing Qwen DEV source artifacts keep their original capture provenance; translated artifacts bind the actual new endpoint and evaluation plan. Do not rerun the parent solely to duplicate an already completed reference.

With broad in place of the prior sensitivity arm and repetition as the formal control, require all of the following unchanged development thresholds:

- Broad gets both distinct answers and accepted EOS correct on at least 16/32 pairs, and at least 8 more pairs than repetition.
- Broad gains at least 8 exact+EOS answers out of 64 over repetition; at most 2 original answers go from repetition-correct to broad-wrong.
- On the same fixed 30 native-valid cases, broad R is positive on at least 24 and has median at least .05. Broad minus repetition R is positive on at least 24 and has median at least .05. R retains its frozen definition and source-zero subtraction.
- Physical source-zero produces at most 2/32 exact+EOS answers for each variant; all frozen integrity and parity checks pass.
- Broad positive matching-versus-crossed margins exceed zero on at least 28/32 directions of the original subset, 23/26 directions of the added 13-case subset, and 51/58 directions of the full inventory. These separate counts prevent familiar cases from masking failure to fit the added cases.
- As a comparison-validity gate, Repetition must have positive margins on at least 28/32 directions of its original trained subset. If that control fails to fit, do not attribute a DEV difference to broader identity coverage. Report margins at least 1 separately for both arms and subsets; positive does not mean the ranking objective was satisfied.

These are exploratory development gates, not quality certification or checkpoint promotion. No heldout evaluation is authorized by a DEV result alone. Preserve failures. If broad TRAIN fit fails, investigate fitting capacity/optimization; if fit succeeds but transfer still fails, the current data coverage remains inadequate and requires a separately defined next experiment. Similar endpoint behavior does not establish a coverage benefit. Broader natural-language quality and all 48 mesh paths remain unproven.

## Resources and execution

Use the already authorized GH200 directory `/home/ubuntu/model-mesh-20260926/paired-source-coverage-v1/`. Preserve service PID25085 and the persistent lock inode 64769:19190451. Never overlap source and target model residency or duplicate a running job. Keep inherited admission boundaries: 64 GiB free device memory before admission, 52 GiB allocator ceiling, 60 GiB observed own-process ceiling, 30 GiB free-disk reserve, and existing spool/copy limits.

Geometry audit bounds: source prefixes 185–1234, target prefixes 202–1297; maximum source prefix is below 1536 and maximum target teacher sequence is at most 1340 under the 2048 limit. Raw source storage for 58 captures is exactly 8,977,121,280 bytes; largest source tensor is 363,921,408 bytes. Admission must account for serialization metadata, two approximately 392 MB endpoint files, atomic-write peak, journals, and reserve; do not substitute source-byte bounds for target-cache/runtime memory checks.

Declare capture and each training arm timeout as 1800 seconds and each endpoint evaluation timeout as 8100 seconds. These are failure ceilings, not ETA promises. Use source capture, training, and evaluation as separately validated stages, with exact payload hashes and process/lock release evidence. Do not alter the numerical evaluation runtime for this study unless a separate parity experiment proves equivalence first. The unrelated H100 tensor upload remains pending and is neither reused nor rerouted here.
