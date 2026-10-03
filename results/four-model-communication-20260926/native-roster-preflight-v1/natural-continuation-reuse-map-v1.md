# Natural continuation reuse map

This is a code and artifact inventory for a prospective mechanism study. It reports no new model outcome and does not authorize route qualification, training, or promotion.

## Reusable execution path

- `research/router/research/real_kv_transfer/mesh_rendering.py:394` provides `render_natural(tokenizer, case, scored_tokens=64)`. It makes a concatenative prefix/continuation split, uses the first continuation token as the unscored decoder seed, and returns exactly 64 scored target IDs plus geometry and content hashes.
- `research/router/research/real_kv_transfer/mesh_campaign.py:263` provides `ModelRuntime.continuation_logits`. Native execution forwards prefix plus continuation inputs; mapped execution forwards only the same continuation inputs with the transferred cache. `continuation_nll` at line 285 computes finite cross-entropy over the same 64 target IDs. `capture` at line 294 captures the source prefix cache.
- `research/router/research/real_kv_transfer/mesh_evaluation.py:76` provides `_native_cache`, the existing source-only prefix forward. `RouteEvaluator.transfer` at line 203 transfers that message through the route while recording cache continuity, layer/position transformations, and that intermediate models did not forward tokens.
- `RouteEvaluator.evaluate_natural` at `mesh_evaluation.py:443` is the closest complete evaluator: it measures native, mapped, and physically zeroed-source NLL and rejects mapped executions that prefill the target prefix or fall back to native context.
- `research/router/research/real_kv_transfer/evaluate.py:329` provides a NumPy `KL(reference || candidate)` helper with shape checks. For GPU-side full-vocabulary tensors, the established implementation is `F.kl_div(mapped.log_softmax(-1), native.softmax(-1), reduction="batchmean") / token_count`, used in `results/four-model-communication-20260926/learned-source-layer-routing-v1/routing_stage.py:344` and `mesh_campaign.py:1282`. `evaluate.py:593` and `:605` also provide NLL/perplexity and next-token KL/top-k reporting helpers.

A minimal reusable measurement therefore renders once per receiver, obtains native logits with the full prefix, captures and transfers only the source prefix cache, obtains mapped logits from continuation inputs plus transferred cache, and scores both against the identical 64 target IDs. Native-to-mapped conditional KL can be computed from those same logits without another forward. The required trace assertions already exist: mapped target `prefix_tokens_forwarded == 0`, no generated/native prefix, no target context prefill, and no native fallback.

## Controls and the missing shuffled arm

Physical source zero is already implemented at `mesh_evaluation.py:223`: source content is zeroed before the first adapter, and every edge records the intervention. The acceptance validator checks this trace at `mesh_acceptance.py:570`.

There is no natural-text shuffled-source arm. `RouteEvaluator.transfer` accepts only `none` and `zero_content` (`mesh_evaluation.py:209`). The existing `wrong_source` arm is a factual original/counterfactual control (`mesh_evaluation.py:423`, validated at `mesh_acceptance.py:757`), so it is not evidence for document shuffling. A prospective natural study would need an outcome-blind, predeclared permutation of source documents at the captured-message boundary, while keeping each receiver's continuation inputs and target IDs unchanged. Its row and transfer trace must bind the source case/hash and permutation. This additive arm and its validator are the only control-path utility missing from the requested native/mapped/physical-zero/shuffled comparison.

## Local corpus evidence

- `.omx/context/four-model-corpus-20260926.json` pins `Salesforce/wikitext`, revision `b08601e04326c79dfdd32d625aee71d232d685c3`, configuration `wikitext-103-raw-v1`, license, and two parquet hashes. Exact pin copies are stored under `data-v1`, `data-v2`, and `data-scale-v1`.
- `research/router/research/real_kv_transfer/mesh_data.py:342` provides `load_wikitext_cases`. It verifies the pinned parquet hashes, partitions articles deterministically by article hash, and preserves contiguous prefix/continuation text and provenance hashes.
- Derived natural records are present locally: `data-v1/dev-natural.json` (8), `data-v2/train-natural.json` (48) and `dev-natural.json` (16), and `data-scale-v1/train-natural.json` (1024) and `dev-natural.json` (256). `data-scale-v1/manifest.json` binds their file hashes and labels them training/development only.
- The two raw parquet files named by the pin are currently absent at their pinned `/private/tmp/four-model-corpus/...` paths, and no replacement Wikitext parquet was found in the repository. Thus the pinned public source corpus is identified but is not presently available locally for generating a fresh cohort. Existing derived JSON cohorts are locally available but already exposed and must not be called fresh or held out.

## Full 48-route acceptance remains unchanged

`research/router/research/real_kv_transfer/mesh_acceptance.py:36` defines the default qualified policy: 2,048 factual cases per category, 2,048 natural documents per route, exactly 64 scored NLL tokens, 100,000 bootstrap resamples, retention limit 0.01, control limit 0.20, and natural mapped-minus-native NLL limit 0.02. The route inventory is 12 directed direct routes, 24 ordered two-hop routes, and 12 roundtrips (`mesh_acceptance.py:73`).

For every route/category/variant, native factual accuracy must be at least 0.90, the conditional-retention Clopper-Pearson upper bound and net deficit must be at most 0.01. The `no_context`, `zero`, `zero_source`, and `wrong_source` controls must each have a success upper bound at most 0.20 (`mesh_acceptance.py:1100`). For natural text, both the point estimate and multiplicity-adjusted bootstrap upper bound for mapped-minus-native NLL must be at most 0.02; mapped-minus-zero-source NLL and its upper bound must both be strictly negative (`mesh_acceptance.py:1137`). Validation also requires exactly the frozen article set for all routes, finite values, target-token/hash agreement, frozen artifacts, and complete source-only transfer traces (`mesh_acceptance.py:863`).

The current status remains `0/48 routes qualified` in `results/four-model-communication-20260926/status.json:2-5`. `mesh_acceptance.py` contains legacy model-ID defaults, but `build_acceptance_report` at line 1010 derives route model IDs from the supplied frozen manifest. Any future current-roster run must bind its manifest and protocol rather than rely on those defaults. A smaller continuation experiment can diagnose information transfer, but it cannot satisfy or replace the full acceptance inventory or gates.
