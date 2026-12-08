# Lexical-policy confirmation release

This is a separate runtime for the frozen cheap CPU lexical router. It preserves the
previous length-only confirmation runtime. Neither runtime may open the sealed panel
until its pinned development and timing evidence passes; both claim the same exclusive
`confirmation/release-intent.json`, so only one candidate can use confirmation.

## Candidate and development evidence

Short original contexts (<1,024 tokens) use native Small before any donor call. Long
contexts use the existing frozen lexical selector: transfer only when evidence score
concentration is at least 0.75 and coverage density lift is at least 1.5. Transfer uses
at most 2,048 Mini input tokens, 32 mapped slots, the genuine Small opening, and the
selected native evidence/question suffix. Other long contexts use native Small.

The frozen development dispatch SHA is
`4f8fe72bb9dc97e07c44c385d94244146dee92ec09616ccfeab044a1e9322263`.
The complete development report is
`fresh-quality-score-20261208/diagnostics/policy-lexical-selective22-native42-dev64`.
It contains 22 genuine transfers and 42 native fallbacks. Macro quality is 77.1205%
versus native Small's 78.9435%; 47/49 native full-credit answers are retained. These
point estimates pass the predeclared −3 percentage-point / 95% retention gate.
The paired exploratory interval remains reported; passing is not proof of equality.

The release validator reconstructs the dispatch and chosen answers from the original
32 actual bounded-transfer responses. It checks original IDs, exact generation
settings, physical donor/receiver proofs, checkpoint and immutable R2 readback hashes.
The CPU preparation dry-run reproduces every selected donor/receiver ID and slot bin
without model calls. Official confirmation scoring retains all three answers, flags
lost target quality, and reports genuine transfer and native-fallback coverage separately.

## Full-panel speed gate

The `frozen_development_panel` release requires all 64 original prompts under both
native Small and the routed service (128 actual cold first-token requests). It accepts
either the serialized or packed implementation, with exact actual deployment pins.
Raw donor capture and eight-rank cache-load receipts must match the same frozen
selection. Native routes must show zero donor tokens and full native prefill.

Both the complete panel and its genuine-transfer branch must have positive aggregate
end-to-end latency benefit. The gate independently recomputes totals from actual clocks;
receiver-only prefill or historical synthetic timings cannot substitute. It additionally
requires a matching optimized standalone native Small run on the identical 64 prompts,
with raw streaming and server-metric proof of full native computation. The service must
beat that baseline for both aggregate comparisons. Native fallback overhead remains in
the service total. This is a panel-specific result, not a claim about other lengths.

The separate `frozen_question_bearing_length` gate uses the frozen generated RULER
screen: three fixed task families at each of 64K, 128K and 256K. It requires all three
original questions at the claimed length, at least one genuine routed transfer, and
at least 1.5× aggregate speedup over stock native Small across all three, plus
positive benefit within genuine transfers and against the co-resident baseline. It
checks co-resident controls, dedicated eager controls, and stock compiled native
Small separately. The stock baseline must prove uncached original-token computation
from its archived before/after metrics. Forced-transfer diagnostics cannot qualify
the router. Full answer requests cannot substitute for streamed first-token timing. The same
three officially scored answers must retain every native Small full-credit result
(with at least one such result) and average within 3 percentage points of native.
Score ties and the three-case denominator are explicit; no population claim is made.
This gate explicitly makes **no full development-panel throughput claim** and no
claim to reproduce official website quality scores. It pins the original nine-case
plan, route freeze and input manifest before using the measured results.

## Runnable interface and once-only execution

Secondary runtime: `/home/ubuntu/inkling-mini-day1/confirmation-lexical`.
The detached CPU waiter is `python -m scripts.inkling_confirmation_lexical --root <root>`.
Its configuration pins the source archive, every runtime file, scorer dependencies,
tokenizer, generation settings and all 288 checkpoint tensors. No request file is
created by preparation. A later explicit selection writes `release-request.json` with:

- `runtime_config_sha256`;
- `development_directory`, `development_receipt_sha256`;
- `timing_claim_scope: frozen_development_panel`;
- `timing_directory`, `timing_receipt_sha256`;
- `standalone_directory`, `standalone_receipt_sha256`.

For a length-specific request, set `timing_claim_scope: frozen_question_bearing_length`
and pin `timing_window`, `long_context_plan_sha256`, `long_context_route_sha256` and
`long_context_input_manifest_sha256`, plus `long_quality_directory` and
`long_quality_receipt_sha256`. Its timing directory contains the complete
`long9-evidence.tar.gz` and `verified.json`; standalone evidence is inside this archive,
so separate standalone-directory fields are not used for this scope.

The request pins completed immutable receipts; missing or mismatched evidence fails
closed before sealed IO. After qualification the runner claims the shared exclusive
release guard, writes its own immutable freeze/intent, downloads the pinned sealed
archive, and prepares its original prompt IDs. It runs genuine native Mini and Small,
then bounded Mini capture, CPU mapping and Small translation. It never regenerates a
request with an uncertain prior attempt. Native outputs use batch 8 and mapped outputs
batch 1; that scheduling difference is preserved. Official CPU scoring and three-arm
QA/interesting flags are uploaded with SHA readback verification under
`day2-20261208/confirmation/lexical/`.

Length-only runtime, sealed archive and original development artifacts remain unchanged.

## Frozen automatic selection

The pre-answer selection policy is immutable at
`confirmation-lexical/selection-policy.json` (SHA
`a8f7ab4b4511a34fb6e5cd0fc24b02b6e74e20cbafb2fcacf9dc4d10ca555480`).
It was frozen before any long9 answer files existed. The detached
`scripts.inkling_confirmation_select` first checks the complete matched development
panel, then the smallest qualifying long window: 64K, 128K, 256K. Failed criteria
are recorded. It writes a hashed request only after all gates pass; the independent
runner recomputes every gate before claiming the shared once-only release guard.
If no candidate qualifies, confirmation stays sealed.

Long-window quality is recomputed from the actual archived full answers and the
pre-query reference manifest. The repository RULER harness score is primary
(non-stop or looped responses score zero); the raw canonical substring-match score
is retained separately. Native Mini, native Small, routed and explicitly reused
forced diagnostics keep their full text, token IDs and finish/cap metadata. The
three-case gate requires at least one native Small full-credit result, no loss of
any such result, and an average quality gap no worse than 3 percentage points.
Ties do not imply identical answers. Passing the sealed64 panel can test general
retention; it cannot establish long-window generalization from three examples.
