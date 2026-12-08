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

A separate longer question-bearing context screen is being prepared. It must have its
own explicit original-input manifest, genuine-route coverage and length-specific timing
gate before it can authorize a length-specific claim; this runtime rejects substituting
that schema for the full-panel gate.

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
