# Sealed confirmation workflow

Status: prepared, **not released**. No confirmation item payloads were opened,
no confirmation model calls were made, and no confirmation scoring was run while
preparing this workflow. Candidate identity is still pending development64.

## Acceptance and release

1. Finish **all 64** paired development questions for Mini, native Small, and the
   exact candidate. Every official score must be final, including isolated
   BigCodeBench execution and successful gold controls. Verify the R2 receipt.
2. Require candidate-minus-native-Small macro gap **at least −3 percentage
   points**, and retain **at least 95%** of native Small's full-credit answers.
   Report the paired, task-stratified document-cluster 95% interval and lost
   full-credit count. These are exploratory point-estimate thresholds; the
   interval is reported, not silently treated as a population guarantee.
3. If selecting task routing, freeze every task's transfer/native-fallback
   decision. Report hybrid quality, genuine-transfer quality, and native-fallback
   coverage separately. An all-native policy does not qualify as translation.
4. Freeze candidate source-plan hashes, full inference/transformation/routing
   policy, training-manifest SHA, checkpoint index and payload-manifest SHAs,
   checkpoint R2 verification-receipt SHA, runtime archive SHA and commit,
   tokenizer SHA, generation-config SHA, and official scorer-pins SHA. No
   checkpoint refitting on development or confirmation questions.
5. Run `scripts.inkling_confirmation_gate` below. It recomputes development
   qualification, rejects incomplete/nonqualifying results or missing pins, and
   creates a new freeze file exclusively. It **does not read sealed data or
   launch anything**. The recorded checkpoint SHA pins must still be checked
   against actual deployed files by the launch supervisor.
6. Publish `freeze.json` under the canonical confirmation prefix and verify its
   SHA by R2 readback. A single supervisor exclusively creates the canonical
   `release-intent.json` before extracting or reading confirmation payloads.
   Existing release intent blocks a second release; inspect preserved work
   instead of replacing it. Pin the freeze SHA in every launch intent.
7. Run only that one frozen candidate/policy on sealed64, with the two genuine
   native references. No policy adjustment, prompt/budget change, or candidate
   replacement after observing confirmation answers. Native batch intent files
   prevent automatic retry of uncertain calls. Each arm has at most 64 question
   generations; forward-only donor/capture work is recorded separately.

Passing this gate qualifies **quality confirmation**, not a speed claim. A
speed claim still needs matched native/translated timing including donor,
mapping, transport, native repair/patch, and any donor decode.

```sh
python -m scripts.inkling_confirmation_gate \
  --dev-manifest /inputs/development.json \
  --paired /candidate-dev64/paired.jsonl \
  --decision /confirmation/candidate-decision.json \
  --receipt /candidate-dev64/verified.json \
  --receipt-sha256 <verified-receipt-SHA256> \
  --output /confirmation/freeze.json
```

`candidate-decision.json` requires `manifest_sha256`, `candidate_label`,
`candidate_variant`, `candidate_source_plan_sha256` (list), `mapper_digests` (the
actual loaded mapper SHA set), `inference_spec`,
`runtime_commit`, and the eight SHA fields in `PIN_FIELDS` in the gate module.
Optional `routing_policy` uses the strict schema in
`scripts/inkling_routing_quality.py`; it must pin the same candidate source plans.
All transformation details—including evidence caps, coverage target, slot count,
repair fraction, donor mode/budget, and patch warmup—belong in `inference_spec`.

## Where the sealed data is

Local, already frozen files (do not open before release):

- `/Users/medha/Desktop/yc/inkling-baseline-input/fresh-panels-20261208/confirmation.json`
- `/Users/medha/Desktop/yc/inkling-baseline-input/fresh-panels-20261208/confirmation-tokens.json`
- Shared unchanged `quality-config.json` and `scorer-pins.json` in that directory.

Laptop-independent canonical archive:

`r2:onetriangle-research/inkling-2/mini-to-small/day2-20261208/frozen-panels/panels.tar.gz`

The archive also contains the already public development panel. Release only
after the gate; do not inspect confirmation payloads while staging code.

| Artifact | Previously frozen SHA256 |
|---|---|
| Archive bytes | `60e2fd15ba21439ab5da762b25e7b10f4434a7382bcf111fdf645e16ec5caca8` |
| Confirmation manifest bytes | `ed2d879bef27d0ec2f05c6b8ea413a076f49fb04b38569937b34a62e2d1cd4ac` |
| Confirmation manifest semantic hash | `45aa40e2a714c7b8705463fff5c1f0e6de47f1b566239cebf4110cb771e64591` |
| Confirmation token-ledger bytes | `11045bd20e363a69a48905630c03a4e31166d22f7b48c2ceee450a828b757e7f` |

Use remote run root `/home/ubuntu/inkling-day2/confirmation` on primary and
`/home/ubuntu/inkling-mini-day1/confirmation` on secondary, with the same freeze
SHA. Canonical R2 output is
`r2:onetriangle-research/inkling-2/mini-to-small/day2-20261208/confirmation/`.

## Exact launch interfaces, after release only

Commands below execute inside the pinned container, with the frozen code at
`/work`, models mounted read-only at `/models/{Mini,Small}`, sealed files at
`/sealed`, and the unique run root mounted read/write at `/confirmation`.
Set `PYTHONPATH=/work`, `HF_HUB_OFFLINE=1`, and `TRANSFORMERS_OFFLINE=1`.
Image: `vllm/vllm-openai@sha256:05721c25041d22cfdd62be17e7691569eb2b0b246f06699ff7f04e186a10ae34`.
All launches need the existing host GPU lease; none are scheduled by this document.

Prepare exact original IDs; no truncation or generation-setting changes:

```sh
python -m kvt_vllm.inkling_pilot prepare --kind quality \
  --manifest /sealed/confirmation.json --ledger /sealed/confirmation-tokens.json \
  --config /sealed/quality-config.json --output /confirmation/native-plan.json
```

Genuine native references, each in its own unique output directory:

```sh
python -m kvt_vllm.inkling_native_batch \
  --plan /confirmation/native-plan.json --directory /confirmation/native-mini \
  --arm small --model /models/Mini --revision fcd43a4241eb71e9f56f5f4d4bb125438cc613d9 \
  --tp 1 --batch-size 8 --batch-tokens 1024 --gpu-memory-utilization 0.85

python -m kvt_vllm.inkling_native_batch \
  --plan /confirmation/native-plan.json --directory /confirmation/native-small \
  --arm big --model /models/Small --revision 885d78bfca61a7e9a498e33cfa7ad35850533b8c \
  --tp 8 --batch-size 8 --batch-tokens 1024 --gpu-memory-utilization 0.96
```

The driver derives the required maximum model window from each original prompt
plus its unchanged task budget; no fixed 32K truncation is introduced. Temperature
0, seed42, original 2048/4096 budgets, exact thinking-off template, eager execution,
and disabled prefix caching remain frozen.

Build the selected candidate using its **already selected** pipeline. There is
no universal mapping command that can silently substitute another architecture:

- Exact-prefix/window candidate: `kvt_vllm.inkling_pilot capture` takes
  `--plan --directory --role mini|small --model --revision --tp`; `map` takes
  `--plan --directory --checkpoint --adapter --attention-adapter --device`.
  Apply only the frozen repair-boundary policy to original IDs before capture/map.
- Compact/sparse candidate: `kvt_vllm.inkling_salience --model --plan --output
  --revision` generates genuine donor probes. `kvt_vllm.inkling_compact_memory
  prepare --plan --directory --tokenizer --salience --slots --budget
  --short-fraction --evidence-fraction --protect-literals --per-eval 8`
  constructs all64 jobs; add `--sparse` only if selected. Its `map` command
  consumes `--plan --directory --checkpoint --lexical --attention --device` as
  applicable to the frozen architecture. Do not substitute default evidence caps.
- Hidden anchors: `kvt_vllm.inkling_hidden_memory prepare --directory --template
  --tokenizer`; `capture --directory --model --revision`; `map --directory
  --adapter --opening --device`. The template must be the frozen sparse policy,
  including the selected slot count. Training is not run on confirmation.
- Donor draft, grounding, coverage, and native patch transforms, if selected,
  must use their exact frozen module/argv from `inference_spec`, with all source
  work and additional receiver prefill/decode explicitly retained in output.

Execute the mapped receiver using the selected arm only:

```sh
python -m kvt_vllm.inkling_replay_batch \
  --plan /confirmation/candidate/plan.json --directory /confirmation/candidate \
  --engine-config /confirmation/receiver-engine.json \
  --arms mapped_replay --model /models/Small \
  --revision 885d78bfca61a7e9a498e33cfa7ad35850533b8c \
  --tp 8 --quality-batch 8 --batch-tokens 1024 --gpu-memory-utilization 0.96
```

Use `--arms mapped` for exact-original-prefix candidates. Batch8 requires the
already verified physical loader path; keep its exact implementation pin.
For a routed policy, build transfer jobs from task metadata before inference;
reuse native Small's already generated reference on declared fallback UIDs,
and label those as native fallback rather than generating or labelling transfer.

## Official scoring, pairing, and archival

Export each saved arm with `python -m scripts.inkling_score_candidate
--candidate-root ROOT --arm small|big|mapped|mapped_replay --scoring-config
LOCAL_SCORERS --output OUTPUT.jsonl`. It preserves full original and actual IDs,
model/loading proof, actual source plans, work counts, and raw answers.

Use the existing isolated `score_fresh_code_arm.py prepare` / staged
`orchestrate.py` / `score_fresh_code_arm.py join`, with unique confirmation stage
directories and `--expected-n 64`. The wrapper consumes the supplied source rows;
it does not select development questions. Freeze its official code/environment
pins, and require every BCB gold control to pass before accepting generated tests.

**Do not reuse the development watcher's hard-coded native-reference paths.**
Pair only confirmation UIDs against confirmation Mini/Small outputs. Validate
the sealed manifest hash, exact64 coverage, source-plan identity, and generation
settings. Run `scripts.inkling_paired_quality.summarize` only after all scores are
final. Retain every question, all three raw answers, parsed answers, gold,
score/finish status, work/identity receipts, and flags for target-quality loss,
lost full credit, Mini-error recovery, gains, budget caps, and native fallback.

Publish incremental groups of8 with explicit partial/unscored status; publish
canonical `paired.jsonl`, `interesting.jsonl`, complete summary, official scoring
evidence, and final readback receipt only after all64 are complete. Report both
point criteria and the paired interval; the one-conversation LoCoMo limitation
remains explicit. A failed confirmation remains a failed result, not a new
development set for another candidate.
