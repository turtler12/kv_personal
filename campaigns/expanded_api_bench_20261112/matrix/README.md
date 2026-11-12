# Expanded API benchmark matrix, 2026-11-12

This directory is a read-only launch specification. It does not modify the runner and is not a directly runnable KVT pipeline.

## Scope

Ten benchmark families are validated against the current repository:

`hellaswag`, `piqa`, `contractnli`, `bamboo`, `longhealth`, `qmsum`, `bcb`, `gsminf`, `longreason`, `docmath`.

The comparison target is two receiver families:

1. Generic Qwen mapped-prefill service (`qwen3.8-27b-prefill`) versus Qwen3.8-27B native.
2. GLM mapped service versus GLM-5.3 native.

Run matched item IDs across mapped and native arms. Do not compare arms with different eligible-item sets.

The Qwen campaign must not use the tau2 service. The validated local tunnel is `http://127.0.0.1:24110`: `/health`
identifies Qwen3.5-4B mapped prefill into Qwen3.8-27B with map digest `3b5ecb09a147fd9b`. Its hard campaign
defaults are thinking off, 32,768 total tokens, at most 1,024 completion tokens, and one serialized request at a time.
Every successful response must report `prefill.mapped=true`.

## N=100 selection contract

- Selection is deterministic repository order after existing salted ordering and eligibility gates.
- An item is eligible only if prompt plus the largest configured decode budget fits every compared arm's effective context gate.
- For the Qwen mapped arm, eligibility additionally requires `prompt_tokens + max_completion_tokens <= 32768`; the
  selected request budget cannot exceed 1,024 tokens.
- Select the first 100 eligible IDs and freeze their ordered IDs plus a digest before paid launch.
- `bamboo` has only 84 configured PaperQA items, so its full population is `N=84`, not 100.
- `gsminf`, `longreason`, and `docmath` are stratified. Existing `screen_n` means **n per bucket**, so setting `screen_n=100` would request up to 300 items per benchmark. A total-N=100 launch therefore needs a frozen external item manifest with a declared 34/33/33 bucket allocation, or a runner enhancement. Until one exists, do not claim a total-N=100 reason benchmark run.
- QMSum has 281 configured rows, ContractNLI 500, LongHealth 200, HellaSwag and PIQA 500 each, and BCB 500, so N=100 is supported after eligibility filtering.

## Existing support verdict

| Benchmark | Existing eval ID | Mode for API matrix | Item support | Scorer | Verdict |
|---|---|---:|---|---|---|
| HellaSwag | `hellaswag@off` | choice/logprob | HF validation, pinned | mean option-token NLL, argmin | Supported locally only. The OpenAI-compatible mapped services expose chat completions, not option continuation logprobs. |
| PIQA | `piqa@off` | choice/logprob | HF validation, pinned | mean option-token NLL, argmin | Supported locally only for the same reason. |
| ContractNLI | `contractnli@on` | chat generation | `contractnli_d50q10` | `letter@v1` | GLM supported. Qwen only as a thinking-off, 1,024-token, <=32k constrained slice after parse validation. |
| BAMBOO | `bamboo@on` | chat generation | `bamboo_paperqa_16k`, 84 rows | `letter@v1` | GLM supported at N=84. Qwen additionally needs the thinking-off 1,024-token constrained protocol. |
| LongHealth | `longhealth@on` | chat generation | deterministic patient test split | `letter@v1` | GLM supported. Qwen only for rows fitting prompt + 1,024 <= 32,768. |
| QMSum | `qmsum@off` for Qwen; `qmsum@on` for GLM | chat generation | pinned QMSum v2 eval | `qmsum_judge@v1` | Qwen's existing 512/1,024 thinking-off budget is compatible on <=32k rows; paid judge and key-facts pin required. |
| BCB | `bcb@on` | chat generation | frozen `bcb-eval-v1.json` | `bcb@v1` pass@1 | GLM supported. Qwen's 1,024 cap is below the canonical 4,096-token first pass, so Qwen is pilot-only and non-equivalent. |
| GSM-Infinite | `gsminf@on` | chat generation | `eval-gsminf-v1` | `gsminf@v1`, exact integer | Supported by KVT, but total-N=100 selection is not representable with current stratified `screen_n`. |
| LongReason | `longreason@on` | chat generation | `eval-longreason-v1` | `letter@v1` | Same stratified-selection blocker. |
| DocMath | `docmath@on` | chat generation | `eval-docmath-v1` | `docmath@v1` | Same stratified-selection blocker. |

HellaSwag and PIQA are not launchable through these chat-only mapped APIs without adding an API logprob protocol or defining a new generated-answer eval. Neither exists in current support, so they remain blocked for the requested API matrix.

## Pilot sizes

Pilots are cumulative and use the frozen final order.

| Stage | Ordinary benchmarks | BAMBOO | Stratified reason benchmarks | Purpose |
|---|---:|---:|---:|---|
| P0 schema/probe | 1 | 1 | 1 per bucket | Model ID, auth, response shape, scorer parse |
| P1 smoke | 5 | 5 | 2 per bucket | Context fit, finish reasons, obvious scorer failures |
| P2 pilot | 20 | 20 | 5 per bucket | Estimate error and out-of-budget rates before paid expansion |
| Final | 100 | 84 | 34/33/33 total, blocked pending frozen-manifest support | Matched-arm comparison |

A stage advances only after every arm has the same completed item IDs and all required scoring rows.

## Decode and scoring budgets

Use repository-native budgets, not ad hoc API caps:

- GLM ContractNLI, BAMBOO, LongHealth thinking-on: 4,096 first pass, retry at 8,192 only on `out_of_budget`.
- Qwen ContractNLI, BAMBOO, LongHealth constrained slices: thinking off, 1,024 first pass, no retry, prompt + decode <=32,768.
- GLM QMSum thinking-on: 4,096 first pass, retry at 8,192. Qwen QMSum uses the existing thinking-off 512/1,024 budget on compatible rows.
- GLM BCB thinking-on: 4,096 first pass, retry at 8,192. Qwen BCB is limited to a noncanonical 1,024-token pilot and must not be reported as protocol-equivalent final BCB.
- GSM-Infinite, LongReason, DocMath: 16,384, no retry.
- HellaSwag and PIQA: no generation budget because supported protocol is local continuation logprob scoring.

Operational caps before a stage starts:

- Freeze the exact request count: `arms × selected items`, plus only configured out-of-budget retries.
- QMSum adds one paid judge request per completed answer and may make up to six attempts only for malformed/missing judge output.
- Require an explicit operator-entered USD cap in the launch record after current provider pricing is checked. Pricing is intentionally not copied here because it can drift.
- Never expose or record credential values. Record only whether each required environment variable is present.

## Early-stop rules

Stop the current stage and do not expand if any condition holds:

1. Served model ID, provider, quantization, reasoning mode, or provenance differs from the pin.
2. Qwen `/health` does not report map digest `3b5ecb09a147fd9b`, or a response lacks `prefill.mapped=true`.
3. Any compared arm uses a different ordered item-ID list.
4. More than 5% of attempted rows fail transport/provider requests after configured retries.
5. More than 10% of rows are out of budget in P1 or P2.
6. More than 5% of generated multiple-choice answers are unparseable after P1.
7. Any context-window refusal appears in only one arm. Recompute the shared eligible set instead.
8. QMSum judge served-endpoint drift occurs, the key-facts pin is missing, or more than 5% remain unscored after judge attempts.
9. BCB scorer environment lock mismatches, its state directory is missing, or sandbox execution is unavailable.
10. A mapped service reports missing cache injection/provenance evidence.
11. Cumulative estimated spend would exceed the operator-entered cap.

A quality difference alone is not an early-stop criterion at P0/P1. At P2, a clearly catastrophic mapped arm may be stopped only if the paired bootstrap interval or an exact paired failure count is recorded and the decision is labeled exploratory.

## Launch order

1. Read-only config validation, then Qwen `/health` verification and a one-row smoke requiring `prefill.mapped=true`.
2. ContractNLI P0/P1, then LongHealth P0/P1. These exercise standard long-context letter scoring.
3. BAMBOO P0/P1, capped at its 84-row population.
4. QMSum P0/P1 with judge disabled first, then score only after generation parity is confirmed.
5. BCB P0/P1 after the scorer environment and state directory pass their checks.
6. Reason benchmarks P0/P1 per bucket on GLM only. Qwen remains blocked by thinking mode, 1,024 decode, and 32k total context. Do not expand to total N=100 until a frozen 34/33/33 manifest is consumable without runner edits.
7. HellaSwag and PIQA only after an approved continuation-logprob API path exists. They must not be silently converted to a different task.
8. Expand successful stages to P2 in the same order.
9. Recheck current provider pricing and set a spend cap.
10. Launch final matched sets, cheapest and shortest first, QMSum judge last.

## Safe validation commands

These commands are read-only or planning-only. They must not start benchmark execution:

```bash
python -m kvt list evals
python -m kvt show evals 'hellaswag@off'
python -m kvt show evals 'qmsum@on'
python -m kvt show pairs qwen3.5-4b__qwen3.8-27b
python -m kvt show pairs glm4.7-flash__glm5.3
python -m kvt run configs/pipelines/reason4-qwen3.5-4b-q38.toml --plan
python -m kvt run configs/pipelines/reason4-glm.toml --plan
```

The two `--plan` commands build/check the DAG only. They can still require local configuration/data visibility, so failure should be recorded as a validation blocker, not bypassed by launching.

See `providers.toml` for exact non-secret service identities and `matrix.toml` for the machine-readable launch specification.
