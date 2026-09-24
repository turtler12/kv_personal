# Subprompt routing prototype

This is an executable research prototype for two pinned Qwen checkpoints:
**Instruct reads, Thinking answers, Instruct checks**. Each worker receives a
separate cache fork. The checker retains the source model's native cache.
See [RESULTS.md](RESULTS.md) for measured outcomes and failed qualification gates.

For the free-ledger workflow on this MPS environment, use
`config-ledger-evidence-eager.json`; for
closed-choice lookup, use `config-choice-agreement.json`. The default binary
checker is retained to reproduce the original experiments and proved unreliable
in them. Neither replacement is a general-purpose verification guarantee.

The default configuration uses Qwen3-4B-Instruct-2507 and
Qwen3-4B-Thinking-2507. They are different checkpoints with the same cache
geometry. Direct cache reuse between them is **approximate**, not exact.
The runtime also accepts this repository's trained directional mapper artifacts.
No arbitrary-family compatibility or production quality guarantee is implied.

`attention_implementation` explicitly selects `sdpa` (the historical default)
or `eager`. The installed PyTorch 2.9.1 MPS SDPA has a relevant upstream GQA
correctness issue; a later local free-generation smoke also broke at KV length
1,024. The diagnostic did not reproduce nonfinite logits, so the exact cause is
unproved. Use the separate eager configuration on this Mac and do not pool its
timings with SDPA. See the [numerical investigation](results/numerics-diagnostic-001/README.md).
Every new model forward checks final-position logits and aborts on nonfinite
values. It does not silently return arbitrary tokens or switch backends.

## Implemented cache path

```mermaid
flowchart LR
    P[Shared document and policy] --> A[Instruct prefill once]
    A --> AK[Retained native Instruct KV]
    A -->|approximate direct reuse| BK[Shared Thinking KV]
    BK -->|separate fork| B1[Thinking: question 1]
    BK -->|separate fork| B2[Thinking: question 2]
    AK -->|separate fork| C1[Instruct: check 1]
    AK -->|separate fork| C2[Instruct: check 2]
    B1 -->|answer tokens| C1
    B2 -->|answer tokens| C2
    C1 --> R[Answers and check results]
    C2 --> R
```

The checker reuses the reader checkpoint, so only two models are loaded.
Each question and checker instruction still receives normal suffix processing.
Workers share the frozen document cache, not one another's mutable generation
state. These branches run serially in the measured reference implementation.
The `native_cached` control replaces the transfer arrow with one full Thinking
prefill and otherwise follows the same path. Source-choice agreement obtains
the source's answer without the answer-token input arrow, then compares values.

## Run

Use the existing `research/kv-transfer` Python environment. No new dependency is
required. Both pinned checkpoints must already be in the Hugging Face cache.
Set `HF_HUB_CACHE` before starting Python when using a custom cache directory.

```bash
PYTHONPATH=.:research research/kv-transfer/.venv/bin/python -m subprompt_routing run \
  --device cuda:0 --context-file document.txt \
  --question "What changed?" --question "What evidence supports the change?" \
  --arm native_cached
```

Use `--arm mapped` to test cross-checkpoint prefix reuse, or `--arm adaptive`
to retry a rejected answer with native target prefill. `mapped` is the experiment
arm name; `config.json` identifies whether its mechanism is `direct_approximate`
or a trained mapper. A checker can incorrectly approve an answer, so adaptive
mode is a quality experiment, not a correctness guarantee.

Edit `config.json` to select pinned source/target models and generation budgets.
This first implementation fixes reader/checker to source and workers to target.
Different-size models require an appropriate trained mapper whose source/target
IDs and revisions match exactly. An incompatible direct transfer is rejected.
No trained mapper is silently replaced with direct injection.
Prompt serialization currently uses Qwen's ChatML tokens. A different model
family also needs its own validated prompt format; merely loading its weights
or a dimension-compatible mapper does not establish support.

The source reads by prefilling the document. A generated reader summary and
generated checklist can be enabled in configuration, but are off by default:
they add serial generation cost and are unnecessary for fixed, user-supplied
subtasks. The default checklist is an independent fixed checking rubric. The
prototype does not autonomously decompose arbitrary projects or execute tools.

The default worker uses its proper `<think>` prompt and a 1,024-token budget.
Qwen's [model card](https://huggingface.co/Qwen/Qwen3-4B-Thinking-2507) specifies
that this checkpoint supports thinking mode only. An initial attempt to force
short answers still produced reasoning and truncated both native and transferred
outputs. Those development rows are retained as invalid quality evidence.
Increase the budget if the intended free-response workload needs more tokens.
An answer from that worker must close `</think>` and contain a nonempty final
response. Raw reasoning is retained for audit, but unfinished reasoning cannot
pass as a final answer, even if the model emits an early end-of-sequence token.
The bounded pilot uses deterministic greedy decoding across all arms. Qwen's
model card recommends sampling (temperature 0.6, top-p 0.95, top-k 20) and much
larger output budgets for its intended reasoning workloads; this pilot does not
claim to reproduce the model's best published accuracy.

The optional `--choice-mode` ledger experiment evaluates explicit eight-choice
tasks. It selects among single-token option-label logits after the complete task
suffix and returns the selected option value. The native checker similarly
classifies the candidate as correct or incorrect. This is a bounded classifier,
not unrestricted reasoning or free-text generation; its scope appears in rows
and the frozen command. No gold label is supplied to either model.

`config-choice-agreement.json` selects an alternative closed-choice checker:
the source independently answers the same A–H question without seeing the
worker's candidate, then accepts only matching option values. Its native prefix
is retained, and one independent answer is reused across any adaptive retry.
Agreement can still be wrong when both models make the same mistake. This mode
rejects free-response tasks. The default `binary_verdict` mode is kept for free
generation and for reproducing the original candidate-conditioned experiments.

For free tasks with one canonical short answer, `config-free-agreement.json`
selects `source_answer_agreement` and explicitly declares `canonical_answers`.
The source independently generates that answer; a truncated/empty reference
cannot approve a candidate. Comparison is exact string equality, so this mode
does not evaluate paraphrases or arbitrary prose. It is rejected unless the
caller explicitly opts into the canonical-answer contract.

`config-ledger-evidence.json` uses a more specific hybrid checker for the exact
free-ledger question formats generated by this benchmark. The source model
independently retrieves each requested item's integer value from its native
cache. Code then computes the sum or compares the values. The worker's candidate
and the gold scorer are absent from those retrieval prompts. Every fact query
counts toward time and FLOPs; adaptive retries reuse the same evidence.
Malformed/truncated facts and comparison ties fail closed. Wrong retrieved
values can still produce a wrong agreement, so this is not a truth guarantee.
Unsupported question formats are rejected before inference. This mode is not a
general prose checker, and it does not parse answers out of the gold dataset.

## Benchmark

```bash
PYTHONPATH=.:research research/kv-transfer/.venv/bin/python -m subprompt_routing benchmark \
  --device cuda:0 --suite functional \
  --output subprompt_routing/results/functional-001

PYTHONPATH=.:research research/kv-transfer/.venv/bin/python -m subprompt_routing benchmark \
  --device cuda:0 --suite ledger --choice-mode --count 60 --records 256 --seed 20260924 \
  --repeats 3 --output subprompt_routing/results/ledger-heldout-001
```

Omit `--choice-mode` for free responses. Outputs include the frozen protocol/configuration, case content and hashes,
software/checkpoint provenance, raw JSONL rows, machine-readable report and
Markdown report. Existing row files are never overwritten. Reports can be
rebuilt with the `report --output <run-directory>` command. Model/mapper loading
is recorded separately. Warmups are excluded. Case and arm orders are randomized
deterministically, with the same questions and budgets in paired arms.
`--warmup-tokens 16` can shorten excluded generation warmups without changing
the measured worker budget; the exact choice is frozen in the protocol.

Arms:

- `native_cached`: source prefills once, target prefills once, workers share the
  target prefix, and source checks each answer. This is the fair cache baseline.
- `mapped`: same workflow, with target prefix construction replaced by transfer.
- `adaptive`: transfer first, then native target replay and a second check when
  the checker rejects or the answer is truncated. Full retry cost is counted.
- `singleB`: target alone answers each subtask using one shared native prefix.
  It omits the extra checker and is a product latency control, not an equivalent
  checked workflow. Its answers are still scored against independent gold.
  Both checkpoints stay loaded during the paired campaign, including this arm;
  a dedicated deployment with only the target resident is not measured here.
- `no_context`: target receives the same task suffix and an empty document.
- `shuffled`: target gets transferred keys with reversed value-token order.

The existing 40-case functional benchmark is a sanity suite. The seeded ledger
suite contains two independent subtasks per document: lookup, addition, or
comparison of randomly placed values. It tests context reuse and simple
composition; it does not establish coding or open-ended reasoning performance.
Development and evaluation seeds must differ. Do not tune on held-out answers.

The checker has its own balanced calibration experiment. It presents one correct
and one incorrect candidate per question and reports both false approvals and
false rejections. The independent method also reports every wrong source answer,
since two models can agree on the same wrong option. Gold constructs and scores
the controlled test fixtures; it never identifies the correct option in a model
prompt. Inputs are frozen before inference and raw rows survive interruption.

```bash
PYTHONPATH=.:research research/kv-transfer/.venv/bin/python -m subprompt_routing.verification \
  --device mps --count 30 --records 64 --categories lookup --seed 20260926 \
  --output subprompt_routing/results/checker-calibration-001

PYTHONPATH=.:research research/kv-transfer/.venv/bin/python -m subprompt_routing benchmark \
  --config subprompt_routing/config-choice-agreement.json --device mps \
  --suite ledger --choice-mode --categories lookup --count 6 --records 128 --seed 20260928 \
  --arms native_cached,mapped,shuffled,singleB \
  --output subprompt_routing/results/choice-agreement-pilot-001
```

Choose unused output directories for reruns. Checker-only timing excludes shared
prefill and is not whole-request timing. The second command measures the complete
workflow with the alternative checker, but six cases remain an exploratory pilot.

Saved, completed free-response runs can be rechecked without rerunning workers:

```bash
PYTHONPATH=.:research research/kv-transfer/.venv/bin/python -m subprompt_routing.free_recheck \
  --device mps --input subprompt_routing/results/free-response-pilot-001 \
  --output subprompt_routing/results/free-recheck-001
```

This freezes the input artifacts and independently generates one canonical
source answer per question, then compares it with every saved candidate. It
reports checker quality and standalone work. Its timing must never be added to,
or substituted into, the original run's end-to-end measurements. Validate a new
checker in a fresh complete workflow before claiming a routing speed benefit.
Pass `--mode ledger_evidence` to evaluate the hybrid ledger checker instead;
its report separates logical references from actual source fact-generation
calls and retains the complete evidence used for each computation.

```bash
PYTHONPATH=.:research research/kv-transfer/.venv/bin/python -m subprompt_routing.free_recheck \
  --mode ledger_evidence --device mps \
  --input subprompt_routing/results/free-response-pilot-001 \
  --output subprompt_routing/results/ledger-evidence-recheck-001

PYTHONPATH=.:research research/kv-transfer/.venv/bin/python -m subprompt_routing benchmark \
  --config subprompt_routing/config-ledger-evidence.json --device mps \
  --suite ledger --count 1 --records 32 --categories addition --seed 20260930 \
  --arms native_cached,mapped --warmup-tokens 16 --max-new-tokens 2048 \
  --output subprompt_routing/results/ledger-evidence-route-smoke-001
```

The second command is an integration smoke with two arithmetic questions, not
a statistically powered performance result. The larger budget follows native
worker truncation in an earlier smoke; that failed run remains recorded. This
SDPA smoke was subsequently stopped after its native output degenerated.
The explicit eager regression uses the same case and budgets in a new directory:

```bash
PYTHONPATH=.:research research/kv-transfer/.venv/bin/python -m subprompt_routing benchmark \
  --config subprompt_routing/config-ledger-evidence-eager.json --device mps \
  --suite ledger --count 1 --records 32 --categories addition --seed 20260930 \
  --arms native_cached,mapped --warmup-tokens 16 \
  --output subprompt_routing/results/ledger-evidence-eager-regression-001
```

Reusing the failed case makes this a development regression, not held-out
quality evidence. The backend selection and token budget are frozen per run.

The fresh mixed-task eager pilot uses three documents and the same protocol:

```bash
PYTHONPATH=.:research research/kv-transfer/.venv/bin/python -m subprompt_routing benchmark \
  --config subprompt_routing/config-ledger-evidence-eager.json --device mps \
  --suite ledger --count 3 --records 32 --categories lookup,addition,comparison \
  --seed 20261001 --arms native_cached,mapped,singleB --warmup-tokens 16 \
  --output subprompt_routing/results/ledger-evidence-eager-pilot-rerun
```

The original run used a pre-frozen copy of these exact cases, retained in its
output directory. Three documents remain a pilot, below the qualification gate.

## What measurements mean

`total_ms` measures a complete warm-resident request, including tokenization,
source prefill, destination preparation, worker suffix processing and decoding,
all model checking and any fallback. `ttft_ms` ends at the first worker token;
it is not time to a checked result. Branches run serially on the shared GPU.
Every actual model forward contributes to processed-token and FLOP counts.
Quality is calculated afterward by the independent task scorer, outside model
prompts. Truncated answers receive zero task score. Checker approvals and false
approvals are reported separately.

Reports verify the frozen case hashes against both the protocol and execution
metadata. Regenerating a report records the current report-builder hashes and
timestamp separately from the original inference-code hashes. Incomplete runs
and missing provenance cannot produce a passing verdict.

`estimated_flops` counts Q/K/V/output projection, SwiGLU matrix products, causal
attention matrix products and the final vocabulary projection, using actual
prefix/suffix/decode lengths. Mapper matrix multiplication is added when used.
It excludes normalization, activation functions, softmax, RoPE, indexing, copies,
kernel overhead and communication. These are mathematical operation estimates,
not measured GPU instructions or energy. The attention term counts causal
query-key pairs; dense eager and SDPA kernels can execute extra masked work.
GPU allocator peak memory covers this Python process; it excludes other resident
processes. Cache byte sizes and transfer bytes are recorded independently.
Same-device direct reuse can alias the immutable source tensors without copying.
That describes the handoff and initial fork only: Hugging Face's DynamicCache
still concatenates KV tensors as a child advances. Internal cache growth/copies
are included in wall time but are not counted by `cache_clone_bytes` or the
matrix-multiplication FLOP estimate. This is not a paged-cache serving engine.
On Apple MPS the allocator peak is unavailable; it is not a measured zero.
Current local experiments identify the Apple M2 Max with 32 GiB unified memory.
Synchronization is restricted to the selected devices, leaving other GPUs alone.

There is no claimed dollar saving without a measured deployment/pricing model.
With both models resident, lower request FLOPs need not reduce rented GPU-hours.

The report requires at least 40 paired cases for its bounded MVP gate: >=80%
task score in native and candidate, paired quality CI lower bound >=-5 percentage
points, >=1.1x p50 speedup and >=1.0x p95 speedup over `native_cached`, and a
destructive no-context control when included. This is explicitly not a production
promotion. Compare against `singleB` too before adopting the extra roles.

## Verify locally

```bash
PYTHONPATH=.:research research/kv-transfer/.venv/bin/python -m pytest subprompt_routing/tests -q
research/kv-transfer/.venv/bin/python -m ruff check subprompt_routing
```

Tests use tiny random models or deterministic protocol fixtures. They establish
cache and measurement correctness; they are not evidence of real-model speed
or task quality. See `EXECUTION.md` for experiment status and hardware constraints.
