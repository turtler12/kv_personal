# Four-model communication: planning draft

Status: consensus complete; handed off to App-native execution. User authorizes autonomous completion,
GPU experimentation, and sufficient time/resources. No goal-mode or tmux runtime
was requested. This App task uses native specialist agents after consensus.

## Requirements and boundary

Create four different model architectures and a communication layer covering all
12 directed source→receiver channels. Transfers must preserve each receiver's
native task quality. The previous TinyLlama→Qwen3 eight-record result is a useful
implementation seed, not evidence for another pair or broader task.

Provisional quality interpretation (optional user clarification pending): empirical
non-inferiority within 1 percentage point on every frozen task stratum, plus
confidence and language-modeling checks. This does not promise identical logits
or quality on every possible input. Unsupported/unverified routes remain disabled;
native target prefill must never be disguised as transferred-cache success.

Candidate roster, exact revisions resolved before execution:
- TinyLlama/TinyLlama-1.1B-Chat-v1.0, model_type llama, existing pinned revision.
- Qwen/Qwen3-4B-Instruct-2507, model_type qwen3, existing pinned revision.
- microsoft/Phi-3.5-mini-instruct, model_type phi3, MHA and LongRoPE.
- stabilityai/stablelm-2-zephyr-1_6b, model_type stablelm, partial RoPE and MHA.
All four are decoder Transformers, not four arbitrary computational paradigms.
StableLM carries a non-commercial research license; this is a research campaign.

## Evidence and touchpoints

- cross_family_prefill.py:89–136 assumes full RoPE and model.model.rotary_emb;
  :179–230 is a pairwise affine-plus-residual adapter; :437–501 trains cache MSE
  plus receiver behavior. Keep the successful historical experiment intact.
- cross_family_alignment.py:82/150/213 supplies validated token offset mapping.
- cross_family_transport.py:108/148 validates identity/geometry/dtype on import.
- subprompt_routing/data.py:21/105 has lookup/addition/comparison generators;
  its Qwen-only prompt/router cannot be reused unchanged.
- Local transformers 4.57.3 contains native Llama/Qwen3/Phi3/StableLM models;
  StableLM key dimensions have a 25% rotary slice which needs separate treatment.
- GH200 192.222.58.253 currently reports 97,871 MiB total, 25,284 MiB in use;
  PID 25085 belongs to another service and must not be changed. Runtime is
  /home/ubuntu/inference/venv-lingbot/bin/python, torch 2.7.0, transformers 4.55.2.
- Previous automatic approval review rejected private source upload to that host.
  Build a concrete narrow upload manifest first; resolve that exact export before
  dispatch. Do not bypass a rejected upload by sending code through another transport.

## Principles / drivers / options

Principles: receiver-relative quality; source-only inference; exact provenance;
per-channel accountability; measured claims with disabled unverified paths.
Drivers: worst-channel quality, architectural diversity, practical iteration speed.

Option A: 12 independent translators, one per directed pair. Strongest existing
implementation evidence, avoids shared-training interference, but quadratic
parameter/training cost and potentially poor multi-hop consistency.

Option B: four encoders and four decoders through a shared latent representation.
Eight modules and reusable messages support broadcast and cycle supervision;
the shared bottleneck may lose information and has no verified quality evidence.

Option C: transmit/reconstruct text and prefill receiver natively. Offers native
quality and is useful as an explicit reference baseline, but does not satisfy the
source-only cache-transfer objective and cannot certify a learned route.

Proposed decision: implement pairwise latent encoder/decoder channels as the first
quality baseline, with a shared, versioned message API and canonical semantic case.
Train a shared-latent hub only after the per-pair evidence indicates it is viable;
never advertise an experimental hub as quality-preserving. Direction-specific
adapters are allowed because the user did not require a universal bottleneck.

## Proposed implementation and experiment ladder

1. Freeze the four model snapshots and supported cache contract. Add new
   mesh_architectures.py with full/partial RoPE strip/apply and real tiny-model
   round-trip tests for all four architectures, including StableLM unrotated
   key-slice exact preservation and Phi short/long RoPE position regimes. Reject
   unsupported cache kinds and any sequence crossing a certified context boundary.
   Model weights remain frozen; train only communication parameters.
2. Add mesh_data.py with canonical semantic cases containing document, instruction,
   probe and counterfactual. Each model uses its own frozen native chat renderer.
   The prefix ends after a constant assistant acknowledgement; the question is
   a later user turn. Validate exact prefix/suffix tokenization and native baselines
   before mapper training. Align named semantic segments (instruction, document,
   acknowledgement) by within-segment character offsets; wrapper regions use
   named renderer anchors and normalized positions, never ordinal special tokens.
   Test token spans that cross segment boundaries. Include structured lookup, prose
   extraction, two-step relation, comparison, and natural-text continuation. Natural
   text uses a separately declared plain-text renderer. No LLM judge is the sole
   quality measure. If native quality fails, fix the renderer or replace the weak
   model on development only before freezing the roster.
3. Add mesh_protocol.py / mesh_transport.py with explicit channel kinds learned_cache,
   learned_latent, latent_relay, text_replay, binding source and receiver
   snapshots, tokenizer versions, architecture geometry, positions, dtype, mapper
   revision, task certification and hop history. Producer may compute offset
   metadata for the roster, but messages contain no original prefix text/token IDs
   or gold answers. Receiver processes only suffix/decode. At every hop strip
   the current model's RoPE, translate, and apply the next model's positions.
4. Add mesh_campaign.py that captures frozen native caches once per model/document,
   stores bounded shards, trains each directed adapter, then selects checkpoints
   on development only. Reuse behavioral gradients, add native suffix-distribution
   supervision where useful, and preserve unsuccessful attempts. Use pairwise
   factorized per-edge latent maps from the start (development-selected rank);
   full dense maps would exceed a billion parameters for the MHA-to-MHA edges.
   Load source/receiver pairwise rather than requiring all four resident.
   After freezing direct adapters, train separate path-aware checkpoints using
   native intermediate caches plus translated caches from every upstream source.
   Preserve clean direct checkpoints and certify direct/path-aware variants
   independently; unchanged-message relay is not cache-to-cache composition.
   Start with single-pair numerical/throughput smoke, then schedule independent
   channels conservatively within observed free GPU memory. Use owned PID/lease
   records, resumable stages and immutable config/source hashes.
5. Add mesh_acceptance.py: fail closed unless every expected case, arm, direction,
   task stratum and hop path exists. Freeze all selected adapters before fresh
   final evaluation; failed final sets are never reused for fitting or selection.
   Measure native/split-native/mapped/zero/no-context/wrong-source controls, actual
   target forward lengths, output scores, target-token NLL, full latency and bytes.
6. Validate all 12 direct channels, all 24 distinct two-hop paths and 12 round trips.
   Three-hop paths are a separate certification extension, and arbitrary-length
   chains are unsupported until explicitly tested. Add maximum_hops enforcement.
   Run at least one independent receiver process for every directed channel and
   compare serialized versus in-memory mapped continuation exactly.
7. Produce an explicit 12-edge quality matrix, path results, model/adapter manifest,
   receiver API, reproducible commands, and disabled/enabled route registry.
   A partially passing network is not completion. Continue substantive training
   and fresh evaluation while meaningful improvements are available.

## Acceptance details to finalize before training

- Four distinct model_type values; twelve distinct ordered non-self edges required.
- Direct channels and certified paths each compare with their final receiver's
  native run using the same prefix, suffix, tokenizer and precision.
- Every one of 48 routes × four exact-answer strata has 2,048 fresh cases, balanced
  across predeclared context lengths. Require mapped accuracy >= native - 0.01
  and one-sided exact Clopper-Pearson upper bound on losses among native-correct
  cases <=0.01. Allocate familywise accuracy alpha=0.0125, per-test alpha=0.0125/384
  across original and counterfactual retention tests. Report
  native-correct sample count and exact losses; mapped-only wins do not offset
  native regressions in this retention gate. No rounding or pooled-average pass.
  Implement the exact binomial bound with stdlib log probabilities and bisection,
  adding no numerical dependency. Freeze sample sizes before final testing.
- Native task floor for simple extraction/lookup: >=0.90. If the quartet cannot
  pass a development-native prompt sanity check, fix prompt rendering or change
  the weak model before any held-out test; do not hide model incapacity.
- Natural text: full teacher-forced 64-token continuation NLL increase <=0.02
  nats/token and one-sided paired document-bootstrap upper bound <=0.02 for every
  route. Allocate familywise alpha=0.025/48, freeze bootstrap seed and 100,000
  resamples. Choose final N from development variance for 90% power at delta=.01,
  minimum 2,048 disjoint documents. Native and mapped use the receiver's identical
  tokenization; the first continuation token is an unscored suffix seed.
  Public corpus articles must be assigned to disjoint train/dev/test sets before
  capture; sampling from official training articles is allowed if explicitly labeled
  adapter-held-out and all article/document fingerprints are excluded from fitting.
- Wrong-document source must follow replacement facts and fail original facts;
  controls use permutation of values to preserve per-model cache lengths.
- No-context/zero tests establish causal dependence, with predeclared ceilings
  appropriate to the task's answer entropy. Native split must match native.
- Successful mapped paths have no target prefix forward and no native fallback.
- File transport may be exact even when learned translation is approximate; keep
  those distinct in metrics and claims. Speed is descriptive, not an acceptance
  prerequisite, because user prioritizes quality.

## Risks and verification

Most likely failures: weak native prompting; RoPE or offset errors; mapper capacity
insufficient for general text; information bottleneck; multi-hop distribution
shift; memory pressure. Mitigate in that order with development-native checks,
four-architecture exact round trips, stronger behavioral/native-logit supervision,
directed capacity increases, path-aware training, and bounded-shard/PID scheduling.

Verification: tiny real-model CPU round trips and gradient tests, malformed message
rejection, dataset split/counterfactual tests, exact matrix completeness tests,
GPU numerical smoke, per-model baseline, full frozen all-edge/path measurements,
independent acceptance recomputation and receiver process checks. Lint/type checks
and existing 44 cross-family regressions must continue passing.

## Staffing and execution handoff

Known roles: architect, critic, researcher, executor, verifier, explore, planner.
Native lanes after sequential Architect→Critic approval: executor for architecture
and transport; executor for data/acceptance; leader for training/orchestration;
verifier for independent acceptance. Current researcher and repository inspection
agents supply evidence. No child recursively orchestrates.

OMX team runtime is unavailable in this App outside tmux; use native subagents as
the available execution surface, without pretending a tmux team exists. The user
already authorized implementation, so consensus is a bounded preparatory phase,
not a request for another permission handoff. Persist completed reviews and a
terminal planning handoff before any implementation. Goal-mode research tracking
could use autoresearch-goal if later explicitly requested; no goal is created now.

## ADR (draft)

Decision: versioned four-model mesh with directed translators first.
Why: quality evidence exists for a pairwise adapter, and every edge can be audited
independently. Shared latent is a later experiment whose quality cannot be assumed.
Consequence: higher adapter/storage/training cost; strict finite-scope certification.
Follow-up: resolve the concrete source deployment, implement frozen statistics and
native renderers, then run model baselines before expensive training.

## Revision 2: incorporated Architect requirements

Native semantic renderers replace the common byte string; pairwise maps are
factorized; multi-hop receives its own training distribution; statistical gates
are explicit and multiplicity-corrected; all channel kinds are labeled. A text
replay correctness ceiling may exist only with target_context_prefilled=true and
is rejected by learned-route certification. No quality requirement was relaxed.

Bootstrap uses the conservative ceiling order-statistic at the simultaneous
quantile. Its finite Monte Carlo resolution is recorded; near-threshold results
fail closed rather than increasing resamples opportunistically after final output.

## Mandatory final Critic amendments and execution handoff

- V1 requires all 12 direct learned-cache routes, 24 distinct two-hop routes and
  12 round trips. Shared latent is an independent extension and may not borrow
  certification; text replay never counts.
- Each exact-answer stratum has at least eight balanced answer possibilities.
  No-context, zero-cache and wrong-source original-answer accuracies must each
  have exact one-sided CP upper bounds <=0.20. Allocate control-family alpha=.0125
  across 48×4×3=576 tests. Original and counterfactual native-correct retention
  share alpha=.0125 across 384 tests. NLL receives alpha=.025 across 48 tests;
  total familywise allocation=.05. Increase frozen final samples to 2,048 per
  stratum before any training to retain useful power with these stronger gates.
- Corpus Salesforce/wikitext, revision b08601e04326c79dfdd32d625aee71d232d685c3,
  wikitext-103-raw-v1: record pinned file hashes/license, deterministic article
  split and all case fingerprints before capture.
- Every certified route ends in a fresh final-receiver process. Composed routes
  serialize the intermediate message; target forward traces prove no native
  intermediate or final prefix prefill. At least one excluded transport case
  per route proves this process boundary in addition to full-route quality runs.
- Planning is terminal COMPLETE after Architect APPROVE and Critic APPROVE WITH
  MANDATORY AMENDMENTS (all above incorporated). Execution is explicitly handed
  to the existing App task and native bounded executors under the user's standing
  autonomous implementation instruction. No additional plan approval is needed.
