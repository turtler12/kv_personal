# Next mechanism recommendation after learned source-layer routing

This is a prospective research recommendation. It does not authorize execution, certify quality, reopen any retired cohort, or permit DEV or heldout evaluation.

## Recommendation

Run one fresh, two-arm **causal-token-mixing versus pointwise-mixing** study with the existing rank-256 position adapter frozen. Insert the mixer after sparse token alignment and before decoding, exactly where the existing `CausalMixerAdapter` places it. Give both arms the same two residual blocks, parameter shapes, optimizer, update order, and zero-output initialization. In the control, enforce by a tested mask that every depthwise convolution can use only the current token. In the treatment, allow the frozen kernel-5 dilations 1 and 4, whose receptive field is 21 tokens.

Only the mixer parameters should update. The rank-256 encoder, alignment FiLM, decoder, source-layer selection, and recipient remain frozen in both arms. This is the smallest clean test of whether the already mapped latent contains useful source information that Phi cannot exploit without computation across aligned target positions. Exact parent parity, including caches and answer logits, is an implementation prerequisite for both arms before any training.

Use the rank-1 broad endpoint as the single predeclared parent after revalidating its binding and finite-state manifest. Do not choose the routed endpoint: the routing result did not support that mechanism and had preservation failures. Do not choose among parent, fixed, routed, or intermediate checkpoints using new outcomes.

## Why this is the next discriminator

The current bridge does not pool a document into a fixed memory vector. It retains a variable token axis, maps each source token to a rank-256 latent, applies sparse row-stochastic source-to-target token alignment, and decodes a full Phi KV cache. Each target layer receives one selected Qwen layer plus layer 0, compressed from 4096 features to rank 256 per token. After alignment, no learned operation combines neighboring target tokens before decoding ([adapter](../mps-qwen-phi-train-multiquery-v1-memory4/execution-mesh_adapter.py), [prior architecture note](../paired-source-ranking-strength-v1/next-mechanism-options.md)). The existing causal mixer is zero-output at initialization and already implements the needed intervention ([mixer](../mps-qwen-phi-train-multiquery-v1-memory4/execution-mesh_mixer.py)).

Learned layer routing was exercised: all 32 routing rows moved and 563 of 1,152 coefficients changed. Yet its median advantage over fixed routing was only 0.00470 nat/token on optimized directions and 0.01166 on one-use internal-validation directions. The routed internal median margin was 0.00236, no internal direction reached margin 1, and several parent-relative own-NLL and teacher-KL preservation gates failed ([comparison](mechanism-comparison-v1.json)). This argues against another layer-routing or objective-strength run as the next useful discriminator.

The earlier 6,144-step memory4 campaign did not test this contrast. Its frozen arguments specify `adapter_kind: position`, `mixer_only_steps: 0`, and a V2 position checkpoint ([memory4 config](../mps-qwen-phi-train-multiquery-v1-memory4/config.json)). Its independent implementation review explicitly says the active path was `PositionAwareAdapter` V2 and the `CausalMixerAdapter` bulk path was out of scope ([memory4 review](../memory4-implementation-review.md)). The mixer code therefore establishes an available zero-compatible implementation, not prior evidence that causal mixing helps or fails. No parameter-matched pointwise control was run. The recommended study differs by freezing the inherited map, training only the mixer, and prospectively comparing causal taps against the same-shaped current-token mask on fresh data.

The native floor also localizes a data problem. Phi was exact through EOS on all 48 internal directions from lookup, prose, and relation, but only 5 of 16 comparison directions. The study was therefore correctly classified `insufficient-native-reference`. The next corpus must repair comparison templates before adapter outcomes are observed. On the 48 non-comparison directions, native success shows that recipient compatibility is available for these task forms, while parent, fixed, and routed exact counts remain low. That makes the bridge computation a better next target than the recipient model itself.

## Fresh data and preflight

Create 64 entirely new cases: 32 optimization and 32 one-use internal validation, with eight cases per category per split and both original and counterfactual directions. Freeze IDs, documents, answers, template-family assignments, generator seed, case order, tokenizer geometry, and hashes before model execution. All 29 broad-training pairs, the 64 learned-routing cases, their optimization directions, their internal-validation directions, prior DEV, and heldout data remain retired.

Run native Phi preflight on the complete frozen cohort before loading an adapter. Do not remove individual failures or replace cases after observing them. Require, separately in optimization and internal validation:

- at least 60 of 64 native exact-EOS directions overall;
- at least 14 of 16 in every category;
- at least 28 of 32 in each variant.

If a split fails, reject that corpus version wholesale before any adapter measurement. A later corpus revision must use a newly frozen seed and template version and must again be evaluated as a complete cohort. Native preflight establishes task validity only; it is not a communication-quality result.

## Fixed execution and measurements

Upgrade two fresh copies of the same parent to the zero-output mixer architecture and prove exact parent parity. Train each arm for 128 updates: four deterministic passes over the 32 optimization cases. Use the same paired CE, teacher-KL, prefix-MSE, and ranking objective, optimizer family, clipping rule, teacher references, and case order in both arms. The pointwise mask is the only representational difference.

Diagnose three fixed roles after both endpoints exist: parent, pointwise, and causal. Read the internal-validation split once, after endpoint fixation, then retire it. Report optimization and internal-validation results separately by category and variant, including own NLL, crossed NLL, margin, teacher KL, exact EOS, physical-source-zero behavior, gradients, clipping, and mixer movement.

Freeze these gates before execution, reusing the established routing thresholds rather than selecting new ones from outcomes:

- native preflight passes all floors above;
- causal minus pointwise internal margin is positive in at least 48 of 64 directions and both directions of at least 24 of 32 pairs; each category has at least 12 positive directions and six positive pairs; each variant has at least 24 positive directions;
- the overall median margin gain is at least 0.10, every category and variant median gain is positive, and the causal absolute median margin is at least 0.25;
- at least 16 causal margins reach 1, at least 12 more than pointwise, with at least one per category and four per variant;
- own-NLL and teacher-KL preservation use the existing overall, category, variant, and large-degradation limits, both causal versus pointwise and each trained arm versus parent;
- each trained arm's own exact-EOS count is no lower than the parent's;
- both arms have finite positive mixer gradients and changed output projections; causal off-current taps must move, while pointwise off-current taps must remain exactly masked throughout.

Classification remains conjunctive and non-quality-bearing: invalid execution, insufficient native reference, mixer not exercised, margin failure, harmful tradeoff, or token-mixing supported. No result authorizes DEV, heldout, promotion, or a quality claim.

## Interpretation

- A preserved internal-validation advantage for causal over pointwise supports missing cross-token computation after alignment.
- Similar gains in both arms support added pointwise nonlinear capacity, not token mixing.
- An optimization-only advantage indicates memorization or corpus dependence.
- Margin gains with preservation failure are a harmful tradeoff.
- If both arms are valid and exercised but neither improves optimized or internal margins, this shallow post-alignment mixer did not recover the missing information. That is evidence to test latent capacity next, not proof that all token interactions are irrelevant.
- Failed native preflight or invalid execution says nothing about the mechanism.

## Strongest alternative

The strongest subsequent alternative is a zero-compatible **latent-width residual branch** that remains pointwise across tokens. Compare a narrow and wider residual path while keeping source-layer selection and token alignment fixed, and report the unavoidable parameter-count difference honestly. This targets the 4096-to-256 per-token compression directly. It should follow only a valid negative causal-versus-pointwise study; combining width and token mixing would make either positive result uninterpretable.

Prefix length is a weaker next choice because the bridge already synthesizes a full variable-length target cache rather than a fixed number of memory tokens. Sequence pooling is not present in the current path. Prefix truncation or expansion would change alignment geometry and recipient context simultaneously. It becomes useful only as a later, prospectively length-stratified intervention.

## Why not more epochs or a larger ranking coefficient

The routing parameters received nonzero gradients and moved substantially, but the treatment-control gain was tiny even on optimized examples. The routed optimization median margin of 0.12893 mostly reflects training shared adapter weights; the routing-specific optimized median gain was only 0.00470. Internal margins then collapsed near zero. More updates would mix mechanism capacity with exposure and overfitting, while a larger ranking coefficient would repeat an objective-strength intervention without locating where information is lost. Neither would distinguish token interaction, latent width, alignment, or recipient compatibility.
