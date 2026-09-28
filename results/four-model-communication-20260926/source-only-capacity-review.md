# Source-only Qwen3 → Phi3 capacity review

## Decision

Finish the already-started 1,536-document scale test before changing the model. If
that materially larger run still fails, the strongest next architecture is a
**causal, layer-recurrent cache compiler**: a target-position latent sequence should
cross-attend to the full causally available source cache and then advance through
target layers recurrently, emitting each Phi3 layer's K/V from the evolving predicted
target state. It must consume only source KV plus the existing text-free structural alignment
geometry. It must not consume target prefix IDs, target embeddings, target native KV,
or target-model prefix activations at inference.

The next bounded experiment should test the missing **target-layer recurrence** before
building the full compiler. A positive result would justify the larger architecture;
a negative result would falsify the leading architectural hypothesis and redirect
work toward source-information/tokenization limits.

## What the current evidence establishes

- V3 did not improve the Qwen3 → Phi3 development route. Across 512 updates it stayed
  at 3–5 mapped correct versus 30 native correct, with 25–27 native regressions and a
  best observed natural-text NLL delta of about +1.49. Step zero remained selected.
  This is evidence against promoting the two-block, 21-token causal convolution on
  the 48-document screen; it is not evidence that sequence modeling can never work.
  See [`iteration-v3-result.json`](iteration-v3-result.json).
- The CPU capacity probe does not support a global rank-256 diagnosis. A full affine
  map beat rank 256 at target layer 0 (held-out normalized MSE 0.186 versus 0.391),
  but generalized worse at layers 16 and 31 despite fitting their training rows about
  44× and 33× more closely. Rank is locally restrictive at the input layer, while
  data volume and structural bias dominate the sampled middle and final layers. See
  [`capacity-probe/results.json`](capacity-probe/results.json).
- The TinyLlama → Qwen result proves real causal cache communication on one narrow
  distribution: 187/192 mapped versus 192/192 native, 191/192 counterfactual-source
  answers, and no target context prefill. It required 1,024 training documents and
  all eight factual questions, after two failed held-out attempts. It does not show
  that Qwen → Phi is intrinsically easier or harder, and it does not establish
  natural-language or architecture-universal transfer. See
  [`cross-family-prefill-campaign-20260925.md`](../../docs/cross-family-prefill-campaign-20260925.md).
- The present Qwen → Phi screen used only 48 training documents across mixed exact
  and natural tasks. The scale increase is therefore a necessary test before
  attributing failure to a fundamental information limit. The frozen token preflight
  shows that the larger data fit all context limits; it does not provide quality
  evidence.

## The actual capacity problem

Raw dimensionality is not the fundamental blocker. Qwen supplies 36 × 2,048 content
values per source token, while Phi requires 32 × 6,144 values per target token. The
output is larger, but native target caches lie on the much lower-dimensional manifold
induced by the prefix. A deterministic expansion can be valid if the source cache and
alignment preserve the prefix information needed to identify a point on that manifold.

The current adapter imposes much stronger restrictions:

1. For target layer `l`, it concatenates one proportionally selected Qwen layer with
   Qwen layer zero, maps that token independently into a rank-256 latent, aligns it,
   and decodes Phi layer `l` independently.
2. V2 geometry FiLM distinguishes target-token splits that V1 collapsed, but it still
   derives every split from the same source-token latent plus eight geometric scalars.
3. V3 mixes neighboring target positions within each layer, but never conditions Phi
   layer `l` on the predicted Phi state at layer `l-1`.

Native Phi K/V at layer `l` is produced from a hidden state recursively transformed by
all lower Phi layers. Independent per-layer regression asks 32 separate maps to infer
that target trajectory directly from selected Qwen states. The V3 token mixer does not
repair this missing axis. This is the strongest structural mismatch not yet tested.

There is also a real information-risk boundary. Different tokenizers can split one
source token into several target tokens. Source KV likely encodes the source token's
identity and context, but geometry supplies only offsets and relative split position;
it does not supply the target subtoken identity. A sufficiently expressive compiler
may decode that identity from source KV, but finite success cannot prove that this is
possible for every prefix or every architecture pair. Exact collisions or lost
distinctions would make perfect source-only translation impossible for those inputs.

## Recommended architecture if scaled V2 fails

Use a direction-specific cache compiler with three constrained stages:

1. **Multi-layer source encoder.** Compress several Qwen layers rather than one
   proportional layer plus layer zero. Preserve raw source positions and de-RoPE
   content.
2. **Causally masked target-position resampler.** Geometry-derived target queries
   cross-attend to source positions whose character spans end no later than the target
   position. This replaces overlap-only pooling and a 21-token convolution with
   content-dependent access to the available source prefix. Queries may use position,
   region, and split geometry, but no target token IDs or embeddings.
3. **Shared target-layer recurrence.** Starting from the resampled target sequence,
   apply a small shared gated recurrent block across target-layer depth. Emit K/V for
   each layer, feed the predicted latent state forward to the next layer, and supervise
   every layer plus suffix behavior. This models target trajectory without executing
   Phi's prefix blocks.

This remains legitimate latent/cache communication if the adapter alone performs the
prefix transformation and the independently loaded Phi receiver processes only the
suffix with the transported cache. It may still be too expensive to yield a speedup;
quality and latency must remain separate claims.

## Bounded falsification experiment

Run this only if the 1,536-document scaled V2 run fails its predeclared development
screen.

1. Freeze one train/development split and the scaled captures. Do not inspect final
   qualification data.
2. Warm-start from the selected scaled V2 checkpoint. Add a shared layer-recurrent
   residual block at rank 256, zero-initialized for exact V2 equivalence. At target
   layer `l`, combine the existing aligned latent `z_l` with the predicted recurrent
   state from `l-1`; do not add token mixing, more source data, wider rank, or target
   replay in this experiment.
3. Compare matched schedules for (A) frozen V2, (B) recurrence with the layer order
   intact, and (C) the same parameterized block receiving the current `z_l` in place
   of the previous-layer state. C controls for added nonlinear capacity without
   providing cross-layer information.
4. Predeclare promotion on both exact behavior and natural NLL. Require B to improve
   over A and C on held-out development, reduce native regressions, and improve middle
   and final-layer normalized cache error without degrading layer zero. Require the
   receiver trace to remain suffix-only for every mapped row.
5. Stop if B does not clearly beat both controls. That result falsifies missing
   layer recurrence as the next bottleneck; then run an offline-only target-token
   identity probe from source KV plus geometry to test whether cross-tokenizer
   information is recoverable. That probe is diagnostic and may not be used as a
   transport channel.

This isolates one untested causal structure. Building cross-attention, recurrence,
larger rank, and more data simultaneously would make another failure uninterpretable.

## Communication boundary

Valid source-only cache/latent communication:

- inference input is source-model KV plus fixed model identities and text-free structural
  token-span/position geometry;
- a learned target-specific adapter emits a native-format target cache;
- the target receiver loads that cache and forwards only the suffix/decoding tokens;
- target native caches and target prefix computation are used only as offline labels
  or named reference arms.

Token relay or target prefill, which requires a separately labeled protocol:

- transmitting target prefix IDs, reconstructible target embeddings, raw text, or a
  token-level code intended for the receiver to invert into the prefix;
- running Phi embeddings or transformer blocks over the prefix at inference, even in
  the sender process and even if the result is called “repair”;
- fusing with a native Phi prefix cache, replaying untranslated target layers, or
  sparsely recomputing target prefix states.

Receiver-side replay can be a useful engineering tradeoff, but it does not satisfy the
current source-only proof. The proof must continue to show a pre-existing cache of the
full prefix and a first Phi forward containing only suffix tokens.

Finally, passing finite frozen tests on all 12 directed edges would certify only those
models, prompts, lengths, and distributions under the stated statistical gates. It
would not prove universal cross-family cache transfer. Two-hop and round-trip paths
also need independent gates because finite edge error can compound.
