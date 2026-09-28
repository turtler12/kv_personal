# Kimi K2 and K3: faster prefill through memory synthesis

Research memo and falsifiable predictions. Prepared 2026-09-25.

**Status:** Research and review complete; no new GPU experiments run for this memo.

Research session: **2026-09-25 23:25:25 UTC → 2026-09-26 00:25:31 UTC**, an elapsed **1 hour, 6 seconds**, meeting the requested minimum hour. Elapsed research time is not an experimental result.

## Executive thesis

The objective is not a smaller cache. It is a cheaper way to construct memory that an unchanged Kimi decoder can use, with at most **5% relative task-quality loss**. For genuinely new long prompts, the most promising research direction is a target-trained memory writer that reduces both depth and attention computation, emits target-native state, and is optimized through the frozen target's continuation behavior.

My concrete starting hypothesis is **direct 512+64 MLA heads for K2**. For K3, share the encoder but compare **direct MLA heads plus bridged KDA write inputs** against direct KDA feature/state heads. Keep exact first-layer write-only anchors, and judge the result against an optimized native/sparse-prefill baseline. This is a research design, not a working model.

This is a hypothesis, not an achieved Kimi result. The repository does not establish the desired K2/K3 quality–latency frontier. Its successful Llama long-context method selected raw prompt tokens for native target prefill; that result must not be relabeled as full-cache synthesis.

Three distinct problems must remain separate:

1. **Cold prefill:** neither source nor target has processed the prompt. Count all writer/source work.
2. **Cross-model handoff:** a source cache already exists for an independently useful reason. Count incremental transfer and target continuation, but label the sunk source cost.
3. **Exact-prefix reuse:** the same target has already processed an identical prefix. This is the highest-confidence production baseline, not a solution to novel prompts.

The research ranking is provisional: exact reuse and tuned native kernels first for production; same-depth compressed computation as a controlled feasibility probe; depth-compressed native-state synthesis as the high-upside cold-prefill experiment; generic post-hoc linear mapping as a baseline, not the default bet. “K2 then K3” describes the research sequence, not an assumption that K2 itself should be K3's source model.

For the shortest route through this memo: [fundamentals](#3-start-from-the-actual-computation), [proposed writer](#8-the-writer-i-would-actually-investigate), [experiments](#10-bottom-up-experiment-ladder), and [predictions](#13-prediction-register).

## Reading guide and evidence language

- **Established:** directly supported by released model code, a primary paper, or a specified repository artifact.
- **Derived:** arithmetic or mathematics under explicitly stated assumptions; not measured Kimi performance.
- **Prediction:** an experimental expectation, with qualitative confidence and a falsifier.
- **Unknown:** evidence required before a claim can be made.

The memo covers the major relevant technique families rather than claiming literal completeness over every possible algorithm. Main scope is text prefill into the released K2/K3 text backbones. Multimodal features, altered target weights, and smaller surrogates are separate tracks, not silent substitutes.

## 1. Requirements and claim boundaries

### 1.1 Primary success contract

For a predeclared deployment distribution and benchmark suite:

- Preserve at least **0.95 × native target score** on every predeclared critical task/length slice, using the same checkpoint, precision, prompt, output budget, and scorer.
- Establish non-inferiority with paired uncertainty, not just a point estimate. A five-percentage-point margin is not equivalent to 5% relative loss.
- Aim for at least **2× end-to-end cold TTFT** on long, uncached prompts. This is a proposed research promotion threshold for “a fraction of the time,” not a speedup already demonstrated on Kimi.
- Include writer, state heads, packing, transfers, target query/tail processing, confidence checks, and fallback costs.
- Report p50/p95 TTFT, total completion latency, output-token latency, GPU-seconds, peak memory, and serving goodput separately.
- Preserve the native target decoder for the primary track. A target-adapted model is a separately named secondary track.
- Do not require identical generated text as the principal quality metric. Exact reinjection and deterministic replay remain valuable implementation controls.

The 95% requirement applies to measured task quality, not 95% hidden-state cosine, 95% cache reconstruction, or 95% matching output tokens. It cannot promise that every individual request loses at most 5% quality.

### 1.2 Non-goals for this research pass

This pass answers the current research-and-planning request. It does not launch GPU jobs, download models, restart servers, make purchases, change production, or rerun benchmarks. The experiment ladder is a proposal, not a record of execution. Existing user changes and historical experiment artifacts are preserved.

## 2. What the repository actually establishes

The following are reports/artifacts inspected for this memo, not new experimental replications. Earlier broad roadmaps are useful context but can be stale; later audited results take precedence.

### 2.1 Llama 8B → 70B: separate the failed map from the successful selection path

- The ridge calibration used 96 sequences of length 256, two source layers per target layer, and synthetic normalized-depth layer ranking. This is a narrow calibration, not a definitive test of all possible cache writers. See [ridge manifest](../results/llama-8b-to-70b-kv-transfer/gpu-runs/ridge-k2-s96x256-l1-manifest.json).
- The four-case 8K direct-mapping pilot retained 0.10 of native F1 and 0.0625 of native containment, despite a 2.74× mean TTFT speedup. Four cases demonstrate failure on those cases, not a precise population estimate. See [pilot](../results/llama-8b-to-70b-kv-transfer/benchmarks/pilot-8192-r512.json).
- The final successful artifact declares `candidate_cache_mode: sparse_exact`. Its 8K RULER result and 65K HELMET LongQA result are useful context-selection baselines, not evidence that all native target cache entries were synthesized. See [final manifest](../results/llama-8b-to-70b-kv-transfer/final/manifest.json).
- The code explicitly selects raw token IDs and runs the target backbone on those tokens. The name `sparse_exact` means native computation on a reduced context, not equivalence to full-prompt prefill. See [selection/prefill implementation](../research/router/research/real_kv_transfer/llama_8b_to_70b_saliency_repair.py).
- The final reports use an NF4 target in this campaign. They cannot directly predict native Kimi FP8/MXFP4 production performance.

**Implication:** keep token selection as a strong comparator. Do not let it satisfy the full-state-transfer claim by changing the problem definition.

### 2.2 Cross-scale Qwen mapping: geometry did not settle quality

The 8B → 32B study rejected all tested direct/ridge/residual arms for its frozen behavioral gate. Its held-out measurements were forced-continuation metrics on a small corpus sample, not broad end-user quality. See [report](../results/qwen3-8b-to-32b-20260819T030800Z/report/RESULTS.md).

The 1.7B → 4B hidden-anchor study found approximately 0.990 cosine at one learned hidden boundary, but the learned bridge worsened multistep KL. Exact-hidden oracle substitution worked much better. The report also found damage spread across many layers. See [H100 diagnostic results](kv-transfer-h100-results.md).

**Implication:** coordinate similarity is a diagnostic, not a deployment acceptance metric. An oracle intervention can distinguish interface defects from representational/optimization failures, but oracle inputs must never be counted as free online computation.

### 2.3 Teacher-derived source: better alignment, modest cold gain

The Minitron 4B → Llama 3.1 8B campaign used a width-pruned/distilled relative of the target, not an unrelated model. A direct-cache rank-8 residual reduced held-out KL32 from 0.20051 to 0.18138 on 64 prompts; it did not establish broad task-quality non-inferiority.

At 8K, the learned method reported **7.91×** incremental speedup with a resident source cache but only **1.25×** when source prefill was included. See [acceptance recheck](../results/minitron-llama-four-way-20260818T012200Z/artifacts/acceptance-recheck/ACCEPTANCE_RECHECK.md).

**Implication:** teacher lineage and direct/identity-anchored residual maps deserve tests. Warm-handoff wins do not imply cold-prefill wins.

### 2.4 Invalid quality runs are not positive evidence

The later Qwen sibling-controls report declares the experiment invalid because its frozen truncation checks failed, despite attractive visible retrieval scores. Its constrained-choice LongBench pilot has wide intervals. See [audited report](../results/kv-transfer/qwen3-4b-sibling-controls-20260819T000200Z/RESULTS.md).

**Implication:** freeze scoring, answer budgets, and truncation policy before final evaluation. Do not reinterpret a truncated reasoning trace as a valid answer after seeing scores.

### 2.5 Newer cross-family pilot: informative, not a Kimi success

The [2026-09-25 cross-family campaign](cross-family-prefill-campaign-20260925.md) uses TinyLlama→Qwen3 ordinary K/V transfer across tokenizers. Its tiny synthetic development ridge result was 6/12 mapped versus 12/12 native; counterfactual controls indicate that source facts can influence the receiver. Behavioral-training attempts encountered non-finite losses/gradients, and no completed acceptance/latency claim was available in the inspected artifacts.

This is evidence that a source-only communication channel can carry information in a controlled task, not that the channel meets long-context quality, numerical stability, or Kimi-state requirements. Stable small-reference gradients belong before trillion-parameter writer training.

## 3. Start from the actual computation

### 3.1 Prefill is computation, not cache allocation

For prompt token IDs \(x_{1:T}\), a normal decoder computes a contextual hidden vector at every position and layer. Schematically, ignoring normalization and residual details:

\[
h_t^{0}=E[x_t],\qquad
a_t^{\ell}=\mathrm{Attention}_{\ell}(h_{\leq t}^{\ell-1}),\qquad
h_t^{\ell}=\mathrm{FFN}_{\ell}(h_t^{\ell-1}+a_t^{\ell})+h_t^{\ell-1}+a_t^{\ell}.
\]

The cache is a by-product of those computations: each layer records the information its future attention will need. Computing a late layer's cache normally requires the earlier layers' contextualization and feed-forward computation. A projection into 512 coordinates can be cheap; obtaining the correct input to that projection can be expensive.

Controlled cache-editing research also finds derived/aggregated information in prefill states, not only copies of local facts. That supports testing reasoning and aggregation, while not proving every native operation is indispensable. [Models Take Notes at Prefill](https://arxiv.org/html/2606.17107).

An MoE changes the feed-forward block, not this dependency. Its router chooses experts **for each token at each MoE layer**. The experts transform that token's hidden vector; they do not each hold a separate attention cache. Faster expert dispatch, smaller experts, or fewer active experts can accelerate prefill, but their errors change the hidden vectors and therefore subsequent memory.

### 3.2 What an approximate prefill system must produce

The full hidden sequence is not required at handoff if the frozen target can continue from a complete, correctly positioned memory state. Use this explicit contract:

```text
prompt prefix P excluding its last token
        │
        ▼
cheap writer(P) ──► target-native memory for P
                                 │
last raw prompt token ────────────┤
                                 ▼
                     one native target step
                                 │
                                 ▼
                    first next-token distribution
                                 │
                                 ▼
                   normal full-target decoding
```

Processing the last raw token natively avoids requiring a separate predictor for the target's final logits. It does **not** repair earlier memory. If the writer includes the last token, it must supply its boundary output or use a deliberately different handoff; feeding it twice is a correctness bug. A longer raw suffix is an experimental option, not an assumption of exactness.

The diagram shows the causal default. A question-conditioned writer may **consume** the complete known request, including its final token, while being instructed to **emit memory only for positions before that token**. Conditioning inputs and emitted-state boundary are separate fields; the target must still append the final token exactly once.

### 3.3 Four questions that are often confused

1. **Information:** does the source representation contain the distinctions the target needs?
2. **Computation:** can a small translator extract those distinctions cheaply?
3. **Compatibility:** do the state shapes, positions, normalization, recurrence, and serving layout match?
4. **Behavior:** does the target answer correctly when it consumes the state?

Let \(s=f_s(P)\) and native target memory \(z=f_t(P)\). An exact deterministic map \(g(s)=z\) exists on a domain only if equal source states imply equal target states. However, it is unjustified to assume a smaller model's **entire cache** necessarily loses the original token sequence. Its early projections might distinguish every vocabulary item. A sufficiently expensive translator could recover the prompt and run the target—accurate, but useless for acceleration.

Thus the research question is not merely whether the map exists. It is whether a **cheap, learnable, generalizing map** exists at the required quality. Poor linear regression does not establish an information-theoretic impossibility; high cosine does not establish success.

### 3.4 Two different kinds of alignment

- **Coordinate alignment:** predict approximately the same native latent coordinates.
- **Functional alignment:** produce memory that gives approximately the same target attention readouts and continuation behavior.

Coordinate loss is convenient supervision. Functional alignment is the objective. It may be possible for useful synthetic memory not to correspond exactly to any native hidden trajectory. Conversely, a visually excellent coordinate match can change a crucial retrieval ranking or MoE route.

## 4. K2: the native memory contract

### 4.1 Verified architecture facts

The initial K2 text architecture has 61 decoder layers, width 7,168, 64 attention heads, and MLA throughout. The first feed-forward layer is dense; the remaining layers use 384 routed experts, top-8 routing, and one shared expert. MLA uses a 512-dimensional content latent and a separate 64-dimensional RoPE key. The released base configuration supports 131,072 positions. Later K2 checkpoints must be checked separately rather than inheriting this context limit by name. [K2 base configuration](https://huggingface.co/moonshotai/Kimi-K2-Base/raw/main/config.json), [technical report](https://arxiv.org/html/2507.20534v1).

The semantic MLA write for layer \(\ell\), token \(t\), is approximately:

\[
c_t^{\ell}=\mathrm{Norm}_{\ell}(W_{c}^{\ell} u_t^{\ell}),\qquad
r_t^{\ell}=\mathrm{RoPE}_{t}(W_{r}^{\ell}u_t^{\ell}),
\]

where \(u_t^{\ell}\) is the normalized attention input, not necessarily the raw residual vector. Content keys and values are derived from the same \(c_t^{\ell}\) through fixed target projections. The separate positional branch participates in attention scores. The reference implementation may materialize expanded per-head K/V; an optimized serving engine can retain the compressed latent. These are equivalent semantic targets, not necessarily identical physical layouts. [K2 implementation](https://huggingface.co/moonshotai/Kimi-K2-Instruct/raw/main/modeling_deepseek.py).

### 4.2 Consequences for the writer — our analysis

**Predict the target's coupled memory, not unrelated expanded K and V.** Emitting \((\hat c,\hat r)\) preserves the target's fixed relationship between content keys and values. Independent expanded K/V heads have many more outputs and may create incompatible pairs.

**Preserve the positional branch explicitly.** Mapping only the 512 latent and omitting the 64 key is not K2 cache transfer. If training on unrotated keys, apply the exact target RoPE/YaRN configuration and absolute token position after mapping. Never apply RoPE twice.

**Do not assume 512 means “easy.”** A token's 512 values can encode difficult, context-dependent computations. They are compressed relative to expanded multi-head K/V, not necessarily easy to infer from an unrelated small model.

**Use the target reader to choose the metric.** For content-only attention, a latent error \(\Delta c_j\) induces score error through the target's absorbed query vector \(\tilde q\): \(\Delta s_j=\tilde q^\top\Delta c_j\). Value error is transformed by the target value projection. Euclidean errors in rarely read directions are less important than errors aligned with actual target queries.

For fixed queries and keys, value errors combine with attention weights. Key errors are different: they change the weights themselves. A small score error near a retrieval tie can move probability between competing tokens, while the same error on irrelevant tokens may do nothing. This predicts that readout/logit supervision and adversarial distractors will outperform cache-MSE-only validation.

### 4.3 Memory scale — derived, not measured latency

Ignoring metadata and quantization, a BF16 native latent cache uses

\[
61\times T\times(512+64)\times2=70{,}272T\text{ bytes}.
\]

At 128 Ki tokens this is **8.578 GiB per sequence**. A writer preserving every token and layer still must materialize and place this memory. It does not make long-context decode memory-free. Exporting teacher labels for 10 million tokens would already require about **703 GB** for these latents alone; storing every hidden state is substantially larger. Teacher traces should be streamed, sharded, selectively sampled, or generated online.

## 5. K3: a hybrid state-synthesis problem

### 5.1 Verified architecture facts

The released K3 text backbone has 93 layers of width 7,168: 69 KDA layers and 24 gated-MLA layers. In one-based indexing, MLA occupies layers **4, 8, …, 92, and 93**. It has 96 attention heads, 896 routed experts with top-16 selection, two shared experts, and one initial dense feed-forward layer. Routed experts operate through a lower-dimensional latent-MoE path. The model also uses Attention Residuals. [K3 configuration](https://huggingface.co/moonshotai/Kimi-K3/raw/main/config.json), [K3 report](https://github.com/MoonshotAI/Kimi-K3/blob/main/k3_tech_report.pdf).

These are 93 complete decoder layers: each contains its KDA/MLA attention operation **and** a feed-forward operation. “KDA layer” does not mean it lacks MoE; only the first layer uses the initial dense feed-forward block.

K3 MLA retains the 512-dimensional latent **and a separate 64-dimensional extra key**, despite using NoPE rather than K2's rotary positions. KDA uses 96 recurrent heads with 128-dimensional keys/values. Its Q/K/V paths include short causal convolutions. A valid handoff therefore needs both MLA memory and KDA continuation state. [K3 attention implementation](https://huggingface.co/moonshotai/Kimi-K3/raw/main/modeling_kimi_linear.py).

### 5.2 The KDA recurrence and what must be predicted

For one head, choose the key-by-value orientation \(S_t\in\mathbb R^{128\times128}\). The recurrence can be written:

\[
D_t=\mathrm{Diag}(\alpha_t),\qquad
S_t=(I-\beta_t k_t k_t^\top)D_t S_{t-1}+\beta_t k_t v_t^\top,\qquad
o_t=S_t^\top q_t.
\]

Interpretation: decay stored features; read what the memory already predicts for the current key; correct that association toward the new value; use the query to read an output. This is not a simple average of all past tokens. The matrix can represent multiple key–value associations, subject to fixed capacity and interference.

There are two plausible synthesis interfaces:

1. **Terminal-state prediction:** directly produce each layer/head's final \(S_T\), plus convolution histories.
2. **Write-feature prediction:** produce target-compatible \(k_t,v_t,\alpha_t,\beta_t\), then run the native KDA update/scan to obtain \(S_T\).

The second preserves update semantics and offers dense teacher supervision, but writes many intermediate features. The first has a smaller final output and avoids a full recurrent replay, but is a harder global prediction problem. Both need a correct continuation boundary. Neither is proven superior.

### 5.3 A useful stability result, with a strict boundary

The released KDA path normalizes keys, sigmoid-bounds \(\beta\), and uses decay factors \(\alpha_i\in(0,1)\). Under **identical subsequent features**, define \(M_t=(I-\beta_t k_tk_t^\top)D_t\). Then

\[
\|M_t\|_2\leq\max_i\alpha_{t,i}\leq1,
\qquad
\|\Delta S_{T+n}\|_F\leq
\left(\prod_{j=T+1}^{T+n}\max_i\alpha_{j,i}\right)\|\Delta S_T\|_F.
\]

This is a genuine conditional non-expansion bound, not a guarantee of fast forgetting. A decay of 0.9999 retains about 95% of an error after 512 steps; 0.99 retains about 0.6%. These are illustrative constants, not measurements of K3 gates. [KDA kernel contract](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/kda/chunk.py).

If the mapped state changes target hidden vectors, later keys, gates, and values also change. Those feature errors inject new error terms; the fixed-feature bound does not certify full-model stability. Therefore “run a short target tail and the KDA error washes out” is an experiment, not a theorem.

There is also a tension: directions that preserve distant useful facts can preserve errors in those same directions. Decay alone does not know which part is signal and which part is approximation error. Fast forgetting is not an unqualified benefit for a long-context memory system.

### 5.4 Why mapping KDA states across unrelated models is constrained

For a bilinear bridge \(L(S_s)=A S_s B\), distinguish **one-shot handoff** from **map/update commutation**. If the mapped terminal state and continuation buffers already equal the target's state, the target can continue exactly using its own dynamics; the source recurrence need not match. But a fixed bridge expected to remain exact after source-side appends or repeated remapping faces stronger constraints. Writing the recurrence as \(S'=MS+U\), sufficient stepwise consistency conditions under corresponding features are

\[
A M_s=M_t A,\qquad A U_s B=U_t.
\]

Arbitrary coordinate rotations generally turn a diagonal decay into a dense operation. The target still applies its own diagonal gates and key updates. Approximate distributional mapping remains possible, and the equations are not necessary for every restricted reachable-state set. Test both ordinary target continuation after one handoff and the stronger **append-then-remap versus map-then-target-update** contract; do not mistake one for the other.

### 5.5 State size and implementation traps

- KDA recurrent matrices contain \(69\times96\times128\times128=108{,}527{,}616\) elements: **207 MiB in BF16** or **414 MiB in FP32**, independent of prompt length. Do not silently change accumulator precision.
- Three Q/K/V convolution branches need previous projected inputs. The semantic minimum for kernel size four is three previous positions per branch: **14.55 MiB BF16** over all KDA layers. The current reference FLA buffer stores four positions, requiring **19.41 MiB**. An actual serving ABI must be inspected and pinned. [Short-convolution implementation](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/modules/conv/short_conv.py).
- The 24 MLA layers still have token-growing memory: \(24T\times576\times2\) bytes, **27 GiB at 1,048,576 tokens**, before metadata.
- Attention Residuals are cross-layer computation, not another historical token cache. Stopping midway through a forward pass can nevertheless require its temporary block-history tensors. An ordinary residual-stream splice is not automatically valid.
- Generic K/V tuple adapters cannot represent this hybrid state. Layer type, tensor orientation, normalization, token count, convolution layout, position protocol, dtype, and sharding must be explicit.

### 5.6 What changes from K2 to K3 — our prediction

K3 is not simply “K2 with fewer expensive attention layers.” It adds a much larger active feed-forward path, substantial KDA projections, hybrid-state consistency, and cross-layer residual aggregation. At moderate lengths these can dominate. At a million tokens, even 24 global MLA layers can again make quadratic attention dominant.

The most promising writer is consequently hybrid: token-indexed MLA heads plus KDA state/update heads, sharing a contextual encoder but allowed separate specialization. Two completely independent full encoders would duplicate reading the prompt; they are a useful ablation, not the first architectural choice.

## 6. Where the speedup could actually come from

### 6.1 A transparent FLOP model

For the **unpadded expanded-K/V mathematical form with triangular causal work skipped**, use

\[
F(T)\approx2P_{\mathrm{linear}}T+aT^2.
\]

\(P_{\mathrm{linear}}\) counts active per-token projection/feed-forward matrix weights, excluding embedding lookup and the final vocabulary projection. With two FLOPs per multiply-add and \(T(T+1)/2\) valid causal pairs,

\[
F_{\mathrm{QK+AV}}=2LH(d_k+d_v)\frac{T(T+1)}2
=LH(d_k+d_v)T(T+1)\approx aT^2.
\]

Thus the causal half-triangle cancels the multiply-add factor of two. A naïve full-matrix-then-mask implementation can spend about twice this attention work. This simplified model omits softmax, normalization, recurrence, dispatch, communication, padding, quantization, and kernel utilization. It is a **structural cost comparison**, not a hardware latency prediction or a faithful model of every absorbed-MLA kernel.

Using the released dimensions gives approximately:

| Backbone | \(P_{\mathrm{linear}}\) | \(a\) | Length where quadratic and linear terms are equal |
|---|---:|---:|---:|
| K2 | 30.512B | 1,249,280 | 48,847 tokens |
| K3 | 103.000B | 737,280 | 279,405 tokens |

The K3 estimate includes active latent-MoE down/up projections, router, shared experts, and selected routed experts. KDA recurrence adds a linear term omitted here. Precise serving profiling must replace this model before choosing hardware or making latency promises.

These counts describe ordinary full-position layer execution. For generation requests needing only the final prompt position's logits, the exact last-layer liveness optimization in §7.1 removes its all-position attention readout and FFN: the quadratic readout-layer counts become 60 for K2 and 23 for K3, plus a linear-size final-token read. Requests for every prompt token's log-probability cannot omit those outputs. Recompute the baseline model if that optimization is implemented.

**Important alternatives:** padding an expanded 128-dimensional value to 192 changes the pairwise dimension sum from 320 to 384. Absorbing content-score computation into the latent while retaining expanded values gives 512+64+128=704. An absorbed-latent kernel that also accumulates 512 latent value dimensions gives 512+64+512=1,088; its illustrative quadratic coefficients are 4,247,552 for K2 and 2,506,752 for K3. Absorption also changes linear work, temporary storage, and utilization, so substituting only that coefficient is not a complete production model. The tables below are explicitly the unpadded expanded-form arithmetic case; a pinned prefill engine may use padded, absorbed, or hybrid paths. This uncertainty can move the bottleneck crossover substantially.

### 6.2 A revealing failed shortcut: retain every attention layer, shrink only FFNs

Consider a hypothetical writer retaining the target's entire attention stack but replacing every feed-forward block with a width-512 gated dense FFN. It is not trained or measured. K2 would have about 6.840B active matrix weights in this model; K3 about 37.204B. Adding one input embedding table raises parameter storage to about 8.014B and 38.378B respectively; a writer need not have a separate language-model output head.

| Prompt length | K2 calculated FLOP reduction | K3 calculated FLOP reduction |
|---|---:|---:|
| 8,192 | 2.98× | 2.64× |
| 32,768 | 1.87× | 2.34× |
| 131,072 | 1.27× | 1.77× |
| 1,048,576 | Outside this K2 checkpoint's context contract | 1.16× |

**Prediction:** same-depth FFN compression is a useful alignment/oracle stepping stone, but unlikely to deliver a large cold-prefill win at the longest contexts by itself. For K2 128K, almost 73% of this simplified native cost is the quadratic term. At K3 1M, it is about 79%. A high-upside writer must also reduce depth, global attention work, or both.

### 6.3 Writing memory is cheaper than replaying every native read

An independent writer predicting all target-layer memories does not need to run each target layer's normal all-token attention readout merely to propagate its own hidden sequence:

- An MLA output head needs content latent and extra key, not target Q, AV, and output projection for every prompt token.
- A KDA state-update head needs keys, values, gates, and the recurrence, not each token's target query/readout/output projection. It still needs continuation convolution state, including Q history.

In ordinary target execution those reads are necessary to create later hidden vectors. They can be omitted **only because the learned writer takes over that job**. This is the central opportunity and the central approximation.

For scale: a shared 2,048-wide feature mapped linearly into all K2 memory slots per token needs \(2048\times61\times576\approx72\) million head weights. That is small beside the target. It does not prove those features contain the required computations.

K3 is less forgiving. A naïve direct linear head from one 7,168-vector into all KDA matrices would need about **778 billion weights**. Conversely, emitting full \(k,v,\alpha,\beta\) for all KDA layers produces about **5.1 MB of BF16 intermediates per token** before streaming. Structured/shared heads, layer-wise streaming, chunking, recurrence fusion, or direct structured-state decoders are mandatory engineering considerations.

### 6.4 Amdahl's law and the honest denominator

If fraction \(p\) of native latency is accelerated to fraction \(r\) of its previous cost, speedup is

\[
\mathrm{speedup}=\frac{1}{1-p+pr}.
\]

Reducing a 90% bottleneck to 5% of its cost gives 6.90× overall; reducing a 25% bottleneck by the same factor gives only 1.31×. Neither the active parameter ratio nor the mapper's isolated runtime is an end-to-end speedup.

For sequential fallback, normalize native prefill latency to one. If writer + checks cost \(w\) and fallback occurs with probability \(f\), expected latency is approximately \(w+f\), before queueing effects. A 2× mean win requires \(w+f\leq0.5\). Fallback requests can be slower than native and dominate p95 even when the average looks attractive.

Finally, faster prefill does not imply proportionally faster completion. Long reasoning outputs may spend most time decoding. Evaluate the request mix before optimizing the wrong bottleneck.

A writer can also shift work rather than remove it: if the target needs longer generated reasoning to recover from weaker prefill, TTFT may improve while completion latency does not. Preserve output-quality/budget controls and report generated lengths.

### 6.5 Asymptotic savings versus constant-factor savings

For fixed model dimensions, native K2 and K3 still contain a \(\Theta(T^2)\) global-attention term. K3's KDA portion is already linear in sequence length. Replacing 61 global layers with four global layers lowers the quadratic coefficient; it does **not** make the writer asymptotically linear. A bounded-window/linear-recurrent writer with bounded sparse global work can approach \(\Theta(T)\) compute, but whether it retains the necessary long-range behavior is the unresolved modeling question.

Explicitly emitting every target MLA slot also requires \(\Omega(T)\) bytes. With a conventional native-state interface, a writer cannot avoid this output-size floor. A lazy/factorized state representation requires a co-designed reader kernel and may move work into decoding instead.

The same simplified cost model yields useful **attention-only** ceilings:

| Case | If quadratic attention were free | If quadratic attention cost fell to 10% |
|---|---:|---:|
| K2 8K | 1.17× | 1.15× |
| K2 32K | 1.67× | 1.57× |
| K2 128K | 3.68× | 2.90× |
| K3 128K | 1.47× | 1.40× |
| K3 1M | 4.75× | 3.46× |

These are FLOP-model ratios, not latency predictions or quality claims. They explain why sparse attention is especially attractive at the longest contexts, while moderate-length K3 needs savings in projections/MoE/depth as well.

## 7. Technique landscape: what each approach actually buys

The following recommendations are our assessment, not claims that the cited papers prove Kimi compatibility. “Frozen target” means the target weights remain unchanged; a new serving kernel or external writer may still be necessary.

### 7.1 Exact reuse and systems optimizations

| Technique | Potential benefit | Main limitation | Decisive experiment / prediction |
|---|---|---|---|
| Identical-prefix caching | Avoids already-computed prefix work without approximation | Requires a genuine same-checkpoint, same-position prefix hit; memory and eviction costs | Replay real request traces; report hit-weighted TTFT and capacity. **Highest-confidence production baseline.** |
| Prefix-tree / document-cache placement | Improves reuse and reduces transfer | Does not accelerate genuinely novel documents | Compare equal-memory cache policies on held-out traces; no synthetic 100% hit assumptions. |
| Prefill/decode disaggregation | Assigns each phase suitable hardware and scheduling | Transfers state; changes utilization rather than necessary model computation | Compare goodput at the same latency SLO and total hardware cost, including links. |
| Optimized MLA/KDA kernels and communication | Removes implementation inefficiency, improves locality | A kernel headline may apply to a different head count, state dtype, or GPU | Profile exact baseline first; require numerical parity and matched resource budgets. |
| Last-layer output liveness optimization | Avoids unused final-layer readouts/FFNs for non-final prompt positions | Only a bounded part of prefill; requires custom scheduling | Write all last-layer memory, compute full output only for required final positions; compare native logits and caches. |
| Weight/cache quantization | Reduces weight/cache bandwidth and capacity; may improve throughput | Precision error, dequantization cost, and kernel availability; not inherently fewer contextualization operations | Compare against the **same production precision** baseline. Keep quantization loss separate from writer loss. |

These mechanisms should be established before claiming a learned writer beats production. [Prompt Cache](https://proceedings.mlsys.org/paper_files/paper/2024/file/a66caa1703fe34705a4368c3014c1966-Paper-Conference.pdf) concerns structured reuse. [CacheGen](https://arxiv.org/abs/2310.07240) reduces the cost of moving already-computed cache. [Prefill as a Service](https://arxiv.org/html/2604.15039v1) studies serving/disaggregation for a large hybrid model; it is not evidence that cross-model state can be synthesized cheaply.

### 7.2 Approximate reuse and transfer

| Technique | Potential benefit | Main limitation | Decisive experiment / prediction |
|---|---|---|---|
| Generic linear/ridge source→target cache map | Simple, fast translator; useful when source work is already sunk | Cross-scale feature and layer mismatch; positional conventions; weak behavioral objective | Retain as the cheapest baseline; test true cold time and long-context tasks. **Low confidence** it meets the full Kimi 5% gate by itself. |
| Nonlinear multi-source-layer map | More capacity; learned layer alignment | Can become a second expensive model; can overfit short calibration | Sweep capacity/data at equal measured latency; compare raw-token augmentation. |
| Teacher-pruned/distilled source plus residual map | Better basis and computation alignment | Same-depth attention can consume savings; lineage does not guarantee quality | Compare with an unrelated source at matched FLOPs and training data. **More promising** than arbitrary source reuse. |
| Same-foundation checkpoint/adapter transfer | Smaller distribution shift; partial native recomputation can suffice | Different problem from a small-to-large architecture jump | Reproduce within one Kimi checkpoint family before extrapolating across scale. |
| Reuse independently prefetched chunks + repair | Saves repeated document/chunk computation | Contextual states depend on earlier chunks; exact positions alone do not restore cross-chunk reasoning | Test reorder, contradictory facts, cross-chunk multi-hop; count selective recomputation. |
| Source attention matrix / sparse pattern transfer | Transfers relationships rather than full values/state | Target V/FFN and often much target computation remain; dense attention matrices are expensive | Compare attention-edge proposals at matched overhead; avoid materializing \(T^2\) matrices. |
| Fuse source and target caches | May improve an already-prefilled target's reasoning | If both models prefill, it is not a cold-target-prefill shortcut | Include both forwards. Treat as a quality method unless target work actually disappears. |

Evidence boundaries:

- [Cross-model KV transfer study](https://arxiv.org/html/2608.03893) shows substantial pair dependence; source-cache availability and calibration scope matter. It supports testing alignment, not assuming universal interoperability.
- [DroidSpeak](https://www.usenix.org/system/files/conference/nsdi26/nsdi26spring_liu-yuhan_prepub.pdf) studies same-foundation fine-tuned models and selectively recomputes critical receiver layers. It also needs intermediate hidden representations for transitions. That is not a demonstrated 8B→70B or K2→K3 writer.
- [CacheBlend](https://arxiv.org/abs/2405.16444) addresses contextual mismatch in non-prefix cache reuse using selective recomputation. Useful for repeated RAG chunks; not free exact composition.
- [Inter-model attention matching](https://arxiv.org/abs/2507.11953) transfers attention relationships while substantial target computation remains. Its reported TTFT examples are modest relative to full-cache-synthesis aspirations, and explicit attention matrices obstruct standard FlashAttention paths.
- [Cache-to-Cache](https://arxiv.org/abs/2510.03215) and [Mixture-of-Translators](https://arxiv.org/abs/2607.28979) are useful latent-communication precedents. Their objectives and target-prefill requirements must be audited before interpreting quality gains as saved cold prefill.

### 7.3 Compute-compressed state writers

| Technique | Potential benefit | Main limitation | Decisive experiment / prediction |
|---|---|---|---|
| Same-depth cheap-FFN writer | Preserves a natural layer correspondence; isolates expensive expert transformations | Retains attention depth and long-context quadratic work | First controlled feasibility probe; compress FFNs progressively and measure the quality–cost frontier. |
| Depth-compressed writer with all-layer state heads | Skips most target prompt computation while preserving full target decode | Must learn deep contextualization and cross-layer coherence | **Primary high-upside research bet.** Train through frozen target continuations; compare 12/24/36 layers at matched compute, not a predetermined “12 is enough.” |
| Exact lower target layers + learned upper-state writer | Provides genuinely native contextual features at one boundary | Exact lower layers cost real time; upper memory remains approximate | Sweep boundaries chosen by measured cost. Native lower state is an oracle anchor, not an automatic 2× win. |
| Target-derived sparse-attention writer | Reduces attention work while preserving token identities and much native computation | Errors propagate into later state; patterns may change by task/length | Pair sparse-attention and cheap-FFN ablations, then combine only after each is understood. |
| Hybrid linear/local/global encoder | Cheap linear/local contextualization plus budgeted global interaction | Dense global layers remain quadratic; bounded sparse interaction may lose useful relationships | Compare against dense writer at equal FLOPs; use random identifiers and cross-document reasoning. |
| Direct KDA terminal-state decoder | Avoids emitting all per-token update features | Large structured global output; hard to learn append compatibility and convolution tails | Compare structured per-head decoder with factor-emitting writer, including suffix commutation tests. |
| KDA feature writer + native scan | Enforces recurrence and gate structure; dense per-token supervision | Feature bandwidth, scan work, and accumulated feature errors | Start here for interpretable KDA diagnosis; fuse and stream before latency claims. |
| Iterative memory refinement | Small additional passes may correct coordinated errors | Iterations consume saved latency; fixed points are not guaranteed | Fixed 1/2/4-pass budget, same wall-clock cap; require gain beyond a larger one-pass writer. |
| Conditional exact computation / fallback | Trades speed for safety on difficult prompts | Confidence can fail under shift; selected-success reporting is misleading | Plot coverage versus task loss and inclusive latency on unseen domains. |

[KV Prediction](https://arxiv.org/html/2410.08391) is a close conceptual precedent: a learned small model/predictor supplies a frozen larger model's cache, trained with downstream supervision. Its demonstrated scales and context workloads are far smaller than Kimi's longest contexts. [Latent-space alignment](https://arxiv.org/html/2601.06123) similarly motivates optimizing what the receiver does rather than treating reconstruction as the only objective. Neither establishes the Kimi target here.

### 7.4 Alternatives that change the problem or the target

| Technique | Potential benefit | Why it is a separate claim | Test / expectation |
|---|---|---|---|
| Raw-token selection / retrieval | Large savings when only a small part of context matters | Target sees fewer original tokens; not full-cache synthesis | Strong baseline already represented in this repo. Stress aggregate, order, and multi-hop questions. |
| Learned latent tokens / context compression | Shortens target sequence; can reduce quadratic work dramatically | Encodes the document into a smaller memory bottleneck; often needs target adaptation | Test 2×/4×/8× compression with literal random facts, citations, and multiple future queries. Not the default for “accurate full cache.” |
| Cache eviction/merge/low-rank residual storage | Saves decode memory and attention work | Often starts from a fully computed prompt cache | Measure initial prefill separately from decode and capacity gains. |
| Cross-layer cache sharing / YOCO-style design | Changes how much prompt computation/state is needed by construction | Requires retraining or adapting the architecture; not frozen native Kimi | Valuable long-term product track, not a retrospective proof of Kimi compatibility. |
| Early-exit prefill with shallow upper-layer memory | Avoids upper prompt computation | Upper decoder semantics are changed and usually adapted | Compare a clearly labeled adapted Kimi to the frozen target, including retraining cost. |
| Small reader adapters trained jointly with the writer | Can make the receiver tolerant of a cheaper synthetic state | Deployed computation is an adapted Kimi, not the unchanged-target primary track | Compare equal total trainable capacity placed in writer-only versus writer+reader; verify both native-context and synthetic-context quality. |
| Attention→linear/SSM distillation | Can remove quadratic prompt work | Produces a new model; inherited weights do not preserve native cache ABI | Useful student initialization research; final Kimi continuation must still be tested. |
| Output speculative decoding | Accelerates generation with exact verification under its assumptions | Does not generally avoid target prompt prefill | Combine after prefill success; report separate gains. |
| Lazy/factorized cache consumed by custom kernels | Can avoid full emitted-state materialization | Shifts reconstruction into target reads and changes runtime state contract | Compare total TTFT+decode+memory; not a free escape from the output-byte cost. |

Relevant primary precedents: [SpecPrefill](https://arxiv.org/abs/2502.02789), [GemFilter](https://arxiv.org/abs/2409.17422), [AutoCompressors](https://arxiv.org/abs/2305.14788), [ICAE](https://arxiv.org/abs/2307.06945), [MiniCache](https://arxiv.org/abs/2405.14366), [LESS](https://arxiv.org/abs/2402.09398), [cross-layer attention](https://arxiv.org/abs/2405.12981), [layer-condensed KV caching](https://arxiv.org/abs/2405.10637), [KVSharer](https://arxiv.org/abs/2410.18517), [YOCO](https://arxiv.org/abs/2405.05254), [SPEED](https://arxiv.org/abs/2605.06105), [MambaInLlama](https://arxiv.org/html/2408.15237), [LAWCAT](https://arxiv.org/html/2509.18467), and [speculative decoding](https://arxiv.org/abs/2211.17192).

### 7.5 The strongest non-transfer competitor: native sparse prefill

Keep all token positions, run target projections and target MoEs, but compute only a selected subset of attention edges. This differs fundamentally from throwing away tokens. It attacks the long-context quadratic term directly and requires less representational translation than a full writer.

The risk remains real: changed attention outputs alter later hidden vectors and caches. Selecting edges cheaply and implementing efficient sparse MLA kernels are central, not incidental. A per-head mask from one model cannot simply be passed into a kernel accepting a different shared-index layout.

[MInference](https://arxiv.org/abs/2407.02490) and [FlexPrefill](https://arxiv.org/abs/2502.20766) provide sparse-prefill precedents. [DeepSeek sparse attention](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp) and [FlashMLA](https://github.com/deepseek-ai/FlashMLA) provide related model/kernel work, not a verified frozen-Kimi drop-in. **Prediction:** for K2 at very long context, a tuned sparse-native baseline may beat the first learned writer on the quality–latency frontier. It deserves a parallel research lane.

### 7.6 Additional checks from the literature sweep

[KV-Runahead](https://arxiv.org/abs/2405.05329) parallelizes native causal cache generation and is an exact-computation systems comparator, not a learned small-model map. [Cake](https://arxiv.org/abs/2410.03065) schedules computation against loading an already-existing native cache; it applies to warm reuse. [KV-Distill](https://arxiv.org/abs/2503.10337) motivates question-independent distribution-preserving cache compression but does not make the first full native prefill disappear. [GoldFinch](https://arxiv.org/abs/2407.12077) is a newly trained recurrent/attention architecture, not frozen Kimi interoperability.

[Generation-focused hybrid distillation](https://arxiv.org/abs/2603.26556) is particularly relevant to evaluation: its small Hybrid-KDA model reports a meaningful speed/quality tradeoff, but its 86–90% teacher-accuracy retention does not meet our 95% requirement. Its comparison of answer likelihood and actual generation reinforces why likelihood-only gates are inadequate.

The reviewed primary evidence does **not** establish a complete small→large native MLA/KDA synthesis result at K2/K3 scale meeting this memo's quality and cold-latency contract. This is a bounded literature finding, not a claim that no unpublished or future result exists.

## 8. The writer I would actually investigate

### 8.1 Define “target-native” as a transition interface

Let the frozen target step be

\[
\mathcal D_{\theta}(M_t,x_{t+1})=(M_{t+1},\text{logits}_{t+1}).
\]

The writer emits a state consumable by this interface. Its memory does not have to match every native coordinate exactly or lie on a native trajectory; its repeated continuation behavior must meet the quality contract. The runtime contract stays strict even when values are approximate.

Keep the semantic state separate from a verified packer for each serving ABI. A generic expanded K/V tensor and a fused engine's latent page are not interchangeable merely because both implement MLA.

Start with a **shared contextual encoder plus typed layer-conditioned output heads**:

```text
target-tokenized prompt prefix
       │
       ▼
target-derived / distilled contextual encoder
       │                    │
       │                    └── selected intermediate features
       ▼
learned layer-conditioned heads
       ├── every MLA layer: tokenwise content latent + extra key
       └── every KDA layer: update factors OR structured terminal state
                            + correct convolution continuation buffers
       │
       ▼
pack directly into the target's sharded memory layout
       │
       ▼
native last-token/tail step → unchanged target decode
```

K2 tests only the MLA branch. K3 extends a validated method with a second state type; it does not inherit a quality guarantee from K2.

### 8.2 Do not hard-code a one-to-one depth map

A 12-layer student does **not** need to represent target layer 12 and stop. Its role can be to synthesize the memory of all 61 or 93 target layers. That is where large savings could arise.

For target layer \(\ell\), compare:

- Final student features only.
- A learned mixture of several student layers.
- A small per-target-block adapter over shared features.
- Monotone depth alignment as a regularizer, not a hard identity assumption.

Start with a larger, easier-to-align writer, then reduce cost. Candidate depth/width grids are exploratory, not prescriptions: e.g. 12/24/36 contextual blocks and 2,048/4,096 hidden width, with a local/linear backbone plus a controlled number of global-attention blocks. No evidence yet identifies the minimum viable size.

Keep original token positions and a token-local path through the encoder so random identifiers need not survive only a pooled semantic summary. Learned summaries can carry global information, but should not be the sole route for exact token content in the primary full-memory track.

### 8.3 Three causality contracts, three separate results

1. **Causal prefix writer:** \(M(P)\) does not use future tokens. Supports stable prefix reuse and incremental append if its state-update interface is trained and validated.
2. **Bidirectional document-only writer:** may use the full known document to synthesize useful memory. Legitimate for immutable documents; its earlier memory can change when the document is extended. It need not reproduce native causal coordinates.
3. **Question-conditioned writer:** can see the question already present in the request. Potentially easier for one-shot QA, but its memory is not automatically reusable for a different future question.

The third writer may use a later question to synthesize memory for earlier document positions. That is deliberately non-causal synthetic memory for a known request, not a causal document-prefix cache; different questions may require different memory for the same document.

Question conditioning is not answer leakage. Seeing a held-out answer, teacher solution, or future generated continuation in online writer inputs would be leakage. Bidirectionality itself is not forbidden; it changes the claimed cache product.

### 8.4 Target-derived initialization and MoE distillation

Investigate pruning/merging experts, distilling the aggregate MoE function into smaller dense or small-MoE blocks, and retaining target-normalization/projection structure where affordable. Shared embeddings and tokenizer reduce one source of mismatch, but they do not make different layers semantically identical.

The pinned K3 experts use **SiTU**, not an assumed generic SiLU/SwiGLU activation; a target-derived surrogate must copy the actual nonlinearity or deliberately distill its replacement. Its router selects top-16 using sigmoid scores plus a correction bias, but normalizes the selected **uncorrected** scores for mixture weights. Distinguish expert-selection overlap from mixture-weight error and aggregate-output error when diagnosing compression. [K3 configuration](https://huggingface.co/moonshotai/Kimi-K3/raw/main/config.json).

The requirement is matching useful transformations, **not matching the exact expert indices**. A smaller dense function might approximate the weighted expert output without reproducing routing. Router entropy, selected-expert frequency, and rare-domain tokens are diagnostics for where compression fails.

A useful intermediate ablation retains the target's shared-expert path and learns a cheaper correction for the aggregate routed-expert contribution. It tests whether common computation can stay native while specialized computation is distilled. It still receives approximate hidden inputs and retains same-depth attention costs; it is not exact expert reuse or the final long-context speed solution.

For K3, compare independent output heads with block-coupled heads aligned to its 12-layer Attention Residuals groups. That grouping is an inductive bias, not a proven sufficient statistic. If a target lower-stack anchor is used, preserve its in-flight residual-block history when executing upper native layers for the same token batch.

### 8.5 Direct KDA state versus write factors

For direct state prediction, avoid a giant fully connected global head. Candidates include head-conditioned cross-attention to writer token features, low-rank state factors with a learned residual, and hierarchical block summaries. A low-rank restriction may discard full-rank associations; measure singular spectra **and** target readout error before choosing rank.

Low-rank output factors must still be expanded to the native state matrix before ordinary target decoding, unless the reader kernel is explicitly co-designed to consume them. Count that expansion and state traffic.

For feature prediction, use normalized keys, bounded beta/decay, and the native recurrence. Emit and scan one layer/chunk at a time. Predicting a low-rank decay intermediate then using the target decay projection can reduce output bandwidth, but constrains expressivity and must be tested.

Specify exactly where the head connects. My initial factor-writer choice would emit **pre-convolution K/V projections**, run the target short convolutions and key normalization, and retain their resulting buffers. If instead predicting post-convolution keys/values directly, separately predict coherent pre-convolution histories for continuation; those histories cannot be recovered merely by calling the final key tensor a cache. Q history needs its own valid path even though full prompt Q readout is omitted.

The KDA heads are not automatically small. A 2,048-wide shared feature mapped independently into K/V, a 128-wide decay intermediate, and 96 beta values for all 69 layers already needs about **3.505B projection weights**, before convolutions and a Q-history path. The corresponding K3 MLA heads need only about **28.3M**. Compare independent heads against shared projection bases, block-wise factorization, and low-rank residual heads **after** measuring the independent-head quality ceiling. Shared weights can reduce storage without reducing execution unless their projected features are actually reused; output traffic remains even when parameter count shrinks.

This motivates an important competing KDA design: **predict each target layer's 7,168-dimensional normalized attention input, then use the target's native write projections.** With independent 2,048→7,168 heads for 69 layers, the learned bridge is about **1.013B weights**, while an unfused execution of native K/V/decay/beta projections adds about **12.37B active matrix weights**. Only the last convolution-window hidden inputs need target Q projection for the Q buffer. The straightforward implementation trades more target-side arithmetic for fewer learned head parameters and consistent write variables. Compare it directly with factor prediction; neither is automatically optimal.

**Compile linear bridges before judging that cost.** If the last bridge operation is \(\hat u=Bz\), a native linear projection obeys \(W\hat u=(WB)z\). Fold \(B\) into the fixed K/V, beta, and low-rank decay-input projections after training; retain the native nonlinear gates, convolutions, key normalization, and recurrence afterward. In this case the all-token projection work is roughly the **3.505B effective-head weights plus 0.109B native decay-expansion weights**, rather than the naive 1.013B + 12.37B two-stage count. Training still uses the lower-parameter, jointly constrained native-input representation; compiled weight storage increases. There is no intervening nonlinearity in these write projections in the inspected [K3 implementation](https://huggingface.co/moonshotai/Kimi-K3/raw/main/modeling_kimi_linear.py).

This algebra does **not** fold an intervening RMS normalization, token-dependent bridge, or arbitrary nonlinear 7,168-dimensional head into a constant matrix. Predicting already-normalized inputs and predicting raw residuals followed by native normalization are different variants. Compare fused and unfused execution for numerical/quantization parity, quality, memory, and latency; keep the Q-tail path separate instead of necessarily storing another giant compiled Q head. Compilation changes the implementation cost, not the approximation quality in exact arithmetic.

For MLA, direct 576-dimensional prediction is much cheaper than predicting a full 7,168-dimensional hidden vector first. Thus the best K3 writer may deliberately use **direct latent heads for MLA and bridged hidden inputs for KDA**, with a shared encoder. This is a more precise hypothesis than “one small model predicts everything through the same projection.” Later factorize the KDA bridge/projections only if behavioral tests show the structure is redundant.

Mixed precision matters here: saved expert FLOPs may run in a lower precision than retained attention/write projections. Parameter/FLOP reductions do not imply the same latency reduction on the intended GPU.

The Q-convolution history remains necessary even if no prompt Q readout is evaluated. State after \(T\) and all convolution buffers must describe the same boundary. Mixing a 512-token-old KDA state with a current MLA cache is not a valid shortcut.

### 8.6 What “refinement” can and cannot mean

- **Native raw tail:** new target processing conditioned on approximate old memory; old MLA entries remain unchanged.
- **Exact lower layers:** exact for all prompt tokens up to the chosen boundary, paid at native cost. Learned upper states are still approximate.
- **Selected upper-layer recomputation:** native weights operate on potentially approximate incoming hidden states; not automatically an exact layer cache.
- **Selective historical repair:** genuinely overwrites selected historical entries, but obtaining their correct deep inputs can require recomputing dependencies. Account for that work.

There is no established cheap verification analogous to exact speculative decoding that certifies a whole synthesized prefix state for every future query. Probe-based confidence is statistical. Full native recomputation remains the exact fallback.

### 8.7 A cheap exact anchor: write the first layer natively

There is one useful dependency shortcut before any learned mapping: **the first layer's memory can be written exactly from target token embeddings without completing that layer's attention readout or FFN.**

- **K2:** embedding → first input normalization → 512+64 write projection → latent normalization and positional transform. The main projection has only \(7168\times576=4{,}128{,}768\) weights. No first-layer Q/AV/output projection or dense FFN is required to populate that historical memory.
- **K3:** mirror the pinned first-layer preprojection path, compute native K/V convolution features, beta/decay, and the KDA recurrence. Preserve K/V convolution histories and compute the last required Q projected inputs for its continuation buffer. No all-token Q readout/output projection or first-layer dense FFN is needed. This is more work than K2's anchor and must be profiled.

Then let the writer predict the remaining layers. This guarantees only the lowest layer's memory, not all later contextualization. **Prediction:** it is a worthwhile low-cost ablation, especially for preserving literal token/position information, but its downstream benefit is unknown.

Train/evaluate the remaining writer with the anchor present. Replacing one component of an already jointly trained synthetic state after the fact can remove compensating errors and hurt behavior; “more native coordinates” is not a monotonic quality theorem.

The K3 write-only saving is a computation-graph opportunity, not an exposed flag in the released reference: `chunk_kda` takes all-token Q and produces readouts. A state-only scan path requires an appropriate kernel/interface. Benchmark that against the public-kernel version, which can still skip later output/FFN work but may retain unnecessary Q/readout/temporary-buffer costs. The same caveat applies to a learned KDA feature writer.

Generalization: after executing \(m\) complete target layers exactly, one can write the next layer's cache exactly from the now-available input, without completing its readout/FFN. If comparing a paid “one exact block” anchor, specify whether its exact hidden output feeds the writer or whether it additionally supplies the next layer's write-only memory. The first block's own memory was already available before its readout.

**K2-specific extension: precompute this first-layer write by token ID.** For fixed text embeddings and checkpoint, the normalized 512 latent and **unrotated** 64 key are token-local functions. A vocabulary × 576 BF16 lookup table is **180 MiB** at 163,840 vocabulary entries. Runtime gathers a row, applies the current target positional transform to the extra key, and writes the native cache. This is exact token-level memoization in algebra, not context compression or learned transfer. Verify floating-point/quantized-kernel parity and version the table with the checkpoint; an expanded-K/V runtime still needs its target projection/packer.

K3 can similarly tabulate first-layer **pre-convolution** features, but a K/V + low-rank decay-input + beta table is roughly **7.57 GiB BF16**, and convolution/recurrence remain. Treat it as a separate bandwidth/capacity experiment, not the default. Neither table eliminates deeper contextualization.

## 9. Training: teach the writer what the target needs

### 9.1 A staged objective, not one reconstruction loss

For each training prefix, retain native teacher state and several held-out continuations/questions. Compare an objective family such as

\[
\mathcal L=
\lambda_{\mathrm{coord}}\mathcal L_{\mathrm{native\ state}}
+\lambda_{\mathrm{read}}\mathcal L_{\mathrm{target\ readout}}
+\lambda_{\mathrm{KL}}\mathcal L_{\mathrm{suffix\ logits}}
+\lambda_{\mathrm{task}}\mathcal L_{\mathrm{answer}}
+\lambda_{\mathrm{dyn}}\mathcal L_{\mathrm{append\ consistency}}.
\]

The coefficients are tuning variables, not theoretical constants. Normalize by layer/component statistics so the largest tensor does not dominate accidentally. Compare each auxiliary term against a behavioral-only baseline; reconstruction can be a useful warm start without being a useful final regularizer.

1. **Coordinate warm start:** robust loss on target MLA latents/extra keys and selected KDA features or states. Preserve target normalization conventions; do not blindly renormalize a post-normalization latent with learned channel scales.
2. **Readout matching:** use native and perturbed/synthetic memories with sampled target queries, then compare attention outputs. Include both teacher-query probes and queries generated by the actual frozen target consuming predicted state.
3. **Forced-suffix distillation:** feed the same continuation tokens through native and predicted-prefix target runs; minimize teacher→candidate logit KL and continuation NLL.
4. **Task/answer training:** optimize correct continuation behavior on a diverse development mixture, without training on benchmark lockboxes.
5. **Free-running validation:** inspect actual generated answers and long rollouts. Teacher forcing alone hides feedback divergence.

For KDA, a query-weighted state metric has a useful interpretation:

\[
\mathbb E_q\|\Delta S^\top q\|^2
=\mathrm{tr}(\Delta S^\top\Sigma_q\Delta S),\qquad
\Sigma_q=\mathbb E[qq^\top].
\]

This weights state error by observed readers. It does not prove that unobserved future queries will ignore the remaining directions. For MLA, score and value-readout losses must both be represented; independently matching a few attention weights is insufficient.

For one MLA head at a **fixed query**, write \(a=\operatorname{softmax}(s)\) and \(o=\sum_t a_t v_t\). Its first-order readout perturbation is

\[
\delta o=\sum_t a_t\,\delta v_t
+\sum_t a_t(v_t-o)\,\delta s_t,
\qquad
\delta s_t=\frac{q^\top\delta k_t}{\sqrt{d_k}}.
\]

In MLA, the same latent error changes both content keys and values through the fixed target projections; the extra key contributes separately to score error. Thus a low-MSE latent error can matter greatly when it changes competition between tokens with different values. Conversely, some large coordinate errors barely affect the observed readout. **Derived experiment:** compare ordinary latent regression with query-weighted readout regression at equal mapper capacity, then validate with perturbed and self-induced queries. Do not minimize score error alone or treat this local, fixed-query derivative as a bound on full autoregressive behavior. Nonlinear readout matching evaluates this effect without materializing the full Jacobian.

### 9.2 Train through short target suffixes first

A practical training decomposition is:

1. Compute native teacher prefix state without gradients.
2. Run the writer on that prefix.
3. Run a **short suffix** through the frozen target with predicted state, retaining gradients to that state and the writer.
4. Compare against native-prefix teacher suffix outputs.

This avoids retaining the full native teacher prefix's activation graph. It does not eliminate target weights, suffix activations, cache gradients, or cross-device communication. Production inference kernels may not support backward to compressed MLA/KDA state; build and gradient-check a small differentiable reference before promising large-scale training.

**Concrete K3 implementation blocker:** the released reference MoE raises in training mode and runs its routed expert inference under `no_grad`. Merely freezing weights and turning autograd on does not yield faithful gradients through the full target. The current FLA chunk-KDA path supports gradients to its initial recurrent state, and its default Triton convolution path supports initial-buffer gradients; the fused recurrent one-token decode path does not expose an equivalent backward surface. A behavior-trained writer therefore needs a differentiable reader/dispatch path and chunked suffix execution, or explicitly labeled surrogate/stop-gradient objectives. Check the pinned backend rather than silently optimizing only the residual/shared paths. [K3 MoE implementation](https://huggingface.co/moonshotai/Kimi-K3/raw/main/modeling_kimi_linear.py), [chunk-KDA autograd](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/kda/chunk.py), [recurrent decode implementation](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/ops/kda/fused_recurrent.py), [convolution backward](https://raw.githubusercontent.com/fla-org/flash-linear-attention/main/fla/modules/conv/triton/ops.py).

**K2 also needs a training path, not a mode switch.** Its released MoE inference uses `no_grad`, and its router/forward are not a supported training-mode implementation. A single-rank differentiable inference-semantics path may be straightforward to construct; expert-parallel backward and activation gradients through the actual FP8 loader/kernel are not established by that reference. [K2 MoE implementation](https://huggingface.co/moonshotai/Kimi-K2-Instruct/raw/main/modeling_deepseek.py).

Practical progression: coordinate and fixed-query readout distillation can begin without end-to-end target backward; then validate a small differentiable reader; then add true suffix training when distributed dispatch and quantized input gradients are understood. A surrogate reader or straight-through quantization gradient is a legitimate experimental choice **if declared**, but it is not evidence that the original inference graph provides the correct backward. Periodic real-target task evaluation must guard against optimizing the surrogate's errors.

An intermediate research option is **iterative query-distribution distillation**: run the real target from predicted memory without gradients, record the queries/features it actually uses, and train the writer so native and predicted memory give similar readouts at those probes. Refresh probes as the writer changes. This can expose the writer to its own induced query distribution without backpropagating through inference-only MoEs. It is not the true end-to-end derivative and can miss cross-layer/long-horizon effects; compare it against static teacher-query probes and actual task outcomes.

Reader adaptation is a secondary track if frozen-target writing plateaus. Train small adapters with both native-memory preservation and synthetic-memory continuation objectives. The final serving claim must disclose the adapted model, and native fallback must use a separately consistent state/adapter mode. This relaxes the communication problem but does not evade benchmark quality or training-resource requirements.

For scale, an explicit gradient tensor for each prefix latent can be comparable to or larger than the 8.58 GiB K2-128K or 27 GiB K3-1M BF16 MLA state itself. Measure peak training memory—including writer activations and optimizer state—before choosing maximum-length suffix training.

Sample layers, token positions, readout queries, and suffix lengths for auxiliary losses. Reuse a teacher document prefix for multiple questions offline. Avoid storing an indiscriminate full hidden-state dump for every layer/token. Explicitly record which teacher traces were free reuse and which required a new expensive forward.

### 9.3 Data curriculum and invariance tests

Use natural text, code, structured records, multilingual text, and instruction/agent traces alongside controlled tasks. Include:

- Random IDs and exact string copying, so the writer cannot substitute semantic gist.
- Conflicting facts, later corrections, and order-sensitive instructions.
- Multi-hop dependencies separated by long distances.
- Aggregation over many records, not only one needle.
- Multiple unseen questions per document.
- Long target-generated continuations and repeated handoffs.

Train across lengths and explicitly test longer, unseen lengths. A 1K-calibrated translator is not a 128K solution. Use a length curriculum for affordability, but add genuine long-context supervision before making extrapolation claims. Monitor errors by position, layer, component, domain, router entropy, and expert rarity.

Do not count recovery of a teacher-produced answer placed in the writer's prompt as reasoning transfer. Teacher solutions may be training labels; online inputs must follow the declared causal/question-known contract.

### 9.4 Training economics must be a result too

A promising architecture that needs prohibitive target-trace generation or repeated trillion-parameter backprop may not be a viable product. Log teacher GPU-hours, writer GPU-hours, data-token counts, trace storage, experiment count, and engineering complexity. Distillation is a fixed cost that can amortize over requests, but its cost and retraining frequency matter when the target checkpoint changes.

## 10. Bottom-up experiment ladder

Each stage has an explicit question, controls, and exit condition. An oracle is allowed for diagnosis, never credited as an online speedup. Do not run the entire Cartesian product at full Kimi scale; use successive elimination on development data, then confirm finalists.

### Stage 0 — freeze the reference and profile it

**Question:** What exact target and request distribution are we trying to accelerate?

Freeze model revision, tokenizer hash, chat template, context/output budget, precision, engine/kernel revision, hardware topology, parallelism, and benchmark revisions. Establish an optimized resident-weight native baseline with cold prompt caches. Measure attention projection, attention mixing, MoE compute, routing/dispatch, collectives, packing, and allocation times at the claimed lengths.

**Controls:** same engine precision and GPUs; warm-up and randomized interleaving of candidate/native timing; exact-prefix hit workload reported separately; target-only and source-only cost breakdowns.

**Exit:** reproducible baseline with no unexplained timing variation or hidden prefix hits. If prefill is not the request bottleneck, change the advertised use case before training a writer.

### Stage 1 — exact state-interface tests on small models

Use an MLA surrogate such as [Moonlight-16B-A3B](https://huggingface.co/moonshotai/Moonlight-16B-A3B/raw/main/config.json) for K2-like state mechanics and [Kimi Linear](https://arxiv.org/abs/2510.26692) for hybrid KDA/MLA mechanics. Neither is a drop-in K3 quality proxy. Moonlight's released configuration is an 8K-context model; do not call an unvalidated extrapolation to 128K a K2 experiment. Verify tokenizers, positions, head geometry, and precision rather than assuming family names imply compatibility.

Before either large surrogate, use tiny code-level MLA/KDA modules for finite-difference gradient checks and state-transition unit tests. As soon as this interface works, run a minimal **actual-K2 ABI/injection/gradient smoke in parallel with surrogate development**, subject to available resident hardware. Do not defer discovering an unusable target interface until after a large training campaign.

Specifically verify gradients with respect to **injected state**, not only trainable mapper parameters receiving some nonzero signal. A reader with a detached routed-expert branch can appear trainable while implementing the wrong derivative.

**Tests:**

- Native capture → serialize → restore → continue.
- Full prefill versus chunked prefill, including lengths around chunk boundaries.
- Prefix excluding last token → native last-token step versus ordinary native prompt logits.
- Empty/single-token prefixes, padding, packed batches, nonzero offsets, and different batch sizes.
- For hybrid models, independently omit/corrupt each convolution buffer and recurrent state to ensure controls detect incompleteness.
- Reference and optimized kernels under the same state dtype; transpose/layout mistakes should fail visibly.
- Exact first-layer write-only anchor versus full native first-layer state, without paying a full prompt forward for the candidate anchor.

**Exit:** numerical differences no larger than a predeclared same-kernel replay baseline, with correct task outputs on smoke tests. Exact token matching is appropriate here as an implementation diagnostic, not the ultimate quality benchmark.

### Stage 2 — measure sensitivity before learning a map

**Question:** How much and what kind of state error can the decoder tolerate?

Start from native state and inject controlled noise or low-rank perturbations into one component/layer/block at a time. Compare isotropic, target-query-aligned, and low-query-energy perturbations at matched norm. Sweep early/middle/late token positions, distractor density, query distance, and output length.

**K2 controls:** content-only, extra-key-only, both; omit or offset RoPE deliberately as a negative control.

**K3 controls:** MLA-only, KDA-only, Q/K/V convolution history, block-group swaps. For KDA, compare fixed future features, recomputed target features, and free generation. This separates recurrence stability from network feedback.

**Tail test:** corrupt an early entry, then run 1/32/128/512 native tail tokens. Check whether the same distant fact remains wrong. Full native recomputation is the exact oracle.

**Exit:** a layer/component/readout sensitivity map. It sets tolerable training errors and identifies whether one component consumes most of the quality budget. Do not assume “early exact” or “late exact” universally wins.

### Stage 3 — separate source information from translator capacity

On a cheap target, compare:

1. Identity/native state and shuffled/wrong-document negative controls.
2. Unrelated frozen source + linear map.
3. Same source + nonlinear/multi-layer map.
4. Same source + raw target-token features.
5. Target-derived/pruned source + direct/residual map.
6. Token-recovery probe from source state, plus a high-capacity translator diagnostic.

Use identical training splits and a held-out domain. Plot task quality, readout error, and cold latency against map capacity/data size.

**Interpretation:** token recovery with poor target behavior suggests computational accessibility/translator limitations, not proven lost information. Failure of a chosen nonlinear map does not prove no cheap map exists. Conversely, success only at near-native compute weakens the acceleration thesis.

Report token recovery separately from early/token-local channels and later/source-final state. A trivial token-identity route does not demonstrate cheap access to deep target computations.

### Stage 4 — controlled same-depth writer, then progressive compression

Replace target FFNs/MoEs gradually while retaining the native attention structure. Train smaller dense or small-MoE replacements against aggregate outputs and downstream state use. Compare raw FFN-output loss, cache loss, and suffix behavior loss.

**Oracles:** restore exact MoE outputs for selected blocks; restore exact attention inputs; restore native state components. These diagnose where quality was lost.

**Exit:** a stable quality–cost frontier on the surrogate. A near-native-cost quality pass is evidence of feasibility, not a product win. If even conservative compression fails repeatedly with sound training and interface controls, do not immediately jump to a 12-layer Kimi writer; investigate the failed computation or prioritize sparse-native methods.

Include predicted-all versus exact-first-layer-write + predicted-rest. If this inexpensive anchor makes no difference, that suggests deeper contextualization or cross-layer compensation dominates; it does not prove the first layer is irrelevant. Use the component-oracle controls to distinguish these explanations.

### Stage 5 — compress depth and attention, not only experts

Compare a small, predeclared architecture set:

- Same-depth compressed-FFN baseline.
- Half/quarter-depth writer with all-layer state heads.
- Local/linear encoder plus a few global-attention blocks.
- Sparse-native target prefill.
- Exact lower target block(s) + upper-state heads.

Match **measured** compute/latency budgets where possible. Compare final-only versus multi-layer student features, independent versus block-coupled heads, and coordinate-only versus readout/suffix objectives. Use one-factor ablations first; otherwise a success cannot be attributed.

**Exit:** at least one candidate with development quality near the 95% target and enough latency margin to absorb state packing, transfer, and final-target-step costs. Optimize kernels only after correctness is credible; otherwise engineering effort hides a modeling failure.

### Stage 6 — validate actual K2 early enough to reject bad extrapolation

Bring the best one or two candidates to the actual declared K2 checkpoint. First repeat Stage 1 native-state controls, then a small component-oracle grid and short-to-long development evaluation. Do not complete an enormous surrogate campaign before checking that the target exposes the required state and gradients.

Measure 8K/32K/64K/128K **total target-token contexts**, leaving room for the required generated output within the checkpoint limit. Include sparse-native, raw-token selection, direct-map, and optimized native comparators.

**Exit:** frozen candidate and powered held-out benchmark evaluation. If it fails quality, report the failing slice and run a targeted diagnosis on development data; do not tune on the final lockbox or rename token selection as mapping.

### Stage 7 — add K3 hybrid state, one component at a time

First establish actual K3 capture/reinjection under its production state dtype/layout. Then compare:

1. Predicted MLA + oracle native KDA.
2. Oracle native MLA + predicted KDA.
3. Both predicted.
4. Direct terminal KDA heads versus write-feature + native-scan heads.
5. Independent versus Attention-Residual-block-coupled heads.

For each, test append consistency, convolution histories, long target continuations, and the transition from chunked prefill to recurrent decode. Oracle arms quantify bottlenecks; their teacher work is not omitted from any production timing claim.

**Exit:** hybrid prediction meets task quality and inclusive latency on actual K3. Passing Kimi Linear or K2 is insufficient. Extend to 512K/1M only within the pinned deployment context contract and with output-space reservations.

Component-swapped oracle states can be off the native model's state trajectory. They localize sensitivity but are not automatically attainable production upper bounds.

### Stage 8 — production-shaped evaluation

Test mixed prompt lengths, multiple concurrent requests, realistic prefix hit rates, p95 latency, and constrained GPU memory. Include fresh documents, repeated documents with new questions, long generations, and 8–16-turn conversations with source catch-up/remapping.

Measure goodput at a fixed SLO and hardware budget, not only isolated batch-one TTFT. Test precision conversion, state transfer, cancellation, retries, cache eviction, and native fallback. A successful laboratory mapping can still lose to native serving under contention.

**Exit:** the advertised quality/speed claim survives the actual serving distribution. If it works only for immutable document QA or source-already-present handoff, ship that narrower claim explicitly.

## 11. Benchmarks and statistical acceptance

### 11.1 Complementary workloads, not one attractive score

- **RULER:** powered controlled tests of retrieval, multiple needles/keys/values, tracking, multi-hop, and aggregation, with independently held-out generation seeds and position sweeps. Start K2 at 8K/32K/64K/128K total context; add K3 512K/1M only when supported. [Official repository](https://github.com/NVIDIA/RULER), [paper](https://arxiv.org/abs/2404.06654).
- **HELMET:** application-oriented recall, retrieval-augmented QA, long-document QA, reranking, citations, summarization, and in-context learning. Its categories are intentionally not interchangeable with a needle score. Pin category prompts and scorers, including judge settings. [Official benchmark](https://princeton-nlp.github.io/HELMET/).
- **LongBench v2:** an external naturalistic check spanning 503 multiple-choice questions in six domains. Preserve its declared direct-answer or chain-of-thought generation/extraction protocol. Option-likelihood scoring is a useful **separate diagnostic**, not silently the official score. Report any context-fitting subset and exclusions; never represent it as the full benchmark. [Official benchmark](https://longbench2.github.io/).
- **Private deployment-shaped lockbox:** document-only memory with multiple unseen questions, code/structured-data tasks, long generations, and multi-turn histories. Public benchmarks cannot establish every commercial workload or rule out training contamination.

[SCBench](https://arxiv.org/abs/2412.10319) is an additional established shared-context/multi-request diagnostic. Its cache-lifecycle focus helps test a claim that single-request QA does not cover; use it before claiming reusable memory rather than adding another arbitrary retrieval-only score.

Synthetic cases can be generated in sufficient numbers to power narrow slices. The finite natural benchmarks may yield inconclusive per-category intervals. Report uncertainty rather than weakening the 5% criterion or making unsupported per-category guarantees.

### 11.2 Directly test the user's relative-loss requirement

For paired native and candidate scores \(N_i,C_i\in[0,1]\), define

\[
Z_i=C_i-0.95N_i.
\]

The desired population condition is \(\mathbb E[Z]\geq0\), equivalent to at least 95% native mean score when the native mean is positive. A predeclared one-sided lower confidence bound on \(\mathbb E[Z]\) avoids dividing by a noisy estimate. Also report native score, candidate score, absolute difference, and relative retention with intervals where meaningful.

This is more faithful than substituting a fixed five-percentage-point margin or a margin derived from a different pilot baseline. If the native score is near zero/chance, relative retention is not a useful capability claim; include absolute performance and no-context controls and label that slice uninformative for the intended capability.

Use paired, task/length-stratified inference and cluster by document when several questions share context. A naïve bootstrap with a handful of all-perfect rows can produce a falsely reassuring degenerate interval; use an appropriate exact paired-binary/multinomial method or conservative bounded-score interval for such cases. Preserve scorer uncertainty and generation/judge seeds where relevant.

For a single **conjunctive** claim that every predeclared critical slice is noninferior, requiring each valid size-\(\alpha\) test to pass is an intersection–union procedure. That is distinct from selecting whichever slices pass or making many individual discovery claims, which requires multiplicity/adaptive-selection control. Define the intended claim before looking at results.

### 11.3 Sample size: paired disagreement is the key quantity

For binary score difference \(D=C-N\), if \(q_{01},q_{10}\) are the two discordant probabilities,

\[
\mathrm{Var}(D)=q_{01}+q_{10}-(q_{01}-q_{10})^2.
\]

The variance can be as high as one; 0.25 is **not** a universal upper bound for paired differences. A rough normal-approximation planning formula is

\[
n\approx\frac{(1.645+0.842)^2\,\mathrm{Var}(D)}{m^2},
\]

where \(m\) is expected distance from the noninferiority boundary, for one-sided 5% testing and 80% power. Use the actual \(Z\)-score variance or simulation in the final design; this difference-based formula is illustrative.

Illustrative difference-margin approximation: native accuracy 0.50, expected equal candidate accuracy, and paired-difference variance 0.10 imply an absolute margin 0.025 and roughly **990 paired cases**. With variance 0.25, roughly **2,475**. These are conservative approximations for those example joint distributions, not exact sample sizes for the \(Z\) test. If the candidate already loses 3% relatively, the remaining margin is smaller and many more examples may be required. A 60-case pilot cannot prove broad 5% noninferiority just because its point estimate is favorable.

Estimate discordance on development data, then freeze sample sizes or a valid sequential-testing rule. Do not repeatedly peek at a fixed-sample p-value until it passes.

An instructive exact special case: for one predeclared slice with independent identically distributed binary pairs, if **every native and candidate answer is correct**, the relative-loss null permits that joint success with probability at most 0.95. All-success probability is therefore at most \(0.95^n\); **59 pairs** is the first count below 0.05. This conservative special test is not a general confidence procedure for other outcome patterns, clustered questions, adaptive slices, or broad capability claims. It explains why nearly perfect retrieval can need far fewer cases than difficult natural QA—and why a degenerate empirical bootstrap is not the justification.

### 11.4 Scoring and generation validity

- Use the same target checkpoint, precision, tokenizer/template, decoding policy, and task-specific output budget in both arms.
- Record raw output, stop reason, generated-token count, parsed answer, official score, and any secondary score.
- Treat generation caps according to a frozen task-specific rule. Do not discard capped failures or change extraction after seeing results. Capped retrieval output and a truncated reasoning trace are not automatically equivalent validity cases.
- Preserve the complete prompt or its exact reproducible hash, original token positions, and preprocessing manifest. Never silently truncate evidence to fit.
- Include no-context, wrong/shuffled-memory, identity-reinjection, direct-map, and native controls. A benchmark solved without the supplied document says little about cache fidelity.
- Keep training, adaptive development, and final lockbox documents/seeds separate. Public lockboxes are not proof against historical model contamination; a private held-out set strengthens deployment evidence.

For quality evaluation alone, native document-prefix state may be reused across questions when the tokenized causal prefix, template, positions, and checkpoint are exactly identical. This can amortize expensive teacher computation; cluster the statistics by document. It does **not** make those runs cold-latency measurements, and it does not authorize reusing a question-conditioned candidate cache for a different question. Keep the quality-computation optimization and the timing workload explicit.

### 11.5 Latency acceptance and denominators

Define cold model TTFT from tokenized prompt availability to first target-generated token; also report full service TTFT including tokenization/queueing. Model weights are resident and warmed for both arms, while prompt-state reuse is disabled in this cold test.

Count writer/source work, mapping, state packing, transfer, sparse-index construction, native raw tail, confidence checks, and native redo. Use paired interleaved runs and enough repeated timings to characterize noise. Report the distribution and confidence interval of the predeclared statistic, not a hand-picked fastest run or an ambiguous mean of speedups.

The proposed promotion target is an inclusive candidate/native cold-TTFT ratio no greater than 0.5, with a one-sided confidence bound supporting that claim at each advertised length. Report p50/p95, throughput, GPU-seconds, peak memory, and end-to-end completion separately.

Leave development margin: a candidate sitting exactly at 95% quality or 0.5 latency ratio will not reliably establish the corresponding one-sided statistical claim. Aiming for roughly 98–100% development quality retention and additional latency headroom is an engineering target, not a new acceptance definition or a predicted result.

For fallback, retain every request in the denominator. Publish accelerated-path quality without fallback, fallback rate, inclusive final quality, inclusive latency, timeouts, and OOMs. A “2×” result only among accepted easy requests is a coverage-conditioned result, not a whole-service win.

## 12. Deployment: the non-modeling costs can decide the result

### 12.1 Native target residency is still required

A writer reduces prompt computation; it does not remove target weights needed for decoding. Idealized weight-only lower bounds are already large:

- K2 at approximately 1.04T total parameters: about **1.04 TB decimal at eight bits**, or **0.52 TB** under hypothetical uniform four-bit storage.
- K3 at approximately 2.78T: about **1.39 TB decimal even at uniform four bits**.

These are lower-bound arithmetic, not deployability estimates. Real formats need scales/metadata, and K3 does not put all weights in four bits. Add activations, state, workspaces, fragmentation, replicas, and the writer. The old screenshot's 8×H100 node, if each GPU has 80 GB, provides 640 GB aggregate—not enough for that idealized K3 weight floor. No current machine availability was checked in this research pass. [K2 released precision configuration](https://huggingface.co/moonshotai/Kimi-K2-Instruct/raw/main/config.json), [K3 release](https://github.com/MoonshotAI/Kimi-K3).

CPU/NVMe offload or a different quantization can make an experiment fit, but changes the latency and numerical baseline. A source/target demonstration under heavy offload does not predict a competitive resident production deployment.

Actual-target validation needs a pinned engine/checkpoint, measured resident footprint with headroom, known TP/EP/PP topology, and a validated state-injection path. A smaller surrogate can test mechanisms; it cannot certify full Kimi performance.

**Do not use expanded-reference cache storage as the production baseline.** At 128 Ki tokens, ordinary BF16 expanded MLA K/V alone is about **305 GiB for K2** and **180 GiB for K3**, versus 8.58 GiB and 3.375 GiB in their semantic latent formats. The K2 reference Flash path can additionally pad value dimensions, raising its cache footprint to about 366 GiB. Reference implementations are useful for small-context correctness/gradient work; 128K/1M capacity and latency claims require a verified compact-cache engine. Otherwise a “speedup” may simply remove reference expansion/copy overhead.

### 12.2 State placement and output traffic

Emit state in destination layer/head/page ownership when possible. Compare:

1. Writer produces a monolithic cache, then sends/reshards it.
2. Writer sends shared features; target-side small heads write their local state.
3. Writer heads are colocated with destination shards and stream directly to native pages.

The second reduces transfer bytes only if shared-feature broadcasting/replication is cheaper than cache movement. The third reduces staging but may contend with decoding workloads. Measure interconnect bytes, HBM bytes, packing time, synchronization, and aggregate GPU work.

The cache-size arithmetic above counts one semantic copy. A tensor-parallel engine may replicate a shared MLA latent across query-head shards, shard token positions, or use another layout. Do not automatically divide the semantic size by GPU count or equate it with aggregate physical allocation; measure the pinned engine's copies and communication.

The physical lower bound is output bytes divided by **achieved** bandwidth, plus necessary inter-rank transport. Peak advertised bandwidth is not an achieved throughput measurement. At K3 1M, the 27 GiB MLA output alone makes careless copies material even if writer arithmetic is cheap.

One scheduling experiment is to emit states in target decode order and pipeline the mandatory native last-token step behind them. Layer \(\ell\) can run once its complete prefix memory and the preceding layer's last-token output are ready, while later heads continue emitting. This may shorten the critical path without reducing total GPU work. Private per-layer readiness is compatible with the separate rule that reusable cross-request hybrid checkpoints publish only when all groups are complete.

### 12.3 Chunking is essential; arbitrary independent chunks are not exact

KDA permits affine composition of per-chunk transitions **when its per-token layer features are already known**. This does not let us process raw document chunks independently through every target layer and concatenate their states: higher-layer features depend on earlier context. MLA also depends on the entire earlier prefix.

Use chunking to bound activation/feature staging memory and overlap valid computation. Measure chunk-boundary quality for approximate writers. If a chunk writer receives only a summary of earlier context, that summary is another information/compute bottleneck to test, not a free exact primitive.

K3's depth residual histories are transient. Materializing eight 7,168-wide BF16 block vectors for all 1,048,576 tokens would be **112 GiB** before sharding; this is not persistent decode cache and need not be simultaneously resident with appropriately chunked execution. A writer or exact-anchor pipeline must budget its own transient equivalents rather than comparing only final-cache sizes.

The final depth mixture uses those eight stored block-start vectors plus the current terminal representation: nine candidates. A depth-pipeline restart must carry the existing block history and original masks/positions for the current token batch; restarting the stock forward after some layers have already appended cache can infer the wrong boundary.

### 12.4 Hybrid prefix reuse is transactional

At a reusable boundary, every MLA layer and every KDA recurrent/convolution group must agree on the token prefix. Publish a complete consistent checkpoint, not whichever components finish first. Share immutable snapshots and clone mutable recurrent state before continuation.

Dense recurrent snapshots can destroy the expected memory advantage. At 1,048,576 tokens, storing a 414 MiB FP32 KDA state at **every** 512-token boundary would cost **828 GiB**, before convolution buffers and MLA. This is illustrative worst-case checkpoint arithmetic, not the released engine's policy; its sparse checkpoint strategy must be preserved or deliberately redesigned. A writer emitting only the terminal state has a different reuse capability from one emitting many checkpoints.

### 12.5 Prevent native/synthetic cache contamination

Cache identity must include target revision, writer revision, state representation, precision/layout, position protocol, and conditioning mode. Query-conditioned memories also need the query identity; a document-prefix hash alone is insufficient.

Include tenant/request authorization in cache access control. Latent memory is not a privacy boundary: compressed states can retain recoverable prompt information. State transfer, persistence, and shared-prefix reuse need the same data-handling protections as the original context.

Keep native and synthetic state namespaces distinct. Otherwise an automatic prefix hit can silently feed synthetic state into a supposedly native baseline. Record state lineage in benchmark artifacts.

If any target suffix token has attended to synthetic prefix memory, that suffix state is also contaminated relative to native execution. A true native fallback must discard/recompute these descendants, not just replace the old prefix while retaining the target-produced suffix. Retain the original transcript tokens as the source of truth; synthetic state is disposable.

### 12.6 Multi-turn continuation: do not pay for unnecessary remapping

The simplest product uses the writer once for a long cold prompt, then retains the target's evolving state and processes ordinary new turns natively. **It does not need to keep the student running during target decoding.** Existing target prefix reuse can make later short turns cheap already.

If the product wants to return to the writer after target-generated text \(Y\), the writer must either catch up on \(Y\), shadow-update during target decode, or rebuild from transcript. Count that cost and retained source state. Test repeated remapping because a new predicted KDA terminal state can overwrite an already-evolved approximate target state discontinuously.

Do not compare a full-history remap against a full native re-prefill if the real native service would simply append a short new user message to its existing cache. That would exaggerate the commercial gain.

### 12.7 Confidence gates are a separate learning problem

Small-model entropy is not a certificate that its mapped cache is correct. Calibrate gates using held-out failures, compare multiple features, and publish risk–coverage curves by domain/length. A small set of native probes cannot certify every future query.

Native fallback run in parallel may reduce worst-case latency but consumes target compute even on successful writer requests. Sequential fallback saves resources on accepted cases but slows rejected cases. Report which policy is used, including cancellation waste and p95 behavior.

The final product decision is cost-adjusted goodput under a quality/SLO constraint, not an isolated mapper benchmark.

## 13. Prediction register

Confidence here is qualitative judgment, not a fitted probability. Quantitative entries below are either derived cost bounds or explicitly proposed targets. None is a new Kimi benchmark result.

| ID | Prediction | Confidence / reason | What would change my mind |
|---|---|---|---|
| P1 | An unrelated frozen small model plus short-calibrated linear maps will usually miss the broad 95% quality gate | **High**, given repository failures and pair dependence in prior work | A frozen, sufficiently powered full-state benchmark pass across tasks/lengths, with source-inclusive timing |
| P2 | A teacher-derived source will improve alignment over an unrelated source at comparable cost | **Medium**; compatible computations help, but do not establish downstream quality | Matched-compute/data trials consistently favor the unrelated source |
| P3 | Readout/suffix training will be more predictive of task retention than raw cache MSE or cosine | **High** directionally; target use determines relevance | Carefully controlled losses show reconstruction alone dominates on held-out long generation and tasks |
| P4 | Same-depth FFN-only compression will run into an attention ceiling at maximum context | **High** structurally; calculated K2 128K reduction is only 1.27× in the stated model | Profiling shows omitted systems effects or alternative kernels fundamentally change the cost balance |
| P5 | K2's exact first-layer write-only/lookup anchor is feasible and cheap; its quality gain is uncertain | **High** algebraic feasibility, **low–medium** behavioral benefit | An unmodeled input dependency would refute lookup parity; negligible quality gain would separately refute its usefulness as a writer anchor |
| P6 | A shallow, target-trained all-layer writer has the highest upside for genuine cold cache synthesis | **Medium** as research ranking, **low** confidence it will meet 95% at large Kimi scale without substantial training | Equal-budget sparse-native methods dominate, or capacity curves require nearly native writer compute |
| P7 | Sparse-native prefill is likely the strongest early competitor at K2 128K and K3 near 1M | **Medium–high** structural case, unknown frozen-Kimi quality | Indexing/kernel overhead or task loss eliminates the expected attention savings |
| P8 | K3 at moderate lengths may need projection/MoE/depth savings, not attention-edge sparsity alone | **Medium**; the active stack is large, but expanded versus absorbed MLA changes the crossover | Actual profiles show MLA mixing already dominates those lengths |
| P9 | KDA feature writers will be easier to diagnose/train than unconstrained giant terminal heads | **Medium**; native recurrence supplies structure | Structured terminal heads match quality with substantially lower training/inference cost |
| P10 | A short native tail will not reliably erase old memory errors | **High** for MLA historical entries; KDA forgetting is conditional | Controlled corruption across tasks shows reliable recovery at a cheap fixed tail length |
| P11 | Query-conditioned writers will outperform reusable causal writers on some one-shot QA workloads | **Medium**, because the required information is task-specific | Matched-capacity causal writers perform equally well across unseen questions without extra cost |
| P12 | Multi-turn and long-output evaluation will expose failures missed by short-answer retrieval | **High** as a testing expectation | A broad candidate family shows no additional degradation under properly powered tests |
| P13 | Cold speedups will be much smaller than source-sunk handoff speedups | **High** unless the source is exceptionally cheap | Full cold pipeline measurements show source processing and state emission are negligible |
| P14 | K3's state packing, intermediate feature traffic, and distributed layout will materially affect the frontier | **High** systems risk, magnitude unknown | Profiled output/transfer overhead stays negligible at target context/concurrency |
| P15 | A useful initial deployment may be narrower than universal Kimi acceleration | **Medium–high**; immutable docs, warm handoffs, and certain task classes are easier | One frozen writer satisfies the full task/length/multi-turn contract without high fallback |

### My actual bet

For a **near-term production win**, first establish exact reuse and a strong native/sparse-prefill baseline. For a **defensible new cache-transfer capability**, invest in a target-derived, behavior-trained memory writer with exact first-layer writes and separate MLA/KDA heads. Start K2; add K3 only after hybrid-state controls and actual-target resource access are solved.

I would **not** bet the project on a universal 8B→Kimi linear cache map, a promise that 12 layers are sufficient, or a claim that 512-dimensional MLA latents make deep contextualization cheap. Nor would I replace the problem with token compression and call it accurate full-cache transfer.

The desired **2–4× cold-prefill region with ≤5% relative quality loss** is a useful search target, not an evidence-backed forecast of what the first writer will achieve. The first credible milestone is a reproducible quality–cost curve demonstrating that some target-native computations can be replaced; the subsequent job is to push that curve past the optimized native and sparse baselines.

## 14. How results should change the plan

1. **Exact reinjection fails:** stop learning experiments; fix the state/position/precision interface.
2. **Oracle exact inputs work, learned inputs fail:** improve representation/objective/data; do not blame the target reader.
3. **Even native-like same-depth compression fails:** localize the indispensable computations before attempting more aggressive depth compression.
4. **Quality passes but cold speed fails:** profile source attention, state emission, transfer, and retained native work. Warm-only wins can still serve a different product.
5. **Retrieval passes, reasoning/aggregation fails:** the writer retained facts but lost useful contextual computation; improve training or narrow the claim.
6. **One-shot passes, append/remap fails:** retain target state after handoff, or restrict to immutable documents; do not claim universal reusable memory.
7. **K2 passes, K3 fails:** isolate KDA versus MLA versus residual-block effects. Do not assume scaling alone caused the failure.
8. **Sparse-native beats learned synthesis:** use it for service acceleration while continuing writer research only where it has an identified advantage.
9. **Only target-adapted variants pass:** decide whether selling a Kimi-derived model is acceptable. Keep it distinct from unchanged Kimi inference.
10. **Final lockbox fails:** report failure, reopen development, and reserve a new untouched confirmation set. Persistence means improving the method, not reusing a test set until it looks successful.

## 15. Concrete repository integration points for later execution

This section describes proposed future implementation, not changes made in this research pass.

The current generic stack assumes ordinary per-layer \((K,V)\) tensors and sequence slicing. Important existing files:

- [cache capture](../research/router/research/real_kv_transfer/cache_capture.py), [cache adapter](../research/router/research/real_kv_transfer/cache_adapter.py), and [compatibility checks](../research/router/research/real_kv_transfer/compatibility.py): do not route KDA matrices through their generic sequence-axis/legacy-tuple assumptions.
- [mapper](../research/router/research/real_kv_transfer/mapper.py): retain ordinary K/V affine maps as baselines; do not mislabel them as a native MLA/KDA mapper.
- [cache interventions](../research/router/research/real_kv_transfer/cache_interventions.py) and [execution diagnostics](../research/router/research/real_kv_transfer/execution.py): reuse oracle-swap and behavioral diagnostics through a typed Kimi state interface.
- [layer-hybrid scaffold](../research/router/research/real_kv_transfer/llama_8b_to_70b_layer_hybrid.py): useful for exact-boundary probes, but K3 also needs in-flight Attention Residuals and original masks/positions when resuming midway through a stack.
- [residual rollout training](../research/router/research/real_kv_transfer/residual_rollout.py): useful loss/forced-suffix patterns; replace the conventional K/V assumptions before using hybrid state.
- [acceptance evaluator](../research/router/research/real_kv_transfer/llama_8b_to_70b_acceptance.py), [HELMET adapter](../research/router/research/real_kv_transfer/helmet_longqa.py), [mapped-cache protocol](mapped-cache-acceptance-protocol.md), and [downstream benchmark plan](kl-to-downstream-benchmark-plan.md): reuse provenance, scoring, and quality gates rather than inventing a new favorable score.

Proposed modules beside those files:

1. `kimi_memory_state.py`: typed semantic MLA and KDA records, separate per-engine physical-state/packer interfaces, checkpoint/position/precision manifest, state cloning and transactional publication.
2. `kimi_state_interventions.py`: exact reinjection, write-only anchors, component corruption/oracle swaps, append/commutation tests.
3. `kimi_cache_writer.py`: shared encoder, layer-conditioned MLA heads, structured KDA heads, causal/question-conditioned contract flags.
4. `kimi_writer_losses.py`: state/readout/suffix losses and small-reference gradient checks, paired with a verified differentiable-reader path rather than assuming inference MoE/KDA kernels expose backward.
5. `kimi_prefill_acceptance.py`: paired relative noninferiority and inclusive cold latency, with native/synthetic cache isolation and frozen task manifests.

Required tests before training: identity round-trip, final-token handoff, no duplicate append, first-layer lookup parity, full/chunk equivalence, KDA buffer omission detection, state orientation, packed/padded batches, hybrid boundary consistency, production precision, wrong-memory negative control, and fallback descendant invalidation.

Required artifacts for every later campaign: immutable config, exact source/target revisions, training data/splits, model-state hashes, raw benchmark rows, parsed/scored rows, timing traces, failure/truncation logs, and a report that separates native-state synthesis from token selection and warm reuse.

## 16. Audit and open uncertainties

### What this memo establishes

It specifies a falsifiable architecture-aware research program, identifies misleading historical success interpretations, derives conditional cost/stability results, and proposes exact anchors and controlled experiments. It does **not** establish that a Kimi cache writer meets the user's latency/quality target.

### Highest-impact unknowns

- Actual K2/K3 deployed bottleneck breakdown at the intended context lengths, precision, and concurrency.
- Whether a sufficiently cheap writer can preserve deep reasoning/aggregation, not just retrieval.
- Whether target-native suffix training is affordable with the available distributed autograd/state interfaces.
- KDA state observability, long-horizon feature-error accumulation, and direct-state versus feature-writer tradeoffs.
- How well behavior survives production cache quantization and mixed-precision kernels.
- The target distribution's prefix hit rate, output length, multi-turn pattern, and tolerance for fallback.
- Whether the available infrastructure can host the actual pinned Kimi target with a fair resident-weight baseline.

### Verification log

- Repository result artifacts and implementation interfaces inspected; historical GPU results were not rerun.
- Released model configurations/code and primary papers consulted; findings and hypotheses are separated.
- Architecture arithmetic and conditional KDA stability were checked independently. The embedded Python arithmetic ran successfully; separate CPU checks confirmed the fixed-query readout derivative and linear bridge-folding identity.
- All 21 local file links and four internal navigation anchors resolve; code fences and display-math delimiters are balanced. External sources were reviewed for the relevant claims, not treated as interchangeable evidence for Kimi performance.
- Independent final scientific review: **OKAY**, with no material errors identified. Remaining gaps are actual-target injection, differentiable distributed execution, kernel/quantization parity, production timing, and benchmark quality.
- No GPU experiment, model download, remote server mutation, or production change was performed for this memo.
- Research started: **2026-09-25 23:25:25 UTC**.
- Research and final scientific review completed: **2026-09-26 00:25:31 UTC**; elapsed **1 hour, 6 seconds**.

## Appendix A. Reproducible arithmetic, not a model benchmark

The following Python uses only arithmetic. It reproduces the unpadded expanded-form matrix counts and cache sizes above; it does not load weights, predict task quality, or measure hardware latency.

```python
D, Q_RANK, KV_RANK = 7168, 1536, 512

def mla_matrix_weights(heads, output_gate=False):
    return (
        D * Q_RANK                         # query low-rank input
        + Q_RANK * heads * 192              # query expansion
        + D * 576                          # content + extra-key write
        + KV_RANK * heads * (128 + 128)     # expanded content keys / values
        + D * heads * 128 * (1 + int(output_gate))
    )

kda = 5 * D * 96 * 128 + D * 128 + 128 * 96 * 128 + D * 96
moe_k2 = D * 384 + 9 * 3 * D * 2048
moe_k3 = D * 896 + 2 * D * 3584 + 16 * 3 * 3584 * 3072 + 2 * 3 * D * 3072
p2 = 61 * mla_matrix_weights(64) + 3 * D * 18432 + 60 * moe_k2
p3 = 69 * kda + 24 * mla_matrix_weights(96, True) + 3 * D * 33792 + 92 * moe_k3
assert p2 == 30_511_661_056
assert p3 == 102_999_687_168

for name, p, layers, heads, attention_weights in [
    ("K2", p2, 61, 64, 61 * mla_matrix_weights(64)),
    ("K3", p3, 93, 96, 69 * kda + 24 * mla_matrix_weights(96, True)),
]:
    mla_layers = 61 if name == "K2" else 24
    a = mla_layers * heads * (192 + 128)    # causal half-triangle, 2 FLOPs/MAC
    student_p = attention_weights + layers * 3 * D * 512
    for t in (8192, 32768, 131072, 1048576):
        if name == "K2" and t > 131072:
            continue
        ratio = (2 * p * t + a * t * t) / (2 * student_p * t + a * t * t)
        print(name, t, "structural FLOP ratio", round(ratio, 4))

assert 61 * 131072 * 576 * 2 / 2**30 == 8.578125
assert 24 * 1048576 * 576 * 2 / 2**30 == 27
assert 69 * 96 * 128 * 128 * 2 / 2**20 == 207
assert 163840 * 576 * 2 / 2**20 == 180
```

A separate CPU-only numerical sanity check used 64 random 16×16 recurrences, each 128 steps, with normalized keys, beta in [0,1], and decay in [0.97,1]. The largest observed error divided by the conditional norm bound was about 0.9858; all checked bounds held. This checks implementation of the algebraic inequality under fixed features, not Kimi stability or task quality. The proof in §5.3—not this small simulation—is the justification.

The fixed-query MLA readout derivative in §9.1 was also checked with central finite differences in a toy NumPy attention head (17 tokens, 5 latent coordinates, 8 key coordinates, 6 value coordinates). Relative derivative error fell from approximately 7.68e-7 at step 1e-3 to 6.58e-11 at step 1e-5. This validates the stated local algebra only; no model weights or task examples were used.
