# Inkling Mini → Small retention experiment

The day-one translator earned 23.44% against native Small's 72.45% on 64 questions. It preserved full credit on 12 of the 44 questions Small got entirely right. The largest identified failure was the sliding-window attention cache. On one held-out chat, replacing only that cache with native Small state cut next-token loss from 12.650 to 1.287 nats. Restoring the final 64 tokens natively improved boundary loss across six documents, but rescued only one of three tested full answers. [Baseline and source records](INKLING_BASELINE.md)

## How a candidate earns promotion

Use the same prompts, output budgets, greedy decoding, model revisions and official graders for all three arms. Score a fresh development panel of eight questions per task. Freeze the candidate and its runtime policy before opening a separate 64-question confirmation panel. Both panels exclude the original 64 questions and the training and adapter-selection text. LoCoMo has only one conversation per panel, which limits how broadly its result can generalize.

The working target is a gap of **at most 3 percentage points** from native Small on the equal-task mean and **at least 95%** retention of Small's full-credit questions. Report the number of questions behind each rate, paired uncertainty, partial credit, generation caps and lost or rescued answers. A one-question-per-task diagnostic helps eliminate weak candidates. The full-panel and cold-latency criteria still apply.

| Candidate | Work during a request | Decision evidence |
|---|---|---|
| Joint lexical ridge | Project Mini's K/V from two compatible layer visits, Mini's current and previous embeddings and frozen Small token embeddings. The Small lookups need no contextual forward. Fit the 96 K/V maps jointly with these inputs. The 192 convolution maps use the baseline weights. | On six documents entirely excluded from all fitting, K/V squared error fell **7.05%** versus the original ridge, **6.45%** on local layers and **9.16%** on global layers. Error fell on every document. A separately fitted additive lexical correction increased error **0.82%**. |
| SiLU residual | Apply a rank-64 nonlinear correction per K/V map, with its strength selected per map. | Seven of 96 maps selected a nonzero correction. Aggregated held-out squared error fell **0.01%**. |
| Compact memory plus evidence | Mini reads the original prefix. Pool contiguous donor states into up to 32 virtual positions and map just the eight global K/V pairs. Small loads its exact chat opening, the virtual cache and zero-initialized local/conv memory for the virtual positions. It reads selected verbatim input and the original question suffix. | For contexts under 1,024 tokens, the first candidate compresses the leading quarter and reads the remaining three quarters natively. For longer contexts it pools the full prefix and replays at most 2,048 source tokens, capped at one quarter of the context. Run the identical native evidence without translated memory as a control. Store both actual and original IDs and source spans. |
| Attention distillation | Apply a rank-eight update per K/V head on top of joint lexical ridge. Train to match what real Small queries attend to and which value vectors they read. | Collect native clipped queries, relative-position features and sink logits. Train on sampled causal keys from 18 documents, choose stopping on six and evaluate on six independent documents. The loss combines attention KL and relative squared readout error. On the six independent documents, mean attention KL across 48 visits fell from 0.3343 to 0.2682 nats (19.8%) and relative squared readout error from 0.2823 to 0.2426 (14.1%). The added weights occupy 7.35 MB on disk. |

State-error results aggregate the sum of squared errors over 96 K/V maps at aligned positions. They do not measure answer retention. A speed claim requires measured cold time to first token, including Mini's prefill, cache transfer, mapping, any native evidence replay and Small's first output token. Prompts with full native fallback must be reported separately.

## Reproducing the candidates

- [Joint lexical fitting](../scripts/inkling_lexical_adapter.py) and [independent holdout evaluation](../scripts/inkling_lexical_holdout.py).
- [Compressed memory mapping](../kvt_vllm/inkling_compact_memory.py) and [question-conditioned evidence selection and controls](../kvt_vllm/inkling_evidence_replay.py).
- [Native Small query collection](../kvt_vllm/inkling_query_capture.py) and [attention distillation](../scripts/inkling_attention_distill.py).
- [Candidate scoring](../scripts/inkling_score_candidate.py) and [paired quality criteria](../scripts/inkling_paired_quality.py).

Cloudflare R2 stores frozen panel manifests, model outputs and scoring receipts under `r2:onetriangle-research/inkling-2/mini-to-small/day2-20261208/`. The joint weights are in `adapters/lexical-joint.tar`; `adapters/lexical-holdout.json` records errors by document and map.

## Fresh native reference

On the development panel, native Mini scored **74.93%** and native Small **78.94%**. Mini kept **45 of Small’s 49** full-credit answers. With this denominator, the working target requires at least **47 of 49** and a macro score of at least **75.94%**. On the six separate boundary-selection documents, joint lexical ridge improved average next-token loss from **2.674 to 2.204 nats**, compared with **0.448** for native Small.

Three follow-up tests target different failure modes. Exact-prompt window repair lets Small natively recompute up to 1,024 document tokens so it can rebuild its local cache. For longer inputs, question-conditioned Mini content attention from global visits 29, 35, 41 and 47 can rank 256-token evidence spans together with lexical relevance. A separate candidate lets Small see the first 32 greedy Mini output tokens as a provisional answer. Its evidence-only control sees the same draft. Cold latency for this candidate must charge Mini’s decoding time. [Exact window policy](../scripts/inkling_window_repair.py) · [Mini attention ranking](../kvt_vllm/inkling_salience.py) · [Bounded draft policy](../scripts/inkling_draft_memory.py)

## What the answers show

On the eight-question diagnostic, native Small scored **95.83%** and earned full credit on seven questions. The first compact transfer scored **62.50%** and preserved five of those seven. Removing its synthetic cache and giving Small exactly the same evidence produced the same score on every question. In one math problem the shortened input lost the quantity “8 Republicans.” On a conversation question the transfer answered “Not mentioned,” even though native Mini answered “Paris and Rome.” The wider retrieval policy therefore protects quantities and their neighbors and lets Small read up to half of a long context, capped at 8,192 tokens.

Recomputing up to 1,024 original tokens with Small kept every input token in its original position. Both the joint ridge and the attention-distilled adapter scored **62.50%** with this policy. They recovered the math question and lost the RULER retrieval question. The improvement in attention distillation loss has yet to improve answer scores on this screen.

Three comparisons distinguish ways to recover lost information.

- **Preserve individual keys.** Select up to 256 actual donor tokens from the context omitted by evidence replay. Stratification covers the omitted ranges. Within each range, favor distinctive content, quantities and query terms. Project the unpooled features with joint lexical weights and the trained per-head attention correction. Use the wide evidence-only arm as the matched control.
- **Let Mini suggest an answer.** Compare a 32-token continuation, a forced public-answer channel capped at 32 generated tokens and an expensive ceiling that includes up to 64 tokens from Mini’s fully decoded answer. Archive the actual donor decode steps separately from tokens shown to Small. Replay the same draft and evidence without translated memory as a control.
- **Measure the cost of preserving original text.** Translate the first quarter of each original document with the joint adapter. Small reads the remaining three quarters in their original positions. Score all 64 development questions and record both the fraction genuinely translated and the fraction recomputed. Actual end-to-end timing determines the speed tradeoff.

Each scored arm has paired native Mini, native Small and candidate answers, individual scores, lost or recovered full-credit flags and execution receipts in its R2 diagnostics directory. Development screens can guide architecture choices. The separate confirmation panel supplies the final quality estimate. [Sparse anchor selection and projection](../kvt_vllm/inkling_sparse_memory.py) · [Bounded direct Mini generation](../kvt_vllm/inkling_direct_draft.py)

## Wider evidence and follow-up candidates

Wider evidence reached **87.50%** on the eight-question screen, versus **95.83%** for Small and **83.33%** for Mini. It retained **6/7** of Small’s full-credit answers. Math recovered to 1,940, and LoCoMo recovered to “Paris, Rome,” earning full credit on a question where native Small earned partial credit. LongBench v2 remained the lost native win. The matched evidence-only arm also scored **87.50%**. The eight answers establish the value of better evidence selection. A benefit attributable to the cache itself requires a paired improvement over that control.

The sparse 256-position attention-trained cache scored **83.33%** with the same native evidence as the 87.50% control. A bounded direct Mini proposal added to wide evidence scored **87.50%**, as did the identical evidence-and-draft control. On unchanged original prompts with the entire document mapped, both joint ridge and attention distillation scored **12.50%**. These diagnostic arms loaded different checkpoint hashes and produced different outputs despite identical total scores.

The full-panel comparisons test how much native context Small needs. One candidate reuses the wide mapped prefix and adds original source spans until they cover 80% of Mini’s measured question-to-document attention, capped at 16,384 tokens and three quarters of the document. Another repairs selected global K/V rows at their original positions by running Small on the corresponding source neighborhoods. Its accounting includes each native opening and preceding warmup. The separate short/diffuse routing study reports native fallback and genuine transfer coverage independently. [Attention coverage](../scripts/inkling_attention_coverage.py) · [Original-position repair](../kvt_vllm/inkling_patch_memory.py) · [Development routing](../scripts/inkling_routing_quality.py)

A complementary Mini K→Small V and Mini V→Small K correction lowered K/V squared error **1.49%** relative to joint lexical ridge on the six unseen documents. Adding the joint prediction to that correction’s inputs lowered error **1.36%**. Both used the same sampled positions. The development answer comparison uses the first correction. [Cross-stream fitting](../scripts/inkling_cross_stream.py)

## Results on the 64-question development panel

Each of the eight tasks contributes eight questions. Native Mini averaged **74.93%** and native Small **78.94%**. Small earned full credit on 49 questions. The development pass criteria are an average within three percentage points of Small and retention of at least 47 of those 49 answers.

- **Wide evidence and 32 translated memory slots on every question** averaged **71.88%** and retained **41/49**. Five of the eight lost answers were short prompts. Of the three longer ones, one lost answer concerned Phidias, one asked where Earl went, and one asked for an internship date.
- **Original-position repair for diffuse attention** averaged **70.31%** and retained **42/49**. The frozen policy changed five answers' execution paths. It recovered the Phidias answer and lost two questions where wide transfer had beaten native Small. Overall benchmark score and retention of Small's wins measure different outcomes.
- **Conditional native fallback** averaged **79.69%** and retained **48/49**. The frozen rule used native Small for short prompts or diffuse donor attention. It genuinely transferred 23 of 64 prompts, containing 66.5% of the original input tokens. These are retrospective development results for the combined service. They do not establish its latency or standalone adapter quality.

At 32,768 tokens the first complete implementation took **10.129 seconds** to first token versus **2.202 seconds** for native Small, using medians over three paired cold requests. The measurements included donor prefill, transfer through files, mapping, evidence replay and the first output token. The GPU-pooled implementation reduces the source features before releasing the cache pages. A second implementation stops Mini after 24 of its 48 logical visits and trains eight replacement Small global K/V projections. On six held-out documents the affected maps had 3.98% more squared error than the corresponding full-depth maps. Neither the depth reduction nor this tensor metric predicts a measured speedup or answer score.

The next decision uses the full development panel, physically verified interventions and latency for the same configuration. The separate 64-question confirmation panel is reserved for a frozen candidate. [Paired scoring and controls](inkling-confirmation-workflow.md) · [Early donor](../kvt_vllm/inkling_early_donor.py) · [Early global fitting](../scripts/inkling_early_global.py)
