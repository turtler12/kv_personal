# KV-Lingo evidence and a Qwen3-8B -> Qwen3-32B experiment boundary

**Status (2026-10-04):** primary-source research only. This is not a result for the
Qwen3-8B -> Qwen3-32B mapper, and it does not claim that that pair works.

## What KV-Lingo establishes

[KV-Lingo: Learning KV-Cache Translators with Distillation](https://arxiv.org/html/2609.32610v1)
uses frozen source and target language models. Its target-layer translator is tokenwise
linear, with separate maps for keys and values. A target layer receives one or a small
set of source layers; head-mixing is unconstrained, while a head-wise variant is cheaper
but less expressive (paper §3.1, especially Eq. 3.1 and the discussion of K/V separation).

The causal cache boundary is material. For a prefix `x[1:n]`, the source cache is
translated only for `x[1:n-1]`; the target then consumes the held-back final prompt token
`x[n]` once, attending to the translated cache. That produces the cache from which both
branches teacher-force the same continuation (paper §3.1, Eq. 3.1; Appendix C, Figure 8).
This is a full-prompt model-switch protocol, not merely a cache of a document followed by
a later unseen private query.

KV-Lingo has two stages:

1. A closed-form cache fit. The main recipe accumulates FP64 second moments over 400
   conversations (about 2.8M prefix positions), then solves per-layer normal equations
   offline with a relative eigenvalue cutoff of `1e-8` (Appendix E, Stage 1).
2. A continuation-only self-distillation stage. The native target distribution is the
   teacher and the translated-cache target is the student at every forced continuation
   position: `KL(p_native || p_mapped)` (paper §3.2, Eq. 3.3). The published objective
   contains no answer cross-entropy, cache-MSE term, temperature, or loss scaling term.
   Stage 2 starts from Stage 1 and uses AdamW for 5,000 steps, effective batch eight,
   cosine schedule with 5% warmup, zero weight decay, gradient clipping at 1.0, and
   validation-KL learning-rate selection on 64 held-out conversations (Appendix E).

The training stream is Nemotron-SFT-Instruction-Following-Chat-v2: model-generated
multi-turn SFT dialogues described by the dataset card and reflected in the local corpus
census, rather than records of real human conversations. It mixes 10--10k token prefixes
and concatenated 12--16k token dialogues. It alternates reasoning-on and reasoning-off
formatting. For reasoning-off, the empty reasoning marker ends the *prefix*; for
reasoning-on, the reasoning trace is in the continuation (Appendix C).

### Published pair evidence and limits

The paper evaluates released Qwen3 0.6B, 1.7B, 4B, and 8B checkpoints, among other
families, including grounded QA and long-context evaluations such as CoQA, RepLiQA,
RULER, LongMemEval, and LongBench-v2 (Appendix E and the evaluation table in Appendix D).
The strongest heterogeneous, independently released small-to-large Qwen example is
**Qwen3-4B -> Qwen3-30B-A3B**, not 8B -> 32B dense. It maps 36 layers with 8 KV heads
(`d=1024`) to 48 layers with 4 KV heads (`d=512`), uses three relative-depth source layers
per target layer, and has 151M translator parameters. With attention-weighted Stage 1,
then 5,000 Stage-2 steps on eight B200s, its held-out KL moved from 0.207 to 0.0634
(Appendix N).

That is evidence that post-hoc frozen-cache transfer can cross released Qwen model sizes,
depths, KV-head counts, and dense-to-MoE architectures. It is **not** evidence that the
unreported Qwen3-8B -> Qwen3-32B dense pair preserves general behavior. The paper also
reports meaningful long-context limitations for heterogeneous transfers. The separate
from-scratch 0.6B/1.7B experiment uses independent initializations but equal cache geometry,
so it is useful causal evidence for post-hoc translatability, not a substitute for an 8B ->
32B result (Appendix V).

## Consequences for the local mapper path

The current training path in `demos/onetriangle-transfer/train_mapper.py` captures a
canonical **document context alone**. It then lets the target process the question and chat
suffix after the transferred cache. The behavioral update teacher-forces synthetic answer
and EOS tokens using answer CE plus native-target KL plus normalized cache MSE. Its ridge
initialization is FP64, and the trainable mapper uses a relative-depth selected source layer
concatenated with source layer 0, a full joint `[K; V]` mapping, and a rank-64 nonlinear
residual.

Some parts already address real cache geometry: the shared helper removes source RoPE and
reapplies target RoPE. This should not be described as KV-Lingo's published *pre-norm*
representation. A captured Qwen cache is post-`k_norm` and post-RoPE; inverse RoPE recovers
**post-`k_norm`** keys. Enabling the helper's `normalize_keys` applies a target normalization
operation to restore the target cache manifold before its RoPE; it does not recover source
pre-`k_norm` inputs or magically make the mapper's inputs pre-norm. It is therefore a
separate, testable representation ablation, not a claim of equivalence to the paper's
pre-norm experiment. KV-Lingo reports that pre-norm (with target key normalization and RoPE
on output) is more robust at long context, whereas post-RoPE is attractive for a different
memory-bound setting (paper §3.1).

The current local capability should be labelled **late-private-query / document-cache
transfer**: the source need not see the later question, but the target must natively process
that question. It is useful for a privacy or late-query flow, but it cannot be presented as
zero-reprefill model switching for one already-complete request.

A different **full-prompt switch** capability would source-prefill rendered context + user
query + assistant header, translate the cache through `n-1`, pass the last header token to
the target, and decode the answer. This is the protocol KV-Lingo actually studies. The two
capabilities have different operational and privacy contracts and should have separate
training and evaluation reports.

## Earlier Qwen -> Phi pure-KL work is a boundary, not a veto

An earlier local plan for natural pure KL used a Qwen -> Phi transfer, 256/512-token
buckets, 64 teacher-forced natural continuation tokens, and 8,192 updates. It is not the
same model family, tokenizer/cache geometry, cache boundary, continuation horizon, or
context-length mixture as the proposed Qwen3-8B -> Qwen3-32B full-prompt experiment.
Accordingly, any disappointing result there is a reason to require controlled baselines and
to avoid asserting that KL alone solves cache transfer. It is not direct evidence that the
KV-Lingo-style intervention will fail for this Qwen pair.

## Pending, falsifiable interventions

These are proposed experiments, not completed changes or quality claims.

1. **Add a full-prompt-switch baseline beside the late-private-query path.** Use real
   `(prefix, continuation)` records, a held-back final prompt/template token, and an
   exact native-cache branch. Report native versus mapped teacher-forced continuation KL
   and separately evaluate full-prompt switch generation. Do not merge its score with the
   document-cache/later-query score.
2. **If that baseline is runnable, test KV-Lingo-shaped training as an isolated ablation.**
   Start with a substantially larger real continuation corpus and an attention-mass-weighted
   least-squares initialization, then use native-target -> mapped-target continuation KL
   alone. Attention mass weights each cache position by target continuation attention;
   KV-Lingo reports a long S->L initialization KL reduction from 1.49 to 0.26 versus
   uniform Frobenius fitting (Appendix O). Compare against the current CE+KL+MSE mapper
   under identical data and boundary before attributing any change to the objective.

Neither intervention removes the need to establish data provenance, tokenizer equality,
context limits, GPU memory/compute budget, reproducible held-out splits, and native/mapped
quality gates. KV-Lingo's large-data training and cross-model results do not make a small
synthetic run, a cache-MSE score, or a ridge reconstruction score a valid proxy for general
real-text behavior.

## Primary source

- [KV-Lingo paper, arXiv v1, 2026](https://arxiv.org/abs/2609.32610): §3.1--3.2;
  Appendix C (training stream), E (protocol), N (Qwen3-4B/30B-A3B), O (attention-weighted
  initialization), and V (independently initialized Qwen-like models).

## Addendum: LongBench-v2 as a context-before-question evaluation (2026-10-04)

[LongBench-v2's official repository](https://github.com/THUDM/LongBench) specifies 503
realistic long-context, multiple-choice tasks across six domains. The dataset schema
separates `context`, `question`, `choice_A` through `choice_D`, and the ground-truth
one-letter `answer`; its current Hugging Face distribution is
[`zai-org/LongBench-v2`](https://huggingface.co/datasets/zai-org/LongBench-v2), 503 rows,
Apache-2.0. The existing frozen local cases record the older pinned dataset revision
`2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9`; preserve that revision, row SHA-256, and
rendered-prompt SHA-256 if they are reused.

The official zero-shot prompt is `context` first, followed by question and four choices;
it asks for `The correct answer is (X)`. The official evaluator extracts that `A`--`D`
letter with regex and scores exact equality with `answer` (official `pred.py` and
`prompts/0shot.txt`). A transfer-specific render can preserve the semantics while
separating the boundary: prefill only the fixed instruction and `<text>context</text>`;
then let the target consume the question, choices, and answer cue before emitting one
letter. This evaluates the late-private-query contract. It is not the official
whole-prompt protocol and must be reported as a derived, immutable rendering rather than
an official leaderboard score.

No truncation is valid for that derived evaluation: admission must require the complete
Qwen3-8B and Qwen3-32B tokenization of the declared prefill plus target suffix and output
budget to fit the runtime cap. Record tokenizer/model revisions, `context` SHA-256,
question/choice SHA-256, token counts of both pieces, and the admission predicate before
running any model. The current cached 60 cases cannot establish raw-dataset eligibility:
their full rendered lengths range from 10,685 to 64,788 target tokens, with only one at
or below 12k and five at or below 16k. Those counts describe the existing frozen subset,
not all 503 official records. Determine raw eligibility only by materializing the pinned
raw data and tokenizing every unmodified context with the pinned Qwen tokenizer; do not
choose cases by native or mapped score.

Qwen's official deployment documentation says Qwen3 was pretrained to 32,768 tokens and
uses a 40,960 default maximum-position configuration; it advises against YaRN when the
average context does not exceed 32,768 tokens. This supports a separately memory-admitted
32k runtime experiment if the engine can prove it fits. It is not official Qwen3-8B versus
32B LongBench-v2 quality evidence; none was found in the official Qwen sources reviewed.

If LongBench-v2 has too few constraint-admitted rows for a stable report, the single
recommended alternate is [RepoQA Search Needle Function](https://github.com/evalplus/repoqa):
real repository code is the prefix; a natural-language description of an undisclosed
function is the later query; the target must emit the function. It has 500 tests across
five languages, ten repositories, and ten needles each. Its official evaluator parses
with tree-sitter and passes only when the generated function is closest to the ground truth
and exceeds its default 0.8 similarity threshold. Use a declared, Qwen-token-length
admission filter without truncation and preserve each upstream repository's license and
commit provenance; the RepoQA harness is Apache-2.0, but that does not replace source-code
corpus licensing.

Primary references: [LongBench-v2 README and schema](https://github.com/THUDM/LongBench),
[official zero-shot template](https://github.com/THUDM/LongBench/blob/main/prompts/0shot.txt),
[official inference/extraction logic](https://github.com/THUDM/LongBench/blob/main/pred.py),
[Qwen3 context guidance](https://github.com/QwenLM/Qwen3/blob/main/docs/source/deployment/vllm.md),
and [RepoQA's official README](https://github.com/evalplus/repoqa).

## Addendum: MuSiQue as the 16K real multi-hop route (2026-10-04)

[MuSiQue](https://github.com/StonyBrookNLP/musique) is the appropriate next hard,
real-text multi-hop QA route if QASPER is retired: its answerable set has 24,814 two-to-four
hop questions and deliberately reduces overlap between train, development, and test at the
single-hop-question, intermediate-answer, and associated-paragraph levels. A question has a
20-paragraph context containing supporting passages and retrieved distractors. The original
release is CC BY 4.0 and provides `MuSiQue-Ans` and `MuSiQue-Full` train, dev, and test
files (release identifier `musique_v1.0.zip`); the data loader also provides IDs of seed
single-hop questions used in dev/test as leakage exclusions.

Use **MuSiQue-Ans train only** for any later behavioral distillation, **dev only** for native
8B-versus-32B headroom and mapper selection, and do not download, inspect, or use the
original test file. The first admission manifest must render every retained example as:
fixed instruction + all 20 paragraphs, followed only after transfer by the question and an
`Answer:` cue. Retain an item only if its complete, unmodified Qwen-rendered prefix, suffix,
and declared output budget fit the 16K runtime cap for both pinned model/tokenizer revisions.
This length-only predicate must be frozen before native or mapped decoding; no passage,
example, or question can be selected by score. It creates a valid late-private-question
protocol, while it is distinct from whole-prompt cache switching.

For primary evaluation, use MuSiQue's official `evaluate_v1.0.py`: each prediction row is
matched in order by `id`; the answer is scored against `answer` plus `answer_aliases`, and
it reports `answer_f1` and `answer_em`. The evaluator also supports evidence and
sufficiency fields, but an answer-only transfer experiment should report answer F1/EM and
clearly state that it does not assess support selection. Preserve the raw ZIP SHA-256,
extracted file SHA-256, upstream repository commit, official evaluator SHA-256, admission
manifest SHA-256, and model/tokenizer revisions. The official LongBench-v1 MuSiQue task is
a useful independent rendering reference (its prompt places passages before `Question:` and
`Answer:` and its metric is normalized token F1), but it is a 200-sample test-only derived
benchmark with average length 11,214 English words; do not treat its test set as training
or assume all rows fit 16K.

No official Qwen3-8B versus Qwen3-32B MuSiQue result was located. A useful-decoder gate is
therefore empirical: run the frozen, constraint-admitted **dev** manifest natively on both
models first, then proceed only if the 32B answer-F1/EM advantage is material under the
same rendering and decoding policy. This is stronger evidence than another retrieval task,
but it is a gate, not a promised headroom claim.

Primary references: [MuSiQue repository/data and licence](https://github.com/StonyBrookNLP/musique),
[official evaluator](https://github.com/StonyBrookNLP/musique/blob/main/evaluate_v1.0.py),
[MuSiQue dataset-construction paper](https://direct.mit.edu/tacl/article/doi/10.1162/tacl_a_00475/110996/MuSiQue-Multihop-Questions-via-Single-hop-Question),
[LongBench task construction and MuSiQue statistics](https://github.com/THUDM/LongBench/blob/main/LongBench/task.md),
[LongBench MuSiQue context-first prompt](https://github.com/THUDM/LongBench/blob/main/LongBench/config/dataset2prompt.json),
and [LongBench normalized QA-F1 code](https://github.com/THUDM/LongBench/blob/main/LongBench/metrics.py).

## Addendum: official MuSiQue train/dev acquisition (2026-10-04)

Official MuSiQue acquisition is now present in `results/onetriangle-qwen-generalization-20261004/data/musique/`, with
`provenance.json` recording source identity and SHA-256 values for every received or
extracted file. The upstream repository was pinned at commit
`922ac98f19a201998dbdae6d7f2887a5258dbdeb`; the official CC-BY-4.0 release path is its
pinned `download_data.sh`, which identifies `musique_v1.0.zip` by Google Drive file ID
`1tGdADlNjWFaHLeZZGShh2IRcpO6Lv24h`. Only `musique_ans_v1.0_train.jsonl` (19,938 rows)
and `musique_ans_v1.0_dev.jsonl` (2,417 rows) were extracted. Their hop distributions are
respectively 14,376/4,387/1,175 and 1,252/760/405 for two/three/four hops.

The archive necessarily includes sealed test bytes. This corrects the earlier prospective
wording that said not to download the original test file: the official archive was
necessarily downloaded, but no test member was opened, decompressed, extracted, parsed, or
used. `provenance.json` records the archive members and this boundary. The pinned official
evaluator and its required metric modules are also local under `official_scorer/`. The
material is ready for a CPU-only deterministic length-admission manifest; it is not a
result and no score-based selection was performed.

## Addendum: KV-Lingo pretrained-translator availability (checked 2026-10-04)

**No downloadable trained KV-Lingo translator checkpoint or official inference repository was
verified.** The primary paper identifies the released language-model inputs as Qwen/Qwen3
checkpoints and describes the dense-to-MoE experiment as Qwen3-4B -> Qwen3-30B-A3B, but it
does not name a translator model ID, weight file, revision, licence, download endpoint, or
source-code repository. Its arXiv HTML has no project, GitHub, or translator-weight link.
Consequently there is no pinned, reusable official 4B->30B-A3B mapper to substitute for a
local trained mapper at this time. This is an evidence-bound availability finding, not a
claim that an unannounced/private artifact cannot exist.

The reported 4B->30B-A3B translator is a paper-trained experimental object: 36 source
layers with eight KV heads (`d=1024`) are mapped to 48 target layers with four KV heads
(`d=512`); each target layer reads three relative-depth source layers through separate
key/value 512-by-3072 maps (151M translator parameters). It is trained on the long natural
instruct mixture, attention-weighted cache fit, then 5,000 native-target-to-mapped-target
continuation-KL steps (Appendix N). This geometry and protocol do not match Qwen3-8B->32B
and cannot be loaded into it.

KV-Lingo's serving contract is a complete rendered prefix: source maps the cache through
prefix token `n-1`, and target consumes held-back final prefix/template token `n` before
continuation. Its instruct stream mixes reasoning-on and reasoning-off full-prefix samples;
it does not establish a stock late-private-query interface in which the source never sees
the later question. The appropriate local late-query mode remains a separate capability
and must be evaluated independently.

Primary reference: [KV-Lingo arXiv v1](https://arxiv.org/html/2609.32610v1), §3.1--3.2,
Appendix C/E/N (released-model list, full-prefix construction, and dense-to-MoE geometry and
training); [arXiv abstract](https://arxiv.org/abs/2609.32610).
