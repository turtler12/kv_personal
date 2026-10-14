# Qwen3 dense cache-transfer ladder: official checkpoint evidence

**Scope note:** this file records checkpoint evidence and a broader proposed
follow-up design. The executed pilot is defined in
[`research/dense_ladder/README.md`](../research/dense_ladder/README.md): 10
adjacent post-trained adapters and 44 directed comparisons including zero-shot
weight substitutions. The 62-adapter and 132-adapter grids below have not been
run. The pilot deliberately uses one common chat wire, including for Base and
Instruct variants; the native-template recommendations below remain separate
follow-up experiments.

Retrieved 2026-10-08 from Qwen's Hugging Face organization and Qwen3
documentation.  Every revision below is a public, ungated BF16
`transformers` checkpoint under Apache-2.0.  The listed commit SHA is the
revision to pin in an experiment manifest; it was obtained from the official
Hugging Face model API, not inferred from a moving branch.

## Recommended canonical ladder: 12 nodes

Use short experiment labels in results and retain the full model ID and SHA in
the manifest.  `B` means an official pretraining-only checkpoint.  `H` means
the April 2025 Qwen3 checkpoint, whose card says "Pretraining &
Post-training" and whose chat template supports selectable thinking.  `I` is
the later official non-thinking 4B variant.

| Label | Official model ID pinned revision | Training role | Layers | Q/KV heads | head dim | RoPE theta | Native context |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| B0.6 | `Qwen/Qwen3-0.6B-Base@da87bfb608c14b7cf20ba1ce41287e8de496c0cd` | pretraining-only | 28 | 16 / 8 | 128 | 1,000,000 | 32,768 |
| B1.7 | `Qwen/Qwen3-1.7B-Base@ea980cb0a6c2ae4b936e82123acc929f1cec04c1` | pretraining-only | 28 | 16 / 8 | 128 | 1,000,000 | 32,768 |
| B4 | `Qwen/Qwen3-4B-Base@906bfd4b4dc7f14ee4320094d8b41684abff8539` | pretraining-only | 36 | 32 / 8 | 128 | 1,000,000 | 32,768 |
| B8 | `Qwen/Qwen3-8B-Base@49e3418fbbbca6ecbdf9608b4d22e5a407081db4` | pretraining-only | 36 | 32 / 8 | 128 | 1,000,000 | 32,768 |
| B14 | `Qwen/Qwen3-14B-Base@0b0bd3732e2c374d483664439ea334928b65f304` | pretraining-only | 40 | 40 / 8 | 128 | 1,000,000 | 32,768 |
| H0.6 | `Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca` | hybrid post-trained | 28 | 16 / 8 | 128 | 1,000,000 | 40,960 config limit |
| H1.7 | `Qwen/Qwen3-1.7B@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` | hybrid post-trained | 28 | 16 / 8 | 128 | 1,000,000 | 40,960 config limit |
| H4 | `Qwen/Qwen3-4B@1cfa9a7208912126459214e8b04321603b3df60c` | hybrid post-trained | 36 | 32 / 8 | 128 | 1,000,000 | 40,960 config limit |
| H8 | `Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218` | hybrid post-trained | 36 | 32 / 8 | 128 | 1,000,000 | 40,960 config limit |
| H14 | `Qwen/Qwen3-14B@40c069824f4251a91eefaf281ebe4c544efd3e18` | hybrid post-trained | 40 | 40 / 8 | 128 | 1,000,000 | 40,960 config limit |
| H32 | `Qwen/Qwen3-32B@9216db5781bf21249d130ec9da846c4624c16137` | hybrid post-trained | 64 | 64 / 8 | 128 | 1,000,000 | 40,960 config limit |
| I4 | `Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554` | official non-thinking 4B variant | 36 | 32 / 8 | 128 | 5,000,000 | 262,144 |

All twelve use the Qwen2 tokenizer class and a 151,936-token vocabulary.
The first eleven have the same per-KV-head width (128) and eight KV heads;
only layer count and model width vary.  Thus the existing layer mapping and
KV projection adapter can cover every recommended edge.  I4 retains the same
KV geometry, but changes RoPE theta and chat-template semantics, so it must
use its own target RoPE angles and its own prompt-builder branch.

There is **no public official `Qwen/Qwen3-32B-Base` node** as of retrieval.
The official H32 model tree lists downstream adapters/finetunes but no base
model, while the 0.6B through 14B hybrid cards explicitly identify their
corresponding `-Base` model.  Do not invent a B32 label or describe H32 as a
post-training derivative of an unpublished base checkpoint.

## Optional thirteenth node: a clean reasoning specialization

`T4 = Qwen/Qwen3-4B-Thinking-2507@768f209d9ea81521153ed38c47d515654e938aea`
has the same 36 layers, 32/8 GQA, 128-dimensional KV heads, 5,000,000 RoPE
theta, and 262,144 native context as I4.  Qwen documents it as a
thinking-only checkpoint whose default template inserts `<think>`.  Keep it
out of the first 12-node matrix: it needs sampled decoding and a larger
generation budget for a fair accuracy baseline.  Add the two directed I4 ↔
T4 edges after the non-thinking matrix is stable.

The official 2507 cards call I4 an updated Qwen3-4B non-thinking mode and T4
an update that continued scaling Qwen3-4B thinking capability.  They do not
provide a pinned HF `base_model` provenance field.  Treat them as official
post-training *variants*, not as an asserted literal fine-tune of the exact
H4 revision.

## Matrix design for downstream accuracy

Do not collapse base, hybrid, and 2507 results into one score.  The useful
first publication matrix contains three labeled blocks:

1. **H scaling matrix:** all 30 directed off-diagonal transfers among H0.6,
   H1.7, H4, H8, H14, and H32.  This is the requested smaller-to-larger
   routing ladder and should be the principal heatmap.
2. **B scaling matrix:** all 20 directed off-diagonal transfers among B0.6,
   B1.7, B4, B8, and B14.  It isolates scale transfer before alignment.
3. **Post-training-shift matrix:** Bx ↔ Hx for x in {0.6, 1.7, 4, 8, 14}
   (10 directed same-size edges), plus H4 ↔ I4 (2 directed edges).  This
   measures checkpoint-specialization transfer with the architecture held
   fixed.

For each edge, report receiver-native accuracy, source-mapped receiver
accuracy, the delta in percentage points, answer-validity rate, and source
prefill/receiver-decode latency.  Plot a separate source-by-receiver heatmap
for accuracy and for `mapped - native`; do not fill an untrained edge with
zero.  Use the same receiver benchmark rows, answer extraction, decoding
budget, and position range for the native and mapped arms.  The full 12-node
all-pairs expansion is 132 directed adapters; the staged design above is 62
adapters and identifies whether that larger sweep is justified.

## Prompt/template constraints

* B checkpoints are pretraining-only.  For downstream multiple-choice or
  short-answer accuracy, use a fixed plain completion prompt, not their
  bundled chat template, and report this as a base-model evaluation.
* H checkpoints are already post-trained hybrid models, not "base" models.
  They default to thinking; Qwen says `enable_thinking=False` strictly turns
  that off.  For deterministic translation comparisons use this non-thinking
  path for both native and mapped H arms.
* I4 supports only non-thinking mode.  Qwen explicitly says
  `enable_thinking=False` is neither needed nor supported for the 2507
  Instruct models.  Its chat template also omits the `<think>` generation
  prefix.
* T4 supports only thinking mode and its template supplies `<think>`.
  Qwen recommends sampled decoding rather than greedy decoding in thinking
  mode; this is why it belongs in its own benchmark block.

## Primary sources

* [Qwen3 0.6B hybrid model card](https://huggingface.co/Qwen/Qwen3-0.6B) —
  describes the checkpoint as pretraining plus post-training, identifies the
  corresponding base model, and documents thinking/non-thinking behavior.
* [Qwen3 4B Base model card](https://huggingface.co/Qwen/Qwen3-4B-Base) —
  identifies Base as pretraining-only and gives the 36-layer, 32-Q/8-KV
  architecture.  The other five Base IDs above are the same official family.
* [Qwen3 32B hybrid model card](https://huggingface.co/Qwen/Qwen3-32B) —
  documents the 64-layer, 64-Q/8-KV 32.8B model and its hybrid training
  stage; its model tree has no published base parent.
* [Qwen3 4B Instruct-2507 model card](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
  and [Thinking-2507 model card](https://huggingface.co/Qwen/Qwen3-4B-Thinking-2507)
  — document their separate only-non-thinking and only-thinking contracts.
* [Qwen3 official quickstart](https://github.com/QwenLM/Qwen3/blob/main/docs/source/getting_started/quickstart.md)
  — states that 2507 Instruct is non-thinking only, while original Qwen3
  models are hybrid.
* Pinned architecture/configuration metadata:
  [B0.6 config](https://huggingface.co/Qwen/Qwen3-0.6B-Base/blob/da87bfb608c14b7cf20ba1ce41287e8de496c0cd/config.json),
  [B1.7 config](https://huggingface.co/Qwen/Qwen3-1.7B-Base/blob/ea980cb0a6c2ae4b936e82123acc929f1cec04c1/config.json),
  [B4 config](https://huggingface.co/Qwen/Qwen3-4B-Base/blob/906bfd4b4dc7f14ee4320094d8b41684abff8539/config.json),
  [B8 config](https://huggingface.co/Qwen/Qwen3-8B-Base/blob/49e3418fbbbca6ecbdf9608b4d22e5a407081db4/config.json),
  [B14 config](https://huggingface.co/Qwen/Qwen3-14B-Base/blob/0b0bd3732e2c374d483664439ea334928b65f304/config.json),
  [H0.6 config](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/config.json),
  [H1.7 config](https://huggingface.co/Qwen/Qwen3-1.7B/blob/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e/config.json),
  [H4 config](https://huggingface.co/Qwen/Qwen3-4B/blob/1cfa9a7208912126459214e8b04321603b3df60c/config.json),
  [H8 config](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/config.json),
  [H14 config](https://huggingface.co/Qwen/Qwen3-14B/blob/40c069824f4251a91eefaf281ebe4c544efd3e18/config.json),
  [H32 config](https://huggingface.co/Qwen/Qwen3-32B/blob/9216db5781bf21249d130ec9da846c4624c16137/config.json),
  [I4 config](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/blob/cdbee75f17c01a7cc42f958dc650907174af0554/config.json),
  and [T4 config](https://huggingface.co/Qwen/Qwen3-4B-Thinking-2507/blob/768f209d9ea81521153ed38c47d515654e938aea/config.json).
