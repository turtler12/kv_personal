# Frozen 1,300-question evaluation

The current primary mapper is **Mini6 + native Small17 auxiliary + mixed affine maps + a fixed 1,024-token document tail**. There is no learned selector. Small executes its first 17 blocks over **every prefix position**, supplies exact early states and global banks, and subsequently reads the native opening, fixed tail and question. This extra native computation must be included in any serving-speed comparison.

The primary recipe was nominated before its official answers were opened. Its recipe digest is `1b1dee999d78886322f922344b1de3ebb23c6eecbbdcfe8284f1a2bc7d59c10f`. The Mini6 base index is `c41860a92a571b4dcffd4287c43deb87065ee6ac2b449532c34efde3b1b8a575`; the mixed auxiliary index is `b8e25533631b5b41a79de6ef971a8388f51acd5c532a6c220b4854838f5bf5c9`. Maps use BF16 with 8,192-row base batches and 512-row auxiliary batches.

## What is evaluated

Every question has the same original token IDs and answer budget for native Mini, native Small and transfer. Generated answers use seed 42 and temperature zero. The fixed tail is capped at half the document, following the existing registered policy. Original answer budgets are never shortened to make a run finish faster.

| Benchmark | Questions | Repository scoring | Answer budget |
|---|---:|---|---:|
| ARC-Challenge | 100 | Parsed answer letter | 2,048 |
| HellaSwag | 100 | Frozen mean option-token NLL | Every registered option token |
| PIQA | 100 | Frozen mean option-token NLL | Every registered option token |
| ZebraLogic | 100 | Parsed answer letter in the registered task | 4,096 |
| QuALITY | 100 | Parsed answer letter | 2,048 |
| ContractNLI | 100 | Frozen mean option-token NLL | Every registered option token |
| BAMBOO PaperQA | 100 | Frozen mean option-token NLL; 84 original + 16 4K rows | Every registered option token |
| RULER | 100 | Repository RULER scorer, including partial credit | 2,048 |
| MRCR | 100 | Repository MRCR scorer | 2,048 |
| LoCoMo | 100 | Repository QA scorer; 10 conversation clusters | 2,048 |
| LongBench v2 | 100 | Parsed answer letter | 2,048 |
| MATH-500 | 100 | Pinned math-verify harness | 4,096 |
| DevEval | 100 | Pinned executable pass@1 harness | 2,048 |

The historical 11-task sample uses selection seed 20261209 and is explicitly an exposed regression panel. New MATH-500 and DevEval samples use seed 20261210; historically exposed Math rows are excluded. Exact dataset revisions, sample IDs, prompts, scorer source hashes and generation settings live in the frozen suite files, not an approximate benchmark-name lookup. The suite membership SHA is `415c17fb88350988f70b6c0f4bbb50e5bb44198e2b5766684cef88951aa72caf`.

## What the development screen showed

The selected configuration scored 0.875 on **four** development questions, compared with 0.75 for both native models. Original affine tail64, mixed affine tail64 and mixed attention tail64 scored 0.0625, 0.375 and 0.625 respectively. This tiny selection sample does **not** establish near-native retention. It contains two QuALITY and two RULER questions outside the official 1,300. Native controls used batch8 and new transfer answers used batch4; that batching difference is preserved in the evidence.

See the [complete development comparison](figures/official-development-screen.html), including all four transfer variants, two native controls, answer lengths and capped responses. Generic training has documented MIT-license boilerplate overlap with one DevEval input; zero literal overlap is not claimed. No official answer is used for fitting.

## Evidence and publication

- [Current official three-arm graph](figures/official-hillclimb-current.html): only completed, scored, archived questions. Missing tasks remain pending rather than receiving zero scores.
- [Previous mapper's 1,100-question baseline](figures/official-hillclimb.html): a separate mapper population.
- Local frozen suite: `/Users/medha/Desktop/yc/inkling-results/2026-12-10/hillclimb-official/suite/`.
- Current paired ledger: `/Users/medha/Desktop/yc/inkling-results/2026-12-10/hillclimb-official/candidates/aux17-mixed-tail1024/paired.jsonl`.
- Development questions, contexts and six actual answer paths: `/Users/medha/Desktop/yc/inkling-results/2026-12-10/hillclimb-official/devscreen-final/paired-development.jsonl`.
- Cloudflare root: `r2:onetriangle-research/inkling-2/mini-to-small/hillclimb-official-20261210/`.

Each published official record pins the original input hash, model revisions, mapper and composition digests, raw and parsed outputs, generated token IDs, scorer result and all eight receiver-load receipts. Forced-choice scoring verifies the receiver restore before every scored option token. Interesting flags include native-correct/transfer-wrong disagreements, caps and unusually long transferred answers. Publication requires the chunk's successful Cloudflare read-back receipt; the local publisher separately uploads and reads back the merged answers and figures.

Quality execution uses full Mini captures while selecting exactly the trained first six states. Its disk staging and batch8 execution are **not serving-latency measurements**. A faster deployed path must independently establish state/output equivalence or be identified as a different numerical configuration, then report complete TTFT against the fastest measured native control. No projected latency or development-score extrapolation is substituted for measured evidence.

## Durable execution

Inkling owns six tasks/600 questions; DeepSeek owns the complementary seven tasks/700 questions, after generating the missing Math/Dev native controls. The dispatcher checks a config-bound host lease before every GPU phase, keeps successful phase markers, and preserves failures. Bounded experimental windows occur only between completed phases; no in-flight answer batch is interrupted.

Implementation: `scripts/inkling_official_dispatch.py`, `scripts/inkling_fixed_tail_chart.py`, `scripts/inkling_official_collect.py`, and `scripts/inkling_official_publish.py`. The collector rejects mixed checkpoint identities, modified prompts/budgets, missing state restores and incomplete chunks. Figures report paired document-bootstrap uncertainty and explicit denominators. Subsequent fitting and checkpoint selection remain separate from the official test answers.
