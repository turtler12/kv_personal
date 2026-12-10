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
- Complete native control ledger: `/Users/medha/Desktop/yc/inkling-results/2026-12-10/hillclimb-official/frozen/native-controls/paired.jsonl` (1,300 questions, 2,600 answers; Cloudflare read-back verified). Its `summary.json` reports all 13 benchmark scores independently of transfer completion. The paired SHA is `89b483d5b8272260e28f52c531f28e32aa122e1b3f49f5bd0d0d5b9548176268`.
- Development questions, contexts and six actual answer paths: `/Users/medha/Desktop/yc/inkling-results/2026-12-10/hillclimb-official/devscreen-final/paired-development.jsonl`.
- Cloudflare root: `r2:onetriangle-research/inkling-2/mini-to-small/hillclimb-official-20261210/`.

Each published official record pins the original input hash, model revisions, mapper and composition digests, raw and parsed outputs, generated token IDs, scorer result and all eight receiver-load receipts. Forced-choice scoring verifies the receiver restore before every scored option token. Interesting flags include native-correct/transfer-wrong disagreements, caps and unusually long transferred answers. Publication requires the chunk's successful Cloudflare read-back receipt; the local publisher separately uploads and reads back the merged answers and figures.

Quality execution uses full Mini captures while selecting exactly the trained first six states. Its disk staging and batch8 execution are **not serving-latency measurements**. A faster deployed path must independently establish state/output equivalence or be identified as a different numerical configuration, then report complete TTFT against the fastest measured native control. No projected latency or development-score extrapolation is substituted for measured evidence.

## Durable execution

The final task allocation is **Inkling 700 / DeepSeek 600**. MATH-500 runs on Inkling; DevEval runs on DeepSeek after its reserved long-context and genuine-Mini timing windows. The earlier ungranted joint Math/Dev assignment was superseded before either task started. A frozen 1,300-UID ownership manifest and config-bound release receipts prevent duplicate execution. No question or generation group changes hosts mid-run. All missing Math/Dev native controls finished and were independently scored before their transfer evaluation. MATH-500 scored 0.95 for both native models; DevEval scored 0.33 for Mini and 0.61 for Small. These are native controls, not transfer results.

The dispatcher checks a config-bound host lease before every GPU phase, keeps successful phase markers, and preserves failures. Bounded experimental windows occur only between completed phases; no in-flight answer batch is interrupted. After LongBench 100, Inkling's next 500 use seven larger disk-staging chunks; DeepSeek's original 700-task preparation used nine before its untouched final Math/Dev tasks were assigned separately. Original question order, native batch groups, answer budgets, mapper identity and GPU runtime are byte-checked against the original preparation. Only disk staging and the declared whole-task ownership change.

Implementation: `scripts/inkling_official_dispatch.py`, `scripts/inkling_fixed_tail_chart.py`, `scripts/inkling_official_collect.py`, and `scripts/inkling_official_publish.py`. The collector rejects mixed checkpoint identities, modified prompts/budgets, missing state restores and incomplete chunks. Figures report paired document-bootstrap uncertainty and explicit denominators. Subsequent fitting and checkpoint selection remain separate from the official test answers.

Some LoCoMo and QuALITY questions share an identical document prefix. The original artifact naming scheme collided on those questions. `inkling_official_uid_dispatch.py` now invokes a separately hashed file-identity wrapper for the map phase: it includes the question UID in the output artifact name, while calling the unchanged frozen numerical mapper with each question's own auxiliary receipt. Original base files/configuration hashes remain preserved. The wrapper source, base-source hash and execution command are archived, and the collector validates them. This is a persistence fix, not a new learned mapper or a changed inference policy. A real pair of distinct LoCoMo questions with the same prefix produced byte-identical tensors in all 2,304 target state groups across eight ranks; this check alone does not authorize arbitrary cache reuse or establish answer quality.

The remaining 60 LoCoMo questions reuse already-computed **native Mini prefix captures** only after checking exact original prefix IDs, model identity, state layout, all eight rank-file hashes and the embedding hash. The immutable files are hard-linked into their later staging chunks, and the original capture runner independently validates them again. Auxiliary capture and question-specific mapping remain separate. This saves evaluation preparation; cold-request serving timing never credits a preexisting cache.

Both hosts have a durable **17:44 UTC GPU cutoff**. `scripts/inkling_official_cutoff.py` binds its manifest to the machine, frozen run configuration, exact owned container labels and pinned image. It rechecks each container immediately before stopping only matching GPU containers. CPU scorers, archives, finished/partial answers and unrelated services remain available. The guard writes and reads back a terminal inventory; unfinished questions stay explicitly unfinished. Experimental controllers have the same deadline and their own scoped guards.

After the verified cutoff, `scripts/inkling_official_terminal_archive.py` separately snapshots and reads back recorded plans, raw answers, mapping/load receipts and statuses, including an unfinished chunk. It excludes tensor scratch files and never promotes an incomplete chunk into the scored population. The main figure continues to require complete scoring and archive verification.

## Preparing a second candidate

The frozen primary still caps its native tail at half the document. A separately proposed **uncapped** final 1,024-token policy would route 565 short questions entirely through native Small and genuinely translate 735. Of the latter, 688 retain the primary's prefix boundary; 47 need fresh captures. Preserve original mixed DevEval batches: its 53 native-only rows must be decoded alongside its 47 transferred rows. With the other native controls reused, this requires 788 fresh receiver evaluations. Report native-only and genuinely transferred quality separately.

Evaluation-only retention is capped at 240 GiB per host, in addition to the existing 16 GiB allowance. Its manifests prohibit training, calibration and development selection; consumers rehash the genuine retained tensors. No terminal local or convolution state is sliced to pretend it came from another prefix. A proposed compact-grid family needs fresh compact native Small states for all 735 transferred rows; full-prefix captures cannot replace them.

`scripts/inkling_official_receiver_queue.py` prepares bounded target queues and reuses one Small engine across unchanged generation groups and choice jobs. It validates recipe identity, original inputs and budgets, rank bytes, host lease and completed answers. Explicit native-only requests have no cache injection. The compact V-only QuALITY100 run completed through this executor with all receiver loads verified. Its two-item development batch1/batch2 check preserved one continuation exactly and changed the other; output equivalence across batch sizes is **not** claimed. See the [separate compact protocol and result](COMPACT_OFFICIAL_PROTOCOL.md). The primary's frozen runtime is unchanged.
