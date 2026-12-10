# Optional fixed-block RULER100 screen

This is an **evaluation-only**, conditional follow-up. The primary 1,300 answers,
compact QuALITY100 and reserved long-context timings retain priority. Preparing
caches does not authorize a GPU job or establish an answer-quality/speed result.

## Frozen inputs and mode selection

Reuse the original 100 RULER questions, exact input IDs, native 12-token opening,
fixed capped 1,024-token document tail, natural answer prompts and 2,048-token
output budgets. Compare actual saved native Mini48 and native Small answers.
Never fit weights, calibrate a policy, or select a mode from these official rows.

Choose only `half` or `quarter` from the independent 12-item development panel.
Among modes with valid measured speed evidence, prefer higher development mean;
if neither has timing evidence, choose higher development mean as **quality-only,
speed pending**. Break exact quality ties in favor of quarter. Publish the actual
64K speed and whether it reaches 3×; missing or sub-3× evidence is not rounded
into success. All-native blocks are a diagnostic, not a Mini-transfer result.
Any GPU mapping recipe must pass its own strict final-state bit comparison or
receive separate generated-answer evidence; it cannot inherit CPU mapper scores.

## CPU preparation

`inkling_fixed_blocks_official_prepare.py` consumes retained evaluation-only
captures at `/home/ubuntu/inkling-official-20261210/evaluation-only-retained`.
All 100 RULER records contain native Mini envelopes, paired full-position
embeddings and the native Small opening. Full 48-state snapshots are retained;
the frozen fitted depth-six mapper consumes only its declared six source visits.
There is no extra Mini prefill and no feature substitution.

The preparer checks exact membership and budgets, hashes every retained input,
uses the existing CPU BF16 mapper with 8,192-row matrix batches, and reloads all
eight written target ranks through the normal validation path. Every completed
question has an atomic mapping receipt. Resumption validates completed questions;
an interrupted rank publication is preserved under its original name and a retry
uses a fresh artifact name. A separate 13-batch manifest groups eight questions
at a time (the final batch contains four). Original global positions are retained.

Observed inventory: 871,740 total prefix tokens, range 1,405–16,559; approximately
54.6 GB of Mini files and 18 TB free host disk. Initial budget estimate is
10–20 minutes on 16 CPU cores and 45–60 GB of new base caches. Native block
captures plus final merged caches may add 50–100 GB. These are estimates until
the smoke/full preparation receipts replace them.

## Conditional GPU execution

Only after a coordinated lease and a frozen development-based nomination:

1. Load Small once. For each resumable batch, capture only the right-aligned
   1,024-token blocks required by the selected mode, their fixed preceding
   128-token overlap, and the final block for native local/convolution history.
2. Use the unchanged fixed-block merge function: native block global rows occupy
   their original context positions; Mini-mapped rows fill every unselected
   position. Native terminal local and short-convolution states replace mapped
   equivalents. Repeated opening/position effects remain part of this recipe.
3. Decode every original full-budget prompt, retain raw token IDs/text, score with
   the canonical RULER scorer, and verify all eight physical load receipts.
4. Join native Mini, native Small and transfer by original prompt hash. Archive
   scores, raw answers, caps, attribution, mode, source/checkpoint/runtime hashes
   and receipts to R2 with download verification. Preserve partial counts on a
   deadline; do not silently replace or reduce difficult items.

A preliminary GPU budget is 25–40 minutes, dominated by the 100 full-budget
answers, plus roughly 2–5 minutes for block captures. This execution is not yet
scheduled. The prepared CPU caches are not a latency measurement.

## Measured smoke and safe pruning

The actual first RULER input exposed CPU overhead: full 288-map preparation took
87.58 seconds at 16 threads, versus 32.04 seconds at one thread. All 2,304 target
state tensors were **bitwise identical** across thread counts (int16 comparison,
including signed zero). The new global-only path keeps exactly the 16 surviving
global K/V maps and their unchanged 8,192-row arithmetic. Its one-thread smoke
took 13.92 seconds including source validation and rank serialization. All 128
global rank tensors match the full mapper bitwise on that actual input.

The remaining 2,176 rank/state tensors are correctly shaped zero scratch buffers,
not translated context. Every receipt marks `native_terminal_required` and
`preterminal_not_decodable`; this path publishes `global-base-complete.json`,
**not** the normal decode-ready completion marker. Native final-block capture
must overwrite all 40 local K/V and all 48×4 short-convolution groups before
any answer decoding. The eventual assembled cache still needs its own full-state
parity/physical-load gate. The smoke proves exact surviving global predictions,
not complete serving equivalence or answer quality.

For the 100-item run, four independent one-thread workers use CPU cores 92–95.
Eight threads were slower (35.29 seconds on the same smoke), so concurrency is
across disjoint questions. Each shard validates its fixed modulo-four membership;
the join requires all 100 original IDs, identical recipes and eight valid rank
files per item. Joined files are hardlinks rather than redundant cache copies.
The final host root is
`/home/ubuntu/quality-hillclimb-20261210/fixed-block-ruler100-prepared`.
Its `global-base-complete.json` and subsequent `ARCHIVE_VERIFIED` are the CPU and
read-back-backup milestones. Neither authorizes decoding before native completion.

## Completed CPU result

All 100 caches joined successfully at **15:15:37 UTC**, 1,498.32 seconds after the
four-worker supervisor started. All 800 target rank files were rehashed. Total
cache size is **47,626,049,120 bytes**. The joined mapping SHA256 is
`0899d0ee5215dfbbf610e7c896dc9108c9cb4894682f6f7b13c96a3a5ee0b886`.
A second, disjoint 14,499-token development input also passed **128/128 exact
int16 global-tensor comparisons**, using matrix batches of 8,192 and 6,295 rows.
Together the actual short/long checks cover both full and remainder row shapes.

The optional promotion reference is frozen from the previous best actual paired
12-question result, `small11-native-query-k-refit-v`: scores
`[0,0,1,0,0,0,1,0,0.5,1,1,1]`, exactly `5.5/12`.
The nominated half/quarter route must strictly exceed that reconstructed mean on
the same 12 prompts and budgets and pass the complete-state overwrite gate.
Passing permits consideration for a separate official QA slot only; the
near-native-quality and 3× speed goals are unchanged.

The RULER100 work plan covers 979,296 original input tokens. Half requires 469
native block calls (526,936 block tokens including overlap/repeated opening),
while quarter requires 243 calls (277,155 tokens). Both retain 107,556 original
native suffix tokens. These are planned native work counts, not measured latency.

Cloudflare prefix:
`r2:onetriangle-research/inkling-2/mini-to-small/quality-hillclimb-20261210/fixed-block-ruler100-prepared`.
`ARCHIVE_VERIFIED` is written only after download verification of the full output
and frozen runtime. The independent four-smoke proof was already read-back
verified (97 files, zero differences) at 15:00:31 UTC. GPU native-block assembly,
complete-state gating and all 100 generated answers remain pending.
