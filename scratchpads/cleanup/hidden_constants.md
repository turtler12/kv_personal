# Hidden result-defining constants (merged sweep, 2026-10-19)

Why this file exists: settings like "self-study document chunks are at most 7,500 tokens"
(`generic_data.CONTEXT_TOKENS`, `~/kvt_ref/kvt/generic_data.py:102`) quietly decide which data
is used and what the results are, yet no config shows them. This file lists every such setting
found by five read-only sweeps (data, stage 1, stage 2, evals, scoring/plots), with duplicates merged.

Paths. "Old" = `~/kvt_ref/kvt/<file>` unless the path starts with `tools/` (= `~/kvt_ref/tools/`).
"New" = `/home/xiaoqingsun004/kv_cache/<path>`. Abbreviations: `SCH` = `kvt/config/schema.py`,
`cfg/` = `configs/`, `SCHEMAS` = `scratchpads/cleanup/SCHEMAS.md`.

New status:
- **EXPL**: set in a config/preset (and hashed where it matters).
- **PART**: partly explicit, or only in a docstring/comment.
- **HID**: a code constant or code rule. It is not in any config or key.
- **CONTRA**: the new docstring/config says something different from what the old code did.
- **PROV**: baked into pinned data at build time and not recorded in the pin.
- **NUM**: changes numerics only.
- **DROP**: old path that was not ported (listed so the drop itself is on record).

Proposed homes:
- `Kind.field` = a new field on that config kind. It is required (no default), it is hashed
  into the relevant key, and every preset writes it out.
- `MF(x)` = a new `provenance` block in that pin's `MANIFEST.json`:
  - `MF(pool)` = `data/generic-mix-v1`
  - `MF(ss)` = `data/generic-selfstudy-v1`
  - `MF(task:b)` = `taskdata/<b>-v1`
  - `MF(evalraw:b)` = the `eval-raw` pin for bench b
  - `MF(keyfacts)` = `qmsum-keyfacts`
  - `MF(policy)` = the legacy policy answer pin
  - `MF(migr)` = the legacy map/score migration manifest
- `PT` = the new `configs/prompts/generic-selfstudy-v1.toml` that DECISIONS #16 requires (it does not exist yet).
- `BENCH` = the new `configs/evals/benches.toml`, hashed into `bench_version`.
- `SCORER` = the new `configs/scorers.toml`, hashed into the scorer version and the score header.
- "doc" = a true constant or definition. Document it only.

Caveat: these are not checked yet, because the code is still a stub:
- `kvt/data/{sources,corpora,prompts,examples,tokcache}.py`
- `kvt/fit.py`
- `kvt/methods/attn_calib.py`
- `kvt/controls/finetune.py`

For those rows the status says what the schema allows. Whether the setting stays hidden
depends on how the stub gets written.

---

## 1. Master table (deduplicated, grouped by area)

### 1A. Stage-1 doc selection (runtime)

| ID | Constant | Old file:line | Value | Affects | New status | Proposed home |
|---|---|---|---|---|---|---|
| A1 | Selection namespace | calibration.py:41, ~392 | `"qwen3-kv-transfer-v1"` | Hash order of every doc, so which docs are train / select / extra | HID (DocSetConfig has no field) | `DocSetConfig.namespace` |
| A2 | Selection-key formula | data.py:87-101 | sha256(ns \0 dataset \0 split \0 row \0 id \0 sha256(text.strip())) | Doc order | HID (stub) | doc; record `dataset_name="kvt-domain/generic-mix-v1"`, `split="train"` in MF(pool) |
| A3 | Pool `row` in the key | generic_data.py:777-786 | row = file slot 0..239 | Doc order | HID; SCHEMAS:309 pool row `{id,text,family,n_tokens}` drops `row` | add `row` to the pool row schema |
| A4 | Text normalisation | data.py:140-141; tokcache.py:63 | `text.strip()`; skip non-str / empty text | Hash, so order; token ids | HID (stub) | doc (or `DocSetConfig.text_norm="strip"`) |
| A5 | add_special_tokens | data.py:225-241; calibration.py:197 | False | Token ids | HID | doc (seq_prefix carries special starts) |
| A6 | Truncation direction | calibration.py:202 | head, `ids[:L]` | Which tokens are fit | PART (SCH:385 docstring) | `DocSetConfig.truncate="head"` |
| A7 | **Double eligibility for pools** | domain.py:202; calibration.py:151; data.py:241 | stored **Qwen3-1.7B** `n_tokens >= L` AND own-tokenizer length >= L | GLM / Mistral / ERNIE doc sets are also filtered by the Qwen count. Contradicts DECISIONS #20. Explains context_len 31488 / 31500 | HID | `DocSetConfig.eligibility = "pin_count_and_own" \| "own"` |
| A8 | Pool candidate margin | calibration.py:151 | `min(2*requested, n_elig)` | Whether selection fails, not the order | HID | doc, or raise with an explanation |
| A9 | Oversample factor (FineWeb path) | calibration.py:133-134 | 8, or 8·(L/1024)² | Failure only | HID | doc |
| A10 | Pool scan window | calibration.py:142-143 | `pool[:scan_limit]`; configs set 160000 | Inert for 240 rows | EXPL but misleading (cfg/methods/kvlingo.toml:26) | keep; add a comment "inert for generic-mix-v1" |
| A11 | Eligibility vs seq_prefix | calibration.py:205-209, 249 | `start + doc[:L-len(start)]`; eligibility counted at L content tokens | Mistral / GLM content is one token shorter | PART (`ModelSpec.seq_prefix` EXPL; the threshold rule is not) | doc in DocSetConfig ("L content tokens before prefix") |
| A12 | generic-mix prefix and family mix | generic_data.py:57-62, 798 | first 232 / 240 rows; 40 per family in train, 7/7/6/6/6 in select (holds only under A1's namespace) | Train / select family mix | PART (comment, kvlingo.toml:21) | MF(pool) `key_stratified=true, namespace=...`; warn that `families={}` depends on it |
| A13 | Stage-1 tokenizer and seq_prefix | learn.py:264,505,738; glm5_map.py:951 | the **source** model's tokenizer; the same ids go to both models | Which tokens and docs are used | HID / not specified (`DocSource.select(cfg, tok, seq_prefix_ids)`, kvt/data/base.py:97; caller fit.py is a stub) | PairConfig rule: "stage-1 uses source tokenizer + seq_prefix; refuse unless both sides' tokenizer@rev and prefix ids match"; record `docs.tokenizer` in the stats record |
| A14 | Sample positions | calibration.py:401,423; glm5_map.py:337 | 0, stride, 2·stride...; **position 0 always sampled** (first token or `<s>` / `[gMASK]` sink row) | Rows of the uncentered Gram | stride EXPL; pos-0 HID (kvt/stats/capture.py:34; kvt/models/base.py:282) | `DocSetConfig.sample_offset=0`, `DocSetConfig.include_prefix_tokens: bool` |
| A15 | Held-out NRMSE stride | learn.py:278 | stride 1 | NRMSE, intercept-auto, select_k | HID (kvt/methods/nrmse.py:62-63; select_k.py:129) | `DocSetConfig.select_stride=1` |
| A16 | Row weighting | suffstats.py | weight 1 per kept position (long docs count more) | Effective doc mix | HID (stats/moments.py) | doc |
| A17 | chat_wrap / dedupe | calibration.py:42-46, 212-218 | False | Doc framing | DROP (inert) | record in the dropped list |
| A18 | draw_len | calibration.py:131; distill.py:99; attn_calib.py:60 | 0 | Eligibility = max(L, draw_len) | DROP | re-add `DocSetConfig/CorpusData.draw_len` only if a "-t" contrast comes back |

### 1B. Corpus-mode stage-2 docs (CorpusData)

| ID | Constant | Old file:line | Value | Affects | New status | Proposed home |
|---|---|---|---|---|---|---|
| B1 | doc_overlap="exclude" identity | calibration.py:291 (IDENTITY_TOKENS) | first **256 tokens** equal means the same doc | Which docs are excluded | CONTRA: base.py:103 says "stage-1 doc ids" (inert today, presets use "allow") | `CorpusData.identity = "doc_id" \| "prefix256"` |
| B2 | Held-out first | distill.py:1319-1322 (`heldout_first=True`) | held-out = first docs in key order | Train / held-out split | PART (docstring) | `CorpusData.heldout = "first"` |
| B3 | Stage-2 corpus source | distill.py:1318-1319 | FineWeb pinned unless pool / eval-matched | Stage-2 docs | EXPL (`CorpusData.source/name`) | ok |
| B4 | **heterofold.toml stage-2 size** | cfg/methods/heterofold.toml:44-52 | 1280+100 docs × 1024 tok from generic-mix-v1 (**240 rows**) | The old code raises. A new implementation could only meet it with an undeclared chunking rule | Not runnable as written | `CorpusData.chunking = {window:int, stride:int}` or a different source; decide before implementing |
| B5 | Null-map pairing | distill.py:352-356 | doc i paired with (i+1) mod n, within train and within held-out | Control data | HID | doc in `CorpusData.pair_shuffle` |

### 1C. G1 generic pool build (PROV, goes to MF(pool); shared with MF(ss) where marked)

| ID | Constant | Old file:line | Value | Affects | New status | Proposed home |
|---|---|---|---|---|---|---|
| C1 | DOC_TOKENS + joiner | generic_data.py:100, 675-705 | join units with `"\n\n"` until >= 32,768 tokens | Doc length and boundaries | PROV (SCHEMAS:310 has only n_tokens) | MF(pool) `doc_tokens=32768, joiner="\n\n"` |
| C2 | Count tokenizer | generic_data.py:780; domain.py:395 | Qwen3-1.7B (model_id@rev) | n_tokens, packing, A7 | PROV | MF(pool) `count_tokenizer="Qwen/Qwen3-1.7B@<rev>"` |
| C3 | MAX_CHARS cut | domain.py:74, 240-244; generic_data.py:699 | 196,608 chars, cut at the last space (if past half), only if still >= 32,768 tok | Doc tail | PROV | MF(pool) `max_chars=196608` |
| C4 | DOCS_PER_FAMILY / FAMILIES | generic_data.py:96, 101 | 48 × (code, dialogue, web, puzzle, chat) | Composition | PROV | MF(pool) |
| C5 | Family interleave | generic_data.py:724-731 | row i = FAMILIES[i%5] | Family order, so the A12 mix | PROV | MF(pool) |
| C6 | grind_id nonce stratification | generic_data.py:708-721 | id `<fam>-<j>~<nonce>`: key i falls in range i/240 | Key order = file order | PROV | MF(pool) `namespace`, `n_slots=240` |
| C7 | Side split (pool+ss) | generic_data.py:217-221 | sha256("generic-v1","side",group)%10: 0 pool, 1 selfstudy, 2-9 stream | Which units can enter at all | PROV | MF(pool), MF(ss) `side_split` |
| C8 | Unit order (pool+ss) | generic_data.py:342-343, 418 | sha256(SALT,"order",uid); code = repo hash, then path | Which units fill the quotas | PROV | MF(pool), MF(ss) |
| C9 | SALT / VERSION | generic_data.py:94-95 | "generic-v1" / "v1" | All hashes above | PROV | MF(pool), MF(ss) |
| C10 | **Web candidate cap** (pool+ss) | generic_data.py:115 | first **3,000** hash-ordered FineWeb-long docs (other families: all) | Web drawn from a small window (a scan window used as a limit) | PROV | MF(pool), MF(ss) `candidates.web=3000` |
| C11 | BASE_EXCLUDE web (pool+ss) | generic_data.py:105, 351-381 | first 232 FineWeb-long docs >= 32,768 tok (1.7B, A1 namespace) excluded | Web units | PROV | MF(pool), MF(ss) |
| C12 | Web source pin | generic_data.py:160-161 | rows250k-2250k, sha a3eac51c... | Web text | PROV | MF(pool) `sources.web` |
| C13 | Code pins / shards | generic_data.py:137-139 | github-code-clean@c48d40f9, **shards 0-3** (docstring says 0+1) | Code units | PROV, and the docstring is wrong | MF(pool) `sources.code.files` (record all 4) |
| C14 | Code file filter | generic_data.py:404-415, 108 | Python; licence in PERMISSIVE (7); repo basename not a DevEval name; non-empty | Code units | PROV | MF(pool) |
| C15 | Code unit text | generic_data.py:416-417 | `"# file: repo/path\n" + code.rstrip() + "\n"` | Code text | PROV | MF(pool) |
| C16 | Meeting grouping | generic_data.py:425-436 | meeting_id minus last `_x` if >= 2 underscores; non-empty `source`; joined `"\n\n"` | Dialogue units | PROV | MF(pool) |
| C17 | OpenThoughts filter | generic_data.py:117-150, 452-458 | shards **0,1,11** (docstring says 0+11); math/biology/physics/chemistry/puzzle; "Problem: ...\n\nSolution: ..." | Puzzle units | PROV, and the docstring is wrong | MF(pool) |
| C18 | K&K / FLD | generic_data.py:144-147, 460-480 | K&K train people3-8; FLD train; proofs[0]; label | Puzzle units | PROV | MF(pool) |
| C19 | GRID regex exclusion (pool+ss) | generic_data.py:109, 482 | zebra / einstein / houses numbered / logic grid (matched on full text) | Puzzle units | PROV | MF(pool), MF(ss) |
| C20 | Puzzle rotation | generic_data.py:110, 742-751 | ot, kk, fld round robin; a dry source is skipped | Puzzle mix | PROV | MF(pool) |
| C21 | AM chat draw (pool+ss) | generic_data.py:106-107, 487-533 | seed **1**, 6,000 rows, math/code/science, minus seed-0 AM_S0 | Chat units | PROV | MF(pool), MF(ss) `sources.chat` |
| C22 | AM file-weight probe | reasoning_corpus.py:196, 463-470 | 64 rows per file, giving file weights | Which AM rows are drawn | PROV | MF `probe=64` |
| C23 | AM row-at-offset | reasoning_corpus.py:420-440 | random byte offset, then the next whole row (length-biased) | AM sampling distribution | PROV | MF (doc) |
| C24 | AM render rules | reasoning_corpus.py:288-306 | multi-turn prefix; earlier assistant turns = final answers; rows lacking think / answer dropped | Chat text | PROV | MF |
| C25 | Decontam STRICT (pool+ss) | generic_data.py:112, 569-574 | ZebraLogic: any shared 13-gram drops the unit | Units | PROV | MF `decontam.strict` |
| C26 | Decontam REFINED (pool+ss) | domain.py:376-380; generic_data.py:577-608 | BENCH_COMMON 3, POOL_COMMON 10, DROP_FRAC 0.03, DROP_COUNT 100, COPY_FRAC 0.3 | Units dropped | PROV | MF `decontam.refined` |
| C27 | Decontam bench sets | generic_data.py:113, 283-327 | deveval (longest ctx + questions per file), qmsum all splits, longqa = RC.DECONTAM minus zebralogic | Units dropped | PROV | MF |
| C28 | 13-gram rule (pool) | domain.py:75, 249-258 | NFKC, lowercase, `[^\W_]+`, blake2b-8 | Contamination test | PROV | MF `ngram=13, words="nfkc-alnum"` |
| C29 | 13-gram rule (AM corpora) | reasoning_corpus.py:195, 309-330 | `\w+` lowercase, **no NFKC**, FNV-poly; tag dc2 | A second contamination rule | PROV | provenance of the AM corpora; doc that two rules exist |

### 1D. Self-study prompt set build (PROV, goes to MF(ss); rules also mirrored in PT)

| ID | Constant | Old file:line | Value | Affects | New status | Proposed home |
|---|---|---|---|---|---|---|
| D1 | **CONTEXT_TOKENS** | generic_data.py:102 | **7,500** | Code / dialogue / web contexts truncated to it. Chat prompts over 7,500 are **skipped** (whole prefix). Puzzle has no cap | PROV / HID | MF(ss) + PT `context_cap=7500` |
| D2 | Chunking tokenizers | generic_data.py:965 | **Qwen3-8B** for head_tokens / MIN_CONTEXT / MAX_PROMPT; **1.7B** for the code-repo sums | Exact cut points. DECISIONS:221 wrongly says 1.7B | PROV | MF(ss)/PT `count_tokenizer={cut:"Qwen/Qwen3-8B@rev", pack:"Qwen/Qwen3-1.7B@rev"}` |
| D3 | head_tokens cut rule | generic_data.py:822-836 | decode the first N; cut at the last `"\n"` (else `". "`) if in the second half; shrink 5% until <= N | Context ends | PROV | PT `cut_rule="line_then_sentence_v1"` |
| D4 | MAX_PROMPT | generic_data.py:103, 882 | 8,192 (header + context + instruction); over it, the row is skipped | Which rows | PROV | MF(ss)/PT `max_prompt=8192` |
| D5 | MIN_CONTEXT | generic_data.py:104, 878 | code 512, dialogue 1024, web 1024, puzzle 1, chat 1 (8B count) | Short units skipped | PROV | PT `min_context={...}` |
| D6 | Code repo packing | generic_data.py:893-903 | whole files while the 1.7B sum (no joiners) <= 7,500; first file always taken; one row per repo | Code contexts | PROV | PT |
| D7 | Dialogue chunking | generic_data.py:905-927 | up to **8** chunk rounds; segments added while the 8B sum <= 7,500, then head_tokens | Dialogue contexts | PROV | PT `dialogue_max_chunks=8` |
| D8 | Web / puzzle / chat context | generic_data.py:928-950 | web = doc head; puzzle = problem only; chat = AM prefix as-is, no instruction | Contexts | PROV | PT |
| D9 | Instruction TEMPLATES | generic_data.py:165-189 | 5/4/4/1/1 per family | Prompt text, so B's answers | PROV (DECISIONS #16 planned, no file) | PT `[templates.<family>]` |
| D10 | Template assignment | generic_data.py:839-840 | sha256(SALT,"template",row_id) % n | Template per row | PROV | PT `template_rule` |
| D11 | Speaker / topic fill | generic_data.py:843-854, 871-872 | most common "Speaker N:"; topic = first reference >= 4 words, first 14 words, lowercase first letter; missing → template 0 | Prompt text | PROV | PT `fill_rules` |
| D12 | "complete" cut | generic_data.py:873-876 | keep the first 50-80% (hash) of **all** context lines (docstring says "last file") | Code contexts | PROV, and the docstring is wrong | PT `complete_cut=[0.5,0.8]` |
| D13 | Prompt assembly | generic_data.py:857-860; glm5_map.py:597 | `HEAD + context.rstrip() + "\n\n" + instruction` (no `\n\n` if the instruction is empty), one encode | Prompt ids | PROV | PT `assemble` + chat-format doc |
| D14 | Per-family thinking | generic_data.py:61, 97 | ON puzzle / chat; OFF code / dialogue / web | Answer sampling, supervised turn | PART (row field `thinking`) | PT `[thinking]` |
| D15 | Rows / held-out / interleave | generic_data.py:956-972 | 1,380 = 276/family, pattern order; first 100 = 20/family held out | Train / held-out | n_train / n_heldout EXPL (kvlingo.toml:33-34); interleave PROV | MF(ss) |
| D16 | Prompt-set sha | reasoning_corpus.py:66-117 | v1 41ee9cde... | Identity | EXPL (header `prompt_sha`) | MF(ss) |
| D17 | Row schema loses fields | SCHEMAS:310-311 | drops `template`, `source`, `parts`, `prefix_tokens` | E2 needs prefix_tokens; no-K&K needs source | lossy | keep these fields in rows |
| D18 | Variants (think / nokk / logic / logic75 / fresh / text) | generic_data.py:152-158, 1031-1373 | all-think; K&K removed; LOGIC_PATTERN; i%4==3; fresh K&K 6-8 × 16 + 48 FLD; TEXT_CONT_CAP 4096, TEXT_MIN_FOLLOW 512 | Those arms' data | PROV (only v1 planned) | MF per variant pin, if kept |
| D19 | 4k stream | generic_data.py:117-121, 1393-1500 | 4096+64 windows, 18M tok/stratum, 1.7B, `\n\n` | Scaling stream | DROP | MF(stream) if revived |

### 1E. Self-study at fit time

| ID | Constant | Old file:line | Value | Affects | New status | Proposed home |
|---|---|---|---|---|---|---|
| E1 | Prompt cap derivation | reasoning_corpus.py:650 | context_len − cont.length (9216 − 1024 = 8192) | Prompt cap | PART (SCH:508) | `SelfStudyData.prompt_cap=8192`, checked against the derivation |
| E2 | **Over-cap behaviour** | reasoning_corpus.py:141-142 (Qwen: **raise**); :148-177 (non-Qwen: **keep**) | error / keep | Which rows (GLM / Mistral / ERNIE) | **CONTRA**: SCH:508 says "skipped" | `SelfStudyData.over_cap = "error" \| "keep" \| "skip"` |
| E3 | Cap counting tokenizer | reasoning_corpus.py:141 vs 150-162 | stored Qwen3 `prefix_tokens` (Qwen); own tokens (non-Qwen, report only) | Cap meaning | HID | `SelfStudyData.cap_count = "stored_qwen" \| "own"` |
| E4 | Prefix / tail encoded separately | reasoning_corpus.py:677-679 | `encode(prefix) + encode(TAIL)` | Boundary token ids | HID (examples.py stub) | chat-format doc (DECISIONS #17) |
| E5 | Chat markup | reasoning_corpus.py:61-63 | HEAD, TAIL, NO_THINK (Qwen3) | Prompt / tail ids | moving to ChatFormat | `ModelSpec.chat` |
| E6 | Held-out = first rows | reasoning_corpus.py:183, 680 | first n_heldout rows, then train | Split | PART (SCH:507) | `SelfStudyData.heldout="first"` |
| E7 | Non-Qwen re-wrap | reasoning_corpus.py:150-175 | `rewrap_qwen_prompt`, BOS check | Non-Qwen prompts | HID | ChatFormat doc |
| E8 | Stored turn truncated to cont.length | glm5_map.py:582-583 | count logged | Supervised span | PART | record the truncation count in the run record |
| E9 | AM / longalign corpus filters | reasoning_corpus.py:226, 514, 627-650 | seed 0 (never passed), min_response, min_total | AM_S0 rows | DROP | MF: AM_S0 = resp1024, pre8192, s0, dc2 |

### 1F. Task corpora and task split files

| ID | Constant | Old file:line | Value | Affects | New status | Proposed home |
|---|---|---|---|---|---|---|
| F1 | **Task doc text** | taskdata.py:86-89 | `"<\|im_start\|>user\n" + context.strip() + "\n\n"` (Qwen chat header inside a "raw" stage-1 doc) | Stage-1 task ids; non-Qwen pairs get Qwen markup | HID | `DocSetConfig.task_doc_format = "qwen_chat_head" \| "raw"` |
| F2 | Task doc order + cap | task_corpus.py:56-68; taskdata.py:522 | doc_id-sorted; **stop** at the first doc that would exceed token_cap; refuse docs > context_len; val uncapped | Which task docs | PART (token_cap EXPL, SCH:387-388; stop rule docstring) | doc in DocSetConfig |
| F3 | Count tokenizer (task) | taskdata.py:465 | Qwen3-1.7B | Length filter | PART (`filter_tokenizer` evals only, cfg/evals/_defaults.toml:11) | MF(task:b) `count_tokenizer` |
| F4 | MAX_DOC_TOKENS | taskdata.py:73, 243, 272, ~286, 354; gen_deveval.py:86 | 32,768; qmsum / deveval / math500 / bcb **28,000** | Docs dropped | PROV | MF(task:b) `max_doc_tokens` |
| F5 | Val split | taskdata.py:72, 372-388 | 10%, min 4, max 100, by doc, seed-0 shuffle, skip overflow docs | Train / val | PROV | MF(task:b) |
| F6 | Item order + TRAIN_CAP | taskdata.py:70-71, 391-394, 503 | `Random(0)` shuffle of id-sorted items; first **1,280** train | Which items are traced / trained | PART: n_train EXPL; `TASK_TRAIN_CAP` is a **new code constant** (kvt/evals/benches/core.py:87) | `TraceData.train_cap=1280` + MF(task:b) `seed=0` |
| F7 | Dedupe | taskdata.py:423-432 | one item per (doc, question); first id wins | Items | PROV | MF(task:b) |
| F8 | Eval-overlap keys | taskdata.py:81, 92-104 | strip 6 headers; whitespace-free lowercase full text + 2,000-char prefix | Docs dropped | PROV | MF(task:b) |
| F9 | Per-bench source filters | taskdata.py:144 (QuALITY `_MAX_ARTICLE_CHARS`), ~160 (ContractNLI), 200 (LongBench2 <= 327,680 chars); LongHealth patient split | — | Docs dropped | PROV | MF(task:b) |
| F10 | DevEval stage-1 docs | gen_deveval.py:629-650 | per file the longest training context (ties by hash); split by repo | Stage-1 task docs | PROV | MF(task:deveval) |
| F11 | MATH task split | gen_math500.py:20-28, 66-70 | drop boxless solutions; drop eval overlap; dedup; val 100 stratified subject × level; <= 28k | Training data | PROV | MF(task:math500) |
| F12 | Oracle evalctx | taskdata.py:303-304 | ORACLE_VAL / ORACLE_N | Diagnostic data | HID | drop, or MF |

### 1G. Stage-1 fitting (ridge / KVLingo base / Recolor / select_k)

| ID | Constant | Old file:line | Value | Affects | New status | Proposed home |
|---|---|---|---|---|---|---|
| G1 | **λ added to the summed Gram** | ridge.py:188, 254; glm5_map.py:262 | effective strength λ/N (N ≈ 409,600 → λ=0.01 ≈ OLS) | Regularization. It silently changes with n_train / context_len / stride | value EXPL (`lam`), scaling HID (methods/ridge.py:44-50) | `{Topk,Reldepth,Rwridge}RidgeConfig.lam_scale = "sum" \| "per_sample"` |
| G2 | Probe λ scaling | layer_selection.py:270; learn.py:34 | 1e-6 on sums | Layer scores | value EXPL (`score_lam`), scaling HID | same field as G1 |
| G3 | No standardization | learn.py:168 | False | λ acts on raw scale | HID (schema.py:37 dropped field) | doc in ridge docstrings |
| G4 | Intercept column penalized | glm5_map.py:226-234, 261 | λ also on the ones column | Index-slot intercept | PART (docstring, methods/ridge.py:125-130) | doc |
| G5 | Centering | ridge.py:113; distill.py:50 | topk True / KVLingo False | Map form | EXPL (`center`) | ok |
| G6 | Reldepth solve dtype | distill.py:494 | float32 | Weights | HID (`SOLVE_DTYPE`, methods/reldepth_ridge.py:21); EXPL for topk/recolor/rwridge | `ReldepthRidgeConfig.solve_dtype` |
| G7 | Solve fallbacks | ridge.py:97-102, 256-265 | Cholesky → LU; fp64 re-solve if fp32 is non-finite | Degenerate cases | NUM (methods/ridge.py:36-59) | record `solve_fallbacks` in the stage-1 record |
| G8 | **GQA RoPE-strip precision** | calibration.py:422 (`strip_keys(key.float())`, then round) | fp32 strip, then bf16 | K features of every Qwen / Mistral / ERNIE fit | **CHANGED, HID**: new strips in bf16 (gqa.py:468; rope.py:125). MOMENTS_SCHEME unchanged, and migrated moments may be extended | strip in fp32 again, or bump MOMENTS_SCHEME + refuse to extend; provenance `strip_dtype` |
| G9 | Feature rounding before fp64 sums | calibration.py:422; glm5_map.py:141,150 | bf16 | Features | EXPL as tag `stream-bf16round-fp64-v1` (stats/base.py:22) | ok |
| G10 | Layer score definition | layer_selection.py:79-92, 255-290 | same-head single-source ridge R², plain mean over dims and heads; SST=0 → 1 if SSE=0 else 0; tag `r2-float-sst-v2` | Which layers | HID (methods/ridge.py:134-178); no version tag recorded | record `layer_scorer` in the topk / rwridge record |
| G11 | K/V score weighting | layer_selection.py | (key_r2 + value_r2)/2 | Layers | HID (methods/ridge.py:240) | `TopkRidgeConfig.score_slots=["k","v"]` |
| G12 | **Unscorable slots silently skipped** | learn.py:299 (old refused) | — | Layer choice on ERNIE / MLA | **NEW HID skip** (methods/ridge.py:226-232) | same field as G11; refuse if a listed slot cannot be scored |
| G13 | One layer set for K and V; top-k tie → lower layer | mapper.py:610-630; layer_selection.py:354 | shared; lower | Layers | PART (docstring, methods/ridge.py:83) | doc |
| G14 | **Relative-depth tie-break** | layer_selection.py:331-339, 354 | ties → lower layer, so even ν gives a **lopsided band** (ν=8, c=10 → layers 6-13) | Every KVLingo band | HID (methods/ridge.py:72) | `ReldepthRidgeConfig.tie_break="lower"` |
| G15 | Relative-depth center | layer_selection.py:331 | c(t) = t(S−1)/(T−1); 0 when T=1 | Bands | PART (docstring) | doc |
| G16 | HeteroFold π(t) rounding | mapper.py:685-688 | Python `round` (half to even); clip + dedupe, so edges get 2 layers | Recolor sources | PART (methods/recolor.py:31-32) | `RecolorConfig.align_round="half_even"` |
| G17 | Recolor radius / jitter / solve dtype | learn.py:746; mapper.py:672-697 | 4 / 1e-6 / fp32 | Recolor | EXPL (old basecache key omitted jitter) | MF(migr) jitter=1e-6 |
| G18 | Recolor floor / covariance | moment_match.py:96-122 | floor = jitter·(mean diag + jitter); population cov /N; needs p >= d | Recolor weights | HID (methods/recolor.py:45-72) | doc |
| G19 | k grid | learn.py:35 | (1,2,4) | Candidates | EXPL (`k_candidates`) | ok |
| G20 | **k selection metric** | select_k.py:274-288 | NLL of **one token per select doc** (decode L−2 on mapped [0,L−2), score L−1); 32 docs = 32 tokens | Chosen k | HID (new select_k.py:34, 124-144; only the `SELECTION_RULE` string is recorded) | `TopkRidgeConfig.k_rule="boundary_nll_v1"` (also Rwridge) |
| G21 | **k decision / ties** | select_k.py:318 | exact min, **no margin**; then −cosine; then **wall-clock ms** (not repeatable); then k | Chosen k | HID (new select_k.py:56) | `k_margin: float`; `k_tiebreak=["neg_cosine","map_ms","k"]` (the ms step is in the CLAUDE.md §1.3 canonical rule but cannot be repeated; dropping it is a USER DECISION) |
| G22 | Invalid candidate | select_k.py:286 | any non-finite doc NLL invalidates it | Chosen k | HID (:145) | doc |
| G23 | Select map dtype / RoPE | select_k.py:276-279 | bf16; receiver RoPE re-applied at 0..L−3 | Chosen k (numerics) | HID (:139) | tie to `EvalSpec.map_dtype` or record `select_map_dtype` |
| G24 | Cosine tie-break definition | select_k.py:292-294 | o_proj inputs at the last position, equal layer weights | Tie-break | HID (:153-156) | doc |
| G25 | select_k at fixed λ (migrated) | select_k.py:109 | `_LAMBDA, _STANDARDIZE = 0.01, False` | Migrated selections | removed | MF(migr) |
| G26 | NRMSE definition | learn.py:158; glm5_map.py:321-322 | sqrt(Σerr²/Σref²), pooled by energy; clamps 1e-12 / 1e-30 | Diagnostic + G28 | HID (methods/nrmse.py:49-50) | doc |
| G27 | NRMSE apply dtype | mapper.py:1273-1300 (Qwen bf16); glm5_map.py:307 (fp32) | bf16 / fp32 | NRMSE values | NUM, new always fp32 (nrmse.py:38) | MF(migr) `nrmse_apply_dtype` |
| G28 | Intercept "auto" | glm5_map.py:984 | keep only if held-out NRMSE strictly lower | GLM map form | EXPL (glm pair toml:28; reldepth_ridge.py:67) | ok |
| G29 | Slot routing / GLM slot contents | glm5_map.py:4-12, 155-213 | K←K, V/latent←latent, index←both; rope key stripped with the source θ; indexer keys on 21 layers | Features | adapter code (kvt/models/base.py:331-336) | doc |
| G30 | rwridge weight rules | rwridge.py:94, 166-178 | normalized over all samples together; docs < min_gap → 0 → clip 0.1; head weights shared K/V; scale = module scaling else d^-0.5 | Weighted fit | HID (methods/rwridge.py ~40-50) | doc; also check the shortest real doc > min_gap |
| G31 | rwridge params | rwridge.py:40-46 | 0.5, 0.1, 10, 1024, 64, 4 | Weights | EXPL (`RwridgeConfig`) | ok |
| G32 | KVLingo corpus gate / base-cache tags | learn.py:462; basecache.py:23 | FineWeb / evalmatched / task only; `relative-depth-v3`, `recolor-radius4-v3`, `glm5-mla-v1` | Migrated identity | removed | MF(migr) |
| G33 | `KVT_STAGE1_MOMENTS` env | learn.py:56-71 | fp64 moments vs fp32 full fit | Numerics | removed | MF(migr) `stage1_stats` |

### 1H. Stage-2 KL distill (training loop)

The old DistillConfig defaults (distill.py:44-219) are already written out in `cfg/methods/kvlingo*.toml`. That covers nu, rank, init_std, alpha, adapter, steps, lr, wd, warmup_frac, schedule, stopping, patience, grad_clip, eff_batch, docs, context_len, cont.length, teacher_topk, eval_every, train_means, loss weights, doc_overlap, prefix_mix, pair_shuffle, continuation, divergence, smoke preset. They are listed here once as EXPL. The fields nobody uses (key_renorm, teacher, adapter_skip, cw_eps, anchor_alpha, decoder_lora_rank, split_at_context, freeze_map, trace_target, trace_loss, chat_layout, min_response, max_train_docs) are DROP. Record them in the schema's DROPPED list.

| ID | Constant | Old file:line | Value | Affects | New status | Proposed home |
|---|---|---|---|---|---|---|
| H1 | **Supervised-row convention** | distill.py:1188-1194, 1221-1225 | row j = logits at cont[j] predicting cont[j+1]. cont[0] is NOT supervised. The row after the last token (after the stop token in natural mode) IS | WHAT is supervised | code matches (kvt/train/batching.py:50-58, 84-110); **CONTRA** docstrings kvt/train/base.py:24-25, kvt/data/base.py:57-58 | `ContinuationConfig.rows="cont_tokens"`; fix both docstrings |
| H2 | Self-study span includes the tail | distill.py:1393, 1426 | cont = tail ids + turn; tail rows count in the mean | Loss weighting | PART (docstring) | `ContinuationConfig.supervise_tail: bool` |
| H3 | Loss reduction | distill.py:1796, 1804; reason_distill.py:105 | per-example mean over rows, then mean over examples | Result | PART (kvt/train/losses.py:1-7) | `LossConfig.reduce="example_mean"` |
| H4 | Example order | distill.py:1795 | `(step*eff_batch + j) % n_train`, no shuffle | Batches | PART (kvt/train/loop.py:93-95) | `OptimConfig.order="cyclic"` |
| H5 | Step-0 base is a candidate; ties → earliest | distill.py:1757, 1768 | strict `<` | Selected checkpoint | PART (loop.py:55-62) | doc |
| H6 | **Warmup rounding** | distill.py:539 | `max(1, int(frac*steps))`: floor, >= 1 even when frac=0 | lr | HID (loop.py:84) | `OptimConfig.warmup_steps: int` (replaces warmup_frac) |
| H7 | Final-step check | distill.py:1808 | extra held-out check at `steps` | Selection | PART (loop.py:199) | doc in StopConfig |
| H8 | AdamW betas / eps | distill.py:1661 | 0.9 / 0.999 / 1e-8 | Result | HID (loop.py:161) | `OptimConfig.betas`, `OptimConfig.eps` |
| H9 | Seed placement / init draw order | learn.py:199-208; distill.py:643-667 | reseeded before init; per layer key A then value A on the global RNG | Init | EXPL seed (kl_distill.py:115); order PART (maps/trainable.py:18-20) | doc |
| H10 | **Held-out selection path** | distill.py:1697 vs task_stage2.py:196-214 | fp32 training path (selfstudy / corpus) vs bf16 eval bridge (traces) | Which checkpoint wins | HID (kl_distill.py:122-131, `isinstance(TraceData)`) | `StopConfig.select_path = "train_fp32" \| "eval_dtype"` |
| H11 | Which slots train | glm5_map.py:43 | GQA k,v; GLM rope_k + latent, NOT index | Trainables | HID (`slot.trainable`) | `AdapterConfig.slots` |
| H12 | Loss epsilons | distill.py:403, 606, 618 | 1e-9, 1e-6, 1e-12 | Loss | named constants (losses.py:33-35) | doc |
| H13 | Per-layer loss layers | distill.py:566 | every Nth (`(i+1)%N==0`) + last | Objective | PART (batching.py:73-75) | doc |
| H14 | Finalize timing | distill.py:1831-1838 | only at a held-out check | Stop step | CHANGED (loop.py:211-216 after any step) | doc; stop_reason recorded |

### 1I. Policy answer sets (stage-2 targets)

| ID | Constant | Old file:line | Value | Affects | New status | Proposed home |
|---|---|---|---|---|---|---|
| I1 | Sampling think / nothink | reason.py:61-62 | 0.6/0.95/20; 0.7/0.8/20 | Answer tokens | EXPL (`answers_sampling`) | ok |
| I2 | Cap, thinking groups, stop ids, tails | distill.py:1376-2031; reasoning_corpus.py:62-63 | cont_len − len(tail); per-row flag; Qwen `<\|im_end\|>`... | Answers | EXPL (header) | ok |
| I3 | **Per-row seed index** | distill.py:2030 (`str(i)`, i = position in [train, heldout]) | held-out row j gets n_train+j | Answer tokens depend on n_train / n_heldout | PROV: `index_map.json` + header `index_rule`, **not hashed into answers_key** (kvt/gen/answers.py:118-120) | hash `index_rule` into answers_key |
| I4 | Seed base / provider seed | distill.py:1996; | `item_seed(0,str(idx),"")`; provider `% (2**31−1)` | Answers | EXPL header `seed_rule` | ok |
| I5 | Loops kept | distill.py:2136 (`stop_loops=False`) | loops run to the cap | Answer content | PART (answers.py:12) | header `loops="keep"` |
| I6 | OpenRouter re-ask (answers) | — / or_native.py:341-367 | +64 tokens, 3 rounds, else the row fails | Which rows exist | HID (answers.py:51-52, 268-277) | header `reask={extra:64, rounds:3}` |
| I7 | Legacy policy answers | or_native.py:341-367, 496 | 1,380 rows; cont 1024 (cap 1022); think on, effort high; z-ai + sail-research; short turns re-asked at cap+64 | Stage-2 data | PROV | MF(policy) |
| I8 | Corpus policy sampling | distill.py:1430-1434 | fixed length, no stop, seed 0 | — | DROP | — |

### 1J. Task traces (stage-2 supervised data for task maps)

| ID | Constant | Old file:line | Value | Affects | New status | Proposed home |
|---|---|---|---|---|---|---|
| J1 | Trace budget / sampling / seed | task_stage2.py:48, 94-103; taskdata.py:562-568 | max_new 1088 (1024+64), alloc 4096, seed 0 | Traces | EXPL (cfg/evals/traces.toml:17) | ok |
| J2 | **Looped traces dropped** | task_stage2.py:140-142; reason.py:225 | loop detector (L1) | WHICH items train | HID (kvt/evals/traces.py:348-372; examples.py docstring) | `TraceData.drop_looped=true` (hashed into inputs_key) |
| J3 | Empty dropped / out-of-budget kept | task_stage2.py:145-149 | — | Which items | HID | `TraceData.drop_empty=true`, `TraceData.keep_out_of_budget=true` |
| J4 | **Stop-token asymmetry** | task_stage2.py:113-124, 143 | thinking-off: trailing `<\|im_end\|>` / `<\|endoftext\|>` stripped; thinking-on: kept | WHAT is supervised | HID; new trace rows keep the stop id (SCHEMAS:117) | `TraceData.strip_stop: bool` per bench |
| J5 | Retokenisation | task_stage2.py:144 | text re-encoded, not gen_ids | Token ids | PROV | MF(migr) `trace_ids="retokenized"` |
| J6 | Trace loss rows | task_stage2.py:62-63 | `slice(q_len−1, q_len−1+t_len)` | Supervised rows | PART (ifc_D-stage2.md) | `Example.loss_rows` (typed) |
| J7 | Item order / count | task_stage2.py:167-168 | task split order, cycled; must equal n | Order | EXPL n; order PROV | MF(task:b) |
| J8 | Legacy CLI filters | reason_distill.py:288-459; reason_sft.py:445-510 | <32-token traces dropped, cosine default, copy items... | — | DROP | — |

### 1K. attn_calib (HeteroFold stage 2)

| ID | Constant | Old file:line | Value | Affects | New status | Proposed home |
|---|---|---|---|---|---|---|
| K1 | rank / lr / wd / epochs / clip / tail_window / init_std / loss weights / value_eps / es_continuation / es_eval_every / cal_* | attn_calib.py:41-72 | 16, 3e-4, 1e-4, 4, 1.0, 64, 0.02, 1, 1, 1e-6, 128, 80, 50/25 | Result | EXPL (heterofold.toml [stage2]) | ok |
| K2 | **Tail clamp** | attn_calib.py:673 | `min(tail_window, seq−1)`, silent | Query positions | HID (stub) | refuse instead of clamping |
| K3 | Doc order | attn_calib.py:899-900 | same 0..n−1 every epoch | Result | HID | `OptimConfig.order="cyclic"` |
| K4 | Warmup rounding | attn_calib.py:897; task_stage2.py:401 | `max(1,int(frac·n·epochs))` if frac>0 else 0 (differs from H6) | lr | HID | `OptimConfig.warmup_steps` |
| K5 | **Selection metric depends on stop.rule** | attn_calib.py:426-497, 883-886 | fixed_best = per-layer attention loss; early_stop = whole-map KL through the bf16 bridge | Checkpoint | HID | `StopConfig.select_metric = "layer_attn" \| "e2e_kl"` |
| K6 | KL eps / key-out normalisation | attn_calib.py:189, 218 | 1e-9; divide by d_model, mean over heads | Loss | HID | doc |
| K7 | Init draws | attn_calib.py:809-817 | all B drawn up front, key then value; G=0 | Init | HID | doc |
| K8 | Trace-mode prefix dedupe | task_stage2.py:514-520 | decode model's traces; prefix from the first item per doc_id | Data | HID (stub) | doc |

### 1L. Controls (SFT, LoRA-KL)

| ID | Constant | Old file:line | Value | Affects | New status | Proposed home |
|---|---|---|---|---|---|---|
| L-1 | SFT eff batch | sft_small.py:514 | 8 if n<500 else 16 | Result | EXPL | ok |
| L-2 | SFT warmup rounding | sft_small.py:517 | `max(1, round(0.05·total))` (ROUND) | lr | HID | `SftControl.warmup_steps` |
| L-3 | SFT epoch shuffle | sft_small.py:415-418 | `Random(f"sft1015\|{seed}\|{epoch}")` | Order | HID (salt) | `SftControl.shuffle_salt="sft1015"` |
| L-4 | SFT LoRA init | sft_small.py:393-394 | kaiming-uniform 1/√in, CPU generator | Init | HID | `SftControl.lora_init="kaiming_uniform_cpu"` |
| L-5 | SFT precision / optimizer | sft_small.py:529-531, 616 | fp32 master + bf16 autocast; fused AdamW (0.9,0.999) | Result | HID | `SftControl.precision`, `.betas`, `.eps` |
| L-6 | **SFT loss reduction** | sft_small.py:582-588, 645 | token mean over the batch (CE and KL) | Result; differs from H3 | HID | `SftControl.reduce="token_mean"` |
| L-7 | SFT target construction | sft_small.py:338-354 | gen_ids, else re-encoded text + `<\|im_end\|>` if finished | Supervised tokens | HID | doc per target kind |
| L-8 | Looped targets skipped | sft_small.py:377 | always | Items | HID | `SftControl.drop_looped=true` |
| L-9 | DevEval gold format | sft_small.py:129-135 | fenced, signature + docstring + body | Targets | PROV | MF(gold target set) |
| L-10 | KD teacher logits bf16; chunk rows 4096 | sft_small.py:557, 578-580 | — | NUM | HID | numerics-only |
| L-11 | LoRA-KL warmup | reason_sft.py:195-198 | `max(1,int(frac·steps))` | lr | HID | `LoraKLControl.warmup_steps` |
| L-12 | LoRA-KL val metric | reason_sft.py:301-312 | A + unmerged LoRA, per-item row mean, item mean | Selection | stub | `StopConfig.select_path` |
| L-13 | SFT/LoRA-KL CLI defaults | sft_small.py:822-832; reason_sft.py:56-72 | epochs 3, rank 64, alpha 128, dropout .05, kd 1; LoRA-KL alpha=rank, std .02, all proj | Result | EXPL | ok |

### 1M. Evals: generation, retries, loops (shared by evals, traces, scoring)

| ID | Constant | Old file:line | Value | Affects | New status | Proposed home |
|---|---|---|---|---|---|---|
| M1 | Sampling / seed / context_cap / budgets | reason.py:61-62, 526, 1055; reason_benches.py; gen_*.py | 0.6/0.95/20, 0.7/0.8/20; seed 0; 32768; budget_first / budget_retry | Outputs | EXPL (cfg/evals/*.toml, _defaults.toml:7,9) | ok (one context_cap for every receiver) |
| M2 | **Sampler algorithm** | reason.py:255-275 | top-k → softmax → keep `cumsum−p < top_p` → inverse CDF (clamped to k−1), one fp64 uniform per token | Generated tokens (evals, traces, answers) | HID: engine/base.py:62-75; tag `SAMPLER="continuous-v1"` (base.py:25) written on rows, **not hashed** | `EvalSpec.sampler="continuous-v1"` hashed into protocol(); answers header `sampler` |
| M3 | Per-item seed formula | reason.py:249-252 | sha256(`"{seed}\|{id}\|{salt}"`)[:8] LE >>1 | Sample stream; any change to an id format redraws everything | HID (engine/base.py:28-30) | part of the `sampler` version; doc |
| M4 | Retry salt | reason.py:1019 | `"retry_of_max_new=<budget_first>"` | Retry samples | HID (evals/generate.py:180) | doc (derived) |
| M5 | **Loop detector** | reason.py:225-236, 378, 969 | period 4..256, >= 3 repeats, checked every 256 tokens; stops generation; a looping tail at max_new → looped | Text, outcome, **retry eligibility**, trace / SFT filtering (J2, L-8) | HID (engine/padded.py:61-72, 160; generate.py:104, 152-155, 212); not hashed | `EvalSpec.loop={min_period=4, max_period=256, repeats=3, check_every=256, stop=true}` hashed |
| M6 | Which rows are retried | reason.py:1016 | only out_of_budget; looped / unparseable never | Final accuracy | HID (generate.py:193-195, 270) | `EvalSpec.retry_on=["out_of_budget"]` |
| M7 | Retry merge | reason.py:663-672 | retry replaces the first row only if the first ran out of budget and was not looped; a missing retry scores the stored row (fail) | Final row | HID (generate.py:275-284; analysis/results.py:135-148) | doc + `PlotConfig.require_retry_complete=true` |
| M8 | Correct requires a stop | reason.py:964-967 | `correct = finished and check` | Accuracy | HID (generate.py:217-218) | doc |
| M9 | Looped / out-of-budget = fail without scoring | reason.py:607; gen_bcb.py:438-440 | — | All metrics | CODE-PINNED (scoring/common.py:35-42, 96) | doc with the scorer version |
| M10 | think_closed / think_tokens | reason.py:965-972 | text before the FIRST `</think>` | Diagnostics | HID | doc |
| M11 | OpenRouter seed / sampling | gen/openrouter.py:74, 99 | provider-side | Remote tokens | PART (`served_pin`) | doc: remote runs are not reproducible |

### 1N. Evals: prompts, item selection, parsing

| ID | Constant | Old file:line | Value | Affects | New status | Proposed home |
|---|---|---|---|---|---|---|
| N1 | Chat turn assembly | reason.py:205-220 | `head + context.strip() + "\n\n"` \| `question.strip() + assistant_open`, two pieces | Prompt ids, split point | HID (models/chat.py:200-215) | templates `chat_join="\n\n"` + doc'd strip |
| N2 | Templates (think line, answer cue, letters, options, qonly placeholder, MATH/BCB/DevEval questions) | reason_benches.py; spec.py:210-226 | — | Prompts | EXPL (cfg/evals templates.toml) | ok |
| N3 | Raw-prompt fallback | evaluate_benchmark.py:107-108 | prompt < 2 tokens → prefix `"Question: "` | Prompt ids | HID (evals/protocol.py:280, 375-376) | templates `short_prompt_fallback` |
| N4 | Chat qonly drops context | reason.py:877 | context removed | qonly arm | PART (protocol.py:344-346, 395) | `EvalSpec.qonly_chat="drop"` |
| N5 | QuALITY article cut | quality.py:147 | 100,000 chars, head kept | Context | HID (options.py:79, 222) | BENCH `[quality_d50q10].max_article_chars=100000` |
| N6 | ContractNLI option order | contractnli.py:220 | No / Yes / Not mentioned → A/B/C | Letter bias | HID (options.py:85) | BENCH `options=[...]` |
| N7 | Option text strip | spec.py:224 | long-QA `.strip()`; short QA raw | Prompt | PART (options.py:223-254) | templates `strip_options` |
| N8 | BAMBOO letter prefix strip + row filter | bamboo.py:35, 51-72 | `^\s*[A-D]\s*[.)]\s*`; lenient JSON, exactly 4 options, single A-D → 84 rows / 22 papers | Items | HID (options.py:89-109) | BENCH rule + PROV count |
| N9 | LongHealth prompt split | longhealth.py:136-145 | context = everything before the LAST `"\n\nQuestion: "` | Context vs question | PART | doc |
| N10 | QMSum transcript join | gen_qmsum.py:128-130 | `"speaker: content"` lines | Prompt | HID (generation.py:75) | doc |
| N11 | Selection key / namespace (evals) | data.py; spec.py:132 | same formula as A2; ns `qwen3-kv-transfer-<old>-v1` | Rows and their order | HID (select.py:348-368; options.py:190) | BENCH `namespace` |
| N12 | **d50q10 sampling** | doc_sampled.py:311 | 50 docs × first 10 questions; docs with >= 10 questions, hash order | Items | HID (options.py:220, 228) | BENCH `n_docs=50, questions_per_doc=10` |
| N13 | Whole-doc order | spec.py:285-305 | docs by sha256(ns\0doc), questions by key | Order | HID (select.py:382-386) | doc |
| N14 | **Round-robin chat order** | reason_benches.py:635-651 | interleave by context; only `_think` evals, so `_off` / `_think` screens use **different subsets** | Which first-n / screen items | HID (protocol.py:312-331; `round_robin_chat=True`) | `EvalSpec.order = "round_robin" \| "bench"` |
| N15 | First-n rule | reason.py:756 | `items[:n]` | Items | EXPL (`n`, `screen_n`) | ok |
| N16 | LongHealth patient split | longhealth.py:163-173 | sha256("longhealth-split-v1"\0pid); 8/2/10 | Eval patients | HID (options.py:120-139) | BENCH `split_salt, n_train, n_val, n_test` |
| N17 | **28k caps and length spans** | longbench2.py:276, 303-340; gen_qmsum.py:52, 157-176; taskdata.py:84 | LongBench2: `"Document:\n"+ctx.strip()+"\n\n"` <= 28,000 → 97 items. QMSum: Qwen chat head + transcript <= 28,000 Qwen3-1.7B tokens, asserts 274 / 34 | Items | tokenizer EXPL (`filter_tokenizer`); cap + span HID (options.py:159, 168; generation.py:33-38, 85-90) | BENCH `max_prefill_tokens=28000`, `length_span="raw_context" \| "qwen3_chat_head"` |
| N18 | LongBench2 char pre-skip | longbench2.py:277 | > 224,000 chars treated as too long without tokenizing (unchecked >= 1 tok / 8 chars) | Could drop an item that fits | HID (options.py:160) | remove, or verify once + PROV |
| N19 | QMSum / MATH-500 order + ids | gen_qmsum.py:57, 179; gen_math500.py:66, 168 | sha256("qmsum-v1"\0id), `<meeting>#g<i>`; sha256("math500-v1"\0uid) | Order (pilot = first 50) | HID | BENCH `order_salt` |
| N20 | ZebraLogic eval set | reason_benches.py:114-137 | 12 Medium+Large sizes; one question per puzzle (smallest sha256("zebra"\0id)); order sha256("zebra-items"\0id); 474 items; first 200 | Items | HID (reasoning.py:160-194); n=200 EXPL | BENCH `[zebralogic] sizes, per_puzzle=1, order_salt` |
| N21 | Token-count cache key | longbench2.py:318 | (name, tokenizer digest, item key) | Stale counts if text changes | HID (sources.py:355-369) | also key by text sha |
| N22 | **`final_part`** | reason.py:100-108 | text after the LAST `</think>`; whole text if never closed | Parsed answer | HID (extract.py:184-189). long_on / zebra say `score_after_think=false` but still parse after think and fall back to the thinking text | honor `score_after_think` in-run, or rename the flag |
| N23 | **Letter parser** | reason_benches.py:97-107, 141, 660 | last case-insensitive `Answer:\s*\**\s*\(?([A-J])\b`, else first letter in the last `\boxed{}`; A-J for any option count | Accuracy | HID (extract.py:181, 212-225); not in bench_version | templates `answer_pattern`, `boxed_fallback`, hashed |
| N24 | Option score | evaluate_benchmark.py:383-384 | mean token NLL, argmin (first min); single-token letters restricted to the item | Choice accuracy | HID (choice.py:77, 102) | `EvalSpec.option_score="mean_nll"` |
| N25 | Own-task arm scope / qonly on split=full | arms.py:334-418, 391-392 | task maps only on their bench; no qonly for short QA | Which arms | HID | pair `[evals].own_task_only=true`; doc |
| N26 | **bench_version scope** | — | `"v1"` + templates hash only | Result keys: N5-N8, N12, N16-N20, M5, N23 changes reuse old keys | HID (templates.py:246, 307) | hash BENCH + parser + loop into bench_version |
| N27 | Frozen DevEval eval (build) | gen_deveval.py:84-88, 552-627, 653-680 | gold passes (16 workers, TimeOut re-run 8, with S5/S6); prefill <= 28k (Qwen head, 1.7B); repo order sha256("deveval-v1"); <= 10/repo; first 500; frozen 2026-10-15 | Eval items | PROV (generation.py:118 checks templates only) | MF(evalraw:deveval) `{max_prefill_tokens, length_tokenizer, length_span, per_repo, n, salt, scorable_rule, scorable_sha256}` |
| N28 | Frozen BCB eval (build) | gen_bcb.py:69-82, 140-186, 270, 298-357 | rarest non-stdlib lib grouping; CORE_FRAC 0.20; groups > 60 → train; eval 500 (max 520); val 60-75; 3 gold runs (2-3 at 1/3 workers); <= 28k; 5 stdlib modules removed | Eval items | PROV | MF(evalraw:bcb) |
| N29 | Dropped benches | reason_benches.py:428-798 | chat_arena, longproc, longbench-v1, gsminf filters | — | DROP | — |

### 1O. Scorers and judge

| ID | Constant | Old file:line | Value | Affects | New status | Proposed home |
|---|---|---|---|---|---|---|
| S1 | DevEval scorer version | gen_deveval.py:91; tools/plot_1013_p1.py:762 | `v2-clean` = same code, re-scored once on one quiet pod | Which rows count | CODE-PINNED (scoring/base.py:35) | SCORER registry text: what v2-clean means |
| S2 | **DevEval concurrency** | gen_deveval.py:865, 1034-1038 | 16 repos; TimeOut re-run at 8 | CPU load turns passes into TimeOut (2/112 at load ~45) | HID (scoring/deveval.py:42-43); not recorded | SCORER `deveval.workers=16, retry_workers=8, max_load` (recorded in the header) |
| S3 | TimeOut re-run rule | gen_deveval.py:928-946 | once | Pass rate | HID (deveval.py:284-299) | SCORER `deveval.timeout_reruns=1` |
| S4 | Legacy extra re-tests | tools/ft1015/rescore_timeouts.py; rescore_resumed.py | `--workers 4 --max-load 20` (`timeout_rescored`); 1,792 units re-run (`resume_rescored`) | Plotted 1015 DevEval rows | not in new code | MF(migr) counts per file |
| S5 | UNPINNED_EGG_REPOS | gen_deveval.py:418 | 9 repos install without the date constraint | Dependency versions → pass | HID (deveval.py:46); **not in harness lock** | SCORER `deveval.unpinned_egg_repos`; hash into lock |
| S6 | Dependency date cutoff | gen_deveval.py:272 | constraints-2024-06-20 | Pass / fail | PART (harness/scripts.py:20); file sha not in lock | hash into lock; MF(evalraw:deveval) |
| S7 | Python 3.9 venv | tools/deveval_harness.sh | 3.9 | Tests | scripts.py:57; minor version not in lock | add interpreter version to lock |
| S8 | Per-item test timeout / harness pins / snapshots | pass_k.py; gen_deveval.py:78-79, 285 | 60 s; pip 23.3 etc.; c1653455e0a1 / 16ff740d87f5 | Pass | CODE-PINNED (lock) | ok; doc |
| S9 | DevEval extraction / body rules | gen_deveval.py:747-806 | longest fence else whole reply; docstring strip; empty body → fail | Pass | CODE-PINNED (deveval.py:63-124, 263) | doc |
| S10 | Which text is scored | reason.py:100-118; gen_math500.py:137; qmsum_score.py:130 | after last think-close; math / qmsum always used the Qwen3 format | Every scorer | CHANGED (scoring/common.py:113-132 uses the decoding model's format) | doc per scorer `reply="final"` |
| S11 | BCB program / sandbox / outer timeout / env pins | tools/bcb_worker.py:24-50; bcb_pin_fix.sh | `code_prompt+"\n    pass\n"+sanitize`; 30 GB, 10 MB stack, 240 s, 300 s; numpy 1.24.3... | Pass | CODE-PINNED (lock) | SCORER `bcb.limits` (doc) |
| S12 | BCB workers / chunk | gen_bcb.py:232 | 48; **no timeout re-run**; new 240 rows/run | Load-dependent timeouts | HID (scoring/bcb.py:31-32) | SCORER `bcb.workers=48, chunk=240` |
| S13 | `/nonexistent_path` must exist | old pod FS | dir present | BigCodeBench/536 test_case_7 | HID (bcb.py:36) | SCORER `bcb.state_dirs` |
| S14 | Test env threads | gen_bcb.py:248 | OMP/MKL/OpenBLAS=1, Agg, no CUDA | Numeric tolerance | bcb.py:100-101 | numerics-only; doc |
| S15 | MATH extraction / verify | gen_math500.py:113; math_verify_worker.py:19-33 | last `\boxed` / `\fbox` / `\boxed x`; math-verify 0.8.0; parse fail = wrong | Accuracy | CODE-PINNED | doc |
| S16 | MATH timeout / workers | math_verify_worker.py:20; gen_math500.py:296 | 60 s → wrong; 48 | Accuracy under load | HID (math500.py:166) | SCORER `math500.timeout_s=60, workers=48` |
| S17 | MATH reference answer | gen_math500.py:273 | eval: `answer`; task: last box of the solution | Accuracy | math500.py:201 (keyed on meta.split) | doc |
| S18 | Judge model / reasoning | tools/qmsum_score.py:56, 58 | gemini-2.5-flash; reasoning 1024 excluded | Recall | EXPL (cfg/openrouter.toml:57, 60) | ok |
| S19 | **Judge provider pin** | none in old | new google-vertex, quantization "unknown" (may reject every endpoint) | Comparable to legacy? | EXPL, not probed (openrouter.toml:58-59) | probe; MF(migr) "legacy judge had no provider pin" |
| S20 | Judge temperature | qmsum_score.py:57 | 0 | Recall | HID (implied by sampling=None, gen/openrouter.py:204) | endpoint `temperature=0` |
| S21 | Judge max_tokens / attempts / backoff | qmsum_score.py:60, 145, 188 | 4096; 6 tries, min(60,2^a)·(1+U(0,.25)); new: missing rows not written (old `score: null`) | Missing rows | HID (qmsum_judge.py:39-40, 152) | SCORER `qmsum_judge.max_tokens=4096, attempts=6` |
| S22 | **Judge prompt** | qmsum_score.py:70 | SUPPORT_PROMPT verbatim | Recall | HID (qmsum_judge.py:44), not hashed | prompt file under cfg/evals/prompts/, sha in the score header |
| S23 | Reply acceptance / zero without judge | qmsum_score.py:73, 89 | finish=stop, one JSON int list in 1..n, dedup; looped / OOB / empty = 0 | Missing vs 0 | CODE-PINNED | doc |
| S24 | Key facts build | qmsum_score.py:59-66, 229 | FACTS_PROMPT, 2-8 facts, 4096, temp 0, reasoning 1024, 6 attempts | Recall denominator | data pin | MF(keyfacts) |
| S25 | ROUGE-L | qmsum_score.py:117 | rouge-score 0.1.2, stemmed | Side column | version not pinned | pin in scorer env |

### 1P. Statistics and plots

| ID | Constant | Old file:line | Value | Affects | New status | Proposed home |
|---|---|---|---|---|---|---|
| P1 | N_BOOT / BOOT_SEED | tools/reason_ci.py:49-50 | 10,000 / 0 | CIs | HID (analysis/stats.py:26-27; only written to plot JSON) | `PlotConfig.stats.n_boot`, `.boot_seed` |
| P2 | CI method / ratio CI | reason_ci.py:160, 172 | 2.5/97.5 percentile, linear; zero-denominator resamples dropped | CIs | CODE-PINNED (stats.py:111, 125-133) | `PlotConfig.stats.ci="percentile95"` |
| P3 | Bootstrap clusters | reason_ci.py:251-263 | patient / paper / document / doc / puzzle; Zebra id before `#`; else sha1(context)[:12] | CI width | HID (bench loaders, results.py:62) | `EvalSpec.cluster_by` |
| P4 | Short-QA pairing | tools/plot_1013_p1.py:361 | sorted ids, each item its own cluster | CI | HID (results.py:88-90) | `EvalSpec.pairing` |
| P5 | Common-prefix rule | reason_ci.py:489-495 | N = smallest coverage among arms covering >= screen_n | n per group | HID (plot.py:364-369) | doc in PlotConfig |
| P6 | **Gap recovered rule** | reason_ci.py:449-450 (require B−A sig); plot_1013_p1.py:529 (no check) | sum(map−A)/sum(B−A) | Headline gap | **CHANGED, HID**: stats.py:147-157 default `require_positive=True` (plot.py:400) | `PlotConfig.stats.gap_rule={require_sig, require_positive}` |
| P7 | Mixed n in a group (legacy) | plot_1013_p1.py:649-662 | full set if complete else 100 screen | Legacy plots | CHANGED (one N) | MF(migr) note |
| P8 | Reasoning-off long-QA item set | plot_1013_p1.py:353-361 | old: items present in both A and B caches | n / items | CHANGED (first n) | doc; check vs legacy |
| P9 | Chance line | tools/chance_levels.py:59-77 | mean 1/options | Chance line | EXPL; `chance="none"` means "compute" | rename to `"auto"` |
| P10 | Result-file picking (legacy) | reason_ci.py:287-310 | seed 0, matching max_new, prefer model-keyed / most rows / newest | Legacy plots | replaced by keys | MF(migr) |
| P11 | Hard-coded captions | plot_1013_p1.py:113-196 | "12/454 dropped", "1,280/100", lr... | Caption text | removed (from config) | ok |
| P12 | Health thresholds | tools/gen_analyze.py:54-55 | unusable > 0.30; B OOB > 0.10 | Process | not ported | `PipelineConfig.health` or drop |
| P13 | Mixed harness locks refused | — | — | Validity | EXPL (plot.py:373-378) | ok |

### 1Q. OpenRouter generation

| ID | Constant | Old file:line | Value | Affects | New status | Proposed home |
|---|---|---|---|---|---|---|
| Q1 | Effort / providers | tools/or_native.py:76-81 | high; z-ai/fp8, venice/fp8; no fallbacks (Flash ignores effort) | Outputs | EXPL (openrouter.toml:16-34) | add "Flash ignores effort" comment |
| Q2 | **Re-ask empty answers** | or_native.py:158 | finish=stop with empty answer re-asked; accepted from the 3rd attempt | Selection effect towards answering | HID (openrouter.py:234) | `OpenRouterEndpoint.reask_empty={max_attempts:int}` |
| Q3 | **Local re-tokenise and cut** | old: provider finish_reason | new cuts at the first local stop id / max_new local tokens, sets `length` | finished / OOB / looped, so retries | CHANGED, HID (openrouter.py:371-380) | doc; record provider + local token counts per row |
| Q4 | Length stop inside reasoning | or_native.py:166 | keep reasoning only, no answer | Scoring | CODE-PINNED (openrouter.py:251) | doc |
| Q5 | Attempts / rate / timeout | or_native.py:91-140 | 8 tries; 400-404 fatal; 18 rpm; 1800 s | Errors only | EXPL / operational | ok |

### 1R. Numerics-only speed knobs (change floats, not data or rules)

| ID | Knob | Old | New | Note |
|---|---|---|---|---|
| R1 | Prefill chunk | calibration.py:405 (Qwen one forward); glm5.py:119 `KVT_PREFILL_CHUNK=1024` | `SpeedConfig.prefill_chunk="auto"` → `ModelSpec.prefill_chunk` (**GLM now 2048**), not hashed | record per stats file; migrated GLM moments at 1024 may be extended at 2048 |
| R2 | Capture batching / moments device / GPU / torch | basecache.py:52-60 keyed them | `capture_docs_per_forward`, `moments_device="auto"` (moments.py:281); not in stats_key | record in stats provenance |
| R3 | Moment shift / chunk rows | suffstats.py:136; learn.py:137 4096 | raw sums; `CHUNK_ROWS=4096` (moments.py:31) | doc |
| R4 | Train / held-out batch | distill.py:1537-1538 env | `SpeedConfig.train_batch/heldout_batch="auto"` from **free memory** (batching.py:456-526; GPU_SHARE 0.5, HOST 0.25, MAX_HELDOUT 64) | same config pads differently per GPU; record |
| R5 | Pad id / grouping | — | batching.py:78-80 pad 0; `plan_batches` length-sorted | doc |
| R6 | Teacher memo from disk | teachercache | `SpeedConfig.heldout_teacher_disk` | float-close across GPUs, not bitwise |
| R7 | **Eval slot count** | reason.py:548-601 deterministic auto_batch (0.92 GPU, 8 GB, max 32), keyed | engine/padded.py:56-60 from free memory (0.9 free, 4 GiB, max 64), not keyed or recorded | record slots in row `served`; pin `ring_slots` for runs of record |
| R8 | Cache alignment / bucket | reason.py:241 (64) | padded.py:57 BUCKET_MIN 1024 | doc |
| R9 | Policy sampling slots / CUDA graphs / decode order | distill.py:2106, 2125, 2137 | `SpeedConfig.ring_slots/cuda_graphs`; can flip sampled tokens | record in answers header |
| R10 | NRMSE apply dtype (G27), select map dtype (G23), rw query_block 256, trace batch (H200_BYTES), SFT chunk rows, KD bf16 teacher, LoRA fp32 residual, SDPA flash, glm held-out batch | various | `SpeedConfig` / code | doc |
| R11 | BCB chunk 240, thread env (S12, S14) | gen_bcb.py | scoring/bcb.py | SCORER |

---

## 2. Classification

### 2a. Must become config fields (required, hashed, no defaults, written in every preset)

Data and stage 1:
- `DocSetConfig.namespace` (A1)
- `DocSetConfig.eligibility` (A7)
- `DocSetConfig.truncate` (A6)
- `DocSetConfig.sample_offset`, `DocSetConfig.include_prefix_tokens` (A14)
- `DocSetConfig.select_stride` (A15)
- `DocSetConfig.task_doc_format` (F1)
- `CorpusData.identity` (B1)
- `CorpusData.heldout` (B2)
- `CorpusData.chunking` (B4, heterofold only)
- `SelfStudyData.over_cap` (E2), `SelfStudyData.cap_count` (E3)
- `SelfStudyData.prompt_cap` (E1), `SelfStudyData.heldout` (E6)
- `SelfStudyData.prompt_spec` (reference to PT; D1-D15)
- ridge configs: `lam_scale` (G1, G2)
- `ReldepthRidgeConfig.solve_dtype` (G6), `ReldepthRidgeConfig.tie_break` (G14)
- `RecolorConfig.align_round` (G16)
- `TopkRidgeConfig.score_slots` (G11, G12)
- `TopkRidgeConfig.k_rule`, `k_margin`, `k_tiebreak` (G20, G21; also Rwridge)
- `PairConfig.stage1_tokenizer` rule (A13)

Stage 2:
- `ContinuationConfig.rows` (H1), `ContinuationConfig.supervise_tail` (H2)
- `LossConfig.reduce` (H3)
- `OptimConfig.order` (H4, K3)
- `OptimConfig.warmup_steps` (H6, K4, L-2, L-11)
- `OptimConfig.betas`, `OptimConfig.eps` (H8)
- `StopConfig.select_path` (H10, L-12), `StopConfig.select_metric` (K5)
- `AdapterConfig.slots` (H11)
- `TraceData.drop_looped`, `drop_empty`, `keep_out_of_budget`, `strip_stop`, `train_cap` (J2-J4, F6)
- `SftControl.reduce`, `warmup_steps`, `shuffle_salt`, `lora_init`, `precision`, `betas`, `eps`, `drop_looped` (L-2 to L-8)
- `LoraKLControl.warmup_steps` (L-11)
- attn_calib: refuse tail clamp (K2; a check, not a field)

Answer sets:
- hash `index_rule` into answers_key (I3)
- header fields `sampler`, `loops`, `reask` (M2, I5, I6)

Evals:
- `EvalSpec.sampler` (M2/M3)
- `EvalSpec.loop` (M5)
- `EvalSpec.retry_on` (M6)
- `EvalSpec.order` (N14)
- `EvalSpec.option_score` (N24)
- `EvalSpec.qonly_chat` (N4)
- `EvalSpec.cluster_by`, `EvalSpec.pairing` (P3, P4)
- templates: `chat_join`, `short_prompt_fallback`, `strip_options`, `answer_pattern`, `boxed_fallback` (N1, N3, N7, N23)
- fix `score_after_think` semantics (N22)
- BENCH table, hashed into bench_version (N5, N6, N8, N11, N12, N16-N20, N26)
- pair `[evals].own_task_only` (N25)

Scoring and plots:
- SCORER table (S2, S3, S5, S12, S13, S16, S20-S22)
- harness lock also hashes constraints sha, Python minor version and the egg list (S5-S7)
- `PlotConfig.stats.{n_boot, boot_seed, ci, gap_rule}` (P1, P2, P6)
- `PlotConfig.require_retry_complete` (M7)
- `OpenRouterEndpoint.reask_empty` (Q2), `OpenRouterEndpoint.temperature` (S20)

### 2b. Provenance of pinned data (record in the pin manifest; verify on load, never re-derive silently)

- MF(pool): A2, A3, A12, C1-C29.
- MF(ss): C7-C11, C19, C21, C25-C27, D1-D19.
  - Plus PT, which holds the human-readable copy of the D rules. The loader checks that PT matches MF(ss).
- MF(task:b): F2-F11, J7.
- MF(evalraw:b): N8 counts, N18 (if kept), N27, N28, S6.
- MF(keyfacts): S24.
- MF(policy): I7.
- MF(migr): G17 jitter, G25, G27, G32, G33, J5, S4, S19, P7, P10.
  - Also record that migrated stats used fp32 RoPE strip (G8) and GLM prefill_chunk 1024 (R1).
- Stats / stage-1 record: `docs.tokenizer`, `strip_dtype`, `layer_scorer`, `solve_fallbacks`, `prefill_chunk`, GPU / torch / device (A13, G7, G8, G10, R1, R2).

### 2c. Numerics-only speed knobs (record, do not hash)

- R1-R11. Also G7, G27, G23 (when not tied to map_dtype), S14, L-10.
- Two of them depend on free memory at run time:
  - R4: same config, different padding on another GPU.
  - R7: eval slots. Pin `ring_slots` for runs of record.

### 2d. Document only (true definitions / constants of the method)

- Data: A2 formula, A4, A5, A8, A9, A11, A16, B5, E4, E5, E7, F2.
- Stage 1: G3, G4, G13, G15, G18, G22, G24, G26, G29, G30.
- Stage 2: H5, H7, H9, H12, H13, H14, K6, K7, K8, L-7.
- Evals: M3, M4, M8-M11, N9, N10, N13.
- Scoring and plots: S8-S11, S14, S15, S17, S23, P5, Q4, Q5.

---

## 3. Concrete schema / config additions

All of these are required fields (no defaults). The values below are what reproduces the old results.

### 3.1 `kvt/config/schema.py`

```text
DocSetConfig
  namespace: str                                  # "qwen3-kv-transfer-v1" in every preset
  eligibility: Literal["pin_count_and_own","own"] # legacy-reproducing presets: "pin_count_and_own"
                                                  # (USER DECISION: DECISIONS #20 says "own")
  truncate: Literal["head"]                       # "head"
  sample_offset: int                              # 0
  include_prefix_tokens: bool                     # true (legacy)
  select_stride: int                              # 1
  task_doc_format: Literal["qwen_chat_head","raw"] | None   # task:* sources: "qwen_chat_head" (legacy); None otherwise

CorpusData
  identity: Literal["doc_id","prefix256"]         # "prefix256" (legacy; inert while doc_overlap="allow")
  heldout: Literal["first"]                       # "first"
  chunking: {window:int, stride:int} | None       # None, except heterofold.toml must pick a value or switch source (B4)

SelfStudyData
  prompt_spec: str                                # "generic-selfstudy-v1" -> configs/prompts/generic-selfstudy-v1.toml
  prompt_cap: int                                 # 8192 (checked == context_len - cont.length)
  over_cap: Literal["error","keep","skip"]        # Qwen pairs "error"; glm/ministral/ernie pairs "keep"
  cap_count: Literal["stored_qwen","own"]         # Qwen "stored_qwen"; others "own" (report only, under "keep")
  heldout: Literal["first"]                       # "first"

TopkRidgeConfig / RwridgeConfig
  lam_scale: Literal["sum","per_sample"]          # "sum"
  score_slots: list[str]                          # ["k","v"]; a listed slot that cannot be scored is refused
  k_rule: Literal["boundary_nll_v1"]              # "boundary_nll_v1"
  k_margin: float                                 # 0.0 (legacy exact-min; user rule "clearly winning" may want >0)
  k_tiebreak: list[Literal["neg_cosine","map_ms","k"]]  # legacy/canonical (CLAUDE.md §1.3): ["neg_cosine","map_ms","k"];
                                                  # USER DECISION whether to drop "map_ms" (not repeatable)
ReldepthRidgeConfig
  lam_scale: "sum"; solve_dtype: "float32"; tie_break: Literal["lower"]  # "lower"
RecolorConfig
  align_round: Literal["half_even"]               # "half_even"

ContinuationConfig
  rows: Literal["cont_tokens"]                    # "cont_tokens" (row j predicts cont[j+1]; after-end row included)
  supervise_tail: bool                            # selfstudy true; corpus/trace n/a -> false
LossConfig
  reduce: Literal["example_mean","token_mean"]    # kl_distill "example_mean"
OptimConfig
  order: Literal["cyclic"]                        # "cyclic"
  warmup_steps: int                               # replaces warmup_frac: kvlingo 32 (=int(.05*640)), kvlingo-task-* 8 (=int(.05*160)),
                                                  # kvlingo-smoke 1, heterofold* = max(1,int(.05*n*epochs)) written out
  betas: [float,float]; eps: float                # [0.9,0.999], 1e-8
StopConfig
  select_path: Literal["train_fp32","eval_dtype"] # kvlingo (selfstudy) "train_fp32"; kvlingo-task-* "eval_dtype"
  select_metric: Literal["layer_attn","e2e_kl"] | None   # heterofold*: "layer_attn" if rule=fixed_best else "e2e_kl"; kl_distill None
AdapterConfig
  slots: list[str]                                # GQA pairs ["k","v"]; glm pair ["rope_k","latent"]

TraceData
  drop_looped: bool; drop_empty: bool; keep_out_of_budget: bool   # true, true, true
  strip_stop: bool                                # = not thinking for that bench (off: true, on: false)
  train_cap: int                                  # 1280 (move TASK_TRAIN_CAP out of kvt/evals/benches/core.py:87)

SftControl
  reduce: "token_mean"; warmup_steps: int (= max(1, round(.05*total))); shuffle_salt: "sft1015";
  lora_init: "kaiming_uniform_cpu"; precision: "fp32_master_bf16_autocast"; betas [0.9,0.999]; eps 1e-8; drop_looped: true
LoraKLControl
  warmup_steps: int (= max(1, int(frac*steps)))

EvalSpec (all hashed into protocol())
  sampler: Literal["continuous-v1"]               # all eval toml via _defaults.toml
  loop: {min_period:int=4, max_period:int=256, repeats:int=3, check_every:int=256, stop:bool=true}  # _defaults.toml
  retry_on: list[str]                             # ["out_of_budget"]
  order: Literal["round_robin","bench"]           # long_on/short_on/gen_on "_think" evals "round_robin"; *_off "bench"
                                                  # (or USER DECISION to make both the same so screens pair)
  option_score: Literal["mean_nll"]               # short_off/long_off choice evals
  qonly_chat: Literal["drop"]                     # chat evals
  cluster_by: str; pairing: Literal["cluster","item"]   # per bench table, from P3/P4
  score_after_think: semantics fixed so long_on/short_on actually honor it (N22)

PlotConfig
  stats: {n_boot:int=10000, boot_seed:int=0, ci:"percentile95",
          gap_rule:{require_sig:bool=true, require_positive:bool}}   # USER DECISION: legacy reason_ci = false
  require_retry_complete: bool                    # true
  chance: "auto" replaces "none"

OpenRouterEndpoint
  reask_empty: {max_attempts:int} | None          # legacy-matching: accept from 3rd attempt
  temperature: float | None                       # qmsum judge: 0
PairConfig
  [evals].own_task_only: bool                     # true
  stage-1 tokenizer rule: refuse unless source/receiver tokenizer@rev and seq_prefix ids match
```

### 3.2 New config files

- `configs/prompts/generic-selfstudy-v1.toml` (PT). This is a provenance mirror; the loader checks it against MF(ss).
  ```text
  context_cap=7500, max_prompt=8192,
  count_tokenizer={cut="Qwen/Qwen3-8B@<rev>", pack="Qwen/Qwen3-1.7B@<rev>"},
  min_context={code=512, dialogue=1024, web=1024, puzzle=1, chat=1},
  cut_rule="line_then_sentence_v1", dialogue_max_chunks=8, complete_cut=[0.5,0.8],
  chat_over_cap="skip_whole_prefix", puzzle_cap=false,
  families=["code","dialogue","web","puzzle","chat"], rows_per_family=276,
  heldout_per_family=20, interleave="family_pattern",
  thinking={puzzle=true, chat=true, code=false, dialogue=false, web=false},
  template_rule="sha256(SALT,'template',row_id)%n", salt="generic-v1",
  [templates.<family>]=[...], fill_rules={...}, assemble="HEAD+ctx.rstrip()+'\n\n'+instr"
  ```
- `configs/evals/benches.toml` (BENCH). It is hashed into `bench_version`. One table per bench:
  ```text
  namespace, n_docs=50, questions_per_doc=10   (d50q10 benches)
  quality.max_article_chars=100000
  contractnli.options=["No","Yes","Not mentioned"]
  bamboo.filter="exactly4_single_letter_v1"
  longbench2: max_prefill_tokens=28000, length_span="raw_context", char_preskip=None|224000
  qmsum: max_prefill_tokens=28000, length_span="qwen3_chat_head", order_salt="qmsum-v1", expect=[274,34]
  zebralogic: sizes=[12 Medium+Large], per_puzzle=1, order_salt="zebra-items"
  longhealth: split_salt="longhealth-split-v1", n_train=8, n_val=2, n_test=10
  math500.order_salt="math500-v1"
  ```
- `configs/scorers.toml` (SCORER). It is hashed into the scorer version and the score header.
  ```text
  deveval: workers=16, retry_workers=8, timeout_reruns=1, max_load=<value>, unpinned_egg_repos=[9 names]
  bcb: workers=48, chunk=240, state_dirs=["/nonexistent_path"], limits (doc)
  math500: workers=48, timeout_s=60
  qmsum_judge: max_tokens=4096, attempts=6, temperature=0, prompt="configs/evals/prompts/qmsum_support.txt"
  ```

### 3.3 Pin manifest schema (SCHEMAS.md:306-311)

Add a required `provenance` object to every data pin manifest. The loader refuses a pin that
has no `provenance` block. The minimum keys for each pin:
- generic-mix-v1:
  - `doc_tokens`, `joiner`, `count_tokenizer`, `max_chars`
  - `families`, `docs_per_family`, `interleave`
  - `namespace`, `n_slots`, `dataset_name`, `split`
  - `salt`, `side_split`
  - `candidates.web`, `base_exclude`
  - `sources.{web,code,dialogue,puzzle,chat}` (with real shard lists)
  - `filters`, `decontam.{strict,refined,bench_sets,ngram_rule}`
- generic-selfstudy-v1:
  - the PT keys above, plus `side_split`, `sources`, `decontam`
  - the D18 variant rules, if variants are kept
- taskdata/<b>-v1:
  - `count_tokenizer`, `max_doc_tokens`, `doc_text_format`
  - `val={frac:0.10, min:4, max:100, seed:0}`, `item_order_seed=0`, `train_cap=1280`
  - `dedupe`, `eval_overlap`, `source_filters`
- eval-raw/<b>:
  - DevEval and BCB build keys (N27, N28)
  - constraints sha, item counts
- Also add `row` and keep `template` / `source` / `parts` / `prefix_tokens` in the row schemas (A3, D17).

### 3.4 Doc / code mismatches to fix now

- SCH:508 says over-cap self-study prompts are "skipped". The old code raised for Qwen and kept the rows for other models (E2).
- kvt/train/base.py:24-25 and kvt/data/base.py:57-58 describe the wrong supervised rows (H1).
- kvt/data/base.py:103 says the exclude identity is the doc id. The old code used the first 256 tokens (B1).
- DECISIONS:221 says self-study chunks were counted with 1.7B. The cuts actually used 8B (D2).
- Old docstrings give the wrong shards:
  - code: docstring says shards 0+1, the code used 0-3 (C13)
  - OpenThoughts: docstring says 0+11, the code used 0, 1, 11 (C17)
  - "complete" cut: docstring says it applies to the last file only, the code applies it to all context lines (D12)
- heterofold.toml stage 2 asks for 1,380 docs of 1,024 tokens from a 240-row pool (B4).
- The new code strips GQA RoPE in bf16, but MOMENTS_SCHEME was not bumped (G8).
- kvt/analysis/stats.py gap rule now requires a positive gap by default (P6).
- `TASK_TRAIN_CAP` is a new hidden code constant (F6).
- `index_rule` is not hashed into answers_key (I3).
