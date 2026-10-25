# ifc_G-data: interface requests from agent G-data (kvt/data/{sources,corpora,prompts,examples,tokcache}.py)

Each item has a local workaround in my files; nothing here blocks the phase-2 tests.

1. **`Example.loss_rows` / `Example.source_prefix`** (re-filing `ifc_D-stage2.md` #1-#2). The builders emit
   subclasses `kvt.data.examples.TraceExample(loss_rows)` and `CrossDocExample(source_prefix)`, which
   `kvt.train.batching` reads by name. Once the fields exist on `Example`, delete both subclasses and D's `getattr`s.
   `Stage2Data.sha` already hashes every field (`plain(example)`).

2. **Pool selection provenance (SCHEMAS.md §13; hidden_constants A1-A3).** The pool reader needs the selection-key
   parameters. It reads them from the pin manifest, and refuses a pool manifest without them:
   `"selection": {"namespace": "qwen3-kv-transfer-v1", "dataset_name": "kvt-domain/generic-mix-v1", "split": "train"}`.
   Selection rows are the file lines in order (row = line position, which must be the old file slot). The `n_tokens`
   column is not read (DECISIONS #34: own-tokenizer eligibility only). **Agent K** must write this block and keep the
   old row order when migrating `generic-mix-v1`.
   - Alternative: a hashed `DocSetConfig.namespace`. The hf source currently uses the documented constant
     `kvt.data.sources.HF_NAMESPACE`.

3. **Prompt-set pin rows (SCHEMAS.md §13).** The rows are `{id, context, instruction, thinking, family}`. With these,
   the old Qwen `prefix` comes out as `HEAD + context + "\n\n" + instruction`. To get there from the legacy rows:
   - `context` = the old chunk, right-stripped. Recover it from the legacy `prefix` by removing `HEAD` and the
     trailing `"\n\n" + instruction`.
   - Chat family: `context = prefix[len(HEAD):]` and `instruction = ""`.
   - `PromptSet.sha` is a CONTENT hash: `h16([[id, context, instruction, thinking, family], ...])`. Migrated answer
     headers must use `load_prompt_set(name).sha` as `prompt_sha`.
   - Agent K: the migrated rows' `AnswerRow.prompt_sha` must equal `h16(user_ids + tail)`, because
     `selfstudy_examples` checks it.

4. **DECISIONS #16 (TOML prompt sets with visible templates) is not implemented.** It needs `configs/prompts/*.toml`,
   a `PromptSetConfig` schema, and a build step from the pool. None of those are mine. `load_prompt_set` reads the
   JSONL pin.

5. **DECISIONS #15 fields are missing** (`ContinuationConfig.supervise / window / supervise_question`, `on_unclosed`).
   The builders implement the legacy masks: the whole continuation (selfstudy, corpus) and the trace rows only
   (traces).
   - That matches D's #7. The old `TraceObjective` / `TraceKL` supervise only the rows that predict the kept trace
     tokens, NOT the question. The task text and DECISIONS #15 say "question + trace".

6. **`CorpusData` has no scan window.** `HfSource.corpus` refuses. Proposed: add a `CorpusData.scan_limit`, or have hf
   sources materialise a pool pin.

7. **Hidden trace rules (hidden_constants J2-J4).** The legacy behaviour is reproduced as documented code rules:
   looped rows dropped, empty traces dropped, out-of-budget rows kept, and trailing stop ids stripped on thinking-off
   benches. Proposed: `TraceData.drop_looped / drop_empty / keep_out_of_budget / strip_stop`.
   - Trace tokens are the row's `gen_ids`. **Agent K:** migrated legacy trace rows must carry
     `gen_ids = encode(text, add_special_tokens=False)`, which is the old re-tokenisation (J5).
   - The golden test checks that this reproduces `build_trace_items`.

8. **heterofold.toml stage 2 cannot run as written (hidden_constants B4).** It asks for 1,280 + 100 docs of 1,024 tokens
   from `generic-mix-v1`, which has 240 rows. `PoolSource.corpus` raises "only 240 eligible docs". A lead decision is
   needed: a chunking rule, or another source.

9. **Signatures I changed in my own stubs** (phase 3 calls these):
   - `stage1_docs(cfg, source, receiver, tok)`: the receiver is needed for the task docs' chat head and for the
     seq_prefix equality check.
   - `corpus_docs(cfg, source, receiver, tok, stage1)`.
   - `doc_source(kind, *, chat=None, loader=None)`.
   - Every builder returns `Built(data: Stage2Data, report: dict)`. The report holds counts and dropped ids for the
     record.
   - `selfstudy_prompts(...) -> (train, heldout, report)`.
   - `trace_examples(data, cont, spec, train_items, val_items, train_rows, val_rows, receiver, tok, *, train_key,
     val_key)`.
   - `stage2_data(kind, train, heldout, inputs_key)` builds a Stage2Data with its sha. Use it for student-rollout data.

10. **Token-count cache duplication.** `kvt.evals.benches.sources.count_tokens` / `tokenizer_digest` (agent H) is a
    second token cache. `kvt/data/tokcache.py` imports H's `tokenizer_digest`. Proposed: move both into
    `kvt/data/tokcache.py`.
