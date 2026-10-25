# ifc_R2-data-R4: core requests from R2-data

None of these blocks anything; the data code already works this way. Items 1–3 change only docstrings, and item 1 also adds one property.

1. **`kvt/data/base.py` `PromptRow` / `PromptSet` docstrings, plus a `text` property.**
   - **What `kvt/data/prompts.py` now builds.** For each prompt row:
     - `context` = the assembled user text up to the instruction, joiner included (`ctx + "\n\n"` under `generic-selfstudy-v1`). This is exactly what the source prefills under `mapped = "context"`.
     - `instruction` = the rest of the text.
     - The user turn is `context + instruction`. A row with no instruction (the chat family) has `context = the whole text` and `instruction = ""`.
   - **`PromptSet.sha`** is the content hash `h16([[id, context + instruction, thinking], ...])`. It is not the sha of the pinned file.
   - **Proposed diff:**
     - Add the property:
       ```python
       @property
       def text(self) -> str:
           return self.context + self.instruction
       ```
     - Reword the `PromptRow` docstring to say the above.
     - Change the `PromptSet` docstring line to: `sha` = content hash (`kvt.data.prompts.prompt_sha`).
   - **Why it matters now.** `kvt/gen/answers.py:77 user_content` still builds `row.context + "\n\n" + row.instruction`. Under the new rows that would double the joiner. R2-gen must use `context + instruction` (or `row.text` once the property exists). The critic already asks for `user_content` to be deleted.

2. **`kvt/train/base.py` `Stage2Data.inputs_key` docstring.**
   - Every builder now stores `canonical_json(stage2_inputs)`, the `run_key` `stage2_inputs` mapping of its kind:
     - selfstudy: `{"answers", "prompts"}`;
     - traces: `{"train", "val"}`;
     - corpus: `{"docs"}`.
   - `kvt.data.kinds.stage2_inputs(data)` returns the mapping, with its keys checked against `DATA_KINDS`.
   - The docstring still says "answers_key for selfstudy ... corpus DocSet sha". Proposed: "canonical JSON of the kind's `run_key` `stage2_inputs` (`kvt.data.kinds`)".

3. **`kvt/data/base.py` `DocSource` docstring.**
   - Sources are built as `DOC_SOURCES[kind](rules: DocRules, chat: ChatFormat)`. The registry is a dict of factories; `doc_source(kind, rules, chat)` looks one up.
   - The selection namespace is `GlobalsConfig.docs.namespace`. A pool pin's `provenance.selection.namespace` must equal it.
   - `corpus(..., exclude)`: `exclude` holds stage-1 doc ids (`docs.corpus_identity = "doc_id"`). The sentence "the old code compared the first 256 tokens" belongs in legacy notes, not in the protocol docstring (hidden_constants B1).
