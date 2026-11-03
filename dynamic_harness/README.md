# Dynamic prefill harness

Experimental harness: given a very large context (target: 5M tokens) and a question,
select which chunks to prefill under a token budget, so the mapped-KV prefill path
(`kvt`) only ever sees a small, relevant window.

Pipeline: chunk -> score vs question -> budgeted order-preserving selection ->
(existing) source prefill + KV map -> target decode.

Modules:
- `chunking.py` - structure-aware token-budgeted chunking
- `selectors.py` - scoring strategies (bm25, tfidf, random, positional, oracle)
- `harness.py`  - budgeted selection + assembly + instrumentation
- `experiment.py` - retrieval-recall experiment on a multi-million-token haystack
  built from local QuALITY + ContractNLI documents with real QuALITY questions
- `qa_check.py` - small answer-quality check with a local model (MPS)

Run from the repo root with the research venv:

```bash
research/kv-transfer/.venv/bin/python -m dynamic_harness.experiment --help
```
