# Frozen Mini query-likelihood passage reranker

Use the same six original natural LongBench2 documents and128-token answer budget. Native Mini and compiled Small answers are reused by exact original input identity. No sealed data, new native answer, task-dependent routing, gold, Small output or judge enters selection.

For every question, split original document tokens into256-token cells. The shortlist contains16 highest BM25 cells and16 uniform midpoint cells, resolving overlaps to the nearest unused cell (earlier position breaks ties). Preserve32 distinct passages. Each scoring prompt is the unchanged12-token native opening, one original passage, and the entire unchanged original question suffix.

Run one native Mini TP1 batched call of32 prompts, with raw prompt log probabilities requested **only for question-suffix causal rows**, temperature0, seed42 and prefix caching off. Rank by mean actual question-token log probability; retain the top12 passages in original order, at most3072 native evidence tokens. The single generated token per prompt is archived and discarded, never used for selection. The pinned runtime supports `prompt_logprobs=0` and `prompt_logprob_start`; the causal start row precedes the first question token. [vLLM API](https://docs.vllm.ai/en/latest/api/vllm/sampling_params/)

The omitted-document complement supplies the unchanged bounded1024-token Mini source and32 real ridge-translated slots. Native Small receives its actual12-token opening, translated slots, selected verbatim evidence and unchanged question. A second answer receives the identical evidence without translated slots. Preserve actual source/target rank receipts and every final answer.

Measure CPU shortlisting and actual batched Mini reranking time separately, including all32 prompt lengths. Record engine startup separately. This staged quality experiment makes no serving-speed claim; it does not hide reranking work inside the adapter cost. Fixed workload:192 reranking prompts,6 mapped answers,6 matched controls, zero new native answers. Stop on an interrupted phase; no automatic repeated requests.

Primary execution uses the existing shared GPU lease and actual-idle check, yielding between phases. No new phase starts after December9 06:00UTC. Private R2 export includes raw log probabilities, input IDs, selected spans, costs, all four answers, official letter scores, caps and lost-native/full-credit flags. This diagnostic has no confirmation or prospective release authority.
