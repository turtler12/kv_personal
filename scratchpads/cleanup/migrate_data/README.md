# One-time data conversion (old kvt -> current answer sets)

`convert_answers.py` converts the old stage-2 answer sets into answer sets of the current code, written exactly as a
fresh `answers` step writes them: the header the pipeline's answers step plans (`index_rule = "prompt_order"`, the
pair's answers backend), `index_map.json` = the prompt-order map of the step's 1380 rows, and `rows.jsonl` with only the
rows that are what the current code would generate for that rid. Nothing in the files says legacy or migrated. The
answers step resumes a partial set: it generates only the rids missing from `rows.jsonl`.
`test_convert_answers.py` tests it (run once on the pod, not part of the main suite). Nothing in `kvt` imports either
file, and they do not import `kvt.migrate`.

A row is reused only if all of these hold:
(a) its rid is in generic-selfstudy-v1, at the same position;
(b) its old prompt is the prompt the current code builds, token for token. For the local stores, the store file-name
key (a hash of the exact old prompt ids) must come out the same from the current prompts. For GLM, each row's old prompt
is rebuilt from the old built prompt file with the old GLM-5 "High" head;
(c) it came from the pinned backend: local hf at the pinned revision, or for GLM the glm5.3-zai-fp8 endpoint
(provider z-ai, fp8, served slug z-ai/glm-5.3);
(d) it has the same cap, tail, sampling, effort and stop ids, seed 0, and is a valid turn under the current rules.

Run 2026-10-21 on the dev pod: `/root/kvc-lead` code, `KVT_HOT=/root/kvt-ladder-stage`, legacy `/root/kvt_data_ref/kvt`.
After that, one `kvt push` of the three dirs to `/workspace/kvt` (files compared equal after the push). The keys were
checked again on the lily tree of 18:45 UTC and came out the same.

| receiver | planned by | key | old rows | reused | rejected | to generate |
|---|---|---|---|---|---|---|
| mistral-128b | mistral.toml answers node | 5aa34c5b02c4c078 | 1380 | 1380 | 0 | 0 |
| glm5.3 | glm.toml answers node | a68edeaa46a6ebfa | 1380 | 332 | 1048 provider (sail-research/fp8) | 1048 |
| ernie-21b | pair ernie-0.3b__ernie-21b (`kvt.fit.answer_set`; no pipeline) | 76c81ba3b58ce3f8 | 1380 | 1380 | 0 | 0 |
| qwen3-4b / 8b / 14b / 32b | ladder-qwen1.7b.toml (check only, not written) | c1d2762c48dee49c / 65c524aa6b9ce9d3 / afa4ee0863121eae / 692745fdc16ab55b | 1380 each | 1380 each | 0 | 0 |

The Qwen keys are the keys of the fresh sets the ladder already pushed, so those sets were left alone.

Judgment calls:
- Reused local rows get their prompt-order seed index. The old code drew them from `item_seed(0, str(old fit index))`, so each
  one is a sample from the same distribution but from a different stream than a fresh set would use ("as if
  generated new"). The GLM rows were already seeded by prompt position, which is the same as the new rule.
- Fields that are recorded but not part of the key, and that the old files did not keep: local `served.gpu/tf/torch` =
  "unknown". For GLM, `prompt_tokens` = the local prompt length (a fresh row has the provider's count),
  `gen_tokens` = len(ids), and `reasoning` / `content` are cut out of the decoded turn at `</think>`.
- GLM reused rows record `served.provider = "Z.AI"`, the provider name the old replies returned. A resumed OpenRouter
  run pins slug / provider / quantization from the first stored row (`z-ai/glm-5.3`, `Z.AI`, `fp8`). If OpenRouter now
  serves a dated slug, the run stops with ServedDrift before it mixes models.
