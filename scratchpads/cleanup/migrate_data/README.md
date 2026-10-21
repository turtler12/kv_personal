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

## Task traces (qwen8b-task, receiver qwen3-8b native)

`convert_traces.py` converts the old Qwen3-8B task traces (`reason/<task>_task_<split>/native/8B/full-*.jsonl`, the
unique file at seed 0 with max_new = budget_first) into the result files a fresh `traces` step writes
(`results/<eval>/native/qwen3-8b/<result_key>.jsonl`, the base file rather than shard files: every shard node reads
base + shards). Rows are built by `kvt.evals.generate.make_row`. `test_convert_traces.py` tests it (3 tests). One
test shows the real `kvt.evals.run._open` resumes a placed file: it generates only the missing items and leaves the
stored bytes unchanged.

A row is reused only if all of these hold:
- item: the id is wanted and the gold matches;
- prompt: the prompt and context token counts equal the current `build_prompt`;
- settings: seed 0, budget, sampling profile, thinking flag, revision b968826d;
- ids: the text re-encodes to exactly `gen_tokens` ids and round-trips; it ends in a stop id if and only if the row
  finished, and fills the budget when it ran out;
- derived: `looped` and `think_closed` agree.

The sampler / seed stream is not checked (user decision 2026-10-21). This reuses the 3,546 rows that the old
static-batch sampler drew (no `"sampler"` tag, batch-offset seeds): all thinking-on traces of zebralogic, quality,
contractnli, bamboo, longhealth and longbench2. These rows are treated like the re-seeded answer rows: same
distribution, a different stream. They are written as fresh rows of their item (the current sampler tag; result rows
store no seed, and a fresh row's stream is `item_seed(EvalSpec.seed, item id, salt)`). The only rejections left are
`ids` (the re-encoded text is off by one token from the generated count, so the ids cannot be recovered).

Run 2026-10-21 on the dev pod: lily tree, `KVT_HOT=/root/kvt-traces-stage`. Every placed key equals the
`result_key()` of the matching `qwen8b-task.toml` traces node. Each file went to `/workspace/kvt` with one serial
`kvt push` (the first 8 in one push, the 12 old-sampler files in a second), and the files compare equal after the push.

| eval | train reused / old (key) | val reused / old (key) | still to generate (train + val) |
|---|---|---|---|
| bcb | 564 / 564 (927536d571aef875) | 62 / 62 (b3891195d00ee7b6) | 0 |
| deveval | 450 / 454 (8972e8ff6a07dd4e) | 66 / 66 (f21514c3546c243a) | 4 + 0 |
| math500 | 1279 / 1280 (7450d20dcf40af7d) | 100 / 100 (9f2b222262da53e1) | 1 + 0 |
| qmsum | 1280 / 1280 (ef271a4212732ee5) | 100 / 100 (71a8d8a68544e434) | 0 |
| zebralogic | 464 / 465 (65380969f2bd7008) | 52 / 52 (4e2a32e9e3bc4f5d) | 1 + 0 |
| quality | 1277 / 1280 (9ca4ae3dcfd15468) | 97 / 99 (b92c277910747676) | 3 + 2 |
| contractnli | 1278 / 1280 (e792f33a36f49af6) | 85 / 85 (3fd27c7888a5cf26) | 2 + 0 |
| bamboo | 67 / 67 (7bdd9f877469b5bc) | 7 / 7 (793b89b8961c87de) | 0 |
| longhealth | 160 / 160 (5b6db05c44121dfd) | 40 / 40 (30948898d39118ba) | 0 |
| longbench2 | 15 / 15 (f57267939f4bfde2) | 4 / 4 (683c3d195a51a850) | 0 |

The `served` field records the pinned revision, with gpu / tf / torch set to "unknown" because the old rows did not
record them. The header has `code_commit` "unknown", as the step writes it. None of these fields are keyed.

## Eval ids: dataset x think (rekey_results.py)

Since 2026-10-21 an eval is a dataset under a thinking mode: `quality_off` -> `quality@off`, `quality_think` ->
`quality@on`, `zebralogic` -> `zebralogic@on`, `zebralogic_cot` -> `zebralogic@off`, `deveval` -> `deveval@off`,
`deveval_think` -> `deveval@on`, `<dataset>_traces` -> `<dataset>@traces` (`OLD2NEW` in the script). The eval id is the
result directory and the `eval` field of every result key, so every result file moves and gets a new key; nothing
else in a key changed (the new registry reproduces every old protocol; checked per file).

`rekey_results.py` re-keys `results/<old id>/...` (base, shards, scores, sidecars) to exactly the path, key and header
the new code plans, archives the originals under `<root>/_archive/rekey-eval-ids/` (never deletes), and refuses any
stem whose old key does not recompute from its header or whose bench / version / protocol / globals differ from what
the new code computes. Dry run by default; `--apply` writes. `test_rekey_results.py` tests it (run on the pod).

Dry run 2026-10-21 against `/workspace/kvt` while the ladder pod was still writing (`rekey_dryrun_2026-10-21.txt`):
100 result stems, 370 file renames, 0 refused, 9 writer `.tmp` files left alone. Run it again with `--apply` after the
ladder pod has finished (then `kvt run <pipeline> --replan`: the frozen plans name the old step ids).
