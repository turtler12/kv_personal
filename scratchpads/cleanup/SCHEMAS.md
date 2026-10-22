# kvt on-disk schemas and keys (FROZEN, phase 1)

Owner: P1-ifc; revised by P2-patch (DECISIONS.md 1-9 + ifc_P1-*.md, 2026-10-19) and by R1-config (DECISIONS.md
15-39, extensibility A1 / A2, hidden_constants.md section 3, ifc_*.md of phase 2; 2026-10-19). Types referenced here live in
`kvt/config/schema.py` and the `kvt/*/base.py` files. Change requests go to `scratchpads/cleanup/ifc_<agent>.md`;
never edit this file from a phase-2 agent.

## 0. Conventions

- **Canonical JSON** (`kvt.config.keys.canonical_json`): dataclasses via `dataclasses.asdict` (every field, the `kind`
  tags included), tuples as lists, Mappings (`FrozenMap`) as objects, `sort_keys=True`, `separators=(",", ":")`,
  `ensure_ascii=False`, `allow_nan=False`. Floats use Python `repr` (configs coerce TOML ints to float for float
  fields, so `lr = 1` and `lr = 1.0` hash alike).
- **h16(x)** = `sha256(canonical_json(x).encode()).hexdigest()[:16]`. Every key below is an h16 of the listed object.
- **Never hashed anywhere:** GPU model, GPU count, transformers / torch versions, host, code commit, paths, `n`,
  `screen_n`, shard counts, batch sizes, any `SpeedConfig` field, `PairConfig.layout`, `Placement`, retries, pair /
  map / control *names* (identities are hashed instead). These are RECORDED per row / header / record.
- Timestamps: ISO-8601 UTC strings `"2026-10-19T14:30:00Z"`.
- `text_sha` / `prompt_sha` / `tokens_sha`: sha256 hex, first 16 chars (text: of the UTF-8 bytes; ids: of the canonical
  JSON list of ints). `kvt.data.base.tokens_sha` is `h16` of `[[id, [ids...]], ...]` (canonical JSON, so non-ASCII doc
  ids hash as UTF-8, like every key).
- **Names.** `"none"` is the TOML spelling of None and is never a valid name (model, pair, preset, pipeline, endpoint,
  eval, suite, map, control, plot, prompt set, control preset; `kvt.config.load.check_name`).
- **Key stability (DECISIONS #18).** Configs are tagged unions without filler fields (adapters, stopping rules, data
  kinds, stage 1 / 2, controls) and loss terms are a map whose absent terms are off, so an ADDITIVE variant (a new
  adapter / stop rule / loss term / data kind) never changes an existing canonical JSON, hence never an existing key.
- Every durable file is written to hot first (`kvt/store/atomic.py`: tmp + `os.replace`), then pushed by the single
  writer, which writes `<file>.sha256` (64-hex sha of the whole file) LAST.

## 1. Durable tree (`$KVT_DURABLE`, mirrored from `$KVT_HOT` by relpath)

`<pair>` = `PairConfig.name` = `<source>__<receiver>` (model names). `<model>` = `ModelSpec.name`.

| relpath | content | key |
|---|---|---|
| `data/<pin>/MANIFEST.json` + files | pinned inputs: `generic-mix-v1`, `generic-selfstudy-v1`, task splits, eval dataset caches, DevEval repos, nltk punkt, BCB env refs, QMSum keyfacts, the filter tokenizer (`qwen3-1.7b` tokenizer files, critic #13) | pin name |
| `policy/<receiver>/<answers_key>/header.json` | answer-set header (§4) | answers_key |
| `policy/<receiver>/<answers_key>/index_map.json` | row -> seed index (§4) | |
| `policy/<receiver>/<answers_key>/rows.jsonl` | answer rows, RowLog (§3, §4) | |
| `policy/<receiver>/<answers_key>/_raw/<rid>.json` | raw OpenRouter replies (paid; durable) | |
| `stats/<pair>/<stats_key>/moments.safetensors` + `record.json` | final nu-free fp64 moments, permanent (§5) | stats_key |
| `maps/<pair>/<run_key>/map.safetensors` + `record.json` | SlotMap (§6) + record (§7) | run_key |
| `maps/legacy/<pair>/<rc-hash>/{map.safetensors, record.json, LEGACY.md}` | a migrated read-only map whose recipe the clean code does not reproduce (`MapEntry.legacy_run_key`, DECISIONS #35); `LEGACY.md` lists every recipe difference | legacy run hash |
| `controls/<pair>/<control_key>/weights.safetensors` + `record.json` | control checkpoint (§8) | control_key |
| `results/<eval_id>/<arm_seg>/<result_key>.jsonl` | result RowLog (§3) | result_key |
| `results/<eval_id>/<arm_seg>/<result_key>.shard<i>.jsonl` | result shard i (unioned with the base file) | |
| `results/<eval_id>/<arm_seg>/<result_key>.scores/<scorer>@<version>.jsonl` | score RowLog (§9) | (id, pass, text_sha) |
| `resume/<owner_key>/<job_key>/<name>/{A,B}/` | Checkpoint slots (§10), pushed latest-only; grouped by the owning stats / run / control key | job_key |
| `WRITER` | the one-active-pod claim of the whole durable tree (§12); written straight to durable, never pushed | — |
| `runs/<pipeline>/{plan.json, events.<pod>.jsonl, status.json, logs/<step_id>/<pod>-<attempt>.log, plots/<plot>-<phase>.png}` | runner output (§12) | pipeline name |
| `migration/` | `map_digests.json`, verify reports, the bitwise gate report | — |

`<arm_seg>` = `ArmId.path_segment()`: `native/<model>` (native and qonly arms; the prompt kind is in the key),
`mapped/<pair>`, `control/<pair>`. A mapped / control arm locates its artifact by `ArmId.map_run_key` /
`ArmId.control_key` (path only, never keyed; the digest is keyed). A legacy map (`MapEntry.legacy_run_key`, DECISIONS
#7 / #35) lives at `maps/legacy/<pair>/rc-<12 hex>/` (`kvt.paths.legacy_map_rel`; `legacy` is never a pair name): it
is never fitted or re-keyed, its record holds the identities it was trained with and its `LEGACY.md` how its recipe
differs from the clean code (doc filter, over-cap prompt handling, BOS, truncated answers, ...). It stays evaluable
and plottable. Traces are result RowLogs too: `results/<traces_eval>/native/<receiver>/...`
with `items` = `task_train` / `task_val`.

**Hot only** (`$KVT_HOT/_hot/`, never pushed): `weights/` (HF hub caches; `ModelSpec.hf_cache` `shm` -> /dev/shm, `disk`
-> here), `venv/`, `captures/` (rwridge CaptureSet), `teacher/<receiver>/<teacher_key>.safetensors` (held-out
teachers), `tokcache/`, `scorer_envs/<scorer>@<version>/`, `ratelimit/<endpoint>.lock` + `.next`, `ledger.sqlite`,
`push.sqlite`, `push.lock` (the one-I/O-stream flock), `push_snapshot/`, `restore_displaced/<relpath>.<unix ts>` (hot files
a restore replaced; never deleted), `setup/*.log`, `runner.log` (`kvt.paths` helpers of the same names).

## 2. Keys (`kvt/config/keys.py`)

| key | h16 of | notes |
|---|---|---|
| `identity(m)` | not hashed by itself: `ModelSpec.identity()` = `{hf_id, revision, adapter, adapter_options, tokenizer_id, tokenizer_revision, chat, chat_options, seq_prefix, weights, rope}` | embedded in the keys below; `adapter` / `adapter_options` decide what the slots hold (ext A1 #10) |
| `prompt_sha` | `[[id, assembled_text, thinking], ...]` of a prompt set (`configs/prompts/<name>.toml` + its contexts pin), in row order; `thinking` = the set's per-row flag before the receiver's rule | CONTENT only: the set's name is never hashed, so an equivalent TOML keeps every key and any template / rule / context change moves them (DECISIONS #16) |
| `answers_key` | `{"format": "kvt-answers-v2", "receiver": identity, "prompt_sha", "cap", "thinking_rule", "stop_ids": [...], "seed_rule": {...}, "index_rule", "backend": BackendId.identity(), "globals": {"sampling", "reask"}}` | EXCLUDES the prompt-set name, row count, index-map entries, notes, provenance, the tail ids (implied by identity.chat). `index_rule` decides every row's sample stream (hidden_constants I3). Extending a set keeps its key |
| `stats_key` | `{"format": "kvt-stats-v3", "source": identity, "receiver": identity, "docs_sha", "stride", "context_len", "groups": [FeatureGroup...], "target_cov", "scheme": MOMENTS_SCHEME, "slot_schemes": {"source", "receiver"}, "globals": {"docs"}}` | what the moments are a function of: selection spellings with identical docs (`scan_limit`, `{}` vs an all-family quota) share moments (ext A1 #11); nu-free: nu variants of a recipe share stats; `slot_schemes` = `ModelAdapter.SLOT_SCHEME` of both adapters |
| `run_key` | `{"format": "kvt-run-v3", "method": MethodConfig (stage1 + stage2 + seed, every field), "source": identity, "receiver": identity, "train": {"source": train_identity, "receiver": train_identity}, "slot_schemes": {...}, "docs_sha": stage-1 DocSet sha, "stage2_inputs": mapping or null, "globals": keys.run_globals(method)}` | `stage2_inputs` = the stage-2 data kind's `inputs_key` (`kvt/data/kinds.py`): selfstudy `{"answers": answers_key \| null (student continuations), "prompts": prompt_sha}`; traces `{"train": result_key, "val": result_key}`; corpus `{"docs": doc-set sha}`; null without stage 2. SelfStudyData carries `answers_cap` (DECISIONS #5) and the supervision fields live in `cont`, so the method names its answers and its loss mask. globals = `docs` + `fit` (+ `stage2`; + `traces` on trace data) |
| `result_key` | `{"format": "kvt-result-v2", "eval": eval_id, "bench": bench, "bench_version", "items": "eval"\|"task_train"\|"task_val", "protocol": EvalSpec.protocol(), "arm": arm_fields, "globals": keys.result_globals(spec)}` | `protocol` = mode, format, split, thinking, budgets, sampling profile, `prompt` (the whole `PromptTemplate`: every text the model sees + the answer rule), seed, score_after_think; NOT the fill `order` (DECISIONS #43). globals = `items` (filter tokenizer, namespace, train cap) + `evals` (context cap, retry rule, ...) (+ `sampling` = the sampler + the DECODING model's `ModelSpec.sampling`, + `loop` when the eval generates; + `benches.<bench>` when the bench has limits). `bench_version` covers loader logic only (templates are in `prompt`, limits in globals). `arm_fields`: native/qonly `{"kind", "model": identity, "backend": BackendId.identity()}` (a migrated legacy multi-provider native: the legacy identity); mapped `{"kind": "mapped", "map": digest, "source": identity, "receiver": identity, "map_dtype"}`; control `{"kind": "control", "model": identity, "ckpt": digest}` |
| `control_key` | `{"format": "kvt-control-v2", "control": ControlConfig (resolved from its preset + task + override), "model": identity (trained source), "receiver": identity (teacher / traces), "train": {"model": train_identity}, "data_key": canonical {"train": rkey, "val": rkey} or gold-target sha, "globals": {"stage2", "traces"(, "sft")}}` | `data_key` = the control's `Stage2Data.inputs_key`: the result keys of the target rows it reads (lora_kl: its traces eval; sft `traces`: a traces eval; sft `eval_rows`: a generate eval on `task_train` / `task_val`, first pass + retry merged), or the gold-target sha |
| `score_name` | not hashed: `"<scorer>@<version>"`, version from `kvt.scoring.base.SCORERS` | file name |
| `teacher_key` | `{"receiver": identity, "example": id, "tokens": tokens_sha(prefix + cont), "teacher_topk", "rows": h16(Example.mask)}` (`mask` = one bool per continuation row) | the supervised rows are keyed (ext A1 #5): an `answer` run never reads the stored teacher of a `both` run over the same tokens |
| `step_key` | `{"kind", "out": the node's LOGICAL output key, "extent": {...}}` (no forbidden-field walk: extents are fixed per kind) | `out` = h16 of the config fields the output is a function of (`kvt/pipeline/dag.py`), so the plan is stable before any fit finishes; the step body resolves the content keys (answers / run / result keys) when it runs. A plot's `out` = h16 of the sorted `(result_key, scorer, n)` it reads (plots are leaves; `eval(full)` depends on `score(screen)`). Extent: eval / native / traces `{"n", "phase", "shard"}` (`shard` = `[i, n_shards]` or null); score `{"scorer", "n"}`; answers `{"rows"}`; plot `{"plot", "phase"}`; scorer_env `{"scorer"}`; parity `{"endpoint", "n"}`; weights / stats / fit / control `{}` |
| `step_id` | not hashed: `<kind>/<seg>/...`, e.g. `eval/<pair>/map:sup1k/quality_off/screen`, `fit/<pair>/<map>`, `native/<model>/<eval>/<phase>`, `plot/<plot>/<phase>`, `weights/<model>` (`kvt.config.keys.step_id`) | the human-readable node id: `kvt step --pipeline P <id>`, `plan.json`, log paths |
| `job_key` | `{"kind", "owner": owner key, "inputs": {...}}` | resume unit, under `resume/<owner_key>/<job_key>/`: kind in moments, captures, stage1 (select_k per (k, doc) + NRMSE per doc, under names), stage2 (training state, held-out checks, chunked student rollouts), attn_calib, control; owner = stats_key / run_key / control_key; inputs = e.g. `{"base": digest, "data": Stage2Data.sha}` |
| DocSet `sha` | `kvt.data.base.tokens_sha(train + select)` over `[[id, [ids...]], ...]` | |
| SlotMap digest | §6 | |

**Globals.** `configs/globals.toml` (`GlobalsConfig`) holds the shared rules; each key embeds exactly the sections
its artifact reads (`GlobalsConfig.part`), so editing a section re-keys only those artifacts and nothing else.

**Map resolution is key-neutral.** A pair map's method = preset (a task template filled with the entry's task row of
`methods/_tasks.toml`) -> the pair's `map_override` (dotted, every map) -> `stage1_context_len` remap (preset length ->
pair length) -> the entry's `override`; only the resolved `MethodConfig` is hashed, so moving a value between these
spellings (or between a template and its table) never moves a key.

## 3. RowLog (generic) and result files

File = JSONL. Line 1 = `{"header": {...}}`; every later line = one row object with a string `"rid"` (the dedup key;
first row wins). Writers flush every 32 rows or 30 s and on SIGTERM / atexit. Readers drop a torn LAST line (no
trailing newline or invalid JSON) with a warning, raise `RowLogError` on mid-file corruption, never rewrite a file they
could not read. Shards: `<base>.shard<i>.jsonl` with the same header except `shard`; union = base then shards ascending,
dedup by rid. Failed rows (`finish == "error"`) are never written as done rows.

Result header (`kvt.evals.base.ResultHeader`):
```json
{"header": {"format": "kvt-results-v1", "result_key": "3f2a9c0d1e2b4a5f", "eval_id": "quality_think",
  "bench": "quality_d50q10", "bench_version": "v1", "items": "eval",
  "protocol": {"mode": "generate", "format": "chat", "split": "ctx", "thinking": true, "budget_first": 4096,
               "budget_retry": 8192, "sampling": "think", "prompt": {PromptTemplate}, "seed": 0,
               "score_after_think": false},
  "globals": {"items": {...}, "evals": {...}, "sampling": {...}, "loop": {...}, "benches.quality_d50q10": {...}},
  "arm": {"kind": "mapped", "map": "50ee6faa75361234", "source": {...}, "receiver": {...}, "map_dtype": "bf16"},
  "arm_label": "map:sup1k", "shard": null, "n_shards": 1, "code_commit": "dd434e7e",
  "env": {"gpu": "NVIDIA H200", "tf": "5.20.1", "torch": "2.9.1", "host": "pod-1"},
  "served_pin": null, "created": "2026-10-20T01:02:03Z"}}
```
`globals` = the hashed globals sections (`keys.result_globals`), recorded as hashed. `served_pin` (OpenRouter arms) = `{"slug": "<dated slug>", "provider", "quantization"}` pinned from the first row; a
later row that differs raises `ServedDrift`.

Traces evals (`mode = "traces"`, never scored: `scorer` None): the step extent comes from the consumer (`TraceData` /
control: `n_train` task-train items + `n_heldout` task-val items), not from `EvalSpec.n` / the screen size; `n` bounds the
train items a consumer may ask for. `kvt run --plan` (`kvt.config.validate`) checks every consumer's `trace_tokens`
(+ 64 when thinking) <= `budget_first` (not equality: the plotted MATH-500 / BCB t1024 task maps read the first 1,024
tokens of the 4,096-budget traces). Choice evals have `scorer` None too (the row's `correct` is final).

Result row (`ResultRow.to_json()`; `rid` = `"<id>|<pass>"`):
```json
{"rid": "q17|first", "id": "q17", "doc": "d4", "arm": "map:sup1k", "pass": "first", "pred": "B", "gold": "B",
 "correct": true, "score": null, "finish": "stop", "looped": false, "think_closed": true, "think_tokens": 812,
 "gen_tokens": 903, "prompt_tokens": 20511, "context_tokens": 20390, "max_new": 4096, "text": "...", "gen_ids": null,
 "option_nll": null, "option_mass": null, "sampler": "continuous-v1",
 "served": {"revision": "b968826d...", "gpu": "NVIDIA H200", "tf": "5.20.1", "torch": "2.9.1"}}
```
Choice rows: `finish`, `text`, `max_new`, `sampler` = null, token counts as computed (gen 0), `option_nll` (option_nll
format) or `option_mass` (letters). Retry rows: `pass = "retry"`, `max_new` = the retry budget actually used,
the item stream is `item_seed(EvalSpec.seed, id, salt)` with salt `""` (first pass) and
`"retry_of_max_new=<budget_first>"` (retry; old `reason.py:1017-1019`). OpenRouter arms send
`item_seed(...) % (2**31 - 1)` as the request seed (provider-side sampling; recorded, not reproducible). `gen_ids` =
the generated ids (stop id kept when finished) on every row over TASK items: traces rows and generate rows on
`task_train` / `task_val` (SFT `eval_rows` targets train on them as generated); migrated rows without ids carry the
re-encoded text (the old trace builder's re-tokenisation). Eval-set rows never carry `gen_ids`. `think_closed` /
`think_tokens` come from `ChatFormat.split_turn` (DECISIONS #17).

## 4. Answer sets (`policy/<receiver>/<answers_key>/`)

`header.json` = `kvt.gen.base.AnswerSetHeader` as JSON (immutable once written):
```json
{"format": "kvt-answers-v1", "receiver": "qwen3-8b", "receiver_identity": {...}, "prompt_set": "generic-selfstudy-v1",
 "prompt_sha": "a1b2...", "cap": 1024,
 "sampling": {"think": {"temperature": 0.6, "top_p": 0.95, "top_k": 20},
              "nothink": {"temperature": 0.7, "top_p": 0.8, "top_k": 20}},
 "thinking_rule": "toggle", "chat": "qwen3", "chat_options": {},
 "tail_ids": {"think": [151645, 198, 151644, 77091, 198], "nothink": [...]}, "stop_ids": [151643, 151645],
 "seed_rule": {"fn": "item_seed", "seed": 0, "item_id": "str(seed_index)", "salt": ""},
 "index_rule": "legacy_fit_order(n_train=1280,n_heldout=100)", "backend": {"kind": "hf"},
 "answers_key": "...", "notes": [], "created": "..."}
```
- **cap comes from the recipe, sampling from the receiver.** A stage-2 recipe names its set: `SelfStudyData.answers_cap`
  = `cap`; `sampling` = the receiver's `ModelSpec.sampling` (its card's profiles, keys `think` / `nothink`; a row uses
  its flag's entry under `thinking_rule`), recorded in the header and hashed through the key's globals `sampling`
  section (`{sampler, think, nothink}`; no-op `min_p` / `presence_penalty` = 0 left out of the canonical JSON).
  Canonical sup1k cap 1024; the 8B set (cap-4096 turns, truncated) is named by `answers_cap = 4096` in the 1.7B->8B and
  4B->8B pairs.
- **cap vs training length.** `cap` caps tail + turn tokens (legacy `cont_len`); row r's generation budget is
  `cap - len(tail_ids[flag_r])`. Stage 2 requires `ContinuationConfig.length <= cap` and truncates the stored turn to
  `length` (tail included), so the sampled length is a separate setting from the trained length. The 1.7B->8B
  `G2n8sup1k` set is migrated with `cap = 4096` and `notes = ["answers truncated from cap 4096"]`.
- **Seed rule (critic #8).** Row r is sampled from the stream `item_seed(seed, str(seed_index[r]), salt)` (local
  backend). `index_map.json` = `{"rule": index_rule, "seed_index": {"<row id>": int, ...}}`, written atomically and only
  ever GAINS entries (an existing entry never changes). Legacy-migrated sets: `index_rule =
  "legacy_fit_order(n_train=1280,n_heldout=100)"` = the position in the old fit's `[train..., heldout...]` list:
  prompt rows 100..1379 (train) -> 0..1279, prompt rows 0..99 (held-out) -> 1280..1379, written out per row. New sets:
  `"prompt_order"` = the row's position in the prompt set. Extension appends rows with new indices from the same rule;
  rows never move. OpenRouter sets: `seed_rule = {"fn": "provider", "request_seed": "item_seed(0, str(seed_index)) %
  (2**31 - 1)"}` (sent, but sampling is provider-side) and the same index map.
- `thinking_rule`: `toggle` = per-row flags of the prompt set; `always` / `never` = every row on / off.
- `rows.jsonl` = RowLog, header line `{"header": {"format": "kvt-answers-rows-v1", "answers_key": "..."}}`, rows =
  `kvt.gen.base.AnswerRow`:
```json
{"rid": "code-17~x3", "seed_index": 117, "prompt_sha": "...", "thinking": false, "ids": [...], "text": "...",
 "finish": "stop", "prompt_tokens": 7012, "gen_tokens": 388,
 "served": {"revision": "...", "gpu": "NVIDIA H200", "tf": "5.20.1", "torch": "2.9.1"}}
```
  `ids` = generated ids after the tail (stop id kept when `finish == "stop"`; OpenRouter: re-tokenised text).
  The legacy GLM mixed-provider set is migrated with `backend = {"kind": "legacy-multi-provider", "endpoints":
  [identity, identity]}` (`BackendId(kind="legacy", endpoints=...)`, built by `BackendId.legacy_set` from the pair's
  `BackendsConfig.legacy`; read-only: generation refuses it) and
  `notes = ["legacy-multi-provider: z-ai/fp8 + sail-research/fp8"]`; rows keep their per-row `served.provider`.
  The endpoint list is declared per pair in `BackendsConfig.legacy` (`answers` / `native:<model>` -> endpoint names, in
  identity order; the GLM pair: `glm5.3-zai-fp8`, `legacy-glm5.3-sail-research-fp8`). Endpoints with `legacy = true`
  exist only for such rows: no pair backend may name them.
- **OpenRouter request fields.** A thinking-on request sends `reasoning = {**endpoint.reasoning, "effort": effort}`
  (effort omitted when None; `reasoning` holds the other provider parameters as typed, e.g. `{"max_tokens": 1024,
  "exclude": true}`); a thinking-off request sends `{"enabled": false}`. `thinking_modes` (what the provider honours)
  and `reasoning_returned` (`full` | `summary` | `none`) are capabilities checked by `kvt.models.thinking`
  (DECISIONS #23); a row served in the wrong mode is `ServedDrift`. Re-asks (`globals.toml [reask]`, hashed): an empty
  answer after `finish=stop` is asked again and accepted from attempt `empty_accept_from`; an answer-set turn cut at its
  budget that re-tokenises short of the cap is asked again with `cut_extra` more tokens, at most `cut_rounds` times. `model` is
  None for scorer-only endpoints (the QMSum judge). Paid calls (answer sets / natives on an `openrouter:` backend,
  parity, the judge) need `PipelineConfig.allow_paid`.
- **Thinking per row.** The header's `thinking` per row = the prompt set's flag mapped through the receiver's rule
  (`kvt.models.thinking.prompt_row_thinking`: toggle = per row, always = on, never = off), recorded, so GLM's "all rows
  on" is a recorded consequence. OpenRouter rows also store the `reasoning` and `content` texts; `ids` = the turn
  rebuilt with `ChatFormat.join_turn` and re-tokenised.
- `prompt_set` in the header is the set's NAME (recorded, not hashed); `prompt_sha` is its content sha (§2).

## 5. Stats (`stats/<pair>/<stats_key>/moments.safetensors`)

fp64 tensors per feature group `g` (name e.g. `k`, `v`, `rope_k+latent`) and per target slot `s` it feeds
(feature layout: `kvt/stats/base.py` docstring, slot-major then layer):

| tensor | shape |
|---|---|
| `{g}.G` | [D, D] sum x x^T |
| `{g}.xs` | [D] sum x |
| `{g}.C.{s}` | [D, Lt_s * w_s] sum x y^T (target layers in `Slot.layers` order) |
| `{g}.ys.{s}` | [Lt_s * w_s] |
| `{g}.yy_diag.{s}` | [Lt_s * w_s] sum y^2 |
| `{g}.yy_block.{s}` | [Lt_s, w_s, w_s] (only with `target_cov`) |

`__metadata__["kvt"]` = canonical JSON `{"format": "kvt-stats-v2", "stats_key", "scheme": "stream-bf16round-fp64-v1",
"slot_schemes": {"source", "receiver"}, "docs": DocSetConfig (recorded, not keyed), "docs_sha", "stride",
"context_len", "n_docs", "target_cov", "groups": [{"name", "slots", "layers", "widths", "n"}], "targets": {"<slot>":
{"layers": [...], "width": w}}, "source": identity, "receiver": identity}`. The record's provenance adds the doc-set
tokenizer (`tokenizer_id@revision` + fingerprint), `strip_dtype` (fp32 then rounded, DECISIONS #24 B1), the resolved
`prefill_chunk`, `moments_device` and docs per forward. Features are
rounded to bf16 before accumulation. Train docs only (held-out docs are re-prefilled by select_k / NRMSE).
`record.json` = the same JSON + provenance (§7 provenance block) + `migrated_from` when converted (critic #18).
Mid-pass state: the same tensor names inside a Checkpoint (`job_key` kind `moments`), state `{"docs_done": k,
"n": {"<g>": n}}`.

## 6. SlotMap (`maps/<pair>/<run_key>/map.safetensors`, `kvt-slotmap-v1`)

Tensor names per (target layer t, target slot s), fp32: `L{t}.{s}.W` [d_in, d_out], `L{t}.{s}.x_mean` [G, d_in],
`L{t}.{s}.y_mean` [d_out], `L{t}.{s}.mlp.up` [d_in, h], `L{t}.{s}.mlp.b1` [h], `L{t}.{s}.mlp.down` [h, d_out]
(optional ones absent when None). `__metadata__` = `{"format": "kvt-slotmap-v1", "digest": "<h16>", "artifact_json":
canonical JSON}` with
```json
{"source": identity, "receiver": identity, "n_target_layers": 36,
 "layers": [{"target_layer": 0, "target_slot": "k", "inputs": [[0, "k"], [1, "k"]], "heads": 8, "d_in": 2048,
             "d_out": 1024, "x_mean_groups": 1, "y_mean": true, "mlp": null}],
 "meta": {"method": {...}, "run_key": "...", "map_name": "sup1k", "provenance": {...}}}
```
`mlp` = `{"hidden": h, "activation": "gelu_erf"}` when present; `x_mean_groups` = G or null.
**Digest** = h16-style sha256 (first 16 hex) over: the bytes of `"kvt-slotmap-v1"`, then canonical JSON of
`{"source", "receiver", "n_target_layers", "layers": [structure...]}` (no `meta`), then per layer in order each tensor
as contiguous little-endian fp32 bytes in the order W, x_mean, y_mean, mlp.up, mlp.b1, mlp.down. `meta` is saved but
never digested. Eval apply: per-head einsum (`kvt/maps/artifact.py` docstring, critic #7).

## 7. Map record (`maps/<pair>/<run_key>/record.json`)

```json
{"format": "kvt-map-record-v1", "run_key": "...", "digest": "...", "pair": "qwen3-1.7b__qwen3-8b", "map_name": "sup1k",
 "preset": "kvlingo", "override": {...}, "map_override": {...}, "stage1_context_len": {...},
 "method": {MethodConfig as canonical JSON},
 "source": identity, "receiver": identity, "train": {"source": {...}, "receiver": {...}},
 "slot_schemes": {"source": "...", "receiver": "..."}, "docs_sha": "...", "stage2_inputs": {...},
 "tokenizer_fingerprint": "<h16>", "trained_max_tokens": 32768,
 "rope": {"<model>": {"<slot>": RopeSpec provenance hash (rope_selfcheck, DECISIONS #24 R3)}},
 "stage1": {Record: k decision (NLL per candidate), NRMSE per slot, intercept choice per slot, layer scorer},
 "stage2": {Record: curve [[step, kl]...], best_step, stopped_at, stop_reason, rule,
            "data": {"rows": n, "skipped_over_cap": [ids], "dropped_unclosed": [ids], "truncated_to_length": n,
                     "trace_filters": {"looped": n, "empty": n}}} | null,
 "provenance": {"code_commit": "...", "gpu": "NVIDIA H200", "gpus": 1, "tf": "5.20.1", "torch": "2.9.1",
                "host": "...", "started": "...", "finished": "..."},
 "migrated_from": null}
```
`tokenizer_fingerprint` = `kvt.models.registry.tokenizer_fingerprint` of the shared source / receiver tokenizer
(`--plan` refuses a pair whose fingerprints differ, DECISIONS #20). `trained_max_tokens` = the longest sequence the
map was trained on (stage-1 `context_len`, stage-2 `context_len`); the plot footer prints "trained <= L tokens"
(DECISIONS #32). The stage-2 data counts are the one-rule records of DECISIONS #35 / #27 (over-cap prompts skipped,
unclosed think blocks dropped under `supervise = "answer"`).
Migrated maps: `migrated_from = {"path": "<legacy path>", "legacy_digest": "...", "legacy_run_hash": "rc-...",
"converter": "kvt.migrate ...", "notes": [...]}`; `method.seed` of legacy unseeded runs is recorded in `notes`, the
record's `method` holds the field values the preset reproduces. Every migrated map's notes record that it was trained
on the old doc set (the double Qwen-count filter, DECISIONS #34). A migrated map whose recipe the clean code does not
reproduce lives under `maps/legacy/<pair>/<rc-hash>/` with `LEGACY.md` (§1).

## 8. Control checkpoint (`controls/<pair>/<control_key>/`)

- `weights.safetensors`:
  - LoRA (`lora_kl`, `sft` mode `lora`): `lora.<module path>.A` [in, r] and `lora.<module path>.B` [r, out], fp32,
    unmerged; scale = alpha / rank. An early-stopped `lora_kl` that selects step 0 stores no tensors
    (`selected_step = 0`: the arm equals the source native).
  - Full (`sft` mode `full`): the trained model's parameters under their HF names, in the model's own dtype (bf16 for
    every real model; master weights fp32 in training).
  - Merge rule (eval): `W <- (W.float() + (alpha / rank) * (A @ B)^T).to(W.dtype)`, one rounding (one rule for
    lora_kl and sft LoRA).
  - `__metadata__` = `{"format": "kvt-control-v1", "kind": "lora" | "full", "digest": "<h16>", "structure":
    canonical JSON {"kind", "rank", "alpha", "targets", "names": [sorted tensor names], "dtypes": {...}}}`.
- **Digest** = sha256 first 16 hex over `"kvt-control-v1"` + canonical structure JSON + tensor bytes in sorted name order.
- `record.json` = `{"format": "kvt-control-record-v1", "control_key", "digest", "pair", "name", "control":
  ControlConfig, "preset", "override", "model": identity, "receiver": identity, "data_key", "selected_step" (lora_kl)
  or "epochs" (sft), "curve", "dropped": {"looped": [ids], "out_of_budget": [ids], "unclosed": [ids]},
  "provenance", "migrated_from"}`. SFT: the stored weights are the checkpoint after `checkpoint_epoch` epochs
  of the `epochs`-epoch schedule; the record lists dropped target ids (looped; out of budget with `finished_only`). Eval arm `control:<name>` = the source + these weights
  (`kvt.controls.finetune.apply_control`).

## 9. Score files (`<result_key>.scores/<scorer>@<version>.jsonl`)

RowLog. Header `{"header": {"format": "kvt-scores-v1", "result_key", "scorer": "<name>@<version>",
"harness_lock": "<12 hex env hash>" | null, "settings": globals [scorers.<name>], "created"}}`. `harness_lock` = the old `env_hash` formula (sorted dist-info
names + sha256 of the worker file, first 12 hex; workers kept byte-equal), so a rebuilt BCB / MATH environment
reproduces the plotted legacy locks (`bcb-score-v1+env-31ee2bc7f098` -> `31ee2bc7f098`). DevEval (no legacy lock)
also hashes the time-pin file sha, the unpinned egg repos and the venv interpreter version
(`kvt.scoring.harness.deveval_extra`); migrated DevEval score files compute theirs with
`kvt.scoring.harness.lock("deveval", env)`. The lock is always 12 hex. Rows = `kvt.evals.base.ScoreRow.to_json()`:
```json
{"rid": "q17|first|9a8b7c6d5e4f3a2b", "id": "q17", "pass": "first", "text_sha": "9a8b7c6d5e4f3a2b",
 "scorer": "deveval@v2-clean", "harness_lock": "31ee2bc7f098", "correct": true, "score": 1.0, "detail": {}}
```
A result row is scored iff a score row with the same (id, pass, text_sha) exists; the reader joins on that and counts
unscored rows as pending. Scorer versions are code constants in `kvt/scoring/base.py` `SCORERS` (name -> module,
version, legacy version, harness, endpoint): `letter@v1`, `deveval@v2-clean` (legacy `deveval-score-v2-clean`),
`bcb@v1` (legacy `bcb-score-v1`; its old `+env-<hash>` suffix becomes `harness_lock`), `math500@v1` (legacy
`math500-score-v1`), `qmsum_judge@v1` (legacy `qmsum-score-v1`, endpoint `qmsum-judge-gemini-2.5-flash`). A scorer
module decorates its score function with `@kvt.scoring.base.register_scorer(NAME)`. A mixed `harness_lock` within one
plotted group refuses that group (critic #21). `score_after_think` scorers score the text after the think block.

## 10. Checkpoint A/B slots (`resume/<owner_key>/<job_key>/<name>/{A,B}/`)

Each slot: `tensors.safetensors`, `state.json` (floats as `float.hex` where bit-exact resume matters), and `SLOT.json`
written LAST: `{"seq": int, "job_key", "name", "fields": {...}, "files": {"tensors.safetensors": sha256,
"state.json": sha256}, "saved": "..."}`. `save` writes into the slot that does NOT hold the highest valid seq (deleting
that slot's `SLOT.json` first), then the files, then `SLOT.json` with seq + 1. `load` returns the valid slot (sidecar
present, file shas match, `fields` equal) with the highest seq, else None. A `fields` mismatch is a clean start that
keeps the old files. Push copies a slot only after its `SLOT.json` exists (latest-only, A/B: a torn push never destroys
the last good state). Units: moments every `moments_checkpoint_docs` docs; stage1 = select_k per (k, doc) + NRMSE per
doc (names `select_k`, `nrmse-<tag>` in one unit); stage 2 at every held-out check or every `SpeedConfig.ckpt_every_s`
(params, AdamW, best snapshot, tracker, step) + student rollouts in chunks; attn_calib per (layer group, per-layer
step) + snapshots. `Step.resume_rels()` = the step's `resume/<owner_key>/` units; restore copies `runs/<p>/` first,
then the inputs, outputs and resume rels of every step not done.

## 11. Ledgers

`_hot/ledger.sqlite` (runner; advisory, `Step.done()` decides):
```sql
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);   -- schema, pipeline, pipeline_path, runner_pid, pod, plan_sha,
                                                        -- stop:<step_id> = finalize | pause, stop_runner
CREATE TABLE steps(
  step_key TEXT PRIMARY KEY, kind TEXT NOT NULL, phase TEXT,
  status TEXT NOT NULL CHECK (status IN ('pending','ready','running','done','failed','blocked','paused')),
  attempt INTEGER NOT NULL DEFAULT 0, pid INTEGER, pgid INTEGER, gpus TEXT,     -- gpus: JSON list of device ids
  started REAL, heartbeat REAL, finished REAL, rc INTEGER, error TEXT, log TEXT);
CREATE TABLE knobs(step_key TEXT NOT NULL, knob TEXT NOT NULL, value TEXT NOT NULL,   -- resolved / halved "auto" knobs
  PRIMARY KEY (step_key, knob));
CREATE TABLE events(id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, step_key TEXT, event TEXT NOT NULL,
  detail TEXT);                                                       -- detail: JSON
```
Heartbeat every `globals.toml [runner] heartbeat_s` (30 s); a dead pid or a heartbeat older than `stale_after_s` (300 s)
requeues the step. Retries: `PipelineConfig.retries`, backoff from `retry_backoff_s`. One runner per pod: `kvt run`
refuses while another live runner owns the ledger.

`_hot/push.sqlite` (push ledger; replaces rsync quick checks on geesefs):
```sql
CREATE TABLE files(relpath TEXT PRIMARY KEY, size INTEGER NOT NULL, mtime_ns INTEGER NOT NULL, sha256 TEXT NOT NULL,
  pushed REAL NOT NULL);
```
A file is pushed when its (size, mtime_ns) differs from the row; growing JSONL files are re-copied whole from a local
snapshot. Push never truncates: a durable file is replaced only when its sha equals the last pushed sha or it is a byte
prefix of the hot file; the push thread re-checks WRITER before each batch. Never deletes.

## 12. Runner output (`runs/<pipeline>/`)

- `<durable>/WRITER` (one per durable tree, not per pipeline; DECISIONS #3; `kvt.paths.writer_path`): `{"pipeline":
  "<name>", "pod": "<id>", "host", "pid", "heartbeat": "...", "takeover_of": null | "<pod>"}`. One active pod per
  durable tree; a second pod refuses unless `--takeover` (critic #15). Written straight to durable by
  `kvt/store/writer.py` (the one exception to hot-first writes; `paths.pushable("WRITER")` is False).
- `plan.json`: the frozen plan (step ids, kinds, deps, logical output keys); `kvt run --replan` diffs against it.
- `events.<pod>.jsonl`: one JSON per event `{"ts", "step_id", "event", "attempt", "detail"}` (start, done, fail,
  retry, oom_halve, push); one file per pod (`kvt.paths.pod_id`: `$KVT_POD`, else the host name).
- `status.json`: the last `kvt status --json` snapshot.
- `logs/<step_id>/<pod>-<attempt>.log`; `plots/<plot name>-<screen|full>.png` (+ `.json` table of the plotted
  numbers and the plot's inputs sha).

## 13. Data pins (`data/<pin>/MANIFEST.json`)

`{"pin": "generic-mix-v1", "files": [{"path": "generic-mix-v1.jsonl", "size": 123, "sha256": "..."}], "source":
"<how it was built / fetched>", "created": "...", "provenance": {...}}`. The `provenance` block is REQUIRED (a pin
without one is refused): every value baked into the data at build time (DECISIONS #33 (b); hidden_constants.md
section 3.3), verified on load and shown by `kvt show`, never re-derived silently.

- **Pools** (`generic-mix-v1`): JSONL rows `{"row", "id", "text", "family", "n_tokens"}` in the old file-slot order
  (`row` = the slot, part of the selection key); `n_tokens` = the stored Qwen3-1.7B count (recorded; eligibility uses
  each model's own tokenizer, DECISIONS #34). Provenance includes `selection = {"namespace": "qwen3-kv-transfer-v1",
  "dataset_name": "kvt-domain/generic-mix-v1", "split": "train"}` (the selection-key parameters the pool reader
  requires), `doc_tokens`, `joiner`, `count_tokenizer`, `max_chars`, families / docs per family / interleave,
  `n_slots`, salt, side split, candidates, base exclusion, sources (real shard lists), filters, decontamination.
- **Prompt-set contexts** (`generic-selfstudy-v1`, file `contexts.jsonl`): rows `{"id", "family", "context", "fill"}`
  in prompt order (`fill` = the template fill values, e.g. `{"speaker": "Speaker 3", "topic": "..."}`); the
  instructions, thinking flags, assignment rule and assembly come from `configs/prompts/<name>.toml` (DECISIONS #16),
  whose `[provenance]` table this pin's provenance block must equal. Converted from the legacy
  `generic-selfstudy-v1.jsonl` (sha256 41ee9cde...): context = the prefix without the Qwen head and without the
  trailing `"\n\n" + instruction`.
- **Task splits** (`taskdata/<bench>-v1`): provenance `count_tokenizer`, `max_doc_tokens`, `doc_text_format`,
  `val = {frac, min, max, seed}`, `item_order_seed`, `train_cap`, `dedupe`, `eval_overlap`, `source_filters`.
- **Eval data**: `eval-raw` (the old `$HF_HOME/kvt-raw` layout: bamboo, longbench2, reason (ZebraLogic, MATH-500,
  BCB parquet), qmsum release + manifest, deveval / bcb frozen eval files, taskdata, deveval repos + constraints +
  nltk punkt) and `eval-hf-datasets` (the datasets cache of HellaSwag, PIQA, ARC, QuALITY, ContractNLI / LongHealth
  parquet); `EvalSpec.data` names the pins an eval reads (restored for its steps). Scorer pins: `bcb-env`
  (`bcb_venv_freeze.txt`, `KEYS.json`), `qmsum-keyfacts` (`keyfacts_gemini-2.5-flash.json`). The filter tokenizer
  (`qwen3-1.7b` tokenizer files) lives in that model's weights cache on every pod (critic #13).

## 14. Config files (`configs/`)

Two layers (SPEC section 2):
- `globals.toml` (GlobalsConfig): `docs`, `items`, `fit`, `stage2`, `traces`, `sft`, `sampling`, `loop`, `evals`,
  `reask`, `plot`, `runner`, `benches.<bench id>`, `scorers.<name>`. Loaded once per config root.
- Run configs (real choices only): `models/<name>.toml` (ModelSpec, `label` = plot name), `openrouter.toml`
  (OpenRouterEndpoint per table), `prompts/<name>.toml` (PromptSetConfig), `methods/<preset>.toml` (MethodConfig;
  `_*.toml` = shared bases, `extends` takes a list; `<method>-task.toml` = ONE task template per method, filled from the
  per-bench table `methods/_tasks.toml`), `controls/<preset>.toml` (control task templates: `lora-r3`, `lora-r32`,
  `ft-distill`, `ft-gold`; per-template task columns in `[tasks.<key>]`), `evals/*.toml` (EvalSpec per table, a
  file's shared fields in its `[defaults]`, `[defaults.prompt]`, `[<id>.prompt]` per eval; `suites.toml`),
  `pairs/<source>__<receiver>.toml` (PairConfig: `arms`, `[backends]`, `[maps.<name>]` = preset + evals (+ override,
  legacy_run_key, tasks), `[controls.<name>]` = preset + tasks + evals (+ override), `[evals]` = the selection;
  optional `layout` (one GPU), `stage1_context_len`, `map_override`, `speed`), `pipelines/<name>.toml`
  (PipelineConfig; plots are `kind = "pair" | "ladder"`). An entry with `tasks = [...]` expands to one entry per task,
  named by its key with `{task}` replaced. Cross-file rules: `kvt/config/validate.py`.

## 15. Legacy field map (old run configs -> these schemas)

```text
Map from the old ``kvt/runconfig.py`` (``BaseFit``, ``CalibStage``, ``DistillStage``, ``RunConfig``),
``kvt/distill.py`` ``DistillConfig``, ``kvt/attn_calib.py`` ``AttnCalibConfig``, ``kvt/rwridge.py`` ``RWRidgeConfig``,
``kvt/sft_small.py`` / ``kvt/reason_sft.py`` CLI flags and the ``KVT_*`` env knobs to the new fields.
"DROPPED" = removed per the user decisions in PLAN.md / DECISIONS.md (no compat code anywhere); a legacy map whose
recipe used a dropped behaviour is migrated read-only with the difference written in its ``LEGACY.md`` (#35).

``RunConfig``
  method ``ridge``             -> stage1 ``TopkRidgeConfig``, stage2 None
  method ``rwridge``           -> stage1 ``RwridgeConfig``, stage2 None
  method ``heterofold``        -> stage1 ``RecolorConfig`` + stage2 ``AttnCalibConfig``
  method ``ridge_distill``     -> stage1 ``ReldepthRidgeConfig`` + stage2 ``KLDistillConfig``
  base                         -> ``<stage1>.docs`` (``DocSetConfig``)
  learned                      -> ``MethodConfig.stage2``
  ridge_lambda                 -> ``<stage1>.lam`` (explicit per stage-1 config; 0.01 in every kept recipe)
  k_candidates                 -> ``TopkRidgeConfig.k_candidates`` / ``RwridgeConfig.k_candidates``
  kv_nu                        -> ``ReldepthRidgeConfig.nu``
  kv_center_ridge              -> ``ReldepthRidgeConfig.center``
  seed                         -> ``MethodConfig.seed`` (required int; legacy ``None`` = unseeded exists only in
                                  migrated map records)
  store_tag, legacy_id, legacy_v1_doc_order, _preset, _flags        DROPPED (keys are hashes of resolved configs)
  standardize (threaded, always False)                              DROPPED
``BaseFit``
  corpus ``domain:generic-mix`` -> ``DocSetConfig(source="pool", name="generic-mix-v1")``
  corpus ``task:<bench>``       -> ``DocSetConfig(source="task", name="<bench>")``
  corpus ``fineweb`` / ``domain:<other>`` / ``evalmatched:<c>``    DROPPED (corpus code deleted; FineWeb-like
                                  sources come back as ``source="hf"`` or a ``families`` filter on the pool)
  n_train, n_select, context_len, stride, scan_limit, token_cap  -> same names on ``DocSetConfig``
  draw_len, extra_pool, reseed, chat_wrap, dedupe                 DROPPED (default in every kept recipe)
  bos                          -> DROPPED; replaced by ``ModelSpec.seq_prefix`` (raw sequences only)
  the pool eligibility "stored Qwen3-1.7B count AND own count >= L" DROPPED: own tokenizer only (DECISIONS #34)
``CalibStage`` / ``AttnCalibConfig`` (HeteroFold stage 2)
  n_train, n_heldout, context_len (cal_train, cal_heldout, cal_seq_len) -> ``AttnCalibConfig.data``
                                  (Trace | SelfStudy | Corpus; the generic recipe trains on the KVLingo self-study
                                  examples, DECISIONS #37)
  epochs, rank, tail_window, lr, weight_decay, grad_clip, init_std, key_kl_weight, key_out_weight, value_eps,
  item_views                   -> same names on ``AttnCalibConfig``
  warmup_frac                  -> ``AttnCalibConfig.warmup_steps`` (old ``max(1, int(frac * n * epochs))``, written out)
  es_continuation              -> ``AttnCalibConfig.cont.length`` (the end-to-end held-out KL span)
  stopping / es_patience / es_min_delta -> ``AttnCalibConfig.stop`` (``EarlyStop`` | ``FixedBest``)
  es_eval_every                -> ``AttnCalibConfig.snapshot_every`` (per-layer steps between whole-map snapshots)
  the selection metric implied by stopping (fixed_best = per-layer attention loss, early_stop = e2e KL)
                               -> ``AttnCalibConfig.select_metric``
  doc_overlap                  -> ``CorpusData.doc_overlap``
  data ``corpus`` | ``traces`` -> ``CorpusData`` | ``TraceData``;  trace_tokens -> ``TraceData.trace_tokens``
  max_train_docs (smoke cap), draw_len / cal_draw_len             DROPPED
``DistillStage`` / ``DistillConfig`` (KVLingo stage 2)
  n_train / distill_docs, n_heldout / heldout_docs, context_len / distill_seq_len -> ``KLDistillConfig.data.*``
  data ``reasoning:generic-selfstudy`` -> ``SelfStudyData(prompts="generic-selfstudy-v1")``; ``traces`` ->
                                  ``TraceData``; ``corpus`` -> ``CorpusData``
  steps, eff_batch, lr, weight_decay, grad_clip -> ``OptimConfig``; lr_schedule -> ``.schedule``
  warmup_frac                  -> ``OptimConfig.warmup_steps`` (old ``max(1, int(frac * steps))``, written out)
  AdamW betas / eps (hard-coded 0.9 / 0.999 / 1e-8) -> ``globals.toml [stage2]``
  rank / distill_rank          -> ``LowRankAdapter.rank`` (or ``MlpAdapter.hidden``; legacy hidden = rank)
  init_std / distill_init_std, train_means, distill_alpha -> ``LowRankAdapter.init_std / .train_means / .alpha``
  adapter ``linear`` | ``mlp`` | ``full`` -> ``LowRankAdapter`` | ``MlpAdapter`` | ``FullAdapter``
  continuation / continuation_len -> ``ContinuationConfig.length`` (traces: == ``TraceData.trace_tokens``)
  continuation_source ``policy`` -> ``cont.source="stored"`` (the answer set); ``student`` -> ``"student"``;
                                  ``next`` -> ``"document"`` (corpus only); ``repeat`` DROPPED
  continuation_mode            -> ``ContinuationConfig.mode``
  heldout_source               -> ``HeldoutConfig.source``
  the whole-turn loss mask     -> ``ContinuationConfig.supervise = "both"``, ``window = "turn_prefix"`` (DECISIONS #15)
  chat_layout ``prompt``       -> implied by ``SelfStudyData``; ``transcript`` DROPPED
  min_response                 DROPPED
  eval_every                   -> ``HeldoutConfig.every``; stopping / es_patience / es_min_delta -> ``StopConfig``
  the held-out selection path chosen by data kind (fp32 training path vs bf16 eval bridge) -> ``HeldoutConfig.path``
  teacher_topk, divergence, loss_kl -> ``LossConfig.terms["kl"]`` (``KLTerm``)
  loss_attn_out, loss_attn_map, loss_hidden, loss_every -> ``LossConfig.terms["attn_out" | "attn_map" | "hidden"]``
                                  (absent = off; ``layer_every`` per term; they need ``Capability.ATTENTION_PROBS``)
  the per-example-mean reduction -> ``LossConfig.reduce``
  doc_overlap                  -> ``CorpusData.doc_overlap`` (selfstudy / traces: DROPPED, it was a no-op there)
  prefix_mix, pair_shuffle     -> ``CorpusData.prefix_mix / .pair_shuffle``
  trace_target ``model``       -> implied by ``TraceData`` (receiver traces); ``gold`` -> ``SftControl.target`` only;
                                  ``8b_filt`` DROPPED
  trace_loss ``kl`` implied; ``ce`` DROPPED
  the trace-row filters (looped / empty dropped, out of budget kept, trailing stop ids stripped on thinking-off
  benches)                     -> ``globals.toml [traces]``
  over-cap self-study prompts (Qwen raised, other families kept) DROPPED: one rule, skip + count (DECISIONS #35)
  key_renorm                   DROPPED
  teacher, adapter_skip, cw_eps, anchor_alpha, decoder_lora_rank, split_at_context, freeze_map   DROPPED (big->small)
  max_train_docs, draw_len / distill_draw_len                     DROPPED
  nu, center_ridge (stage-1 knobs inside DistillConfig) -> ``ReldepthRidgeConfig.nu / .center``
GLM ``glm5_map`` index intercept "fit both, keep lower held-out NRMSE" -> ``ReldepthRidgeConfig.intercept = {index =
  "auto"}``; the per-slot ``"none" | "fit" | "auto"`` is a general knob. Solve dtypes (hard-coded float32), lambda
  scaling, layer ties and rounding -> ``globals.toml [fit]``.
Recolor (``mapper.fit_heterofold*``): hard-coded radius 4, jitter 1e-6, solve float32 -> ``RecolorConfig``.
``RWRidgeConfig`` gamma, clip_min, clip_max, min_gap, query_every, sinks -> ``RwridgeConfig``; query_block (memory
  bound, exact) -> ``SpeedConfig.rw_query_block``. Layer-scoring probe lambda 1e-6 -> ``TopkRidgeConfig.score_lam``;
  the scored slots (key + value R^2 averaged) -> ``score_slots``. k selection: lowest held-out NLL, then smaller k
  (DECISIONS #36; the old cosine / mapping-time tie-breaks DROPPED).
Controls: ``reason_sft --task`` (A+LoRA KL) -> ``LoraKLControl``; ``sft_small train`` -> ``SftControl`` (--mode,
  --target, --kd, --kd-weight, --lr, --epochs, --eff-batch, --rank, --alpha, --dropout, --seed, --finished-only ->
  ``finished_only``; the per-epoch checkpoint picked by val -> ``checkpoint_epoch``; the task-train items ->
  ``n_train``). ``--fold`` (DevEval CV) DROPPED; target ``gold`` -> ``"gold"``; ``8b_s0`` (the task map's own
  first-pass trace file) -> ``"traces"`` (DevEval / QMSum) or ``"eval_rows"`` (MATH-500 / BCB, whose 8b_s0 rows
  were merged with the seed-0 out-of-budget retry); ``8b_think`` -> ``"eval_rows"`` (the receiver's eval-protocol rows
  on the task splits, first pass + retry merged); ``8b_filt`` DROPPED; ``--teacher`` = the pair's receiver (not a
  field). Eff batch "8 below 500 items, else 16" is written out per control. Control recipes are presets
  (``configs/controls/*.toml``) referenced from a pair's ``[controls]`` (DECISIONS #26).
Env knobs (never hashed): KVT_DISTILL_BATCH / KVT_GLM5_TRAIN_BATCH / KVT_DISTILL_EVAL_BATCH / KVT_GLM5_HELDOUT_BATCH dropped
  (stage 2 runs one example per forward); KVT_TEACHER_MEMO_GB -> ``teacher_memo_gb``;
  KVT_HELDOUT_SRC_CACHE_GB -> ``heldout_src_cache_gb``; KVT_PREFILL_CHUNK -> ``prefill_chunk`` (``"auto"`` =
  ``ModelSpec.prefill_chunk``); KVT_GLM5_MOMENTS_EVERY -> ``moments_checkpoint_docs``; KVT_CALIB_HOST_GB /
  KVT_JOB_MEM_GB -> ``calib_host_gb``; KVT_FP8_BWD_DTYPE -> ``ModelSpec.fp8_bwd_dtype`` (hashed into run_key via
  ``ModelSpec.train_identity``); KVT_RECEIVER_GPUS / KVT_RECEIVER_GPU0_SHARE -> ``PairConfig.layout``;
  KVT_GLM5_EFFORT -> ``ModelSpec.chat_options``;
  KVT_STAGE1_MOMENTS, KVT_MAP_FP32, KVT_MAP_FUSED, KVT_RESUME, KVT_BASE_CACHE DROPPED (one path each);
  ``EvalSpec.map_dtype`` replaces KVT_MAP_FP32.
```
