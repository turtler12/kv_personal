# kvt on-disk schemas and keys (FROZEN, phase 1)

Owner: P1-ifc; revised by P2-patch (DECISIONS.md 1-9 + ifc_P1-*.md, 2026-10-19). Types referenced here live in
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
  eval, suite, map, control, plot; `kvt.config.load.check_name`).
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
| `controls/<pair>/<control_key>/weights.safetensors` + `record.json` | control checkpoint (§8) | control_key |
| `results/<eval_id>/<arm_seg>/<result_key>.jsonl` | result RowLog (§3) | result_key |
| `results/<eval_id>/<arm_seg>/<result_key>.shard<i>.jsonl` | result shard i (unioned with the base file) | |
| `results/<eval_id>/<arm_seg>/<result_key>.scores/<scorer>@<version>.jsonl` | score RowLog (§9) | (id, pass, text_sha) |
| `resume/<job_key>/<name>/{A,B}/` | Checkpoint slots (§10), pushed latest-only | job_key |
| `WRITER` | the one-active-pod claim of the whole durable tree (§12); written straight to durable, never pushed | — |
| `runs/<pipeline>/{events.jsonl, status.json, logs/<step_key>/<attempt>.log, plots/<plot>-<phase>.png}` | runner output (§12) | pipeline name |
| `migration/` | `map_digests.json`, verify reports, the bitwise gate report | — |

`<arm_seg>` = `ArmId.path_segment()`: `native/<model>` (native and qonly arms; the prompt kind is in the key),
`mapped/<pair>`, `control/<pair>`. A mapped / control arm locates its artifact by `ArmId.map_run_key` /
`ArmId.control_key` (path only, never keyed; the digest is keyed). A legacy map (`MapEntry.legacy_run_key`, DECISIONS
#7) lives at `maps/<pair>/rc-<12 hex>/`: the legacy run hash, a namespace disjoint from 16-hex run keys; it is never
fitted or re-keyed, and its record holds the identities it was trained with. Traces are result RowLogs too: `results/<traces_eval>/native/<receiver>/...`
with `items` = `task_train` / `task_val`.

**Hot only** (`$KVT_HOT/_hot/`, never pushed): `weights/` (HF hub caches; `ModelSpec.hf_cache` `shm` -> /dev/shm, `disk`
-> here), `venv/`, `captures/` (rwridge CaptureSet), `teacher/<receiver>/<teacher_key>.safetensors` (held-out
teachers), `tokcache/`, `scorer_envs/<scorer>@<version>/`, `ratelimit/<endpoint>.lock` + `.next`, `ledger.sqlite`,
`push.sqlite`.

## 2. Keys (`kvt/config/keys.py`)

| key | h16 of | notes |
|---|---|---|
| `identity(m)` | not hashed by itself: `ModelSpec.identity()` = `{hf_id, revision, tokenizer_id, tokenizer_revision, chat, chat_options, seq_prefix, weights, rope}` | embedded in the keys below |
| `answers_key` | `{"format": "kvt-answers-v1", "receiver": identity, "prompt_set": name, "prompt_sha", "cap", "sampling": {"think": S, "nothink": S}, "thinking_rule", "stop_ids": [...], "seed_rule": {...}, "backend": BackendId.identity()}` | EXCLUDES row count, index map, notes, provenance, the tail ids (implied by identity.chat). Extending a set keeps its key |
| `stats_key` | `{"format": "kvt-stats-v1", "source": identity, "receiver": identity, "docs": DocSetConfig, "docs_sha", "groups": [FeatureGroup...], "target_cov", "scheme": MOMENTS_SCHEME}` | nu-free: nu variants of a recipe share stats |
| `run_key` | `{"format": "kvt-run-v1", "method": MethodConfig (stage1 + stage2 + seed, every field), "source": identity, "receiver": identity, "train": {"source": train_identity, "receiver": train_identity}, "docs_sha": stage-1 DocSet sha, "stage2_inputs": Stage2Data.inputs_key or null}` | `stage2_inputs`: answers_key (selfstudy, stored), `canonical_json({"train": rkey, "val": rkey})` (traces), corpus DocSet sha (corpus), null (no stage 2). SelfStudyData carries `answers_cap` / `answers_sampling` (= the answer set's header `cap` / `sampling`, DECISIONS #5), so the method itself names its answers |
| `result_key` | `{"format": "kvt-result-v1", "eval": eval_id, "bench": bench, "bench_version", "items": "eval"\|"task_train"\|"task_val", "protocol": EvalSpec.protocol(), "arm": arm_fields}` | `arm_fields`: native/qonly `{"kind", "model": identity, "backend": BackendId.identity()}`; mapped `{"kind": "mapped", "map": digest, "source": identity, "receiver": identity, "map_dtype"}`; control `{"kind": "control", "model": identity, "ckpt": digest}` |
| `control_key` | `{"format": "kvt-control-v1", "control": ControlConfig, "model": identity (trained source), "receiver": identity (teacher / traces), "train": {"model": train_identity}, "data_key": canonical {"train": rkey, "val": rkey} or gold-target sha}` | `data_key` = the control's `Stage2Data.inputs_key`: the result keys of the target rows it reads (lora_kl: its traces eval; sft `traces`: a traces eval; sft `eval_rows`: a generate eval on `task_train` / `task_val`, first pass + retry merged), or the gold-target sha |
| `score_name` | not hashed: `"<scorer>@<version>"`, version from `kvt.scoring.base.SCORERS` | file name |
| `step_key` | `{"kind", "out": primary output key, "extent": {...}}` | extent: eval / native / traces `{"n", "phase"}`; score `{"scorer", "n"}`; answers `{"rows"}`; plot `{"plot", "phase"}`; scorer_env `{"scorer"}`; parity `{"endpoint", "n"}`; stats / fit / control `{}` |
| `job_key` | `{"kind", "owner": owner key, "inputs": {...}}` | resume unit: kind in moments, captures, select_k, nrmse, stage2, attn_calib, control; owner = stats_key / run_key / control_key; inputs = e.g. `{"base": digest, "data": Stage2Data.sha}` |
| `teacher_key` | `{"receiver": identity, "example": id, "tokens": tokens_sha(prefix + cont), "teacher_topk"}` | |
| DocSet `sha` | `kvt.data.base.tokens_sha(train + select)` over `[[id, [ids...]], ...]` | |
| SlotMap digest | §6 | |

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
               "budget_retry": 8192, "sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20}, "seed": 0,
               "context_cap": 32768, "score_after_think": false, "filter_tokenizer": "qwen3-1.7b"},
  "arm": {"kind": "mapped", "map": "50ee6faa75361234", "source": {...}, "receiver": {...}, "map_dtype": "bf16"},
  "arm_label": "map:sup1k", "shard": null, "n_shards": 1, "code_commit": "dd434e7e",
  "env": {"gpu": "NVIDIA H200", "tf": "5.20.1", "torch": "2.9.1", "host": "pod-1"},
  "served_pin": null, "created": "2026-10-20T01:02:03Z"}}
```
`served_pin` (OpenRouter arms) = `{"slug": "<dated slug>", "provider", "quantization"}` pinned from the first row; a
later row that differs raises `ServedDrift`.

Traces evals (`mode = "traces"`, never scored: `scorer` None): the step extent comes from the consumer (`TraceData` /
control: `n_train` task-train items + `n_heldout` task-val items), not from `EvalSpec.n` / `screen_n`; `n` bounds the
train items a consumer may ask for. `kvt run --plan` checks every consumer's `trace_tokens` (+ 64 when thinking) <=
`budget_first`. Choice evals have `scorer` None too (the row's `correct` is final).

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
`item_seed(...) % (2**31 - 1)` as the request seed (provider-side sampling; recorded, not reproducible). Traces rows: `gen_ids` = generated ids (stop id kept when finished).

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
- **cap / sampling come from the recipe.** A stage-2 recipe names its set: `SelfStudyData.answers_cap` = `cap`,
  `answers_sampling` = `sampling` (keys `think` / `nothink`; a row uses its flag's entry under `thinking_rule`).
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
  [identity, identity]}` (not a `BackendId`; `answers_key` takes the backend identity Mapping, so it hashes too) and
  `notes = ["legacy-multi-provider: z-ai/fp8 + sail-research/fp8"]`; rows keep their per-row `served.provider`.
  The endpoint list is declared per pair in `BackendsConfig.legacy` (`answers` / `native:<model>` -> endpoint names, in
  identity order; the GLM pair: `glm5.3-zai-fp8`, `legacy-glm5.3-sail-research-fp8`). Endpoints with `legacy = true`
  exist only for such rows: no pair backend may name them.
- **OpenRouter request fields.** `OpenRouterEndpoint.reasoning` is sent as typed (`{"effort": "high"}`,
  `{"max_tokens": 1024, "exclude": true}`); `model` is None for scorer-only endpoints (the QMSum judge). Paid calls
  (answer sets / natives on an `openrouter:` backend, parity, the judge) need `PipelineConfig.allow_paid`.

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

`__metadata__["kvt"]` = canonical JSON `{"format": "kvt-stats-v1", "stats_key", "scheme": "stream-bf16round-fp64-v1",
"docs": DocSetConfig, "docs_sha", "stride", "n_docs", "target_cov", "groups": [{"name", "slots", "layers", "widths",
"n"}], "targets": {"<slot>": {"layers": [...], "width": w}}, "source": identity, "receiver": identity}`. Features are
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
 "preset": "kvlingo", "override": {...}, "method": {MethodConfig as canonical JSON},
 "source": identity, "receiver": identity, "train": {"source": {...}, "receiver": {...}},
 "docs_sha": "...", "stage2_inputs": "...",
 "stage1": {Record: k decision / selection, NRMSE per slot, intercept choice per slot},
 "stage2": {Record: curve [[step, kl]...], best_step, stopped_at, rule} | null,
 "provenance": {"code_commit": "...", "gpu": "NVIDIA H200", "gpus": 1, "tf": "5.20.1", "torch": "2.9.1",
                "host": "...", "started": "...", "finished": "..."},
 "migrated_from": null}
```
Migrated maps: `migrated_from = {"path": "<legacy path>", "legacy_digest": "...", "legacy_run_hash": "rc-...",
"converter": "kvt.migrate ...", "notes": [...]}`; `method.seed` of legacy unseeded runs is recorded in `notes`, the
record's `method` holds the field values the preset reproduces.

## 8. Control checkpoint (`controls/<pair>/<control_key>/`)

- `weights.safetensors`:
  - LoRA (`lora_kl`, `sft` mode `lora`): `lora.<module path>.A` [in, r] and `lora.<module path>.B` [r, out], fp32,
    unmerged; scale = alpha / rank. An early-stopped `lora_kl` that selects step 0 stores no tensors
    (`selected_step = 0`: the arm equals the source native).
  - Full (`sft` mode `full`): the trained model's parameters under their HF names, bf16 (master weights fp32 in
    training).
  - `__metadata__` = `{"format": "kvt-control-v1", "kind": "lora" | "full", "digest": "<h16>", "structure":
    canonical JSON {"kind", "rank", "alpha", "targets", "names": [sorted tensor names], "dtypes": {...}}}`.
- **Digest** = sha256 first 16 hex over `"kvt-control-v1"` + canonical structure JSON + tensor bytes in sorted name order.
- `record.json` = `{"format": "kvt-control-record-v1", "control_key", "digest", "pair", "name", "control":
  ControlConfig, "model": identity, "receiver": identity, "data_key", "selected_step" (lora_kl) or "epochs" (sft),
  "curve", "provenance", "migrated_from"}`. SFT: the stored weights are the checkpoint after `checkpoint_epoch` epochs
  of the `epochs`-epoch schedule; the record lists dropped target ids (looped; out of budget with `finished_only`). Eval arm `control:<name>` = the source + these weights
  (`kvt.controls.finetune.apply_control`).

## 9. Score files (`<result_key>.scores/<scorer>@<version>.jsonl`)

RowLog. Header `{"header": {"format": "kvt-scores-v1", "result_key", "scorer": "<name>@<version>",
"harness_lock": "<sha16 of the harness env lock>" | null, "created"}}`. Rows = `kvt.evals.base.ScoreRow.to_json()`:
```json
{"rid": "q17|first|9a8b7c6d5e4f3a2b", "id": "q17", "pass": "first", "text_sha": "9a8b7c6d5e4f3a2b",
 "scorer": "deveval@v2-clean", "harness_lock": "31ee2bc7f098aaaa", "correct": true, "score": 1.0, "detail": {}}
```
A result row is scored iff a score row with the same (id, pass, text_sha) exists; the reader joins on that and counts
unscored rows as pending. Scorer versions are code constants in `kvt/scoring/base.py` `SCORERS` (name -> module,
version, legacy version, harness, endpoint): `letter@v1`, `deveval@v2-clean` (legacy `deveval-score-v2-clean`),
`bcb@v1` (legacy `bcb-score-v1`; its old `+env-<hash>` suffix becomes `harness_lock`), `math500@v1` (legacy
`math500-score-v1`), `qmsum_judge@v1` (legacy `qmsum-score-v1`, endpoint `qmsum-judge-gemini-2.5-flash`). Plots refuse mixed `harness_lock` within one plotted set
(critic #21). `score_after_think` scorers score the text after the think block.

## 10. Checkpoint A/B slots (`resume/<job_key>/<name>/{A,B}/`)

Each slot: `tensors.safetensors`, `state.json` (floats as `float.hex` where bit-exact resume matters), and `SLOT.json`
written LAST: `{"seq": int, "job_key", "name", "fields": {...}, "files": {"tensors.safetensors": sha256,
"state.json": sha256}, "saved": "..."}`. `save` writes into the slot that does NOT hold the highest valid seq (deleting
that slot's `SLOT.json` first), then the files, then `SLOT.json` with seq + 1. `load` returns the valid slot (sidecar
present, file shas match, `fields` equal) with the highest seq, else None. A `fields` mismatch is a clean start that
keeps the old files. Push copies a slot only after its `SLOT.json` exists (latest-only, A/B: a torn push never destroys
the last good state). Units: moments every `moments_checkpoint_docs` docs; select_k per (k, doc); NRMSE per doc;
stage 2 at every held-out check (params, AdamW, best snapshot, tracker, step); attn_calib per (layer group, per-layer
step) + snapshots.

## 11. Ledgers

`_hot/ledger.sqlite` (runner; advisory, `Step.done()` decides):
```sql
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT);                 -- ("schema", "kvt-ledger-v1"), ("pipeline", name)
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
Heartbeat every 30 s; a dead pid or a heartbeat older than 5 min requeues the step. Retries: 3, backoff from
`PipelineConfig.retry_backoff_s`.

`_hot/push.sqlite` (push ledger; replaces rsync quick checks on geesefs):
```sql
CREATE TABLE files(relpath TEXT PRIMARY KEY, size INTEGER NOT NULL, mtime_ns INTEGER NOT NULL, sha256 TEXT NOT NULL,
  pushed REAL NOT NULL);
```
A file is pushed when its (size, mtime_ns) differs from the row; growing JSONL files are re-copied whole from a local
snapshot. Never deletes.

## 12. Runner output (`runs/<pipeline>/`)

- `<durable>/WRITER` (one per durable tree, not per pipeline; DECISIONS #3; `kvt.paths.writer_path`): `{"pipeline":
  "<name>", "pod": "<id>", "host", "pid", "heartbeat": "...", "takeover_of": null | "<pod>"}`. One active pod per
  durable tree; a second pod refuses unless `--takeover` (critic #15). Written straight to durable by
  `kvt/store/writer.py` (the one exception to hot-first writes; `paths.pushable("WRITER")` is False).
- `events.jsonl`: one JSON per event `{"ts", "step_key", "event", "attempt", "detail"}` (start, done, fail, retry,
  oom_halve, push).
- `status.json`: the last `kvt status --json` snapshot.
- `logs/<step_key>/<attempt>.log`; `plots/<plot name>-<screen|full>.png` (+ `.json` table of the plotted numbers).

## 13. Data pins (`data/<pin>/MANIFEST.json`)

`{"pin": "generic-mix-v1", "files": [{"path": "generic-mix-v1.jsonl", "size": 123, "sha256": "..."}], "source":
"<how it was built / fetched>", "created": "..."}`. Pools are JSONL rows `{"id", "text", "family", "n_tokens"}`
(`n_tokens` = Qwen3 token count used by the old eligibility filter); prompt sets are JSONL rows `{"id", "context",
"instruction", "thinking", "family"}`.
