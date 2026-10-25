# METHODS — the KV-transfer methods as implemented in `kvt/`

A map turns the SOURCE model's KV cache of a context into the RECEIVER's KV cache, so the receiver answers without
prefilling the context. Every method is a stage 1 (closed form from fp64 moments) plus an optional stage 2 (learned on
the receiver's own behaviour); the result is one artifact format. The canonical recipe and its decision log:
`docs/CANONICAL_RECIPE.md`. The pre-cleanup description (1013 / 1018 runs, file:line into the old toolkit):
`reports/docs_history/METHODS_legacy.md`.

## Configs

| layer | file | what it fixes |
|---|---|---|
| method preset | `configs/methods/<preset>.toml` (`kvlingo`, `ridge`, `heterofold`, `rwridge`, `*-task`; bases `_generic-docs`, `_selfstudy`, `_task`, `_tasks`) | stage-1 kind + fields, stage-2 kind + fields, data |
| recipe | `configs/recipes.toml` `[maps.<name>]` / `[controls.<name>]` | a preset + an `override`; one knob per recipe vs its parent (comment) |
| pair | `configs/pairs/<src>__<rcv>.toml` | `[data]` pool / prompts (fill `"{pool}"` / `"{prompts}"`), `map_override` |

Resolution per pair: preset -> pair `map_override` -> recipe `override` (`kvt.config.load.load_pair`). Inspect with
`python -m kvt show methods kvlingo` or `python -m kvt show pairs <pair>`.

## Shared machinery

* **Artifact** (`kvt/maps/artifact.py`, `kvt-slotmap-v1`): per (target layer, target slot) an affine map over the
  concatenated source slot features, `y = (x - x_mean) @ W + y_mean` (`x_mean` / `y_mean` None for uncentered maps).
  Slots are adapter-defined (GQA `k` / `v`; Qwen3.5 adds DeltaNet slots; MLA `latent` / `rope_k` / `index`; Gemma-4
  `k_sw` / `v_sw` / `k_g`).
* **Apply** (`kvt/maps/bridge.py`, the one mapped-cache path): source prefill -> `to_slots` (keys RoPE-free) -> map ->
  receiver `from_slots` (receiver RoPE re-applied at absolute positions). No receiver layer runs on the context.
* **Mapping protocol** (`docs/CANONICAL_RECIPE.md` §2): the source maps only the context; the receiver's own
  prefill supplies the constant chat head (`native_head_slots`, once per receiver and head); question, assistant
  opening, thinking and decode are native. Same layout in evals and stage 2 (`stage2.data.mapped = "context_only"`).
* **Stage-1 statistics** (`kvt/stats/`): source and receiver slots captured on the same docs (train docs at
  `stride`, select docs at stride 1), accumulated as fp64 Gram / cross moments (`moments.py`; sharded over TP ranks
  when they do not fit one GPU). Every stage-1 solve reads off these moments in `globals [fit] solve_dtype` (float32,
  float64 re-solve on failure).
* **Token features** (`kvt/maps/tokfeat.py`, `stage1.token_features = "embed_t_tm1"`): the SOURCE input-embedding rows
  of token t and t-1 appended to every design (zeros at a sequence start). Embedding lookups only. Supported source
  adapters: `gqa`, `qwen3_5`, `mla_dsa`, `gemma4_kv`.
* **k rule** (`kvt/methods/select_k.py`): candidates are scored on the select docs by mean boundary NLL (map the
  source cache of [0, L-2), the receiver decodes token L-2, NLL of token L-1); lowest wins, ties -> smaller k.
  Held-out NRMSE is recorded as a diagnostic only.
* **Early stop** (`kvt/train/stopping.py`): a held-out check is a new best iff `value < best * (1 - min_delta)`;
  stop after `patience` checks without one; keep the best; step 0 (the stage-1 map) is the first check.

## Stage 1 methods (`kvt/methods/`)

| kind | used by | rule |
|---|---|---|
| `reldepth_ridge` | KVLingo (canonical) | target layer t reads the `nu` source layers nearest `t * (S-1)/(T-1)` (ties -> lower); ridge `lam` per (layer, slot), uncentered by default, `intercept` none / fit / auto; `band = "type_abs_depth"` = per attention type (Gemma-4) |
| `topk_ridge` | `ridge` | source layers ranked per target layer by single-source R^2; top-k ridge for each `k_candidates`, then the k rule |
| `recolor` | HeteroFold | moment matching on `{pi - r, pi, pi + r}`: whiten source, Procrustes onto whitened target, recolor |
| `rwridge` | `rwridge` | top-k ridge with samples weighted by the receiver's long-range attention mass |

**nu sweep** (`kvt fit --pair P --map M --stage1-only --nu 2,4,8`, `kvt.fit.nu_sweep`): one moments pass, every nu
solved and scored by the boundary NLL + NRMSE in one held-out pass; each nu's solve is the stage-1 resume unit of that
recipe, so a fit with the chosen nu restores it. Output in `stats/<pair>/<stats_key>/nu-sweep-<key>/` (`table.md`,
`table.json`, `knee.png`). Choose nu on this held-out loss, never on evals.

## Stage 2 methods

**KVLingo `kl_distill`** (`kvt/methods/kl_distill.py`, `kvt/train/`): a trainable adapter on the frozen stage-1 map
(`lowrank` rank 16, init 0.02, `B = 0` so step 0 is the base map; also `mlp`, `full`) trained by forward KL from the
receiver on the mapped prefix (student) to the receiver on its own cache (teacher) over the receiver's stored answers
(`supervise = "both"`, first 1,024 tokens). Optimizer: AdamW lr 3e-4 constant, warmup 32, eff_batch 8, clip 1, cap
640 steps; held-out KL every 5 steps (`path = "train_fp32"`), early stop patience 4. Optional loss terms
(`attn_out`, `attn_map`, `hidden`, copy weighting) are recipe knobs, off in the canonical recipe.

**HeteroFold `attn_calib`** (`kvt/methods/attn_calib.py`): per target layer an output-side rank-r correction of the
`k` / `v` maps, `y = y0 + (y0 @ B) @ G`, trained one layer at a time so the receiver's attention over the mapped cache
matches its native attention at chosen query positions (key: KL + output term; value: normalized output error),
folded exactly into the affine map. Snapshots selected by whole-map held-out KL (`select_metric = "e2e_kl"`). Maps
context and instruction mapped (`mapped = "context+instruction"`).

**Task maps** (`kvlingo-task`, `ridge-task`, `heterofold-task`; recipes `task_{task}`): stage 1 on the task's train
documents, stage 2 on the receiver's own thinking-on traces of the task's train items (`<dataset>@traces`, budget
1,088), held out on its val split. Qwen3 pairs only (task data is Qwen3-counted, guarded at plan time).

## Controls (`kvt/controls/finetune.py`)

The SOURCE model tuned on a task, evaluated alone as `control:<name>`:
* **A+LoRA** (`lora_r3_task_{task}`, `LoraKLControl`): LoRA on the source trained by forward KL(receiver native ||
  source + LoRA) over the receiver's trace rows; held-out checks from step 0 (= the source), early stop, best kept.
* **A+FT** (`ft_distill_{task}`, `ft_gold_{task}`, `SftControl`): completion-only SFT (full or LoRA), optionally plus
  KD to the receiver, fixed epoch schedule.

## Keys and reuse

Every artifact is keyed by exactly the fields that define it (`kvt/config/keys.py`); speed knobs (`[speed]`, TP
degree) are never keyed. Stats key = pair + docs + feature groups (nu-free); a recipe change re-keys only the steps
that read the changed field.
