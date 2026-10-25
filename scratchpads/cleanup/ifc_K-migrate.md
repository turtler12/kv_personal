# Interface requests from agent K (migration)

1. **Wire `kvt migrate` to `kvt.migrate.cli.handle`** (`kvt/cli.py`, P1-config's file). Today the subcommand is
   `_todo("migrate", ...)` with `action in {plan, apply, verify}` and `--only`.
   - Proposed: `sp = cmd("migrate", lambda a: __import__("kvt.migrate.cli", fromlist=["handle"]).handle(a), ...)`,
     action choices `plan | apply | verify | gate`, plus the options of `kvt.migrate.cli.parser()`:
     `--manifest`, `--no-mirror`, `--old-python`, `--kvt-ref`, `--plots`, `--old-hf-home`.
   - Workaround: `python -m kvt.migrate.cli ...` works today (`handle` reads options with `getattr`, so the current
     parser's namespace also works for plan / apply / verify).

2. **Native arms on a legacy endpoint set.** `BackendsConfig.legacy["native:<model>"]` declares that the migrated
   natives of that model are a legacy multi-provider set (GLM-5.3: ZebraLogic on z-ai, every other eval on
   sail-research). Migration files those rows under the result key whose backend identity is
   `{"kind": "legacy-multi-provider", "endpoints": [identity, ...]}` (SCHEMAS.md 4 for answer sets; the same rule for
   natives), with each row's served provider recorded. But `ArmId.backend` is a `BackendId` (`hf` | `openrouter`), and
   `kvt.evals.arms.resolve_arms` builds native arms from `backends.natives` (= the Z.AI pin). So the plot reader and the
   DAG compute the Z.AI key: the migrated GLM-5.3 natives show "pending" and the runner would plan paid regeneration.
   - Proposed: a third `BackendId.kind = "legacy"` carrying the declared endpoints (identity = the legacy mapping
     above; generation refuses it), and `resolve_arms` using it for every model the pair declares in
     `backends.legacy` (`native:<model>`). Alternatively an `ArmId.backend_identity` override.
   - The same applies to a single-endpoint legacy file of an UNdeclared model (its key names that endpoint, e.g. the
     legacy sail endpoint); none exist in the configured pairs.

3. **`ResultHeader` has no field for migration provenance.** Migrated files carry `code_commit = "legacy"` and `env`
   values `"legacy"`; the plot footer will print those. Proposed: an optional `notes: tuple[str, ...]` on
   `ResultHeader` (not keyed), so a migrated file can say which legacy files it came from and what was re-derived
   (letter re-parse, re-tokenised trace ids, no token counts on choice rows). Today that lives only in
   `migration/apply-results.json`.

4. **Durable path of legacy maps.** DECISIONS #35 says `maps/legacy/<pair>/<old-id>/`; SCHEMAS.md 1, `MapEntry` and
   `paths.map_rel` say `maps/<pair>/<legacy_run_key>/` (the `rc-<12 hex>` namespace). I followed SCHEMAS / paths (the
   plot's `_legacy_artifacts` and `resolve_arms` read that path). Please confirm or change both together.

5. **Keys that need data the migration cannot compute alone** (the manifest can pin each value):
   - `run_key.docs_sha` of a migrated map: `PodResolver.docs_sha` selects the recipe's stage-1 doc set with the
     SOURCE model's tokenizer and `seq_prefix` (`kvt.data.sources.doc_source(...).select`). Phase 3's `fit.py` must
     use the same rule, or a migrated map is not a cache hit for its recipe.
   - `control_key.data_key` of the four `ft_gold_*` controls (the gold-target sha): no builder exists yet
     (`PodResolver.gold_key` raises; pin `data_key` in the manifest or add the builder to `kvt/data/examples.py`).

6. **Data pins are not converted by `kvt migrate`.** ifc_H-evals #6 asks migration to copy the old `kvt-raw` and HF
   datasets caches into `data/eval-raw` / `data/eval-hf-datasets`, and `generic-selfstudy-v1` must be re-expressed as
   the new prompt-set rows (`kvt/data/prompts.py`); the pools, task splits, QMSum keyfacts and BCB refs need pins too.
   None of these were in my task list (maps, answers, stats, traces, controls, results, scores), and the prompt-set
   conversion is the data agent's format. Please assign them (a `data` kind in `kvt/migrate` is easy to add once the
   pin builders exist: the answer-set and results converters already take the prompt set / items from the resolver).

7. **SCHEMAS.md 3 `gen_ids`.** Migrated traces rows always carry `gen_ids` (re-tokenised from the text when the old
   row has none, as the old trace builder did), and so do generate rows on task splits (eval-row targets); same as
   ifc_H-evals #7.
