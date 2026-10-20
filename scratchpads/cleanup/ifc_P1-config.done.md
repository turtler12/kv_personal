# Interface notes from P1-config (none block my work)

1. `kvt/data/base.py::tokens_sha` serialises with `json.dumps(..., separators=(",", ":"))`, which keeps the default
   `ensure_ascii=True`. SCHEMAS.md section 0 says ids are hashed over "the canonical JSON list", and
   `kvt.config.keys.canonical_json` uses `ensure_ascii=False`. The two agree on ASCII doc ids but not on non-ASCII ones.
   Proposed diff: `body = canonical_json([[d.id, list(d.ids)] for d in docs])`, importing it from `kvt.config.keys`,
   which has no runtime kvt imports. Alternatively, state in SCHEMAS.md that doc ids are ASCII. Decide before any
   stats_key or run_key is written to durable storage.
2. `PairConfig.speed` and `PipelineConfig.speed` have no dataclass default. `kvt/config/load.py` fills `[speed]` with
   `{}` (all "auto") when the TOML leaves it out. `MapEntry.override` likewise defaults to `{}` when a
   `[maps.<name>]` table omits it. No run-defining field is ever defaulted. If you want `[speed]` to be mandatory in
   TOML, remove the two `setdefault("speed", {})` calls.
