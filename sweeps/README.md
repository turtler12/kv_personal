# Sweep specs (`python -m kvt.sweeps show|jobs <spec.json>`)

One JSON per one-knob sweep: a `base` run (`{"legacy_id": ...}` or a full `RunConfig.to_dict()`), one `axis` (a
dotted RunConfig field, e.g. `base.n_train`, `base.context_len`, `base.corpus`, `learned.n_train`,
`learned.context_len`), its `values`, declared `couplings` (`fixed_passes_per_doc`, `fixed_base_samples`,
`draw_equals_context`), and -- required, no defaults -- `pairs`, `evals` (`n2`, `n2c`, `long_<bench>`,
`short_<bench>`) and `examples`. `show` prints every point's slug, samples, passes/doc and the held-fixed settings
(and refuses multi-knob points); `jobs` prints tools/qmulti.py lines (generate them ON the pod: they embed the
run-config registry path). The base point keeps its legacy slot and eval rows. See CLAUDE.md §7.

The examples here re-express sweeps of the 10-06..10-08 campaign (results in reports/1006_hetero_kvlingo.md).
