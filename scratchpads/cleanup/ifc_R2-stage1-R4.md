# ifc_R2-stage1-R4: `Stage1Context.rules`

**What.** Add one field to `kvt/methods/base.py::Stage1Context`:

```python
    rules: GlobalsConfig          # the globals the run keys were built from (fit.solve_dtype, docs.select_stride, ...)
```

(`GlobalsConfig` under `TYPE_CHECKING`, next to `SpeedConfig`.) `kvt/fit.py` (phase 3) passes the same object it hands
to `run_key` / `stats_key`.

**Why.** Stage-1 plug-ins now read `fit.solve_dtype` and the Literal rules (`lam_scale`, `layer_tie`, `align_round`,
`k_rule`, `k_tie`) and the held-out pass reads `docs.select_stride` and `docs.sample_offset`. The context has no
globals, so the plug-ins can't see the object the keys hashed.

**Workaround in place.** `kvt/methods/ridge.py::stage1_rules()` calls `load_globals()` (the default config root),
checks the rule values and returns the config. All stage-1 reads go through that one function.

**After the change.** `stage1_rules()` becomes `stage1_rules(ctx)` and returns the checked `ctx.rules`. The call
sites are `reldepth_ridge.py`, `topk_ridge.py`, `recolor.py`, `rwridge.py` and `nrmse.py`, one line each. R2-stage1
or the lead makes this edit, and `tests/stage1/stage1_helpers.py::context` passes `rules=load_globals()`.

**Diff.**
```diff
 @dataclass
 class Stage1Context:
@@
     ckpt: Checkpoint
     speed: SpeedConfig
+    rules: GlobalsConfig
     log: Callable[[str], None]
```
