# Independent analysis recheck

The paired analysis was rerun from the six immutable `final_samples.json` files after the campaign.

## Finding

The frozen `analysis.json` represented `selected_beats_ridge_input_nn=true` when `ridge-r8` was itself selected. That boolean was a control-flow shortcut, not an empirical claim, because the selected arm and ridge-input arm are identical and their paired difference is exactly zero.

The analyzer now reports the semantics explicitly:

- `selected_is_ridge_input_nn`: `true`
- `selected_beats_ridge_input_nn`: `false`
- `selected_beats_static_ridge`: `true`
- recommendation: `ridge-r8`
- verdict: `confirmed ridge input`

All sample metrics, confidence intervals, plots, arm ordering, and the recommendation are unchanged. The corrected rerun is stored as `analysis.rechecked.json`; the original remote-generated file is retained as `analysis.json` for provenance.

Validation: Ruff and Pyright passed, and an isolated rerun asserted the corrected fields plus the confirmation interval `[-0.0061628795, -0.0031999135]` for candidate-minus-static-ridge.
