# Phi→Granite attempt-v1 initialization failure

The H100 run completed all 16 Granite initialization-teacher captures and then
failed in `fresh_adapter_init.py` at the combined report validator. The failure
occurred before scratch, production training, or DEV evaluation.

## Proven failure predicate

`DirectedAdapter.initialize()` constructs its report inventory with invariants:

- it iterates once over each of the 40 target layers;
- `enumerate` supplies each integer `layer` value in order;
- concatenating 16 nonempty initialization captures supplies at least 16 rows;
- `Tensor.shape[0]` supplies an integer `rows` value; and
- `.item()` supplies a Python float for `normalized_mse`.

The initializer separately rejected nonfinite fitted coefficients before it
built the report. These facts eliminate every predicate in the combined
validator except `math.isfinite(normalized_mse)`. At least one report MSE was
therefore nonfinite. This conclusion follows from the frozen code and does not
require the unpersisted report values.

## Reproduced mechanism

The report currently evaluates
`(latent @ coefficient - y).square().mean()` in float32. Finite float32
operands and a finite fitted coefficient do not imply a finite squared-error
diagnostic: a finite residual with magnitude above roughly `1.84e19` overflows
when squared. The diagnostic script reproduces that failure and shows the same
calculation remains finite in float64.

The failed attempt did not persist the 40 report rows or their intermediate
maxima. The retrieved evidence therefore proves a nonfinite MSE, while the
local regression proves float32 diagnostic overflow is a sufficient mechanism;
it does not distinguish overflow in the prediction, subtraction, or square.

## Minimal safe repair

Change only the report diagnostic in `DirectedAdapter.initialize()`:

```python
residual = latent.double() @ coefficient.double() - y.double()
normalized_mse = float(residual.square().mean().item())
reports.append({
    "layer": target_layer,
    "rows": int(x.shape[0]),
    "normalized_mse": normalized_mse,
})
```

Keep the ridge solve, its regularization, the float32 coefficient cast, and
`self.decoder[target_layer].copy_(coefficient)` unchanged. The extra `int` cast
only makes the JSON report type explicit.

This preserves the initializer's mathematical behavior because the adapter
coefficient is already finalized and copied before the diagnostic is computed.
The change affects only how the residual metric is accumulated for evidence.
The regression hashes the coefficient before and after both diagnostic paths to
prove it is unchanged.

The repaired code should retain the existing final finite-report check. If the
float64 diagnostic is still nonfinite, the repair must fail closed rather than
relaxing the validator.

Before authorizing a new full attempt, a bounded TRAIN-only H100 diagnostic can
apply this change and record, for each layer, finiteness and maximum absolute
values for `latent`, `coefficient`, `y`, the float32 residual, and the float64
residual. It should stop after initialization and strict-zero cleanup. This
would confirm the exact overflowing operation on the real frozen tensors
without scratch, training, or DEV access.
