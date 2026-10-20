# ifc_R2-gqa-R4: interface requests from R2-gqa

## 1. One shared `to_slots` positions helper in `kvt/models/base.py` (optional, dedup)
**What.** `GqaAdapter.to_slots` (`gqa.py`) and `MlaDsaAdapter.to_slots` (`mla_dsa.py:349-367`) each carry the same
~10 lines: refuse a marked cache when `positions` is None, check `positions` is `[B, T]` or `[1, T]`, and slice
`[:, ::stride]`. `from_slots` in both adapters also repeats the "positions != arange(T) -> mark_shifted" check.
**Proposed diff** (next to `shifted_feed`):
```python
def column_positions(cache: NativeCache, positions: Tensor | None, *, batch: int, length: int, stride: int) -> Tensor:
    """The token position of every sampled column, [T'] (None: column = position) or [B|1, T']; raises the B2
    ValueError on a marked cache without positions and on a wrongly shaped ``positions``."""

def mark_if_shifted(cache: NativeCache, positions: Tensor) -> None:
    """``from_slots``: mark ``cache`` when ``positions`` ([T] or [B, T]) is not 0..T-1 in every row."""
```
Both adapters then call these. **Workaround:** GQA keeps its own copy.

## 2. For the lead (not core): delete `_UNDECLARED_ROUTES`
`GqaAdapter` now declares `ROUTES` and `SLOT_SCHEME = "gqa-fp32strip-v1"`. The fallback in `base.py:455-473` is
still needed only by `tests/fakes/fake_adapter.py` (kind `"gqa"`); once the fakes declare `ROUTES`, delete it.

## 3. For R2-gen (not core): use `GqaDecodeState.compile_step`
`kvt/engine/ring.py::_GraphedModel` still swaps `state.model`. Replace it with
`state.compile_step(_compiled_forward(adapter.model))` when `state.graphable`; that marks the K/V and step-input
buffers as static addresses (ifc_F-gen #2). The swap still works meanwhile (`_run` falls back to `state.model`).
