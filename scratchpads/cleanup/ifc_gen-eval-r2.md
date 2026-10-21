# ifc_gen-eval-r2: `DecodeState.fill` (batched fresh-prompt refill) in the frozen protocol

**What.** Add to `kvt/models/base.py::DecodeState`:

```python
def fill(self, slots: Sequence[int], prompts: Sequence[Tensor]) -> Tensor:
    """Write each prompt [n_b] into its slot from column 0 (replacing the slot's contents) in one batched forward;
    return each prompt's next-token logits [k, V] fp32."""
```

and implement it in `MlaDecodeState` (`kvt/models/mla_dsa.py`) and `FakeDecodeState` (`tests/fakes/fake_adapter.py`,
which already has the multi-slot `_advance(slots, ids)`; a right-padded `_advance` + per-row last logits is enough).

**Why.** Round 2 gen-eval measured an eager prompt forward at ~16.5 ms of host launch time on Qwen3-1.7B whether
the prompt has 30 or 300 tokens (GPU compute ~1.5 ms), against a ~4.6 ms decode step at 128 slots: one refill costs
about 4 decode steps. `GqaDecodeState.fill` writes k short prompts in one right-padded forward (causal over the
batch's own keys), and the engine batches refills (`REFILL_SHARE`, `FILL_TOKENS` in `kvt/engine/padded.py`).

**Work-around now.** The engine calls `getattr(state, "fill", None)`; states without it refill slot by slot
(`evict` + `extend` from column 0). Once every DecodeState has `fill`, delete the `getattr` and the per-slot branch
in `PaddedEngine._fill`.
