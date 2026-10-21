# Interface requests from the gen-eval round-4 implementer (gen-eval-r4)

Worked around locally; please apply (or reject) between waves.

1. **`kvt/models/base.py` `PrefixProvider` protocol** gains two calls (implemented by `NativePrefix` / `MappedPrefix`
   in `kvt/evals/arms.py`; the engine calls them):
   - `pieces(receiver, chunk) -> Iterator[Tensor | NativeCache]`: the prefix in order, each piece either token ids the
     receiver prefills on top of what came before, or the batch-1 cache of the next positions. A paged decode state
     writes them straight into its pages (`GqaDecodeState.build_prefix`), so the whole prefix cache never exists next
     to the pool. `chunk` = the tokens one refill forward may hold (`fill_limits`); a mapped prefix scales it down by
     its own per-token memory (source slots and activations, mapped slots, their receiver cache).
   - `build_bytes() -> dict[torch.device, int]`: what a piecewise build holds outside the receiver's pages until its
     last piece (a mapped prefix: the source's cache of the prefix, per source device; native: nothing). The engine's
     pool plan (`kv_budget_bytes`) sets it aside.
   `build(receiver)` stays (fixed-capacity MLA states and multi-token choice options still take the whole cache).
2. **Paged decode-state calls** (round-3 item 1, still open): `add_prefix(key, cache, length)` is deleted. In its place
   `build_prefix(slot, prefix, chunk)` (writes the pieces into a free slot, then keeps its pages under `prefix.key`)
   and `adopt(slot, key)` (the slot's tokens become a cached prefix; used by `build_prefix` and by tests that insert a
   whole cache). The engine's `_Fixed` wrapper (MLA / fakes) implements `build_prefix` with `prefix.build`.
3. **One free-memory helper** (supports `ifc_stage2-r4.md` item 1): `kvt/engine/padded.py` now sizes from
   `kvt.train.batching.room_bytes` (and `vocab_size`); its own `room` copy is deleted. When `room_bytes` /
   `available_bytes` move to `kvt/models/placement.py`, change the one import line in `padded.py` (and the
   `padded.room_bytes` monkeypatches in `tests/perf_eq/gen-eval_r2_engine_test.py`, `gen-eval_r4_engine_test.py`).
4. **`CacheSpec.bytes_per_token(dtype_bytes=2)`** defaults to 2-byte elements, so the engine's pool and fill sizing
   under-count an fp32 decode state by 2x (only CPU test models; every real run is bf16). A `dtype_bytes` from the
   adapter's `dtype` at the engine call sites would make it exact; flagged, not changed.
5. **Tests of other areas touched (API change only):** `tests/perf_eq/attack_r3_cpu_test.py` (`_Pre` subclasses
   `NativePrefix`; the `kv_budget_bytes` monkeypatch takes `(a, reqs, slots)`), `tests/perf_eq/attack_r3_gpu_test.py`
   (`add_prefix` -> `insert` + `adopt`), `tests/guards/constants_allowlist.py` (`AUTO_MAX_SLOTS`, `FREE_FRACTION`,
   `DEVICE_RESERVE`, `PREFILL_COPIES`, `FILL_SHARE` out).
