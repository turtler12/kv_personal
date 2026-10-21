# Interface requests from gen-eval round 3

Worked around locally; please apply (or reject) between waves.

1. **`kvt/models/base.py` `DecodeState` protocol** (paged decode states, `kvt/models/gqa_decode.py`):
   - delete `compile_step` (nothing calls it: the engine captures the whole step + draw as a raw CUDA graph; the GQA
     state raises `NotImplementedError`, MLA / fakes never implemented it);
   - the docstring still says "GQA = a StaticCache ring (kvt/models/gqa.py, driven by kvt/engine/ring.py)": it is a
     paged KV pool driven by `kvt/engine/padded.py` (ring.py is deleted);
   - optional, to remove the engine's `_Fixed` wrapper and its `getattr(adapter, "paged_decode")` switch: add the
     paged calls to the protocol (`available(keep)`, `has_prefix(key)`, `add_prefix(key, cache, length)`,
     `share(slot, key)`, `reserve(slot, tokens)`, `move(src, dst)`, `prepare()`) with the trivial fixed-capacity
     versions in `MlaDecodeState` / `FakeDecodeState` (see `_Fixed` in `kvt/engine/padded.py`), and let
     `new_decode_state` take `pool_pages`.
2. **`ModelAdapter.engine`** (`"ring" | "padded"`) is no longer read anywhere: one engine for all adapters. Delete the
   ClassVar from `base.py` and the adapters. `GqaAdapter.paged_decode = True` (added in `gqa.py`) is the switch the
   engine reads instead (`getattr` default False for MLA / fakes) until item 1 lands.
3. **`kvt/gen/base.py` `Generator.run`**: the sink may now return follow-up requests (`Iterable[GenRequest] | None`),
   which run in the same call (local engine: same decode stream; OpenRouter: same worker pool). Updated the protocol's
   type hint and docstring in place (types only); SCHEMAS.md should say so.
4. **`kvt/models/placement.free_bytes`** should count what the CUDA caching allocator holds reserved but unused
   (`memory_reserved - memory_allocated`): a freed decode-state pool stays cached so the next generate call reuses it
   (re-mapping 90 GB after `empty_cache` costs 0.32 s), and `kvt/train/batching.available_bytes` already adds it for
   stage 2. Local workaround: `kvt.engine.padded.room`. With it in `free_bytes`, delete both copies.
5. **`tests/guards/constants_allowlist.py`**: replaced `kvt/models/gqa.py::CACHE_ALIGN` and
   `kvt/engine/ring.py::RECOMPILE_LIMIT` (deleted) by `kvt/models/paged.py::PAGE`, `::CHUNK`, `::GROUP_ROWS` and
   `kvt/models/gqa_decode.py::SCRATCH`, `::CASCADE_L2`, `::RECOMPILE_LIMIT`; reworded `AUTO_MAX_SLOTS` / `LOOKAHEAD`.
6. **`kvt/models/fuse.py` recompile limit:** `_compiled` raises `torch._dynamo.config.recompile_limit` to
   `8 * device_count`. A process that prefills and decodes (or loads two models, as `kvt perf`) gives
   `Qwen3RMSNorm.forward` more than 8 variants (3-D layer norms vs 4-D q/k norms, grad modes, B = 1 specialisation),
   dynamo then runs the new variants eagerly, and a decode step gets about 1.5 ms slower (8B: 7.1 vs 6.0 ms per step on
   `kvt perf`'s zebralogic). Local workaround: `kvt.models.gqa_decode.RECOMPILE_LIMIT` (64, the value the deleted
   ring engine set) applied when a decode state is built. Please raise it in `fuse.py` (it owns the compiles) and
   delete the workaround.
