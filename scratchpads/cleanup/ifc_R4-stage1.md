# Interface notes from stage1-r4 (slot cache, chunked capture)

## Applied in my area (please confirm)
`kvt/models/base.py` (`ModelAdapter`, the capture part of the frozen interface):
- `prefill(..., chunk: int | None = None)`: None = `self.prefill_chunk` (as before).
- `capture_slots(ids, *, stride=1, chunk=None)`: the capture prefill's chunk (sized by
  `kvt.stats.capture.capture_chunk` from free memory).
- NEW `capture_chunks(ids, *, stride, chunk) -> Iterator[Slots]`: the capture piece by piece (default: one capture,
  sliced; `GqaAdapter` streams each forward's own columns).
- NEW `capture_bytes() -> (kv bytes, activation bytes)` per token (sizing only; default activations 0 = unknown, so
  MLA keeps chunking by `prefill_chunk` only until its owner adds an estimate).

## Requests (not applied: other owners' files)
1. **One `available_bytes(device)` in `kvt/models/placement.py`** (`free_bytes` + CUDA reserved-but-unused). There
   are now three copies: `kvt/engine/padded.py`, `kvt/train/batching.py`, `kvt/stats/capture.py`. Proposed: move the
   batching.py version to placement and import it in all three.
2. **Free disk in the same helper module**: `free_bytes` could accept a path (`shutil.disk_usage(path).free`);
   `kvt/stats/slot_cache.py` calls `shutil.disk_usage` directly today.
3. **`paths.slots_dir()`** (`<hot>/_hot/slots`, hot only, never pushed) next to `captures_dir()`;
   `kvt/stats/slot_cache.py::root()` builds `paths.hot_only() / "slots"` today.
4. **One code-digest helper**: `kvt/fit.py::_code_digest` (private) and `kvt/stats/slot_cache.py::_code_sha` both
   sha256 module files; a public one in `kvt/store/atomic.py` (or `kvt/config/keys.py`) would serve both.
