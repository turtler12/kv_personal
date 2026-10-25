# Interface notes from P1-fixtures (none block my work)

1. **Test imports need the repo root on `sys.path`.** Phase-2 tests import the shared doubles as
   `from tests.fixtures.tiny_models import ...` and `from tests.fakes.fake_adapter import ...`. `tests/` is a namespace
   package; `tests/fixtures/` and `tests/fakes/` have `__init__.py`. This works under the brief's
   `.venv/bin/python -m pytest` (cwd on `sys.path`) but not under a bare `pytest` entry point.
   Proposed diff (`pyproject.toml`): add `pythonpath = ["."]` under `[tool.pytest.ini_options]`.

2. **`AttnProbe.q` semantics.** The contract (`test_attention_probe`) asserts
   `o == softmax(q k^T * scaling, causal) v W_o^T` per query. So `q` must be the EFFECTIVE query: post-`q_norm`,
   RoPE'd, and including any position-dependent query scale the model applies. Ministral3 multiplies by the Llama-4
   factor `1 + beta * log(1 + floor(pos / original_max))` after RoPE (beta 0.1 on Ministral-3-3B, 0 on the 128B).
   Proposed docstring addition in `kvt/models/base.py::AttnProbe`: "q includes every query scale the model applies
   after RoPE (Ministral3 Llama-4 beta), so `o = softmax(q k^T * scaling) v W_o^T` holds exactly."

3. **`to_slots` on left-padded caches.** `to_slots(cache, stride=)` takes no positions, so it can only strip RoPE
   correctly when column t holds position t. The contract calls `to_slots` only on unpadded caches.
   Proposed docstring addition: "The cache must be unpadded (column t = position t); left-padded batch caches are
   decode-only."

4. **`ModelAdapter.load` must accept a local directory as `spec.hf_id` / `spec.tokenizer_id`.** The tiny fixtures
   point the spec at a local checkpoint directory with a fixed 40-hex `revision`, which `from_pretrained` ignores for
   local paths. Adapters that fetch files through hub-only APIs (`hf_hub_download`, `snapshot_download`) would fail
   the contract. Agents A and B should load through `from_pretrained` / `AutoConfig.from_pretrained`. Their FP8
   streaming loaders should resolve files with a helper that accepts a local directory.

5. **`attention_mass` head count.** The contract expects `heads` = `cache.slots[0].heads` for GQA (n_kv: query heads
   summed per KV group) and `1` for MLA (summed over all heads). It also expects the result not to depend on
   `query_block` (to 1e-4 relative in fp32), and keys `t > T - 1 - min_gap` to get exactly 0. The base docstring
   implies all three; they are listed here because the contract now enforces them.
