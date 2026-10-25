# ifc_R2-mla-R3: requests from R2-mla for core (R1-owned) and shared test files

Nothing here blocks the MLA adapter: every item is a cleanup or a shared-fixture change.

## 1. Delete `_UNDECLARED_ROUTES` in `kvt/models/base.py`
- **What.** `MlaDsaAdapter.ROUTES` is declared now (the same table: `rope_k <- rope_k`, `latent <- latent`,
  `index <- (rope_k, latent)`). The `"mla_dsa"` entry of `_UNDECLARED_ROUTES` is dead.
- **Why I left it.** `base.py` is R1-owned. The `"gqa"` entry is still live until R2-gqa declares `GqaAdapter.ROUTES`,
  and the fakes need it too (item 2).
- **Proposed diff.** Once GqaAdapter and the fakes declare `ROUTES`, delete `_UNDECLARED_ROUTES` and the fallback
  branch in `_same_kind_routes` (`routes = getattr(a, "ROUTES", None)` becomes `a.ROUTES`).

## 2. `tests/fakes/fake_adapter.py` (`FakeMlaAdapter`, `FakeAdapter`)
- **What.** Add `ROUTES`, `SLOT_SCHEME` and `to_slots(cache, *, stride=1, positions=None)` with the left-padding
  refusal. Two contract cases are still xfail for this reason:
  `test_left_padded_slots_need_positions[fake-mla-fp32]` and `[fake-mla-noindex-bf16]`.
- **Why.** No R2 agent owns `tests/fakes/`. The fake's `ToyCache.positions()` already knows each column's position,
  so it can raise when `positions` is None and the cache is left-padded.

## 3. Share the B2 marker in `base.py` (optional, for consistency with GQA)
- **What.** The MLA adapter marks a native cache whose column t may not hold position t with an attribute
  (`mla_dsa.SHIFTED_ATTR = "_kvt_columns_shifted"`, read by `mla_dsa.is_shifted(cache)`). A cache is marked when:
  - `forward` sees a 2-D mask with a pad BEFORE a real token (left padding; right padding is not marked, because
    `train/batching.source_slots` prefills right-padded and calls `to_slots` without positions);
  - `forward` gets positions other than `past .. past+T-1`;
  - `from_slots` builds at positions other than `0..T-1`.

  `to_slots` without `positions` raises on a marked cache, and `MlaDecodeState.insert` refuses a marked prefix.
- **Proposal.** Move `SHIFTED_ATTR` / `is_shifted` / the feed check into `base.py`, so GQA uses the same rule and
  callers (bridge, batching, engines) can query one helper. Otherwise each adapter keeps its own.

## 4. One line edited outside my files: `tests/fixtures/tiny_models.py::_expected`
- **What.** The GLM branch now passes `rope_interleave=il` to `rope_spec`, with
  `il = model_type == "glm_moe_dsa" or config.rope_interleave`.
- **Why.** The adapter's `cache_spec_for` now records R5, so the contract test's equality
  `cache_spec_for == expected` needs the fixture to state it.
- **Ask.** Please confirm who owns this file, or keep the edit.

## 5. `tests/rope_audit/test_rope_audit.py::mla_adapter` builds an MlaDsaAdapter by hand
- **What.** It sets `_codecs` and `_index_layers` directly. I kept both private names, so it still works.
- **Not mine.** The 4 known failures in that file (dynamic / longrope now refused, from R1-models) are unrelated to
  MLA.

## Resolution (CORE, R3)
1. The `mla_dsa` entry of `_UNDECLARED_ROUTES` is deleted; the `gqa` entry stays until `GqaAdapter` and the fakes
   declare `ROUTES` (R2-gqa / fakes owner), then the fallback goes.
2. Not a core file (`tests/fakes/`); left for the lead.
3. Done: `kvt.models.base.SHIFTED_ATTR`, `mark_shifted`, `is_shifted`, `shifted_feed` (the same rule as
   `mla_dsa._shifted_feed`). R2-mla: import them and delete the private copies; R2-gqa: mark the same way.
4. Keep the edit (the lead owns `tests/fixtures/`).
5. Not core.
