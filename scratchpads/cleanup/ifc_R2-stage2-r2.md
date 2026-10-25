# Interface / ownership notes from the stage-2 round-2 implementer

1. **SpeedConfig.train_batch / heldout_batch are now dead** (kvt/config/schema.py:1252-1253, frozen). Stage 2 runs one
   example per forward; nothing reads them. Proposed: delete both fields (and their mentions in configs/, the runner's
   halve_auto tests `tests/pipeline/test_pipeline_ledger.py` / `test_pipeline_runner.py` which use them as sample knob
   names, and `tests/attn_calib/ac_helpers.py`, `tests/config/*`).
2. **kvt/train/base.py (frozen types):** deleted the dead `Batch` dataclass; added `TeacherMemo.flush()` (the CUDA memo
   writes held-out entries on a writer thread; kl_distill flushes after training). `StudentOut.example` is documented
   as host-resident.
3. **Edits outside the stage-2 area (small, needed by the change):**
   - `kvt/models/gqa.py`: `CAUSAL_IMPL` (`kvt_causal`) mask + attention functions next to `_register_gqa`, registered
     and switched on in `GqaAdapter.from_model` for sdpa models; `to_slots` default positions built on the cache device.
   - `kvt/models/rope.py`: `RotaryCodec` caches `inv_freq` per device (no host copy per call).
   - `kvt/controls/finetune.py`: `_NO_SPEED = Stage2Speed(recompute=False, src_cache_bytes=0)`; `obj.teacher_out(...)`.
   - `kvt/methods/attn_calib.py`: `resolve_speed(...)` lost its `eff_batch` argument.
   - `tests/guards/constants_allowlist.py`: new teacher.py constants; MAX_HELDOUT_BATCH removed.
4. **Not done (MLA):** `kvt/models/mla_dsa.py` still loads with plain `sdpa`; an MLA receiver's cached feed keeps the
   materialised mask (q/k head dim 192 != v 128 never reaches flash anyway). Adopting `kvt_causal` there needs a check
   that the DSA indexer path never relies on the mask object.
5. **perf.py (iteration area):** `kvt perf --stage stage2` never exercises train-teacher memo puts (steps x eff_batch <
   n_train at --n 64). Suggest sizing n_train below steps x eff_batch (or a flag) so the memo put path is measured.
