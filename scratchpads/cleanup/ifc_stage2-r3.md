# Interface requests from the stage-2 round-3 implementer (stage2-r3)

Applied locally (in files the round-3 auditor assigned to stage 2), please confirm:
1. `kvt/config/keys.py` `teacher_key(*, receiver, example_id, prefix, cont)`: format tag `kvt-teacher-hidden-v1`; `teacher_topk`
   and `loss_rows` left the key (one hidden-state entry serves exact / top-K / any row mask). `tests/config/test_config_keys.py`
   adapted. Old logit entries on hot disk are never read (other key, and a format check on load).
2. `kvt/models/gqa.py` (new, self-contained): `_Packing` / `_PACKING` / `_packed_attention` (flash varlen, per-segment SDPA
   fallback), the hook at the top of `_causal_attention`, `PackedPrefixLayer` in `_cache_layer_classes`, and
   `GqaAdapter.pack(q_lens, k_lens)` / `GqaAdapter.pack_prefix(cache, prefix, cont)`.
3. `kvt/train/base.py` `TeacherMemo` protocol: `get(key) -> Tensor | None`, `put(key, hidden)` (hidden states, no `heldout`).

Requested (outside stage 2):
4. `kvt/models/base.py` `ModelAdapter`: declare `pack` / `pack_prefix` as optional (default: not packable). Today batching
   checks `callable(getattr(adapter, "pack", None))`; MLA (`mla_dsa.py`) has no varlen path and runs one example per forward.
5. `kvt/config/schema.py` `SpeedConfig`: rename `heldout_teacher_disk` -> `teacher_disk` (it now persists every teacher and
   the step-0 held-out KL); `teacher_memo_gb` comment -> "teacher memo budget when training on CPU" (CUDA training uses
   `teacher_memo_gpu_gb`; there is no host tier any more). `configs/pairs/glm4.7-flash__glm5.3.toml` `teacher_memo_gb = 420`
   is now inert on GPU (delete it).
6. `kvt/fit.py` `_teacher` and `kvt/perf.py` stage2: `need_bytes = rows * hidden_size * dtype bytes` (hidden states, not
   logits). Today the logits estimate only over-states the cap of the auto budget (harmless).
7. `kvt/models/gqa.py` `to_slots`: write each slot's layers straight into one `[B, T, L, w]` buffer (views per layer), so
   `kvt.maps.bridge.stacked` (one extra copy of the source slots, ~1 ms at 7.5k) can go.
8. Long context (directive 6): build each layer's mapped K/V inside `FrozenPrefixLayer.update` (map per layer on demand)
   so the fp32 mapped slots of all layers (+ grads) are never resident at once (~38-75 GB at 128k on the 8B).
9. Stage-1 `kvt/models/fuse.py` regresses stage-2 SHORT examples (host-bound): same tree with/without `fuse_elementwise`,
   real 1.7B->8B, 1024-row continuation, memo hit: train fwd+bwd at a 146-token prefix 176 ms without vs 215 ms with
   (+22%); at 7.5k 340 vs 297 (-13%); held-out and teacher/source prefills are faster with it. Packing (this round) hides
   most of the short-example cost; worth a look by the stage-1 owner (guard / AOT-wrapper overhead per compiled call).
