# Interface requests from the stage-2 round-4 implementer (stage2-r4)

1. **One free-memory helper (directive 5).** `kvt/train/batching.py::available_bytes` (free + allocator-cached) and
   `room_bytes` (that minus `HEADROOM` = 0.1) are now what every stage-2 plan sizes from (`resolve_speed`, the teacher
   memo). `kvt/engine/padded.py::room` is the same function as `available_bytes`. Proposal: move both to
   `kvt/models/placement.py` next to `free_bytes` (`available_bytes(device)`, `room_bytes(device, free=None)`), and
   have padded / attn_calib / finetune / moments use them; batching and teacher then import them from there.
2. **`FrozenPrefixLayer.update` (gqa.py) copies the whole prefix per layer** (`torch.cat([prefix, new])`), and flash
   attention saves that copy: one extra receiver cache (t bytes per prefix token, 19 GB at 128k on the 8B) for the
   whole backward. Build the frozen cache as a `[B, H, p + c_max, D]` buffer whose tail the continuation writes, or
   give flash the two pieces (split-KV + log-sum-exp merge). With it the stage-2 prefix footprint drops from about
   s + 2.2 t to s + 1.2 t (`Footprint.prefix` in batching.py would follow).
3. **`kvt/models/gqa.py::GqaAdapter.from_slots` rounds the mapped key to bf16 before re-applying RoPE** (MLA's rounds
   after, in fp32). If GQA also rotated in fp32 and rounded once (SPEC 3, "round once"), `bridge.mapped_cache` could
   not cast the key slot early, so nothing changes in memory; it is a numerics consistency note only.
4. **`kvt perf --stage stage2` cannot time long context**: it draws prompts of 1/4 .. 1 x `prompt_cap` (about 8k).
   Proposal: `--prompt-len N` (all train / held-out prompts exactly N tokens) so the measurer can time 32k / 64k /
   128k stage 2 with the real pipeline; until then `tests/perf_eq/stage2_r4_gpu_check.py` times it.
5. `kvt/perf.py` / `kvt/pipeline/steps.py` still pass `need_bytes = rows * vocab * 2` to `memo_for` (logits, not
   hidden states, round-3 item 6). Harmless now (the auto memo budget is `min(need, room)` and `resolve_speed` sets
   aside the real hidden-state bytes), but `rows * hidden * itemsize` is the true need.
