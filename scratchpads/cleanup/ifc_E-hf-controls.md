# ifc_E-hf-controls: interface requests from agent E (methods/attn_calib, controls/finetune)

Nothing here blocks the code: each item is worked around locally and says how.

1. **`Example.loss_rows` (supports ifc_D-stage2 #1).** attn_calib's trace queries and both controls read the supervised
   rows through `kvt.train.batching.supervised_rows` (D's `getattr`). Without the field, trace examples supervise every
   row: attn_calib then queries one position past the sequence and refuses, and lora_kl / sft-on-traces train on the
   question rows too. G must fill it for traces (`(q_len - 1, q_len - 1 + t_len)`).
2. **`ModelAdapter.dtype` (= ifc_D-stage2 #5).** attn_calib applies the base map in `tgt.dtype` (the old rt_dtype) and
   sizes captures from it (`# type: ignore[attr-defined]` today).
3. **Corpus data for attn_calib (phase 3 / G, no schema change).** `AttnCalibConfig` has no `ContinuationConfig`, but
   `data/examples.corpus_examples` takes one. Contract implemented here: every corpus example is one whole document
   (`prefix + cont`, mapped whole, queries = its last `tail_window` positions) and `cont` = its last `es_continuation`
   tokens (the held-out e2e KL span; checked on the held-out examples). Phase 3 can pass
   `ContinuationConfig(source="document", heldout_source="same", mode="fixed", length=cfg.es_continuation)`.
4. **A host-memory knob for attn_calib layer groups.** The old `KVT_CALIB_HOST_GB` / `KVT_JOB_MEM_GB` env vars are gone;
   the grouping is now `min(256 GiB, 0.5 x MemAvailable)` (the old implicit default; memory only, never the result).
   Proposed: `SpeedConfig.calib_host_gb: float | "auto" = "auto"` (not hashed). Tests monkeypatch
   `kvt.methods.attn_calib.host_budget`.
5. **`ControlContext.loader` (new optional field, my file).** `ControlContext` carries specs and a layout but no loaded
   models, so the control fit loads them: `loader(spec, placement, train)`, default `kvt.models.registry.load(...,
   speed=ctx.speed)` on the fit layout (source train=True on `layout.source`, receiver on `layout.receiver` with
   `first_share`). Tests pass prebuilt adapters through it. Phase 3 may pass its own loader (e.g. to reuse a loaded
   receiver).
6. **SFT dropped target ids (SCHEMAS section 8).** The record should "list dropped target ids (looped; out of budget
   with finished_only)", but `Stage2Data` cannot carry them and the examples carry no finish/looped flags, so the
   builder must drop them and the control cannot know which. Proposed: `Stage2Data.notes: Mapping[str, object]`
   (e.g. `{"dropped": {"looped": [...], "out_of_budget": [...]}}`, not hashed) copied into the record. Today the
   record lists `train_ids` only.
7. **Record provenance `code_commit`.** `ControlContext` has no code commit; the record's provenance has gpu / tf /
   torch / host / timestamps only. Proposed: a `code_commit: str` field on `ControlContext` (and on
   `Stage2Context` / fit records, where phase 3 writes it).
8. **SCHEMAS section 8 wording.** (a) Full weights are saved in the model's own dtype (bf16 for every real model; a
   fp32 test model stays fp32), not "bf16" unconditionally. (b) Add the merge rule: `W <- (W.float() + (alpha / rank)
   (A B)^T).to(W.dtype)` (one rounding; the old lora_kl merged in bf16, the old SFT in fp32 - one clean rule). (c) A
   lora_kl that selects step 0 writes a weights file with NO tensors (the digest still exists) and `selected_step = 0`.
9. **hidden_constants.md items kept as documented code constants, not config fields** (proposed fields listed there;
   adding any of them would re-key controls / attn_calib maps):
   - K5 the selection metric depends on `stop.rule` (fixed_best = per-layer held-out calibration loss, early_stop =
     whole-map e2e KL), K6 KL eps 1e-9, K7 init draw order, K4 warmup rounding `max(1, int(frac x steps))`;
   - L-2 SFT warmup `max(1, round(frac x total))`, L-3 shuffle salt `"sft1015"`, L-4 SFT LoRA kaiming-uniform init
     from a CPU generator, L-5 fp32 master + autocast, fused AdamW on CUDA, default betas / eps, L-6 token-mean
     reduction over the effective batch, L-10 KD teacher logits rounded to bf16 (`KD_TEACHER_DTYPE`);
   - K2 (tail clamp) is now a refusal (`tail_window >= len(doc)` raises), as hidden_constants.md proposed.
