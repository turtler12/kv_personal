# ifc_D-stage2: interface requests from agent D-stage2 (stage 2: maps/trainable, train/*, methods/kl_distill)

Items 1–2 block exact numerics for two kept recipes and are worked around locally with one `getattr` each in
`kvt/train/batching.py` (`supervised_rows`, `source_prefix`); remove the `getattr` once the fields exist. Items 3–6
are docstring / ABC fixes. Item 7 is a contradiction in DECISIONS #15 for the lead to resolve.

1. **`Example.loss_rows: tuple[int, int] | None = None`** (`kvt/data/base.py`). The continuation rows `[r0, r1)` whose
   next-token distribution carries the loss; None = every row. The task-trace recipe needs it: the old
   `reason_distill.TraceObjective` (and the held-out metric `task_stage2.TraceKL`, `item.rows`) averages the KL only over
   the rows predicting the kept trace tokens, `slice(q_len - 1, q_len - 1 + t_len)` of the continuation
   question + header + trace. The question rows are NOT supervised. The DECISIONS #15 masks (`supervise` think / answer
   / both, `window`) are contiguous spans too, so one span field covers them.
   - Proposed diff: add the field after `group`, with this docstring line: "`loss_rows` = [r0, r1) continuation rows whose
     next-token distribution is supervised (row j = the distribution after cont[j]); None = all rows".
   - `data/examples.py` (agent G) fills it: traces `(q_len - 1, q_len - 1 + t_len)`; selfstudy / corpus None.
   - The teacher memo stores every continuation row, keyed by tokens only, so the field does not need to enter
     `teacher_key`.
2. **`Example.source_prefix: tuple[int, ...] | None = None`.** The tokens the SOURCE prefills, when they differ from
   `prefix`. This is for corpus `pair_shuffle = "cross_doc"` (the null-map control: the old `DocObjective.src_partner`
   prefills doc σ(d)'s prefix while the student and teacher use doc d), and it must have the same length as `prefix`.
   Without the field the control cannot be expressed as an Example.
3. **The supervised positions in the `Batch` / `Example` / `StudentOut` docstrings are off by one** compared with the
   old code. The docstrings say "last prefix token .. cont[-2]". The old student runs the continuation tokens on the
   mapped prefix and supervises the logits AT every continuation token: positions `split .. split + c - 1`, so row j is
   the distribution after `cont[j]`, and the last row predicts the token after the continuation. Both
   `DocObjective.loss` and GLM `doc_kl` do this, and every migrated map was trained that way. I implemented the old
   positions (golden parity passes).
   - Proposed `Example` text: "the loss covers the receiver's next-token distributions at the continuation tokens
     (row j = after cont[j]), the rows in `loss_rows`".
4. **`Batch` layout docstring.** It describes one left-padded sequence. What is implemented (and needed) is:
   - the student layout: the mapped prefix left-padded to P (a frozen cache with per-row positions), plus the
     continuation right-padded to C, with a 2-D mask [B, P + C]. This is the GLM `doc_kl_many` recipe.
   - `loss_mask` = the supervised continuation columns `P + j`.
   - The source prefill is RIGHT-padded (`to_slots` needs an unpadded cache), then re-aligned. The teacher is the whole
     example left-padded.

   Proposed: replace the `Batch` docstring with the `make_batch` docstring of `kvt/train/batching.py`.
5. **Add `dtype: torch.dtype` (the compute / cache dtype) to the `ModelAdapter` ABC.** Stage 2 passes it to
   `from_slots` and the eval-path map. GqaAdapter, MlaDsaAdapter and FakeAdapter all have it already, but the ABC
   does not declare it.
6. **`TeacherOut` docstring says exact logits are "fp32".** The memo keeps the dtype the teacher produced: bf16 on a
   bf16 receiver, which is half the memory and is what the old memo did. Every loss casts to fp32. Proposed wording:
   "logits [N, V] (the receiver's logit dtype; losses cast to fp32)".
7. **DECISIONS #15 vs the old trace recipe.** #15 says "The traces recipe supervises the question tokens too; that is
   legacy for kind="traces"". The old code says otherwise: `reason_distill.TraceObjective` sets `pos_weight` = a 0/1
   mask over the trace rows only, and `TraceKL` scores `item.rows` only. So legacy = `supervise_question = false`
   for traces. Please re-check before G encodes it.

## For phase 3 (fit.py) and agent E (no interface change, how to call)
- `Stage2Context.teacher`: build it with `kvt.train.teacher.memo_for(speed, device=tgt.input_device,
  receiver=tgt.spec.name, need_bytes=...)`. It resolves `"auto"` memo tiers from free memory and puts held-out
  teachers on hot disk when `heldout_teacher_disk` is set.
- `train_loop(step_loss=...)`: `step_loss(examples)` may backpropagate itself in micro-batches and return the detached
  step loss. If the returned loss still requires grad, the loop backpropagates it. `kvt.train.loop.TrainingPaused`
  is raised on `kvt stop --pause` after the state is saved. The step should exit with a "paused" status, not as a
  failure.
- The shared held-out evaluator for attn_calib is `kvt.train.batching.PairObjective.heldout_kl(examples, mapper,
  frozen=False)` with `mapper = kvt.maps.trainable.slotmap_mapper(slotmap, tgt.dtype)`: the eval path, as the old
  HeteroFold check.
