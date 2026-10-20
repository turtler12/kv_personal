# ifc R2-stage2 -> lead / R4 (core, guards, configs, R2-data)

Stage-2 work-arounds are in place; nothing below blocks my tests.

1. **`tests/guards/constants_allowlist.py`** (R2-guards / lead):
   - `kvt/train/losses.py` became `kvt/train/loss_terms.py` (the `LOSS_TERMS` registry the guard expects). Rename the
     keys `kvt/train/losses.py::{TOPK_EPS,REL_MSE_EPS,PROB_FLOOR}` to `kvt/train/loss_terms.py::...`.
   - Delete `kvt/controls/finetune.py::_KL` (gone).
   - Add `kvt/methods/kl_distill.py::ROLLOUT_CHUNK`: ("ops", "student rollouts per resume save: crash granularity only").
2. **`kvt/methods/base.py::required_capabilities`** (core, ext A2 #8): replace the `loss.per_layer` special case with
   `for k in m.stage2.loss.terms: LOSS_TERMS[k].requires` (`kvt.train.loss_terms.LOSS_TERMS[k].requires` is
   `ATTENTION_PROBS` for attn_out / attn_map / hidden, `NONE` for kl). Not urgent: `LossConfig.per_layer` still
   gives the same answer.
3. **`Stage2Context.rules: GlobalsConfig`** (core, optional): stage 2 and the controls read `GlobalsConfig.stage2` /
   `.sft` through `load_globals()` (`kvt.train.loop.stage2_rules`, `kvt.controls.finetune.sft_rules`), the same
   work-around R2-stage1 uses. A context field would let the fit step pass the exact globals it hashed.
4. **`configs/methods/heterofold-task.toml`** (core configs): it inherits `queries = "native"` from `heterofold`, which
   queries every receiver-native position (question + header + trace). The old task calibration
   (`~/kvt_ref/kvt/task_stage2.py:66-69`) queried the trace-token positions only, i.e. `queries = "supervised"`. Add
   `queries = "supervised"` under `[stage2]` there if the task maps must reproduce the old recipe (DECISIONS #37 says
   task mode keeps the old rule). The golden trace test runs with `supervised`.
5. **R2-data / fit wiring** (not core, for the lead to route):
   - SFT and lora_kl read targets ONLY from `Example.mask` (row r = logits at `len(prefix) + r`, target
     `seq[len(prefix) + r + 1]`). A gold / eval-row target example must therefore carry the prompt's last token as
     `cont[0]` with mask `(True,) * len(answer) + (False,)` (the after-end row has no target). Same layout as traces.
   - `Stage2Context.rollout` must return the rolled-out examples with their masks set (data/examples' one mask
     builder); `kl_distill` stores and restores them.
   - `tests/data/test_data_{traces,corpus}.py` import `kvt.train.batching.supervised_rows` / `source_prefix`, both
     deleted: use `Example.mask` / `Example.source_ids`.
