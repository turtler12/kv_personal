# ifc_R2-stage1-r2-sdpa: cuDNN-first SDPA for every GQA forward (owner of kvt/models/gqa.py)

**What.** Speedup round 2, stage 1, put the cuDNN-first SDPA order on the stage-1 prefills only. It is
`kvt/stats/capture.py::SDPA_ORDER`, used in `doc_slots`. Another round-2 agent was editing the attention of
`kvt/models/gqa.py` (`CAUSAL_IMPL`) at the same time, so this change was not made there.

**Proposed.** Move it into `GqaAdapter.forward` and delete the copy in capture.py:

```diff
+from torch.nn.attention import SDPBackend, sdpa_kernel
+SDPA_PRIORITY = [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]
 ...
-        with _hooks(handles), self._grad():
+        with _hooks(handles), self._grad(), sdpa_kernel(SDPA_PRIORITY, set_priority=True):
```

**Why.** Measured on the H200 with torch 2.9.1 and cuDNN 9.10 (`tests/perf_eq/stage1_r2_gpu_check.py`):

- At 32k causal GQA, the kernel takes 24.7 ms with flash and 13.5 ms with cuDNN (32q/8kv), and 12.7 ms vs 6.7 ms (16q/8kv).
- The GLM-shaped masked chunk (d 256) takes 1.4 ms vs 1.0 ms.
- Distance to a float64 reference is the same for both kernels: 2.1e-3 at 32k and 2.27e-3 for the GLM chunk.
- The scout measured forward plus backward at 95.8 → 52.4 ms (32k) and 8.5 → 4.6 ms (9k), so stage-2 teacher and student and eval prefill gain too.

**Still to check on the GPU before moving it** (not covered by the stage-1 check):

- gradients through a frozen mapped prefix (`_causal_attention` with `causal_lower_right`, the stage-2 student);
- left-padded masked batches: fully masked pad-query rows must stay finite under cuDNN.
