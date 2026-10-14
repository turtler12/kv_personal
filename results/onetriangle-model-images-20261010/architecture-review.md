# Independent implementation review

The independent reviewer found no blocking layout, prompt, RoPE or numerical
parity defect in the implemented two-rank path. The source runs on the exact
target-rendered prefix, tokenizer offsets are aligned sparsely, source RoPE is
removed, the accepted mapper is folded to BF16, and target RoPE is applied in
FP32 before the final BF16 cast. Each decoder rank receives only its contiguous
KV-head partition in its own allocation. TP8 was initially exposed by the CLI
but unsupported in the IPC lifecycle; the final CLI now permits only TP1/2/4.

The reviewer also inspected the installed vLLM0.31.0 image on the test host.
For a caught load failure on only one tensor-parallel rank:

- `vllm/v1/worker/kv_connector_model_runner_mixin.py:79` drains each worker's
  invalid blocks into its connector output.
- `vllm/v1/executor/multiproc_executor.py:340` uses `KVOutputAggregator` and
  gathers responses from all ranks.
- `vllm/distributed/kv_transfer/kv_connector/utils.py:95` unions invalid block
  IDs across workers and attaches the union to the primary output.
- `vllm/v1/core/sched/scheduler.py:1998` identifies the affected requests;
  line2029 discards the generated token, and line2243 applies the configured
  `fail` policy, finishing the request with an error.

A CPU-only probe in that pinned image confirmed that an empty rank0 error set
and rank1 errors `{17,18}` produce `{17,18}` in the aggregated primary output.
An extra connector-side collective was therefore unnecessary. Actual GPU
rank1-only corruption and replay results are recorded separately in the final
validation evidence; this review does not substitute for those tests.
