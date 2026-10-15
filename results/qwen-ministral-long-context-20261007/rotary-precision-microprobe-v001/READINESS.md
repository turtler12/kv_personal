# Rotary precision microprobe worker readiness

Implementation is ready for independent review and separately supervised admission.
No remote access, GPU execution or model-weight loading occurred during this slice.

- Worker SHA256: `bd360dc391c604fb04f52a4a5f3c9dd7f67f815db4fef365ab42c7b51cd16104`
- Test SHA256: `b35016f8e9ec72c9a2148d33844feb977fa62b2c01e5281a7e542809dd149ec9`
- Frozen root design SHA256: `54c173d029919be58672b925be59581f3249b599ae426bae24698ebb4ecf472f`

## Invocation

`python worker.py --design /absolute/design.json --output /new/attempt/result`

The output directory must not exist. The parent launches high and highest in
fresh sequential subprocesses; it imports Torch only after both finish, loads
artifacts with `weights_only=True, map_location='cpu'`, and checks that parent CUDA
remains uninitialized. Its `result.json` contains CPU comparisons. Child policy
receipts live in `high/child-result.json` and `highest/child-result.json`.
The supervisor, not this worker, owns four shared GPU locks and process-group
wall/RSS limits. The worker enforces its CUDA allocation and artifact limits.

Children use CUDA_VISIBLE_DEVICES=0,1 and active cuda:1. They set only the legacy
`torch.set_float32_matmul_precision` API, never newer mixed precision APIs. They
check the exact installed module and config SHA256 values before constructing
only `Ministral3RotaryEmbedding(Ministral3Config(**text_config), device=cuda:1)`.
Thus the actual pinned YaRN constructor and attention scaling remain operative;
there is no hand-coded default-frequency replacement or full-model constructor.
FP32 default dtype is required and recorded. Constructor buffer dtype/values stay
unchanged in the constructor arm. The separately labeled bf16_sensitivity arm is
included if constructor inverse-frequency buffers are FP32. It is not evidence
of actual from_pretrained buffer dtype.

Actual `aten.bmm` output is captured using TorchDispatchMode. Independently built
inverse-frequency/position operands are checked against dispatched operands and
passed to explicit `torch.bmm`. Exactly one full actual FP32 frequency tensor is
saved per call; explicit recomputation retains equality, max difference and raw
value hashes only. Returned BF16 cosine/sine, actual position tensors and strides,
both inverse-frequency buffers and attention scaling are preserved. CPU loading
checks file hashes and actual frequency hashes before comparing cross-policy,
full-vs-prefix/suffix, and repeat tensors. Discrepancies are reported, not repaired.

The fixed 2 policies x 2 buffer conditions x 2 repeats contain 96 calls: full,
prefix, suffix, and nine individual decode positions each. Primary retained
frequency/cos/sin tensors total 400,816,128 bytes; positions total 4,175,168 bytes.
The constructor config head_dim=128 and these byte formulas are independently
checked. 64 MiB reserve covers small buffers/metadata/serialization, for an
estimate of 472,100,160 bytes below 512 MiB. Per-call peak CUDA allocation is
checked against 1 GiB. Network and common external model-weight file opens are
blocked by a child audit hook; this is defense in depth, not a general sandbox.

## Validation

`research/kv-transfer/.venv/bin/python -m pytest -q .../test_worker.py`
→ **13 passed in 1.55s**.

Compilation of worker and tests passed. The root-created frozen design validates.
CPU tests cover actual BMM dispatch capture using tiny rotary modules, constructor
FP32 versus BF16 buffers, full/split including a length-one suffix, repeat equality,
real cross-policy changes, file hash corruption, duplicate artifact avoidance,
nonfinite/type mismatch comparisons, scope guards, failed receipts and refusal
to overwrite previous attempts. Parent comparison integration runs entirely on
CPU. The local venv lacks the installed Ministral3 module; exact installed-runtime
constructor validation must occur on the authorized host before scientific use.

All-equal results close only this tested rotary-policy effect. They cannot pass
native reconstruction or transfer gates. Any discrepancy warrants a separately
frozen next diagnostic. No training, scoring, tokenizer, model weights, or FINAL
input is part of this worker.
