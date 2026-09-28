# Output-span oracle diagnostic

This diagnostic projects archived native Phi3 prefix-cache content into the exact
affine output span of the frozen selected V2 decoder. It compares mapped content,
projected-native content, and the archived native cache using suffix-only Phi3 calls.
All arms are oracle-only and set `oracle_target_prefill_used=true`,
`quality_certified=false`, and `checkpoint_promotion_allowed=false`.

CPU-only validation checks the frozen 12-case selection, checkpoint/capture lineage,
and projection rank, idempotence, span reconstruction, basis orthogonality, and
residual orthogonality on deterministic small fixtures:

```bash
PYTHONPATH=research research/kv-transfer/.venv/bin/python \
  results/four-model-communication-20260926/output-span-oracle-diagnostic/run.py \
  --validate-only
```

The later scheduled MPS run is:

```bash
PYTHONPATH=research research/kv-transfer/.venv/bin/python -u \
  results/four-model-communication-20260926/output-span-oracle-diagnostic/run.py \
  --output results/four-model-communication-20260926/output-span-oracle-diagnostic/mps-run-v1 \
  --device mps --dtype float16 --attention eager
```

For each layer, the script computes a CPU float32 thin SVD of the 320×6,144 direction
matrix. The affine center is `bias * y_scale + y_mean`; direction rows are
`concat(decoder, residual_up) * y_scale`. Only singular vectors above the standard
shape-scaled numerical tolerance are retained. Projection and Phi suffix evaluation
then run on the selected device.

The combined row span is an optimistic containing space: nonlinear residual
coefficients are coupled to the decoder latent in the actual adapter. Every V2 output
lies in this span, but not every projected point is necessarily attainable by one
latent. Failure of the projected-native arm implicates the fixed output basis;
success only shows that the containing basis is large enough.

For the frozen cases, the largest source/target prefixes are 330/337 tokens. The
static report estimates an upper-bound non-Phi working set of about 1.3 GiB for
the resident V2 adapter, all bases, source content, two target-content buffers, and
one fp16 target cache. It also records the 392 MB checkpoint file separately. The
estimate excludes Phi3 weights, SVD/BLAS workspace, allocator retention,
generation activations, and logits.

The result can show whether the fixed selected decoder subspace loses material native
cache information. It cannot establish that rank 320 is globally sufficient or
insufficient, certify source-only inference, or justify checkpoint promotion.
