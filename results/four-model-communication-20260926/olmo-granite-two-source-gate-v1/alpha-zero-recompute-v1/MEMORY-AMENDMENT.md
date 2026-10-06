# Alpha-zero gate backward recomputation amendment

The accepted bit-preserving feasibility run failed during the unwritten
`probe-2-moments-resident-pass-complete` resource observation. The last recorded
stage used 45,455,769,600 bytes of owned GPU memory against the unchanged
46,170,898,432-byte process ceiling. The failure evidence is
`feasibility-bit-preserving-v1/memory-failure-evidence-v1.json`, 64,251 bytes,
SHA-256 `005c4ca9e66ec2548388da04935e78722d09a93c9f57ecc2f6d79285a292934c`.

This additive helper changes only the gate's autograd storage policy. Its input
is the already-live frozen source tensor, the accepted primary and secondary
layer-index vectors, and the existing one-value-per-layer alpha parameter.
Forward retains the declared `primary + alpha * (secondary - primary)` operation
and exact primary-bit selection at positive or negative alpha zero. Backward
saves no full gate-shaped delta. It retains a reference to the frozen source and
the two small index vectors, then recomputes one selected-layer delta at a time
for the alpha dot-gradient. The source remains frozen and receives no gradient.

The public boundary is intentionally narrower than the earlier generic helper:
it requires a frozen source, int64 layer indices, and per-layer alpha. Scalar
alpha and source-gradient behavior are outside this fixed experiment contract;
there is no fallback path. CPU tests compare forward bits, alpha gradients, and
downstream normal-parameter gradients to the accepted helper, run gradcheck, and
prove through saved-tensor hooks that no full gate-shaped delta is retained.

All architecture, mappings, objective, optimizer, seeds, precision, cases,
resource ceilings, cleanup requirements, and qualification gates remain
unchanged. This amendment does not authorize a GPU run or make a quality claim.
