# Genuine Mini maximum-context trial: exact static input table

This is a physical transport variant of the genuine Mini route, not the distilled
Mini-K/V candidate. Mini still reads every original prefix token through its first
five local blocks and writes the first global layer's contextual K/V at every
original position. Only its static normalized input embeddings are reconstructed
from a previously captured native vocabulary table.

The pinned native forward implementation is
`embed_input_ids(ids) = embed_norm(embed_tokens(ids))` in
`vllm/models/inkling2/nvidia/model.py`, SHA-256
`b4d2bc025ea9fc1177f374c73b145268bf84924209f29b80645b0d50fa778948`.
This operation depends on the token ID and fixed embedding/normalization weights,
not the token's position or context. The actual native TP8 vocabulary capture
contains all 200,058 IDs, each with 2,304 BF16 values, from the pinned Mini revision
`fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`. CPU preflight verifies the complete
capture coverage and every requested original token ID, including special IDs.

For position t, the client reconstructs `[E(token[t]), E(token[t−1])]`; the second
vector is zero only at absolute position zero. Carry across every 512-row chunk is
preserved. The original 6,656-wide BF16 projection input keeps its exact column
order: contextual K, contextual V, then the two static embeddings. Its original
512-row CPU GEMM, including the final short chunk, is unchanged.

The change removes the `[N,2,2304]` GPU embedding export (about 9 GiB on GPU0 at
one million tokens) and its device-to-host copy. The vocabulary table is amortized
model setup; binding original IDs, gathering table rows, actual Mini prefill,
projection, Small prefill, correction, and the first token remain within request
timing. It introduces no content selector.

Each host has a separately pinned ticket under
`/home/ubuntu/inkling-grid-true-max-table-20261210`. Before any timing, both real
development canaries must match every one of the 2,304 final target state groups.
The requested timing order is max input 1,048,575 tokens, then optional 524,288.
Both use the already frozen original input hashes and a fixed 1,024-token document
suffix. A same-host native control is required for a speed ratio; cross-host
numbers remain explicitly unpaired. All new GPU work stops by 17:44 UTC.

Verification before a GPU grant: 24 focused tests pass, lint and compilation pass,
and the pinned image imports the new service in a CPU-only container. Full GPU
state equivalence and maximum-context feasibility remain runtime gates. No new
latency or answer-quality result is claimed by this document.
