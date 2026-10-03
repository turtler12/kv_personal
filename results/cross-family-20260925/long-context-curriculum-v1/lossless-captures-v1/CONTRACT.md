# Lossless capture storage: infrastructure acceptance contract

This is an additive local storage helper for a possible future experiment. It does not authorize promotion, change a scientific objective, qualify a route, or modify the running heldout evaluation. Local implementation is already authorized; actual future data preparation, capture and training remain conditional on the completed heldout controls and an independently reviewed experiment protocol.

## Invariants

- Preserve every existing capture, checkpoint, result and failed attempt. Never overwrite a destination or mutate the input file.
- Use only the Python standard library for the codec: a single zlib stream at level 1, with codec identity and settings recorded.
- Record exact raw and compressed byte lengths and SHA-256 digests. Restoration must reproduce the serialized raw bytes exactly, not merely approximately equal tensors.
- Bound input and decompressor output chunks. Reject malformed metadata, truncation, trailing bytes, incorrect hashes and sizes, missing EOF, and expansion beyond the declared raw size. Do not expose an unverified decoded path.
- Publish encoded output exclusively and only after successful encoding. Successful `os.link` is the commit point; never inspect or delete the destination to roll it back. Before commit, clean the operation's temporary on failure. After commit, if temporary cleanup fails, raise `CommittedCaptureCleanupError` with `committed=True`, destination, owned temporary path, and complete byte/hash metadata. The caller must record this committed outcome, stop normal publication, and reconcile only its own temporary; it must not retry or roll back the destination. A concurrent replacement must survive. Cleanup failures cannot guarantee the filesystem removed the temporary.
- Provide a context-managed verified local spool for consumers requiring a seekable file. Clean only that context's spool on normal exit or error. Document that callers must finish file-backed reads within its lifetime.
- Do not import models or use GPUs. Tests may round-trip tiny existing-library CPU tensors in temporary fixtures.

## Caller responsibilities before any future GPU use

The future caller must independently bind the new codec, schema, input manifests and protocol; retain the 30 GiB free-space reserve; and account for the compressed corpus, the largest simultaneous raw/decoded spool, checkpoint publication temporaries, journals and concurrency headroom. One historical shard's compression ratio is an estimate, not a capacity guarantee. This helper must not lower reserve checks or silently shrink datasets.

The caller must validate original tensor geometry, dtypes and content metadata after byte-exact restoration. Any mmap-backed object must remain valid until its consumer finishes; an existing loader's mmap lifetime must not be assumed to work after the spool is closed. A future source capture may use an explicitly temporary raw staging file before publishing a compressed artifact, but existing published evidence is never replaced or deleted.

A committed cleanup exception describes the bytes published at the commit point; it does not establish that a concurrently replaced destination still contains those bytes. Reconciliation must verify its current contents against the recorded metadata before accepting an artifact. Preserve the exception and its chained cause as failure evidence.

## Required CPU evidence

Tests must cover byte-exact encode/decode and tiny CPU tensor equality; digest/length corruption; truncated and trailing streams; output-overrun refusal; existing-destination preservation; cleanup after encoding, verification and consumer failures; and bounded decompression. Run targeted tests, Ruff and Pyright, then obtain a separate implementation review before integrating into a new experimental runner. Preserve failed tests and probes where they represent experimental evidence. No quality, latency or whole-corpus capacity claim follows from these codec checks.
