# Receiver-memory diagnosis and observed failure

Subsequent capacity-v2 evidence confirms a 32K backward OOM on GPU 1 at
1791521228.1910772, after successful 8K/16K stages. It attempted another
512 MiB with 382.56 MiB free on a 39.49 GiB card; PyTorch reported 36.39 GiB
allocated and 2.22 GiB reserved but unused. The failure is preserved with SHA
`40163d55ceb543a283d805c0e898b28e96f87c6b11944897d6a08b37ac56bb0b`.
48K and 64K were not attempted. The causal explanation below still requires
the proposed diagnostic; observing an OOM alone does not identify its cause.

This read-only diagnosis follows the completed public 8K capacity stage and
the running 16K stage. It does not establish a failure at an untested length
or authorize a claim that a memory repair has passed. Active capacity-v2 source
and all output artifacts remain unchanged.

The 8K full objective update used 25.7297 GiB maximum allocated memory and
26.2695 GiB maximum reserved memory. At 16K, live memory use was approximately
32 GiB on the busiest 40 GB A100; the terminal peak is still pending.

The runtime builds one mapped receiver cache per question, immediately
backpropagates, and releases the graph. Captures are detached CPU BF16 tensors;
mapper arithmetic already checkpoints fixed token blocks. There is no intended
cross-question graph accumulation.

Transformers 4.57.3 `sdpa_attention_forward` expands grouped-query K/V when
an attention mask is present. Cached multi-token suffixes require a causal mask.
For Qwen's 64 query heads, eight KV heads and head dimension 128, expanded
BF16 K+V occupies 256 MiB per layer at 8K. Across a 12-layer receiver shard,
that is about 3, 6, 12, 18 and 24 GiB at 8K, 16K, 32K, 48K and 64K.

Retention of those expanded tensors by SDPA backward is a strong explanation
for the observed memory growth, but the saved tensors and selected backend
must be measured on the actual Torch 2.7.0 runtime. The local inspection runtime
uses Torch 2.9.1. Compact caches, rotary operations and concatenation also grow
with context length.

If a real backward OOM occurs, the smallest proposed repair is non-reentrant
checkpointing of only `sdpa_attention_forward`, after `cache.update` and before
K/V expansion. Recompute expansion and SDPA during backward while retaining
compact Q/K/V and the same mask. Do not checkpoint the mutable cache update.
Do not enable the default Transformers decoder checkpointing path: it discards
supplied `past_key_values`, which would remove mapped-prefix conditioning.

Before any adoption, use a new immutable diagnostic/source/output version:

1. Measure saved tensor metadata and synchronized allocated peaks on the pinned
   A100 runtime, without retaining extra tensor references in instrumentation.
2. Compare ordinary and checkpointed attention at actual GQA geometry in FP32
   and BF16, including both absent and present query gradients. Require the
   same mask, cache length, outputs and strict Q/K/V gradients.
3. Re-run the twelve corrected full-objective qualification configurations,
   retaining unchanged thresholds and AdamW checks.
4. Repeat the full public capacity ladder with resident optimizer moments.

No such repair or diagnostic has been launched at this note.
