# Interpretation and candidate optimizations

Measured Llama3.1-8B to Qwen3-14B, checkpoint256; synthetic recall; shared H100s.
The source prefill33.5ms plus receiver question pass32.8ms already equals the
native full first-forward66.2ms. The current runtime executes these serially.
The receiver still runs all40 layers for the question. Mapper17.9ms plus
alignment/RoPE15.6ms and target-cache construction7.0ms add to that path.
Instrumented means sum108.3ms; separate paired-boundary median is102.1ms.

Candidates below are hypotheses, not measured improvements:

1. Runtime-only first: test TF32 internal matmul precision for the FP32 mapper,
   then BF16 mapper inference if quality remains acceptable. Fold constant
   normalization where algebra permits and inspect GEMM efficiency. Same
   checkpoint, dev checks then a fresh frozen evaluation; no silent changes to
   the completed measurement. PyTorch2.7 documents the precision/performance
   tradeoff: https://docs.pytorch.org/docs/2.7/generated/torch.set_float32_matmul_precision.html
2. Fuse/batch alignment, inverse RoPE, pooling and target-cache operations;
   preallocate buffers and reduce Python loops and many device copies. Profiling
   must distinguish CPU overhead, GPU kernels and transfers before selecting
   a kernel rewrite. Intra-call RoPE table reuse is ALREADY implemented.
   Sparse overlap reduction previously changed numerics: never assume equality.
3. Larger scheduling change: pipeline source and receiver layers. Each target
   layer's translator uses only one selected source layer plus layer0, and the
   selected source depth is monotone. Thus once that source cache exists, Qwen
   can process the question at the corresponding target layer while Llama
   continues later layers. Needs a custom executor and CUDA dependencies;
   shared target/sourceGPU0 for32B limits overlap. More per-layer launches,
   copies and reduced batching could erase gains. This was independently
   reviewed for dependency validity, not benchmarked.
4. If the source cache already exists for the application, reuse it and measure
   a distinct warm-source scenario. That avoids recomputing the33.5ms source
   stage; it is not an optimization to claim against the cold-source benchmark.

Compilation/CUDA graphs may help shape-stable tensor regions but can increase
memory and require compatible nonmutating CUDA graphs. Do not blindly promise
full-prefill speedups from a decode/static-cache recipe:
https://docs.pytorch.org/docs/2.7/generated/torch.compile.html
https://huggingface.co/docs/transformers/v4.57.3/en/kv_cache

No experimental speedup is claimed. The ongoing32B run retains the frozen
model/mapper recipe; only allocator configuration changed for OOM recovery.
