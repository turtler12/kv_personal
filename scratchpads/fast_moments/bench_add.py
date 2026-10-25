# CPU micro-benchmark (fast-moments): python scratchpads/fast_moments/bench_add.py THREADS [COLS]
"""Per-doc host-side accumulate of one realistic moment block (X = 49152 features, a 4096-column Y block of C by
default: ~8 GB of RAM), old vs new, on the CPU (no GPU here: the GEMM / DMA are not timed; the 'device' outputs are
pre-made host tensors).

old: product fp32 copied into a FRESH pageable host buffer (what ``.to("cpu")`` of a GPU product does), then
     ``acc.add_(fp32)`` (TensorIterator promotes the fp32 operand: a fresh fp64 temporary), all on the main thread.
new: the GPU sums the batch's products in fp64; the 1 GiB block is DMA'd into a REUSED page-locked buffer (not timed:
     async copy engine) and added fp64 += fp64 (torch intra-op threads) on the adder thread; per doc / K docs.
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import torch

threads = int(sys.argv[1])
torch.set_num_threads(threads)
d, q = 49152, int(sys.argv[2]) if len(sys.argv) > 2 else 4096
acc = torch.zeros(d, q, dtype=torch.float64)
prod32 = torch.randn(d, q)                                    # stands for the GPU product
blk64 = prod32.double()                                       # stands for the GPU fp64 block sum
stage = torch.empty(d, q, dtype=torch.float64)                # reused (page-locked on the pod)
pool = ThreadPoolExecutor(1)

def old():
    host = torch.empty(d, q, dtype=torch.float32)             # fresh pageable buffer (page faults)
    host.copy_(prod32)                                        # the D2H memcpy into it
    acc.add_(host)                                            # fp64 += fp32: fp64 temporary
    del host

def new():
    stage.copy_(blk64)                                        # NOT on the CPU on the pod (DMA); timed separately
    pool.submit(acc.add_, stage).result()

def new_add_only():
    pool.submit(acc.add_, stage).result()

def t(f, n=4):
    f()
    out = []
    for _ in range(n):
        t0 = time.perf_counter()
        f()
        out.append(time.perf_counter() - t0)
    return min(out)

el = d * q
r_old, r_new, r_add = t(old), t(new), t(new_add_only)
doc27 = 36864 * (36864 + 496128)                              # 2B->27B: G + C elements per doc (h group)
print(f"threads {threads}: block {d}x{q} ({el*8/2**30:.2f} GiB fp64)")
for name, r in (("old  (fresh pageable + fp32->fp64 add)", r_old), ("new  (stage copy + fp64 add)", r_new),
                ("new  (fp64 add only; copy = DMA on GPU)", r_add)):
    print(f"  {name:42s} {r:.3f} s  = {el/r/1e9:.2f} G elem/s -> 27B per-doc host part {doc27/el*r:.0f} s")
