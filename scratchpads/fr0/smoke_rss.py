"""Host-RAM smoke (fit-rank0-moments): every rank of a torchrun group loads the same local safetensors file as the fit
loads its stats file (``parse_safetensors`` on CPU) either the OLD way (``atomic.read_bytes``: a private bytearray per
rank) or the NEW way (``atomic.map_bytes``: a shared copy-on-write mapping), reads every tensor (as a host solve
would), and prints its RssAnon / RssFile / VmHWM deltas; rank 0 also prints the host's MemAvailable drop.

    python scratchpads/fr0/smoke_rss.py make <file> <gb>
    torchrun --standalone --nproc-per-node 2 scratchpads/fr0/smoke_rss.py load <file> old|new
"""

from __future__ import annotations

import json
import os
import sys
import time

import torch


def status() -> dict[str, int]:
    out = {}
    for line in open("/proc/self/status"):
        k, _, v = line.partition(":")
        if k in ("VmRSS", "RssAnon", "RssFile", "RssShmem", "VmHWM"):
            out[k] = int(v.split()[0]) // 1024   # MiB
    return out


def avail() -> int:
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    return 0


def main() -> None:
    from kvt.store import atomic

    mode, path = sys.argv[1], sys.argv[2]
    if mode == "make":
        gb = float(sys.argv[3])
        n = int(gb * 2**30 / 8 / 8)
        ts = {f"t{i}": torch.randn(n, dtype=torch.float64) for i in range(8)}
        atomic.save_safetensors_atomic(path, ts, {"kvt": "{}"})
        return
    import torch.distributed as dist

    dist.init_process_group("gloo")
    rank = dist.get_rank()
    dist.barrier()
    a0, s0 = avail(), status()
    data = atomic.read_bytes(path) if sys.argv[3] == "old" else atomic.map_bytes(path)
    tensors, _ = atomic.parse_safetensors(data, name=path)
    del data
    t0 = time.time()
    total = sum(float(t.sum()) for t in tensors.values())   # touch every page, as a host solve reads the moments
    s1 = status()
    dist.barrier()
    a1 = avail()
    row = {"rank": rank, "mode": sys.argv[3], "read_s": round(time.time() - t0, 2), "checksum": total,
           **{f"d_{k}_MiB": s1[k] - s0.get(k, 0) for k in s1}, "VmHWM_MiB": s1["VmHWM"]}
    if rank == 0:
        row["host_MemAvailable_drop_MiB"] = a0 - a1
    print(json.dumps(row), flush=True)
    dist.barrier()
    del tensors
    dist.destroy_process_group()


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    main()
