"""Perf scout (round 10), CPU only: checkpoint read cost per rank. Not collected by pytest.

``python _perf10_read.py <model> <mode> <rank> <world>``: walk every tensor of the model's checkpoint (safe_open, mmap)
and read it whole (``full``), as dim-0 slice ``rank`` of ``world`` (``slice``), or whole into a pinned host buffer
(``pinned``); prints GB read and seconds. ``pretrained``: ``AutoModelForCausalLM.from_pretrained`` on the CPU (the
plain GQA TP path every rank runs today)."""

from __future__ import annotations

import json
import sys
import time

import torch


def main() -> None:
    model, mode, rank, world = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    from safetensors import safe_open

    from kvt.config.load import load_models
    from kvt.models.fp8_dequant import CheckpointIndex, checkpoint_dir
    from kvt.models.gqa import _weights_cache

    spec = load_models()[model]
    t0 = time.perf_counter()
    if mode == "pretrained":
        from transformers import AutoModelForCausalLM
        m = AutoModelForCausalLM.from_pretrained(spec.hf_id, revision=spec.revision, cache_dir=_weights_cache(spec),
                                                 dtype=torch.bfloat16, device_map={"": "cpu"})
        n = sum(p.numel() * p.element_size() for p in m.parameters())
        print(json.dumps({"mode": mode, "rank": rank, "gb": round(n / 1e9, 1),
                          "s": round(time.perf_counter() - t0, 1)}), flush=True)
        return
    index = CheckpointIndex.of(checkpoint_dir(spec.hf_id, spec.revision, cache_dir=_weights_cache(spec)))
    by: dict[str, list[str]] = {}
    for k, s in index.weight_map.items():
        by.setdefault(s, []).append(k)
    n = 0
    for shard in sorted(by):
        with safe_open(str(index.root / shard), framework="pt", device="cpu") as f:
            for k in by[shard]:
                if mode == "slice":
                    sl = f.get_slice(k)
                    shp = sl.get_shape()
                    if len(shp) >= 1 and shp[0] >= world:
                        c = shp[0] // world
                        t = sl[rank * c:(rank + 1) * c]
                    else:
                        t = f.get_tensor(k)
                else:
                    t = f.get_tensor(k)
                if mode == "pinned":
                    t = torch.empty_like(t, pin_memory=True).copy_(t)
                else:
                    t = t.clone()   # touch every page (get_tensor is a lazy mmap view)
                n += t.numel() * t.element_size()
    print(json.dumps({"model": model, "mode": mode, "rank": rank, "world": world, "gb": round(n / 1e9, 1),
                      "s": round(time.perf_counter() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()
