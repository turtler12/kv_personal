"""Measure isolated ridge GEMMs on one previously recorded, nonpublic live arena."""
import argparse
import hashlib
import json
import mmap
import statistics
from pathlib import Path

import torch

from kvt_vllm.inkling_live import _slots
from kvt_vllm.inkling_map import REPLICAS, _start


@torch.inference_mode()
def probe(arena_dir, checkpoint, output):
    config = json.loads((arena_dir / "arena.json").read_text())
    slots, size = _slots(config)
    assert slots == config["slots"] and (arena_dir / "storage").stat().st_size == size
    index_bytes = (checkpoint / "index.json").read_bytes()
    index = json.loads(index_bytes)
    length = config["length"]
    rows = []
    with (arena_dir / "storage").open("rb") as stream, mmap.mmap(
        stream.fileno(), 0, access=mmap.ACCESS_COPY
    ) as buf:
        def view(key):
            slot = slots[key]
            return torch.frombuffer(buf, dtype=torch.bfloat16, offset=slot["offset"],
                                    count=slot["count"]).reshape(slot["shape"])

        for key, record in sorted(index["maps"].items()):
            path = checkpoint / record["path"]
            with path.open("rb") as weights_file:
                assert hashlib.file_digest(weights_file, "sha256").hexdigest() == record["sha256"]
            state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
            spec = state["metadata"]["map"]
            visit, group = spec["target_visit"], spec["state"]
            replicated = group in REPLICAS
            begin = _start(config["target"]["signature"][visit], group, length)
            features = []
            for source in spec["source_visits"]:
                base = _start(config["source"]["signature"][source], group, length)
                for rank in range(1 if replicated else config["source"]["identity"]["world"]):
                    features.append(view(f"source/{rank}/{source}/{group}")[begin-base:].flatten(1))
            features.append(view("embeddings")[begin:].flatten(1))
            inputs = torch.cat(features, dim=1).cuda()
            del features
            expected = torch.cat([view(f"target/{r}/{visit}/{group}").flatten(1)
                                  for r in range(1 if replicated else config["target"]["identity"]["world"])],
                                 dim=1).cuda()
            w = state["W"].cuda()
            for precision in ("fp32", "tf32", "bf16"):
                torch.set_float32_matmul_precision("high" if precision == "tf32" else "highest")
                dtype = torch.bfloat16 if precision == "bf16" else torch.float32
                x, weights = inputs.to(dtype), w.to(dtype)
                result = torch.empty((x.shape[0], weights.shape[1]), dtype=dtype, device=x.device)
                torch.mm(x, weights, out=result)
                times = []
                for _ in range(5):
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record()
                    torch.mm(x, weights, out=result)
                    end.record()
                    end.synchronize()
                    times.append(start.elapsed_time(end))
                pred = result.bfloat16()
                error_sq = (pred.float() - expected.float()).square().sum(dtype=torch.float64).item()
                reference_sq = expected.float().square().sum(dtype=torch.float64).item()
                rows.append(dict(map=key, precision=precision, rows=len(x), flops=2*x.numel()*weights.shape[1],
                                 gemm_ms=statistics.median(times), trials_ms=times, elements=pred.numel(),
                                 equal=(pred == expected).sum().item(), error_sq=error_sq, reference_sq=reference_sq))
                del pred, x, weights, result
    summary = {}
    for precision in ("fp32", "tf32", "bf16"):
        r = [row for row in rows if row["precision"] == precision]
        summary[precision] = dict(maps=len(r), sum_of_median_gemm_ms=sum(x["gemm_ms"] for x in r),
                                  flops=sum(x["flops"] for x in r),
                                  relative_l2=(sum(x["error_sq"] for x in r) /
                                               sum(x["reference_sq"] for x in r))**0.5,
                                  fraction_bf16_values_equal=sum(x["equal"] for x in r)/sum(x["elements"] for x in r))
    output.write_text(json.dumps(dict(scope="CUDA GEMMs only; full retained rows per map, timed individually after warmup",
                                      prefix_tokens=length, arena=config["generation"], gpu=torch.cuda.get_device_name(),
                                      torch=torch.__version__, index_sha256=hashlib.sha256(index_bytes).hexdigest(),
                                      summary=summary, rows=rows)))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("arena", "checkpoint", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    probe(args.arena, args.checkpoint, args.output)
