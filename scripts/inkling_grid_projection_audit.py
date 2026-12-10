"""Isolate GPU projection rounding on frozen native source tensors; no model calls."""

import argparse
import json
from pathlib import Path

import torch

from kvt_vllm.inkling_grid_sharded import project_source_cpu_streamed
from kvt_vllm.inkling_transfer import atomic_write, file_digest


def compare(actual, expected):
    delta = actual.float() - expected.float()
    return dict(exact=torch.equal(actual, expected), changed=(actual != expected).sum().item(),
                elements=actual.numel(), max_abs=delta.abs().max().item(),
                rms=delta.square().mean().sqrt().item())


@torch.inference_mode()
def run(args):
    torch.set_num_threads(8)
    assert args.device.startswith("cuda:") and not args.output.exists()
    args.output.mkdir(parents=True)
    manifest = json.loads((args.fixtures / "cpu-summary.json").read_text())
    assert manifest["complete"]
    rows = []
    initial = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    initial_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        for spec in manifest["rows"]:
            path = args.fixtures / spec["file"]
            assert file_digest(path) == spec["file_sha256"]
            obj = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            x, weight, expected = obj["x"], obj["projection"], obj["reference"]
            replay = torch.cat([x[i:i + 512] @ weight for i in range(0, len(x), 512)])
            assert torch.equal(replay, expected), "CPU runtime differs from saved reference"
            raw = x.to(args.device)

            class Source:
                def __init__(self, value):
                    self.columns = [value[:, i * 128:(i + 1) * 128].contiguous() for i in range(16)]
                    self.columns.append(value[:, 2048:].contiguous())
                    torch.cuda.synchronize(value.device)

                def ready(self, role, rank=0):
                    assert role in {"source", "embeddings"}

                def tensor(self, name):
                    if name == "embeddings":
                        return self.columns[-1]
                    _, rank, visit, state = name.split("/")
                    assert visit == "5"
                    column = int(rank) + 8 * (state == "cached_v")
                    return self.columns[column]

            streamed = project_source_cpu_streamed(Source(raw), weight)
            cells = {}
            for name, dtype, reduced in (("bf16-reduced", torch.bfloat16, True),
                                         ("bf16-no-reduction", torch.bfloat16, False),
                                         ("fp32-ieee", torch.float32, False),
                                         ("fp64", torch.float64, False)):
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = reduced
                a, b = x.to(device=args.device, dtype=dtype), weight.to(device=args.device, dtype=dtype)
                actual = torch.cat([(a[i:i + 512] @ b).bfloat16().cpu() for i in range(0, len(x), 512)])
                cells[name] = compare(actual, expected)
                torch.save(actual, args.output / f"{spec['file']}.{name}.pt")
            rows.append(dict(uid=obj["uid"], prefix_sha256=obj["prefix_sha256"], shape=list(x.shape),
                             cpu_reference_exact=True, gpu_modes=cells,
                             single_gpu_pinned_transport=compare(streamed, expected)))
            atomic_write(args.output / "summary.json", dict(complete=False, rows=rows))
        atomic_write(args.output / "summary.json", dict(complete=True, rows=rows,
                     source_manifest_sha256=file_digest(args.fixtures / "cpu-summary.json"),
                     client_sha256=file_digest(__file__), device=torch.cuda.get_device_name(args.device),
                     torch_version=torch.__version__, timing_claim=False, quality_claim=False))
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = initial
        torch.backends.cuda.matmul.allow_tf32 = initial_tf32


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    run(parser.parse_args())
