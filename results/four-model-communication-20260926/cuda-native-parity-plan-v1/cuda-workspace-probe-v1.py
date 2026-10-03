"""Tiny process-local allocator probe; no model or quality measurement."""
import gc
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

base = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("bound_parity_runner", base / "runner.py")
runner = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = runner
spec.loader.exec_module(runner)
runner.validate_protocol(base / "protocol.json")
os.environ.update(runner.validate_pretorch_environment(os.environ))
os.environ.update(USE_TF="0", USE_FLAX="0")
with runner.persistent_lock():
    before = runner.nvidia_snapshot(0)
    runner.validate_gpu_admission(before, os.getpid())
    assert before["gpu"]["uuid"] == "GPU-6921986c-762e-7cca-b03f-abc354e13109"
    import torch
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction((1 << 30) / torch.cuda.get_device_properties(0).total_memory)
    controls = runner.configure_cuda_precision(torch)
    measurements = []
    def observe(label):
        torch.cuda.synchronize()
        measurements.append({"label": label, "allocated": torch.cuda.memory_allocated(), "reserved": torch.cuda.memory_reserved()})
    observe("before_tensors")
    left = torch.ones((1024, 1024), dtype=torch.float16, device="cuda")
    right = torch.ones_like(left)
    product = left @ right
    observe("after_matmul")
    del left, right, product
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    observe("after_tensor_deletion_gc_empty_cache")
    clear = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
    assert callable(clear), "Pinned Torch runtime lacks the reviewed process-local cleanup function"
    clear()
    gc.collect()
    torch.cuda.empty_cache()
    observe("after_clear_cublas_workspaces")
    report = {"schema": "cuda-workspace-allocation-probe/v1", "observed_unix": time.time(), "torch": torch.__version__, "gpu": before, "precision_controls": controls, "measurements": measurements, "no_model_loaded": True, "quality_certified": False}
    with (base / "cuda-workspace-probe-v1-result.json").open("x") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    print(json.dumps(report))
