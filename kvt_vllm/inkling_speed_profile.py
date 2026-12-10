"""Opt-in worker CUDA intervals for one diagnostic request, never a speed claim."""

import time

import torch

from kvt_vllm.inkling_worker import _require


class SpeedProfileMixin:
    def inkling_speed_profile_begin(self):
        _require(not getattr(self, 'speed_profile_active', False), 'profile already armed')
        self.speed_profile_active, self.speed_profile_steps = True, []
        if getattr(self, 'speed_profile_installed', False):
            return
        model = self.model_runner.get_model()
        methods = [(model, name, name) for name in ('forward', 'compute_logits')]
        for visit, layer in enumerate(model.model.layers):
            for component in ('attn', 'mlp'):
                methods.append((getattr(layer, component), 'forward', f'layer{visit}.{component}'))
        for owner, attribute, name in methods:
            native = getattr(owner, attribute)

            def install(native, name):
                def wrapped(*args, **kwargs):
                    if not self.speed_profile_active:
                        return native(*args, **kwargs)
                    a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                    start = time.perf_counter()
                    a.record()
                    value = native(*args, **kwargs)
                    b.record()
                    self.speed_profile_steps.append((name, a, b, time.perf_counter()-start))
                    return value
                return wrapped

            setattr(owner, attribute, install(native, name))
        self.speed_profile_installed = True

    def inkling_speed_profile_end(self):
        from vllm.distributed import get_tensor_model_parallel_rank
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed

        _require(self.speed_profile_active, 'profile was not armed')
        self.speed_profile_active = False
        rows = []
        with gpu_sync_allowed():
            for name, a, b, cpu in self.speed_profile_steps:
                b.synchronize()
                rows.append(dict(stage=name, cpu_dispatch_seconds=cpu, cuda_interval_ms=a.elapsed_time(b)))
        self.speed_profile_steps = []
        _require(any(row['stage'] == 'forward' for row in rows), 'profile missed model forward')
        return dict(rank=get_tensor_model_parallel_rank(), diagnostic_only=True, stages=rows)
