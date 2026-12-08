"""Diagnostic-only exact prefill chunk boundaries; native model kernels unchanged."""

from vllm.v1.core.sched.scheduler import Scheduler

from kvt_vllm.inkling_worker import _require

BOUNDARIES = [1024, 2048, 3072, 4095, 4160]


class GeometryScheduler(Scheduler):
    def schedule(self, *args, **kwargs):
        active = [r for r in self.requests.values() if not r.is_finished()]
        _require(len(active) <= 1, "geometry proof requires one native request")
        budget = self.max_num_scheduled_tokens
        if active:
            request = active[0]
            params = request.kv_transfer_params or {}
            boundaries = params.get("inkling_geometry_boundaries")
            _require(boundaries == BOUNDARIES and request.num_prompt_tokens == 4160, "unregistered geometry request")
            computed = request.num_computed_tokens
            if params.get("inkling_action") == "load":
                computed = max(computed, params["inkling_prefix_length"])
            _require(computed in [0, *BOUNDARIES[:-1]], "unexpected/replayed prefill start")
            stop = next(p for p in boundaries if p > computed)
            self.max_num_scheduled_tokens = min(budget, stop - computed)
        try:
            return super().schedule(*args, **kwargs)
        finally:
            self.max_num_scheduled_tokens = budget
