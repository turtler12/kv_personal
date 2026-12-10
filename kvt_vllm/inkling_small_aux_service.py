"""Explicit Small auxiliary endpoint alongside ordinary teacher/transfer APIs."""

import time
from pathlib import Path

from kvt_vllm import inkling_depth_transfer as depth
from kvt_vllm import inkling_fixed_tail_fast as fast
from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_small_aux import SmallAuxMixin
from kvt_vllm.inkling_teacher_probe import Service as TeacherService
from kvt_vllm.inkling_teacher_probe import TeacherWorker
from kvt_vllm.inkling_transfer import digest, file_digest
from kvt_vllm.inkling_worker import _require


class Worker(SmallAuxMixin, TeacherWorker):
    pass


class Service(TeacherService):
    def configure_settings(self, settings, role):
        super().configure_settings(settings, role)
        if role == "small":
            settings["worker_extension_cls"] = "kvt_vllm.inkling_small_aux_service.Worker"

    def request(self, route, body, emit):
        if route != "/aux-capture":
            return super().request(route, body, emit)
        _require(self.role == "small" and body.get("purpose") == "auxiliary", "explicit auxiliary request required")
        ids = body["input_ids"]
        _require(0 < len(ids) < self.maximum and all(type(i) is int and i >= 0 for i in ids), "invalid auxiliary input")
        _require(body["deployment_sha256"] == self.metadata["deployment_sha256"], "deployment differs")
        truncate, capture = body.get("truncate", True), body.get("capture", True)
        _require(type(truncate) is bool and type(capture) is bool, "auxiliary flags must be booleans")
        anchor, early = body.get("anchor_visit", 5), body.get("capture_early", False)
        _require(anchor in (5, 11, 17) and type(early) is bool and (not early or capture), "invalid auxiliary state policy")
        store = Path("/result/small-aux-captures") / digest([body["nonce"], ids, truncate, capture, anchor, early])
        self.llm.collective_rpc(
            "inkling_aux_begin", args=(body["nonce"], len(ids), digest(ids), truncate, capture, anchor, early)
        )
        began = time.perf_counter()
        try:
            output = pilot.native_generate(self.llm, ids, {"max_tokens": 1, "temperature": 0, "seed": 42})
        finally:
            seconds = time.perf_counter() - began
            ranks = self.llm.collective_rpc("inkling_aux_end", args=(str(store),))
        _require(output.finished and list(output.prompt_token_ids) == ids, "auxiliary changed prompt")
        _require({r["rank"] for r in ranks} == set(range(self.info["identity"]["world"])), "missing auxiliary rank")
        return dict(
            prompt_sha256=digest(ids),
            tokens=len(ids),
            ranks=ranks,
            directory=str(store),
            prefill_seconds=seconds,
            anchor_visit=anchor,
            capture_early=early,
            truncate=truncate,
            capture=capture,
            auxiliary_source_sha256=file_digest(Path(__file__)),
            unused_sampler_output=True,
            timing_scope="native auxiliary generation; capture copies included when enabled",
        )


if __name__ == "__main__":
    fast.main(service=Service, measurement=depth.measure)
