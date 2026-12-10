"""Raw next-token teacher/student distributions over fixed compact cache membership."""

import math
import time
from pathlib import Path

from kvt_vllm import inkling_fixed_tail_fast as fast
from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_live import Arena
from kvt_vllm.inkling_logit_distillation import TOPK, probabilities
from kvt_vllm.inkling_teacher_probe import Service as TeacherService
from kvt_vllm.inkling_transfer import digest, file_digest
from kvt_vllm.inkling_worker import _require


class Service(TeacherService):
    arena_class = Arena
    max_chunk_tokens = 2048
    scope = "fixed-compact-receiver-logit-calibration-v1"

    def configure_settings(self, settings, role):
        _require(role == "small", "receiver calibration only serves Small")
        fast.Service.configure_settings(self, settings, role)
        settings["kv_transfer_config"].update(
            kv_connector="ReceiverLogitConnector",
            kv_connector_module_path="kvt_vllm.inkling_receiver_logit_connector",
        )
        settings["max_logprobs"] = TOPK
        settings["logprobs_mode"] = "raw_logprobs"

    def implementation_digest(self):
        return digest([
            fast.implementation_digest(),
            *[file_digest(Path(__file__).with_name(name)) for name in (
                "inkling_receiver_logit_service.py",
                "inkling_receiver_logit_connector.py",
                "inkling_receiver_logit_plans.py",
            )],
        ])

    def request(self, route, body, emit):
        if route != "/training-logits":
            return super().request(route, body, emit)
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt
        ids = body["input_ids"]
        support = body.get("support_ids")
        artifact, end = body.get("artifact"), body.get("prefix_length", 0)
        _require(body["purpose"] == "train" and self.role == "small", "training-only logits")
        _require(body["deployment_sha256"] == self.metadata["deployment_sha256"], "deployment changed")
        _require(0 < len(ids) < self.maximum and all(type(x) is int and x >= 0 for x in ids), "bad IDs")
        _require((artifact and 0 < end < len(ids)) or (not artifact and end == 0), "bad prefix")
        _require(support is None or len(support) == len(set(support)) == TOPK, "bad teacher support")
        ranks = self.verify_target(artifact, end, ids) if artifact else []
        transfer = (
            dict(inkling_action="load", inkling_artifact=artifact, inkling_prefix_length=end) if artifact else None
        )
        sampling = dict(
            max_tokens=1,
            temperature=1.0,
            top_p=1.0,
            top_k=-1,
            min_p=0.0,
            repetition_penalty=1.0,
            seed=42,
            ignore_eos=True,
            detokenize=False,
        )
        sampling.update(logprobs=TOPK) if support is None else sampling.update(logprob_token_ids=support)
        began, start_ns = time.perf_counter(), time.time_ns()
        out = self.llm.generate(
            [TokensPrompt(prompt_token_ids=ids)],
            [SamplingParams(**sampling, extra_args={"kv_transfer_params": transfer} if transfer else None)],
            use_tqdm=False,
        )[0]
        _require(out.finished and list(out.prompt_token_ids) == ids and len(out.outputs) == 1, "incomplete logits")
        result = out.outputs[0]
        _require(len(result.token_ids) == len(result.logprobs) == 1, "need one actual terminal")
        raw = result.logprobs[0]
        if support is None:
            support = sorted(raw, key=lambda x: (-float(raw[x].logprob), x))[:TOPK]
        _require(len(support) == TOPK and all(x in raw for x in support), "missing teacher support token")
        logs = [float(raw[x].logprob) for x in support]
        partition = probabilities(logs)
        loads = []
        if artifact:
            request_id = pilot.loaded_request_id(out, artifact, end, len(ids))
            loads = pilot.verify_loaded(
                self.root, artifact, ranks, dict(boundary=dict(input_ids=ids), prefix_length=end), request_id, start_ns
            )
        return dict(
            uid=body["uid"],
            input_ids_sha256=digest(ids),
            prompt_tokens=len(ids),
            support_ids=support,
            logprobs=logs,
            raw_support_mass=math.fsum(math.exp(x) for x in logs),
            other_probability=partition[-1],
            sampled_ids=list(result.token_ids),
            prefix_length=end,
            load_receipts=loads,
            request_id=out.request_id,
            logprobs_mode="raw_logprobs",
            wall_seconds=time.perf_counter() - began,
            implementation_sha256=self.implementation_digest(),
        )


if __name__ == "__main__":
    fast.main(service=Service)
