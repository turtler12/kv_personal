"""Training-only native continuation capture for explicitly positioned content KL."""

import time
from pathlib import Path

from kvt_vllm import inkling_fixed_tail_fast as fast
from kvt_vllm.inkling_content_logit import GENERATION_TOKENS
from kvt_vllm.inkling_receiver_logit_service import Service as LogitService
from kvt_vllm.inkling_transfer import digest, file_digest
from kvt_vllm.inkling_worker import _require


class Service(LogitService):
    def implementation_digest(self):
        return digest(
            [
                super().implementation_digest(),
                file_digest(Path(__file__)),
                file_digest(Path(__file__).with_name("inkling_content_logit.py")),
            ]
        )

    def request(self, route, body, emit):
        if route != "/training-continuation":
            return super().request(route, body, emit)
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt

        ids = body["input_ids"]
        _require(self.role == "small" and body["purpose"] == "train", "training reference only")
        _require(body["deployment_sha256"] == self.metadata["deployment_sha256"], "deployment changed")
        _require(
            0 < len(ids) and len(ids) + GENERATION_TOKENS <= self.maximum and ids[-1] == 200010,
            "question boundary differs",
        )
        _require(all(type(x) is int and x >= 0 for x in ids), "invalid original IDs")
        sampling = dict(max_tokens=GENERATION_TOKENS, temperature=0.0, seed=42, detokenize=False)
        began = time.perf_counter()
        out = self.llm.generate([TokensPrompt(prompt_token_ids=ids)], [SamplingParams(**sampling)], use_tqdm=False)[0]
        _require(out.finished and list(out.prompt_token_ids) == ids and len(out.outputs) == 1, "native incomplete")
        result = out.outputs[0]
        generated = list(result.token_ids)
        _require(0 < len(generated) <= GENERATION_TOKENS, "native output budget differs")
        return dict(
            uid=body["uid"],
            input_ids_sha256=digest(ids),
            input_tokens=len(ids),
            generated_ids=generated,
            generation=sampling,
            request_id=out.request_id,
            finish_reason=result.finish_reason,
            wall_seconds=time.perf_counter() - began,
            implementation_sha256=self.implementation_digest(),
            purpose="training native teacher reference",
            cache_injection=False,
        )


if __name__ == "__main__":
    fast.main(service=Service)
