"""Actual Mini contextual K/V capture without exporting static input embeddings."""

import time
from pathlib import Path

from kvt_vllm import inkling_fixed_tail_fast as fast
from kvt_vllm import inkling_grid_reference_service as reference
from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_transfer import artifact_name, digest, file_digest
from kvt_vllm.inkling_worker import _require


class Service(reference.Service):
    scope = "compact-grid-native-table-serving-v1"

    def implementation_digest(self):
        return digest([reference.implementation_digest(), file_digest(Path(__file__))])

    def request(self, route, body, emit):
        if route != "/grid-mini-table-capture":
            return super().request(route, body, emit)
        _require(self.role == "mini" and body["deployment_sha256"] == self.metadata["deployment_sha256"],
                 "Mini table capture deployment differs")
        ids = body["input_ids"]
        _require(0 < len(ids) < self.maximum and all(type(i) is int and i >= 0 for i in ids),
                 "invalid original Mini prefix")
        artifact = artifact_name({"inkling_artifact": body["artifact"]})
        arena = self.arena_class(self.root / artifact)
        try:
            _require(arena.config.get("omit_embeddings") is True
                     and arena.config.get("embedding_source") == "native-table"
                     and arena.config["source"]["identity"] == self.info["identity"]
                     and arena.config["length"] == len(ids)
                     and arena.config["prefix_sha256"] == digest(ids), "Mini table allocation differs")
            self.llm.collective_rpc("inkling_grid_raw_begin",
                args=(len(ids), self.metadata["settings"]["max_num_batched_tokens"], False))
            output = pilot.native_generate(self.llm, ids, {}, capture=True,
                transfer={"inkling_action": "capture", "inkling_artifact": artifact})
            _require(list(output.prompt_token_ids) == ids and output.finished, "incomplete Mini table forward")
            deadline = time.monotonic() + 120
            while not all((arena.directory / f"source.{rank}.ready.json").exists() for rank in range(8)):
                _require(time.monotonic() < deadline, "Mini table capture timed out")
                time.sleep(.001)
            traces = self.llm.collective_rpc("inkling_grid_raw_end", args=(False,))
            for trace in traces:
                trace["retained_groups"] = ["5.cached_k", "5.cached_v"]
                trace["static_embedding_source"] = "native-normalized-vocabulary-table"
            return dict(artifact=artifact, request_id=output.request_id, prefix_sha256=digest(ids),
                        generation=arena.config["generation"],
                        rank_receipts=[arena.ready("source", r) for r in range(8)],
                        grid_feature_trace=traces, feature_only=True, embedding_capture=False)
        finally:
            arena.close()


if __name__ == "__main__":
    def unsupported(args):
        raise ValueError("use the explicit compact-grid timing client")

    fast.main(service=Service, measurement=unsupported)
