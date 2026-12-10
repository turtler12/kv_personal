"""Native Small reference capture for paired training and diagnostic state swaps.

The ordinary transfer endpoints and their transport digest are inherited.
Only explicitly tagged diagnostic calls run the expensive teacher prefix.
"""

import time
from pathlib import Path

from kvt_vllm import inkling_depth_transfer as depth
from kvt_vllm import inkling_fixed_tail_fast as fast
from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_tail_queries import TailQueryMixin
from kvt_vllm.inkling_transfer import artifact_name, digest, file_digest
from kvt_vllm.inkling_worker import _require


class TeacherWorker(TailQueryMixin, depth.DepthWorker):
    pass


class Service(depth.Service):
    def configure_settings(self, settings, role):
        super().configure_settings(settings, role)
        if role == "small":
            settings["worker_extension_cls"] = "kvt_vllm.inkling_teacher_probe.TeacherWorker"

    def tail_queries(self, body):
        ids, uid, positions = body["input_ids"], body["uid"], body["query_positions"]
        _require(self.role == "small" and body.get("purpose") == "train", "query capture is a training reference")
        _require(body["deployment_sha256"] == self.metadata["deployment_sha256"], "deployment differs")
        _require(0 < len(ids) < self.maximum and all(type(i) is int and i >= 0 for i in ids), "invalid full prompt")
        _require(
            positions == sorted(set(positions))
            and 0 < len(positions) <= 32
            and all(type(i) is int and 0 <= i < len(ids) for i in positions),
            "invalid query positions",
        )
        store = Path("/result/teacher-tail-queries") / digest([uid, ids, positions])
        store.mkdir(parents=True, exist_ok=True)
        self.llm.collective_rpc("inkling_begin_tail_queries", args=(uid, len(ids), positions, "train", digest(ids)))
        try:
            out = pilot.native_generate(self.llm, ids, {"max_tokens": 1, "temperature": 0, "seed": 42})
        finally:
            ranks = self.llm.collective_rpc("inkling_end_tail_queries", args=(str(store),))
        _require(
            out.finished and list(out.prompt_token_ids) == ids and {r["rank"] for r in ranks} == set(range(8)),
            "incomplete native question capture",
        )
        return dict(
            uid=uid,
            prompt_sha256=digest(ids),
            query_positions=positions,
            ranks=ranks,
            directory=str(store),
            purpose="train",
            teacher_probe_sha256=file_digest(Path(__file__)),
        )

    def request(self, route, body, emit):
        if route == "/teacher-queries":
            return self.tail_queries(body)
        if route != "/teacher-capture":
            return super().request(route, body, emit)
        _require(
            self.role == "small" and body.get("purpose") in {"train", "oracle"}, "expected explicit teacher request"
        )
        _require(body["deployment_sha256"] == self.metadata["deployment_sha256"], "deployment differs")
        ids = body["input_ids"]
        _require(0 < len(ids) < self.maximum and all(type(i) is int and i >= 0 for i in ids), "invalid teacher prefix")
        artifact = artifact_name({"inkling_artifact": body["artifact"]})
        arena = self.arena_class(self.root / artifact)
        try:
            _require(
                arena.config["source"]["identity"] == self.info["identity"]
                and arena.config["length"] == len(ids)
                and arena.config["prefix_sha256"] == digest(ids),
                "teacher allocation does not match this complete prefix",
            )
            output = pilot.native_generate(
                self.llm, ids, {}, capture=True, transfer={"inkling_action": "capture", "inkling_artifact": artifact}
            )
            _require(list(output.prompt_token_ids) == ids and output.finished, "incomplete teacher forward")
            end = time.monotonic() + 120
            world = self.info["identity"]["world"]
            while not all((arena.directory / f"source.{r}.ready.json").exists() for r in range(world)):
                _require(time.monotonic() < end, "teacher capture timed out")
                time.sleep(0.002)
            receipts = [arena.ready("source", r) for r in range(world)]
            return dict(
                artifact=artifact,
                request_id=output.request_id,
                generation=arena.config["generation"],
                prefix_sha256=digest(ids),
                rank_receipts=receipts,
                teacher_probe_sha256=file_digest(Path(__file__)),
                purpose=body["purpose"],
                scope="native-small-reference-only",
            )
        finally:
            arena.close()


if __name__ == "__main__":
    fast.main(service=Service, measurement=depth.measure)
