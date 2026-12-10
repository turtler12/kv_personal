"""Compact-grid serving with native Small state and audited Mini feature-only capture."""

import time
from pathlib import Path

import torch

from kvt_vllm import inkling_depth_transfer as depth
from kvt_vllm import inkling_fixed_tail_fast as fast
from kvt_vllm import inkling_local_tail_service as local
from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_embedding_table import NormalizedEmbeddingTable, audit_native_rows, capture_native_vocabulary
from kvt_vllm.inkling_transfer import artifact_name, atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import _require


class Worker(local.LocalTailWorker):
    def inkling_grid_raw_begin(self, length, chunk, reference):
        _require(type(reference) is bool, "explicit Mini raw/reference policy required")
        self.inkling_local_tail_begin(length, chunk)
        self.terminal_seen = 0
        self.terminal_full_start = length
        self.terminal_enabled = not reference
        self.local_tail_active = not reference
        return dict(prefix_tokens=length, reference=reference, retained_groups=["5.cached_k", "5.cached_v"])

    def inkling_grid_raw_end(self, reference):
        self.local_tail_active = False
        position = 0
        for step in self.depth_steps:
            _require(
                step["original_start"] == position
                and step["visits"] == 6
                and step["cache_only_final_attention"] == (not reference),
                "Mini raw trace differs",
            )
            _require(
                step["native_final_attention_queries"] == (step["tokens"] if reference else 0),
                "unexpected Mini global attention queries",
            )
            position += step["tokens"]
        _require(position == self.terminal_length, "Mini raw capture omitted original positions")
        return dict(
            steps=self.depth_steps,
            prefix_tokens=position,
            reference=reference,
            retained_groups=["5.cached_k", "5.cached_v", "paired_normalized_embeddings"],
            post_attention_convolutions_available=reference,
        )

    @torch.inference_mode()
    def inkling_grid_vocabulary(self, identity, prompts, directory):
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed

        info = pilot.worker_geometry(self, identity["model_revision"])
        _require(info["identity"] == identity and identity["world"] == 8, "vocabulary native identity differs")
        _require(getattr(self, "embedding_capture", None) is None, "vocabulary during active feature capture")
        native = self.model_runner.get_model()
        rank, model = info["rank"], native.model
        vocab, hidden = int(native.text_config.vocab_size), int(native.text_config.hidden_size)
        table = (
            torch.empty((vocab, hidden), dtype=torch.bfloat16, device=model.embed_tokens.weight.device)
            if rank == 0
            else None
        )
        with gpu_sync_allowed():
            capture = capture_native_vocabulary(
                model, table, rank=rank, world=8, vocabulary_size=vocab, identity=identity
            )
            lookup = NormalizedEmbeddingTable(table, capture) if rank == 0 else None
            audits = [
                audit_native_rows(
                    model, lookup.bind(ids, expected_identity=identity) if lookup else None, ids, rank=rank
                )
                for ids in prompts
            ]
            saved = None
            if rank == 0:
                path = Path(directory) / "normalized-vocabulary.pt"
                atomic_write(path, dict(table=table.cpu(), capture=capture), tensor=True)
                saved = dict(file=path.name, sha256=file_digest(path), table_shape=list(table.shape))
        return dict(
            rank=rank,
            capture=capture,
            audits=audits,
            saved=saved,
            transformer_executed=False,
            implementation_sha256=implementation_digest(),
        )


class Service(local.Service):
    scope = "compact-grid-reference-serving-v1"

    def configure_settings(self, settings, role):
        super().configure_settings(settings, role)
        settings["worker_extension_cls"] = "kvt_vllm.inkling_grid_reference_service.Worker"

    def implementation_digest(self):
        return implementation_digest()

    def request(self, route, body, emit):
        if route not in {"/grid-native-capture", "/grid-mini-capture", "/grid-mini-reference", "/grid-vocabulary"}:
            return super().request(route, body, emit)
        _require(body["deployment_sha256"] == self.metadata["deployment_sha256"], "grid deployment differs")
        artifact = artifact_name({"inkling_artifact": body["artifact"]})
        if route == "/grid-vocabulary":
            _require(self.role == "mini" and 2 <= len(body["prompts"]) <= 4, "Mini vocabulary requires2–4 prompts")
            destination = self.root / artifact
            destination.mkdir(parents=True, exist_ok=False)
            ranks = self.llm.collective_rpc(
                "inkling_grid_vocabulary", args=(self.info["identity"], body["prompts"], str(destination))
            )
            _require({r["rank"] for r in ranks} == set(range(8)), "missing vocabulary ranks")
            return dict(
                ranks=ranks,
                identity=self.info["identity"],
                artifact=artifact,
                implementation_sha256=implementation_digest(),
                setup_only=True,
            )
        ids = body["input_ids"]
        _require(0 < len(ids) < self.maximum and all(type(i) is int and i >= 0 for i in ids), "invalid grid prefix")
        if route in {"/grid-mini-capture", "/grid-mini-reference"}:
            _require(self.role == "mini", "raw features require Mini")
            reference = route.endswith("reference")
            self.llm.collective_rpc(
                "inkling_grid_raw_begin",
                args=(len(ids), self.metadata["settings"]["max_num_batched_tokens"], reference),
            )
            self.llm.collective_rpc("inkling_bind_embedding_capture", args=(ids, str(self.root), artifact))
            try:
                # Bypass the normal terminal scheduling reset; this call still
                # validates complete source ranks and completes the same-pass embeddings.
                reply = depth.Service.request(self, "/capture", body, emit)
                reply["grid_feature_trace"] = self.llm.collective_rpc("inkling_grid_raw_end", args=(reference,))
                reply["feature_only"] = True
                return reply
            except BaseException:
                self.llm.collective_rpc("inkling_abort_embedding_capture")
                raise
        _require(self.role == "small", "compact native capture requires Small")
        arena = self.arena_class(self.root / artifact)
        try:
            _require(
                arena.config["source"]["identity"] == self.info["identity"]
                and arena.config["length"] == len(ids)
                and arena.config["prefix_sha256"] == digest(ids),
                "compact native allocation identity/extent differs",
            )
            output = pilot.native_generate(
                self.llm, ids, {}, capture=True, transfer={"inkling_action": "capture", "inkling_artifact": artifact}
            )
            _require(list(output.prompt_token_ids) == ids and output.finished, "incomplete compact native forward")
            deadline = time.monotonic() + 120
            while not all((arena.directory / f"source.{rank}.ready.json").exists() for rank in range(8)):
                _require(time.monotonic() < deadline, "compact native capture timed out")
                time.sleep(0.001)
            return dict(
                artifact=artifact,
                request_id=output.request_id,
                prefix_sha256=digest(ids),
                generation=arena.config["generation"],
                rank_receipts=[arena.ready("source", r) for r in range(8)],
                scope="native-small-on-explicit-compressed-input",
                physical_positions="consecutive",
            )
        finally:
            arena.close()


def implementation_digest():
    return digest(
        [
            local.implementation_digest(),
            *[
                file_digest(Path(__file__).with_name(n))
                for n in ("inkling_grid_reference_service.py", "inkling_embedding_table.py")
            ],
        ]
    )


if __name__ == "__main__":

    def unsupported(args):
        raise ValueError("use the explicit compact-grid timing client")

    fast.main(service=Service, measurement=unsupported)
