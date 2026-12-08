"""Full64 causal distributions with actual native chunk/ID proofs."""

from pathlib import Path

import torch

from kvt_vllm.inkling_full_kl_worker import FullKLWorker, full_metrics
from kvt_vllm.inkling_transfer import digest, file_digest
from kvt_vllm.inkling_worker import _require


class GeometryWorker(FullKLWorker):
    def inkling_geometry_kl_begin(self, spec):
        armed = self.inkling_full_kl_begin(spec)
        self.geometry_chunks = []
        if getattr(self, "geometry_hook", None) is None:

            def trace(module, args, kwargs):
                if self.kl_spec is None:
                    return
                from vllm.utils.gpu_sync_debug import gpu_sync_allowed

                positions = args[0] if args else kwargs["positions"]
                # Native Inkling text model signature is (positions, hidden_states).
                with gpu_sync_allowed():
                    p = positions.detach().cpu().tolist()
                _require(p and p == list(range(p[0], p[-1] + 1)), "noncontiguous actual positions")
                self.geometry_chunks.append(dict(start=p[0], stop=p[-1] + 1, count=len(p)))

            self.geometry_hook = self.model_runner.get_model().model.register_forward_pre_hook(trace, with_kwargs=True)
        return armed

    @torch.inference_mode()
    def inkling_geometry_kl_end(
        self,
        teacher_path,
        teacher_sha,
        save_teacher,
        targets,
        validation_path,
        old_teacher_path,
        old_teacher_sha,
        expected_chunks,
    ):
        spec = dict(self.kl_spec)
        result = self.inkling_full_kl_end(teacher_path, teacher_sha, save_teacher, targets, validation_path, True)
        _require(self.geometry_chunks == expected_chunks, "actual worker prefill geometry differs from prescription")
        result["actual_prefill_chunks"] = self.geometry_chunks
        result["original_input_ids_sha256"] = spec["input_ids_sha256"]
        if self.kl_rank == 0:
            from vllm.utils.gpu_sync_debug import gpu_sync_allowed

            _require(file_digest(old_teacher_path) == old_teacher_sha, "historical native teacher changed")
            old = torch.load(Path(old_teacher_path), weights_only=True, map_location="cpu")
            current = torch.load(Path(validation_path), weights_only=True, map_location="cpu")
            _require(old["targets"] == current["targets"] == targets, "teacher continuation differs")
            _require(
                old["spec"]["input_ids_sha256"] == spec["input_ids_sha256"]
                and old["spec"]["start"] == spec["start"]
                and old["spec"]["stop"] == spec["stop"],
                "historical full64 rows/IDs differ",
            )
            with gpu_sync_allowed():
                result["versus_original_monolithic"] = full_metrics(
                    old["logits"].cuda(), current["logits"].cuda(), targets
                )
            result["historical_teacher_sha256"] = old_teacher_sha
        result["trace_sha256"] = digest(self.geometry_chunks)
        return result
