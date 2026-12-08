"""Isolated guarded-objective worker; identical native row/head projection geometry."""

from pathlib import Path

import torch

from kvt_vllm.inkling_rpc import InklingRPCWorkerExtension
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest
from kvt_vllm.inkling_worker import _require
from scripts.inkling_full_kl_guarded_policy import SETTINGS_SHA, metrics


class GuardedKLWorker(InklingRPCWorkerExtension):
    def inkling_full_kl_begin(self, spec):
        from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size

        _require(get_tensor_model_parallel_world_size() == 8, "Small TP8 required")
        _require(getattr(self, "kl_spec", None) is None, "previous projection incomplete")
        _require(
            spec["stop"] - spec["start"] == 64 and 0 < spec["start"] < spec["stop"] <= spec["length"],
            "exact64 causal rows",
        )
        self.kl_spec, self.kl_rows = spec, []
        self.kl_rank = get_tensor_model_parallel_rank()
        if getattr(self, "kl_hook", None) is None:
            model = self.model_runner.get_model()
            _require(type(model).__name__ == "Inkling2ForConditionalGeneration", "native packed Inkling required")

            def collect(module, args, output):
                if self.kl_spec is None:
                    return
                from vllm.utils.gpu_sync_debug import gpu_sync_allowed

                with gpu_sync_allowed():
                    positions = args[0]
                    hidden = output[0] if isinstance(output, tuple) else output
                    _require(
                        hidden.ndim == 2 and len(hidden) == len(positions),
                        "sequence-parallel/padded output unsupported",
                    )
                    mask = (positions >= self.kl_spec["start"]) & (positions < self.kl_spec["stop"])
                    if bool(mask.any()):
                        self.kl_rows.append((positions[mask].detach().clone(), hidden[mask].detach().clone()))

            self.kl_hook = model.model.register_forward_hook(collect)
        return dict(rank=self.kl_rank, nonce=spec["nonce"], spec_sha256=digest(spec))

    @torch.inference_mode()
    def inkling_full_kl_end(
        self, teacher_path, teacher_sha, save_teacher, targets, validation_path=None, validation_save=False
    ):
        from vllm.utils.gpu_sync_debug import gpu_sync_allowed

        from kvt_vllm.inkling_map import _tensor_digest

        spec, self.kl_spec = self.kl_spec, None
        _require(spec is not None and self.kl_rows, "no native final rows observed")
        with gpu_sync_allowed():
            positions = torch.cat([x[0] for x in self.kl_rows])
            hidden = torch.cat([x[1] for x in self.kl_rows])
            self.kl_rows = []
            _require(
                torch.equal(positions, torch.arange(spec["start"], spec["stop"], device=positions.device)),
                "missing/replayed causal rows",
            )
            # All ranks participate in the native TP head collectives. Only rank0
            # retains trusted full vectors and computes the scalar objective.
            logits = self.model_runner.get_model().compute_logits(hidden)
            result = dict(
                rank=self.kl_rank,
                nonce=spec["nonce"],
                spec_sha256=digest(spec),
                positions=positions.cpu().tolist(),
                hidden_dtype=str(hidden.dtype),
                hidden_sha256=_tensor_digest(hidden.cpu()),
                native_output_head=True,
                guarded_settings_sha256=SETTINGS_SHA,
            )
            if self.kl_rank == 0:
                _require(logits is not None and logits.shape[0] == 64, "native output head omitted rank0 logits")
                logits = logits.float()
                path = Path(teacher_path)
                path.parent.mkdir(parents=True, exist_ok=True)
                if save_teacher:
                    _require(not path.exists(), "teacher immutable file already exists")
                    atomic_write(path, dict(spec=spec, logits=logits.cpu(), targets=targets), tensor=True)
                    teacher = logits
                else:
                    _require(file_digest(path) == teacher_sha, "teacher physical SHA changed")
                    saved = torch.load(path, weights_only=True, map_location="cpu")
                    _require(saved["targets"] == targets, "different continuation labels")
                    teacher = saved["logits"].to(logits.device)
                result.update(metrics=metrics(teacher, logits, targets), teacher_sha256=file_digest(path))
                if validation_path is not None:
                    validation = Path(validation_path)
                    validation.parent.mkdir(parents=True, exist_ok=True)
                    if validation_save:
                        _require(not validation.exists(), "zero validation vector already exists")
                        atomic_write(validation, dict(logits=logits.cpu(), targets=targets), tensor=True)
                    else:
                        saved = torch.load(validation, weights_only=True, map_location="cpu")
                        _require(saved["targets"] == targets, "zero validation targets differ")
                        result["zero_validation"] = metrics(saved["logits"].to(logits.device), logits, targets)
                    result["zero_validation_sha256"] = file_digest(validation)
            return result
