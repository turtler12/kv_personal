"""Pure CPU boundary for a fresh Phi-to-Granite ridge initialization."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
import hashlib
import json
import math
from typing import Any


SELECTED_CASES = 16
RIDGE = 0.01
MAXIMUM_TOKENS = 16_384
SEED = 2026100103
DIMENSIONS = {
    "source_layers": 32,
    "source_width": 6144,
    "target_layers": 40,
    "target_width": 2048,
    "rank": 256,
    "residual_rank": 64,
}
EXPECTED_PARAMETERS = 152_965_120
_BINDING_KEYS = {
    "case_id",
    "article_sha256",
    "source_capture_sha256",
    "source_tensor_sha256",
    "source_render_sha256",
    "target_render_sha256",
}
_PAIR_KEYS = _BINDING_KEYS | {
    "study_split",
    "source",
    "target",
    "source_geometry",
    "target_geometry",
    "source_prefix_ids",
    "target_prefix_ids",
    "target_native_prefix_proof",
}


class FreshAdapterInitError(ValueError):
    """The prospective initialization inventory or evidence changed."""


def _canonical(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _digest(value: Any) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(
        character not in "0123456789abcdef" for character in value
    ):
        raise FreshAdapterInitError("binding digest must be lowercase SHA-256")
    return value


def _ids(value: Any, *, label: str) -> list[int]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise FreshAdapterInitError(f"{label} must be a token-ID sequence")
    result = list(value)
    if not result or any(
        isinstance(token, bool) or not isinstance(token, int) or token < 0
        for token in result
    ):
        raise FreshAdapterInitError(f"{label} contains invalid token IDs")
    return result


def _tensor_digest(tensor: Any) -> str:
    cpu = tensor.detach().cpu().contiguous()
    header = {
        "shape": list(cpu.shape),
        "dtype": str(cpu.dtype),
    }
    digest = hashlib.sha256(
        json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    )
    digest.update(cpu.numpy().tobytes())
    return digest.hexdigest()


def _validate_tensor(
    tensor: Any,
    *,
    shape: tuple[int, int, int],
    label: str,
    torch: Any,
) -> None:
    if (
        not isinstance(tensor, torch.Tensor)
        or tuple(tensor.shape) != shape
        or tensor.device.type != "cpu"
        or tensor.dtype != torch.float32
        or tensor.requires_grad
        or not bool(torch.isfinite(tensor).all())
    ):
        raise FreshAdapterInitError(
            f"{label} must be a detached finite CPU float32 tensor with shape {shape}"
        )


def _binding(record: Any) -> dict[str, Any]:
    if not isinstance(record, dict) or set(record) != _BINDING_KEYS:
        raise FreshAdapterInitError("predeclared binding fields changed")
    if not isinstance(record["case_id"], str) or not record["case_id"]:
        raise FreshAdapterInitError("case_id must be nonempty")
    for key in _BINDING_KEYS - {"case_id"}:
        _digest(record[key])
    return record


def _native_prefix_proof(proof: Any, prefix: list[int]) -> None:
    expected = {
        "input_tokens": len(prefix),
        "consumed_input_ids": prefix,
        "input_ids_sha256": _canonical([prefix]),
        "resulting_cache_tokens": len(prefix),
    }
    if proof != expected:
        raise FreshAdapterInitError("target native-prefix teacher proof changed")


def init_from_paired_captures(
    pairs: Sequence[Mapping[str, Any]],
    *,
    predeclared: Sequence[Mapping[str, Any]],
    training_case_ids: Collection[str],
    adapter_class: Any,
    rendering: Any,
    torch: Any,
    seed: int = SEED,
) -> tuple[Any, dict[str, Any]]:
    """Validate 16 already-loaded TRAIN pairs and initialize a fresh adapter.

    Runtime and filesystem I/O deliberately remain outside this function. The
    caller must hash-bind capture files before loading and pass the resulting
    immutable metadata in both ``predeclared`` and ``pairs``.
    """

    if (
        len(pairs) != SELECTED_CASES
        or len(predeclared) != SELECTED_CASES
        or isinstance(seed, bool)
        or not isinstance(seed, int)
        or seed < 0
    ):
        raise FreshAdapterInitError("initialization requires 16 predeclared pairs and a seed")
    bindings = [_binding(dict(record)) for record in predeclared]
    selected_ids = [record["case_id"] for record in bindings]
    if len(set(selected_ids)) != SELECTED_CASES:
        raise FreshAdapterInitError("predeclared initialization cases must be unique")
    train_ids = set(training_case_ids)
    if len(train_ids) < SELECTED_CASES or not set(selected_ids).issubset(train_ids):
        raise FreshAdapterInitError("initialization cases must belong to frozen TRAIN")

    initialization: list[dict[str, Any]] = []
    pair_proofs: list[dict[str, Any]] = []
    for pair_value, expected in zip(pairs, bindings, strict=True):
        pair = dict(pair_value)
        if set(pair) != _PAIR_KEYS:
            raise FreshAdapterInitError("paired capture fields changed")
        if any(pair[key] != expected[key] for key in _BINDING_KEYS):
            raise FreshAdapterInitError("paired capture differs from its predeclared binding")
        if pair["study_split"] != "training" or pair["case_id"] not in train_ids:
            raise FreshAdapterInitError("DEV or unknown case entered initialization")

        source_ids = _ids(pair["source_prefix_ids"], label="source_prefix_ids")
        target_ids = _ids(pair["target_prefix_ids"], label="target_prefix_ids")
        _native_prefix_proof(pair["target_native_prefix_proof"], target_ids)
        if pair["source_render_sha256"] != _canonical(
            {"prefix_ids": source_ids, "geometry": pair["source_geometry"]}
        ) or pair["target_render_sha256"] != _canonical(
            {"prefix_ids": target_ids, "geometry": pair["target_geometry"]}
        ):
            raise FreshAdapterInitError("render binding changed")

        source, target = pair["source"], pair["target"]
        _validate_tensor(
            source,
            shape=(DIMENSIONS["source_layers"], len(source_ids), DIMENSIONS["source_width"]),
            label="source",
            torch=torch,
        )
        _validate_tensor(
            target,
            shape=(DIMENSIONS["target_layers"], len(target_ids), DIMENSIONS["target_width"]),
            label="target",
            torch=torch,
        )
        if _tensor_digest(source) != pair["source_tensor_sha256"]:
            raise FreshAdapterInitError("source tensor content hash changed")
        try:
            plan = rendering.alignment_plan(
                pair["source_geometry"], pair["target_geometry"], device="cpu"
            )
        except (TypeError, ValueError, RuntimeError) as error:
            raise FreshAdapterInitError("source/target geometry cannot be aligned") from error
        if plan.source_tokens != len(source_ids) or plan.target_tokens != len(target_ids):
            raise FreshAdapterInitError("alignment plan token geometry changed")
        dense = plan.to_dense()
        if (
            tuple(dense.shape) != (len(target_ids), len(source_ids))
            or dense.device.type != "cpu"
            or not bool(torch.isfinite(dense).all())
        ):
            raise FreshAdapterInitError("alignment matrix is invalid")
        aligned = dense @ source
        _validate_tensor(
            aligned,
            shape=(DIMENSIONS["source_layers"], len(target_ids), DIMENSIONS["source_width"]),
            label="aligned source",
            torch=torch,
        )
        initialization.append({"source": aligned, "target": target})
        pair_proofs.append(
            {
                **expected,
                "source_tokens": len(source_ids),
                "target_tokens": len(target_ids),
                "alignment_edges": int(plan.weight.numel()),
            }
        )

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        adapter = adapter_class(**DIMENSIONS).to(device="cpu", dtype=torch.float32)
    if getattr(adapter, "dimensions", None) != DIMENSIONS:
        raise FreshAdapterInitError("fresh adapter dimensions changed")
    parameters = list(adapter.parameters())
    if sum(int(parameter.numel()) for parameter in parameters) != EXPECTED_PARAMETERS:
        raise FreshAdapterInitError("fresh adapter parameter count changed")
    if not parameters or any(
        parameter.device.type != "cpu"
        or parameter.dtype != torch.float32
        or not bool(torch.isfinite(parameter).all())
        for parameter in parameters
    ):
        raise FreshAdapterInitError("fresh adapter parameters are not finite CPU float32")

    reports = adapter.initialize(
        initialization, ridge=RIDGE, maximum_tokens=MAXIMUM_TOKENS
    )
    if (
        not isinstance(reports, list)
        or len(reports) != DIMENSIONS["target_layers"]
        or any(
            not isinstance(report, dict)
            or report.get("layer") != index
            or isinstance(report.get("rows"), bool)
            or not isinstance(report.get("rows"), int)
            or report["rows"] < 2
            or isinstance(report.get("normalized_mse"), bool)
            or not isinstance(report.get("normalized_mse"), (int, float))
            or not math.isfinite(float(report["normalized_mse"]))
            for index, report in enumerate(reports)
        )
    ):
        raise FreshAdapterInitError("ridge initialization report changed")
    if any(not bool(torch.isfinite(parameter).all()) for parameter in parameters):
        raise FreshAdapterInitError("ridge initialization produced nonfinite parameters")

    proof = {
        "schema": "phi-granite-fresh-adapter-initialization/v1",
        "case_ids": selected_ids,
        "cases": SELECTED_CASES,
        "training_only": True,
        "seed": seed,
        "dimensions": dict(DIMENSIONS),
        "parameters": EXPECTED_PARAMETERS,
        "ridge": RIDGE,
        "maximum_tokens": MAXIMUM_TOKENS,
        "pairs": pair_proofs,
        "reports": reports,
        "runtime_io_performed": False,
        "quality_certified": False,
        "promotion_allowed": False,
    }
    return adapter, proof


__all__ = [
    "DIMENSIONS",
    "EXPECTED_PARAMETERS",
    "FreshAdapterInitError",
    "MAXIMUM_TOKENS",
    "RIDGE",
    "SEED",
    "SELECTED_CASES",
    "init_from_paired_captures",
]
