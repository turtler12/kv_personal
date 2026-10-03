"""Exact-architecture fresh control for the supervised initializer study."""

from __future__ import annotations

from typing import Any


CONTROL_SEED = 2026100207


def build_supervised_untrained_control(parent: Any) -> tuple[Any, dict[str, Any]]:
    """Reuse the accepted multisource control and bind this study's role."""

    from multisource_adapter import (  # pyright: ignore[reportMissingImports]
        COPIED_BUFFERS,
        EXPECTED_PARAMETERS,
        MultisourcePositionAwareAdapter,
        build_multisource_untrained_control,
    )

    if type(parent) is not MultisourcePositionAwareAdapter:
        raise TypeError("supervised control requires the exact multisource adapter class")
    control, metadata = build_multisource_untrained_control(parent, seed=CONTROL_SEED)
    if (
        type(control) is not MultisourcePositionAwareAdapter
        or metadata.get("schema") != "qwen-phi-multisource-untrained-control/v1"
        or metadata.get("seed") != CONTROL_SEED
        or metadata.get("fresh_trainable_parameters") != EXPECTED_PARAMETERS
        or metadata.get("copied_buffers") != list(COPIED_BUFFERS)
        or metadata.get("endpoint_parameters_copied") is not False
        or metadata.get("parameter_storage_aliased") is not False
        or metadata.get("buffer_storage_aliased") is not False
        or metadata.get("finite") is not True
    ):
        raise ValueError("accepted multisource control contract changed")
    return control, {
        **metadata,
        "study_role": "supervised_initializer_architecture_matched_untrained_control",
        "supervised_endpoint_parameters_copied": False,
    }
