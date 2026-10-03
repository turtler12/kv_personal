"""CPU-only regression for the Phi->Granite ridge report overflow.

This does not import or modify an attempt directory.  It exercises the exact
diagnostic expression used by ``DirectedAdapter.initialize`` and verifies that
the proposed float64 diagnostic leaves the fitted coefficient byte-identical.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import torch


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
sys.path.insert(0, str(STUDY))

from mesh_adapter import DirectedAdapter  # noqa: E402


def tensor_sha256(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().contiguous().numpy().tobytes()).hexdigest()


def current_diagnostic(
    latent: torch.Tensor, coefficient: torch.Tensor, target: torch.Tensor,
) -> float:
    return float((latent @ coefficient - target).square().mean().item())


def repaired_diagnostic(
    latent: torch.Tensor, coefficient: torch.Tensor, target: torch.Tensor,
) -> float:
    residual = latent.double() @ coefficient.double() - target.double()
    return float(residual.square().mean().item())


def main() -> None:
    # The fit already checks that ``coefficient`` is finite.  This finite input
    # is sufficient to show that the subsequent float32 report can overflow.
    latent = torch.tensor([[1.0e20]], dtype=torch.float32)
    coefficient = torch.tensor([[1.0]], dtype=torch.float32)
    target = torch.zeros((1, 1), dtype=torch.float32)
    before = tensor_sha256(coefficient)
    current = current_diagnostic(latent, coefficient, target)
    repaired = repaired_diagnostic(latent, coefficient, target)
    after = tensor_sha256(coefficient)

    # Exercise the real implementation at small dimensions to prove its
    # structural report fields are fixed by construction: list length equals
    # target layers, enumerate supplies int layers, and Tensor.shape supplies
    # int rows.  These predicates cannot explain the H100 failure.
    generator = torch.Generator().manual_seed(2026100103)
    adapter = DirectedAdapter(
        source_layers=2, source_width=4, target_layers=3, target_width=5,
        rank=2, residual_rank=1,
    )
    reports = adapter.initialize(
        [{"source": torch.randn((2, 4, 4), generator=generator),
          "target": torch.randn((3, 4, 5), generator=generator)}],
        ridge=0.01, maximum_tokens=16,
    )
    structural_contract = (
        isinstance(reports, list) and len(reports) == 3
        and all(isinstance(row, dict) and row["layer"] == index
                and isinstance(row["layer"], int) and isinstance(row["rows"], int)
                and row["rows"] >= 2 and isinstance(row["normalized_mse"], float)
                for index, row in enumerate(reports))
    )

    result: dict[str, Any] = {
        "schema": "phi-granite-ridge-report-overflow-repro/v1",
        "torch_version": torch.__version__,
        "current_float32_normalized_mse": current if math.isfinite(current) else "Infinity",
        "current_is_finite": math.isfinite(current),
        "repaired_float64_normalized_mse": repaired,
        "repaired_is_finite": math.isfinite(repaired),
        "coefficient_sha256_before": before,
        "coefficient_sha256_after": after,
        "coefficient_unchanged": before == after,
        "real_report_structural_contract": structural_contract,
        "passed": (not math.isfinite(current) and math.isfinite(repaired)
                   and before == after and structural_contract),
    }
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    if result["passed"] is not True:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
