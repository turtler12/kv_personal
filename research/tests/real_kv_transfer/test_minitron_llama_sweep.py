from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType


MODULE_PATH = (
    Path(__file__).resolve().parents[2]
    / "kv-transfer"
    / "analyze_minitron_llama_sweep.py"
)


def _module() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "analyze_minitron_llama_sweep", MODULE_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")


def test_screen_selection_uses_best_checkpoint_and_retains_both_bases(
    tmp_path: Path,
) -> None:
    module = _module()
    for index in range(20):
        arm_id = f"s{index + 1:02d}"
        arm_dir = tmp_path / "screen" / arm_id
        base_mode = "direct" if index == 19 else "ridge"
        _write(
            arm_dir / "arm.json",
            {
                "arm_id": arm_id,
                "base_mode": base_mode,
                "rank": 8,
                "ridge_k": 1,
                "feature_mode": "base",
                "residual_kind": "linear",
                "learning_rate": 3e-4,
                "kv_mse_warmup_steps": 20,
            },
        )
        arm_dir.joinpath("COMPLETE").touch()
        rows = [
            {"split": "val", "step": 20, "kl32": 0.1 + index / 100, "top1": 0.8},
            {"split": "val", "step": 40, "kl32": 0.09 + index / 100, "top1": 0.81},
        ]
        arm_dir.joinpath("metrics.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )

    payload = module.select_screen(tmp_path)

    assert len(payload["selected"]) == 6
    assert {row["base_mode"] for row in payload["selected"]} == {"direct", "ridge"}
    assert payload["candidates"][0]["selected_step"] == 40


def test_validation_selection_considers_positive_alpha_when_zero_wins_checkpoint(
    tmp_path: Path,
) -> None:
    module = _module()
    selected = []
    for index, arm_id in enumerate(("s01", "s02")):
        arm = {
            "arm_id": arm_id,
            "base_mode": "ridge",
            "rank": 8,
            "ridge_k": 1,
            "feature_mode": "base",
            "residual_kind": "linear",
            "learning_rate": 3e-4,
            "kv_mse_warmup_steps": 20,
        }
        _write(tmp_path / "screen" / arm_id / "arm.json", arm)
        selected.append(arm)
        _write(
            tmp_path
            / "validation"
            / f"{arm_id}-step-40"
            / "validation_scale_sweep.json",
            [
                {
                    "residual_scale": 0.0,
                    "validation_kl32": 0.08,
                    "validation_kl32_se": 0.01,
                    "validation_top1": 0.9,
                    "validation_ridge_kl32": 0.08,
                },
                {
                    "residual_scale": 0.5,
                    "validation_kl32": 0.09 + index / 100,
                    "validation_kl32_se": 0.01,
                    "validation_top1": 0.88,
                    "validation_ridge_kl32": 0.08,
                },
            ],
        )
    _write(tmp_path / "screen-selection.json", {"selected": selected})

    payload = module.select_validation(tmp_path)

    assert [row["arm_id"] for row in payload["selected"]] == ["s01", "s02"]
    assert all(row["residual_scale"] == 0.5 for row in payload["selected"])


def test_confirmation_selection_aggregates_three_seeds(tmp_path: Path) -> None:
    module = _module()
    for arm_index, arm_id in enumerate(("s01", "s02")):
        for seed in (11, 22, 33):
            run_id = f"{arm_id}-seed-{seed}"
            run_dir = tmp_path / "confirmation" / run_id
            arm = {
                "arm_id": arm_id,
                "base_mode": "ridge",
                "rank": 8,
                "ridge_k": 1,
                "feature_mode": "base",
                "residual_kind": "linear",
                "learning_rate": 3e-4,
                "kv_mse_warmup_steps": 20,
                "seed": seed,
            }
            _write(run_dir / "arm.json", arm)
            run_dir.joinpath("COMPLETE").touch()
            rows = [
                {
                    "split": "val",
                    "step": step,
                    "kl32": 0.1 + arm_index / 10 + step / 10_000 + seed / 1_000_000,
                    "top1": 0.9 - arm_index / 100,
                }
                for step in (20, 40, 60)
            ]
            run_dir.joinpath("metrics.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
            for step in (20, 40):
                _write(
                    tmp_path
                    / "confirmation-validation"
                    / f"{run_id}-step-{step}"
                    / "validation_scale_sweep.json",
                    [
                        {
                            "residual_scale": alpha,
                            "validation_kl32": 0.1
                            + arm_index / 10
                            + step / 10_000
                            + alpha / 100,
                            "validation_top1": 0.9 - arm_index / 100,
                            "validation_ridge_kl32": 0.2,
                        }
                        for alpha in (0.0, 0.5, 1.0)
                    ],
                )

    step_payload = module.select_confirmation_steps(tmp_path)
    final_payload = module.select_confirmation(tmp_path)

    assert len(step_payload["selected"]) == 4
    assert final_payload["selected"]["arm_id"] == "s01"
    assert final_payload["selected"]["selected_step"] == 20
    assert final_payload["selected"]["residual_scale"] == 0.5
    assert final_payload["selected"]["seed_count"] == 3
