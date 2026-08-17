from __future__ import annotations

import importlib.util
from pathlib import Path


HERE = Path(__file__).resolve().parent
MODULE_PATH = HERE / "update_live_performance.py"


def load_module():
    spec = importlib.util.spec_from_file_location("update_live_performance", MODULE_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def payload() -> dict:
    return {
        "updated_at_utc": "2026-08-17T22:00:00+00:00",
        "training_host": {
            "campaign": {
                "alive": True,
                "complete": False,
                "failed": False,
                "grid": [
                    {
                        "name": "r8-lr3e-4",
                        "status": "complete",
                        "step": 120,
                        "total_steps": 120,
                        "summary": {"rank": 8},
                        "best_validation": {
                            "split": "val",
                            "step": 80,
                            "kl32": 0.0109,
                            "residual_scale": 1.0,
                        },
                        "validation_history": [
                            {"split": "val", "step": 40, "kl32": 0.0113},
                            {"split": "val", "step": 80, "kl32": 0.0109},
                            {"split": "val", "step": 120, "kl32": 0.0110},
                        ],
                    }
                ],
                "scale_evals": [
                    {
                        "name": "new-r8-lr3e-4-raw",
                        "progress": {"status": "complete"},
                        "selection_summary": {
                            "rank": 8,
                            "residual_scale": 0.75,
                            "step": 80,
                            "validation_kl32": 0.0108,
                        },
                    },
                    {
                        "name": "legacy-r4",
                        "progress": {"status": "complete"},
                        "selection_summary": {
                            "rank": 4,
                            "residual_scale": 0.25,
                            "step": 40,
                            "validation_kl32": 0.0115,
                        },
                    },
                ],
                "finals": [],
            },
            "queued_final": {"alive": False, "complete": False, "failed": False, "finals": []},
        },
        "functional_host": {
            "alive": False,
            "complete": True,
            "failed": False,
            "rows": 200,
            "report": {},
        },
    }


def test_validation_trajectories_attach_raw_history_and_keep_point_only_legacy() -> None:
    module = load_module()
    series = module.validation_trajectories(payload())

    assert len(series) == 2
    tuned = next(row for row in series if row["kind"] == "new_scaled")
    legacy = next(row for row in series if row["kind"] == "legacy")
    assert tuned["source_grid_name"] == "r8-lr3e-4"
    assert "lr=3e-4" in tuned["label"]
    assert tuned["trajectory_scale"] == 1.0
    assert [point["step"] for point in tuned["points"]] == [40, 80, 120]
    assert tuned["scale"] == 0.75
    assert legacy["trajectory_scale"] is None
    assert legacy["points"] == []


def test_render_validation_uses_step_and_improvement_axes(tmp_path: Path) -> None:
    module = load_module()
    module.PNG_PATH = tmp_path / "trajectory.png"
    module.SVG_PATH = tmp_path / "trajectory.svg"
    module.GRAPH_DIR = tmp_path / "mirrors"
    module.GRAPH_MIRRORS = {}

    module.render(payload())

    assert module.PNG_PATH.is_file()
    svg = module.SVG_PATH.read_text()
    assert "Training step" in svg
    assert "Validation KL32 improvement over static ridge" in svg
    assert "Lines show raw" in svg
