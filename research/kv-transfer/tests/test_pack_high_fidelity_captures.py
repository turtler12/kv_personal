from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


MODULE_PATH = Path(__file__).parents[1] / "pack_high_fidelity_captures.py"
SPEC = importlib.util.spec_from_file_location("pack_high_fidelity_captures", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_pack_exposes_explicit_model_identity_parameters() -> None:
    defaults = MODULE.pack.__defaults__
    assert defaults is not None
    assert defaults[-2:] == ("Qwen/Qwen3-8B", "Qwen/Qwen3-32B")


def test_cli_exposes_model_identity_flags(monkeypatch, capsys) -> None:
    captured: dict[str, object] = {}

    def fake_pack(*args):
        captured["args"] = args
        return Path("manifest.json")

    monkeypatch.setattr(MODULE, "pack", fake_pack)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(MODULE_PATH),
            "--root",
            "captures",
            "--output",
            "packed",
            "--source-model",
            "Qwen/Qwen3-14B",
            "--target-model",
            "Qwen/Qwen3-32B",
        ],
    )

    assert MODULE.main() == 0
    assert captured["args"][-2:] == ("Qwen/Qwen3-14B", "Qwen/Qwen3-32B")
    assert '"status": "complete"' in capsys.readouterr().out
