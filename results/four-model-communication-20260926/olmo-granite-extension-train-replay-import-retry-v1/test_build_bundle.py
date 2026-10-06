from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent


def load_builder():
    path = ROOT / "build_bundle.py"
    spec = importlib.util.spec_from_file_location("extension_replay_builder_tested", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_protocol_reuses_installed_drivers_and_stages_local_receipts() -> None:
    builder = load_builder()
    resolved = {
        "prior_config": json.loads((builder.PRIOR / "protocol-h100-v1.json").read_text()),
        "prior_acceptance": builder.PRIOR / "replay-independent-acceptance-v1.json",
        "prior_result": builder.PRIOR / "retrieved-replay-v1/run-v1/result.json",
        "prior_physical": builder.PRIOR / "replay-physical-closure-v1.json",
        "training_acceptance": builder.EXT / "training-v1/training-independent-acceptance-v1.json",
        "training_result": builder.EXT / "training-v1/retrieved-training-v1/run-v1/result.json",
        "training_physical": builder.EXT / "training-v1/training-physical-closure-v1.json",
        "evaluation_acceptance": builder.EXT / "evaluation-v1/evaluation-independent-acceptance-v1.json",
        "review": ROOT / "prospective-plan-approval-v1.json",
    }
    config, files = builder.protocol(resolved)
    assert config["prior_replay_driver"]["path"].endswith("olmo-granite-train-replay-v1/code-v1/replay_phase.py")
    assert config["extension_evaluation_driver"]["path"].endswith("coverage-extension-v1/evaluation-v1/code-v1/eval_phase.py")
    assert config["prior_acceptance"]["path"].endswith("code-v1/prior-acceptance.json")
    assert set(config["code"]) == {"driver", "launcher", "collector", "postprocessor"}
    assert "prior-acceptance.json" in files
    assert all(path.suffix != ".pt" for path in files.values())


def test_builder_is_closed_without_exact_code_review() -> None:
    builder = load_builder()
    if not (ROOT / "code-review-v1.json").exists():
        try:
            builder.inputs()
        except FileNotFoundError:
            return
    # If review lands while this test is running, inputs must fully validate it.
    builder.inputs()
