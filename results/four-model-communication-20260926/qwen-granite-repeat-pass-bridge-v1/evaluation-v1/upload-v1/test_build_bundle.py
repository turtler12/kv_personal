from __future__ import annotations
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    assert s and s.loader
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def test_protocol_exact_producer_top_and_metadata_only():
    b = load("bb", ROOT / "build_bundle.py")
    p = load("bp", ROOT / "evaluate_bridge.py")
    prospective = json.loads((b.STUDY / "prospective-inputs-v1.json").read_bytes())
    e = prospective["accepted_evidence_bindings"]
    base = json.loads(Path(e["repeat_evaluation_config"]["path"]).read_bytes())
    review = ROOT / "code-review-v1.json"
    x = {
        "prospective": prospective,
        "evidence": e,
        "base": base,
        "raw": lambda path: (
            b"{}\n" if Path(path) == review else Path(path).read_bytes()
        ),
        "plan": b.STUDY / "PLAN.md",
        "prospective_path": b.STUDY / "prospective-inputs-v1.json",
        "approval_path": b.STUDY / "prospective-plan-review-v1.json",
        "review_path": review,
    }
    config, files = b.protocol(x)
    assert set(config) == p.TOP_KEYS
    assert config["tensor_budget"] == {
        "historical_tensor_files": 130,
        "new_tensor_files": 0,
        "disk_reserve_bytes": 30 << 30,
    }
    assert config["output_root"].endswith(
        "/qwen-granite-repeat-pass-bridge-v1/evaluation-v1/attempt-v1"
    )
    assert (
        config["current_endpoint_00576_checkpoint"]
        == x["prospective"]["bridge_candidate"]["checkpoint"]
    )
    assert (
        config["seeded_untrained_checkpoint"]
        == x["prospective"]["seeded_control"]["checkpoint"]
    )
    assert not any(Path(n).suffix == ".pt" for n in files)
    assert set(config["code"]) == {"driver", "launcher", "collector"}


def test_builder_fails_before_overwrite(tmp_path, monkeypatch):
    b = load("bb2", ROOT / "build_bundle.py")
    monkeypatch.setattr(b, "ROOT", tmp_path)
    (tmp_path / "protocol-gh200-v1.json").write_text("old")
    try:
        b.build()
    except FileExistsError:
        pass
    else:
        raise AssertionError("overwrite allowed")
