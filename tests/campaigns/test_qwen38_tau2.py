from __future__ import annotations

import importlib.util
import json
from pathlib import Path

MODULE = Path(__file__).resolve().parents[2] / "campaigns/qwen38_tau2_2026_11_10.py"
spec = importlib.util.spec_from_file_location("tau_campaign", MODULE)
assert spec and spec.loader
campaign = importlib.util.module_from_spec(spec)
spec.loader.exec_module(campaign)


def test_commands_keep_identical_protocol_settings(tmp_path):
    commands = [campaign.command(arm, "airline", 2, tmp_path / arm) for arm in campaign.ARMS]
    for argv in commands:
        assert argv[argv.index("--benchmark") + 1] == "text"
        assert argv[argv.index("--language") + 1] == "en"
        assert argv[argv.index("--user-llm") + 1] == campaign.USER_MODEL
        assert argv[argv.index("--seed") + 1] == "0"
        assert argv[argv.index("--num-trials") + 1] == "1"


def test_full_command_is_complete_english_frame(tmp_path):
    argv = campaign.command("receiver_native", None, None, tmp_path / "full")
    assert "--domain" not in argv
    assert "--num-tasks" not in argv


def test_manifest_is_pinned_and_blocks_unproved_map(monkeypatch, tmp_path):
    monkeypatch.setattr(campaign, "REPORT", tmp_path)
    monkeypatch.delenv("TAU2_MAPPED_BASE_URL", raising=False)
    monkeypatch.delenv("TAU2_MAPPED_PROVENANCE", raising=False)
    doc = campaign.create()
    assert doc["tau2_revision"] == campaign.TAU_REV
    assert doc["benchmark"] == "text-v1"
    assert doc["availability"]["mapped_sup1k_s2_tok"]["runnable"] is False
    assert len([j for j in doc["jobs"] if j["scope"] == "smoke"]) == 9
    assert len([j for j in doc["jobs"] if j["scope"] == "full"]) == 3
    saved = json.loads((tmp_path / "manifests/campaign.json").read_text())
    assert saved["user_simulator"] == {"model": campaign.USER_MODEL, "seed": 0}
