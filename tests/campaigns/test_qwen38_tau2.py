from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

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
        assert argv[argv.index("--seed") + 1] == "300"
        assert argv[argv.index("--num-trials") + 1] == "1"
        assert argv[argv.index("--max-concurrency") + 1] == "3"
        assert argv[argv.index("--workers") + 1] == "1"


def test_mapped_command_uses_registered_custom_agent(tmp_path):
    argv = campaign.command("mapped_sup1k_s2_tok", "airline", 2, tmp_path / "mapped")
    assert argv[:4] == ["uv", "run", "python", str(campaign.ROOT / "campaigns/tau2_entrypoint.py")]
    assert argv[argv.index("--agent") + 1] == "exact_kvt_mapped_agent"


def test_exact_factory_is_registered_and_instantiated():
    python = campaign.TAU / ".venv/bin/python"
    script = f"""
import os, sys
sys.path.insert(0, {str(campaign.ROOT / 'campaigns')!r})
import tau2_mapped_agent as m
class Response:
    def raise_for_status(self): pass
    def json(self): return dict(m.EXPECTED)
class Client:
    def __init__(self, *a, **k): pass
    def __enter__(self): return self
    def __exit__(self, *a): pass
    def get(self, url, headers=None):
        assert headers == {{'Authorization': 'Bearer mapped-secret'}}
        return Response()
m.httpx.Client = Client
os.environ['TAU2_MAPPED_BASE_URL'] = 'http://mapped.test'
os.environ['TAU2_MAPPED_API_KEY'] = 'mapped-secret'
m.register()
factory = m.registry.get_agent_factory('exact_kvt_mapped_agent')
agent = factory([], 'policy')
assert isinstance(agent, m.ExactKvtMappedAgent)
assert agent.llm_args['api_base'] == 'http://mapped.test/v1'
print(type(agent).__name__)
"""
    result = subprocess.run([str(python), "-c", script], text=True, capture_output=True, check=True)
    assert "ExactKvtMappedAgent" in result.stdout


def test_sitecustomize_registers_agent_in_spawned_worker(monkeypatch):
    monkeypatch.setenv("TAU2_MAPPED_BASE_URL", "http://mapped")
    monkeypatch.setenv("TAU2_MAPPED_API_KEY", "secret")
    env = campaign.job_environment("mapped_sup1k_s2_tok")
    python = campaign.TAU / ".venv/bin/python"
    script = (
        "from tau2.registry import registry; "
        "assert registry.get_agent_factory('exact_kvt_mapped_agent') is not None"
    )
    subprocess.run([str(python), "-c", script], env=env, check=True)


def test_full_command_is_complete_english_frame(tmp_path):
    argv = campaign.command("receiver_native", None, None, tmp_path / "full")
    assert "--domain" not in argv
    assert "--num-tasks" not in argv


def test_arm_environments_do_not_bleed(monkeypatch):
    monkeypatch.setenv("OPENAI_API_BASE", "http://stale")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://stale-two")
    monkeypatch.setenv("TAU2_MAPPED_BASE_URL", "http://mapped")
    monkeypatch.setenv("TAU2_MAPPED_API_KEY", "mapped-secret")
    source = campaign.job_environment("source_native")
    mapped = campaign.job_environment("mapped_sup1k_s2_tok")
    receiver = campaign.job_environment("receiver_native")
    for env in (source, mapped, receiver):
        assert "OPENAI_API_BASE" not in env
        assert "OPENAI_BASE_URL" not in env
    assert mapped["TAU2_MAPPED_BASE_URL"] == "http://mapped"
    assert mapped["TAU2_MAPPED_API_KEY"] == "mapped-secret"
    assert mapped["TAU2_REGISTER_EXACT_KVT_AGENT"] == "1"
    assert mapped["PYTHONPATH"].split(campaign.os.pathsep)[0] == str(campaign.ROOT / "campaigns")
    assert "TAU2_MAPPED_BASE_URL" not in source
    assert "TAU2_MAPPED_BASE_URL" not in receiver


def test_native_commands_bind_distinct_base_urls(monkeypatch, tmp_path):
    monkeypatch.setenv("TAU2_SOURCE_BASE_URL", "http://source")
    monkeypatch.setenv("TAU2_RECEIVER_BASE_URL", "http://receiver")
    source = campaign.command("source_native", "airline", 2, tmp_path / "source")
    receiver = campaign.command("receiver_native", "airline", 2, tmp_path / "receiver")
    source_args = json.loads(source[source.index("--agent-llm-args") + 1])
    receiver_args = json.loads(receiver[receiver.index("--agent-llm-args") + 1])
    assert source_args["api_base"] == "http://source/v1"
    assert receiver_args["api_base"] == "http://receiver/v1"
    assert source_args != receiver_args


def test_availability_probes_reachability_and_actual_provenance(monkeypatch):
    monkeypatch.setenv("TAU2_SOURCE_BASE_URL", "http://source")
    monkeypatch.setenv("TAU2_MAPPED_BASE_URL", "http://mapped")
    monkeypatch.setenv("TAU2_MAPPED_API_KEY", "mapped-secret")
    monkeypatch.setenv("TAU2_RECEIVER_BASE_URL", "http://receiver")

    def probe(base, path, timeout=5.0, api_key=None):
        if path == "/v1/kvt/provenance":
            assert api_key == "mapped-secret"
        if path == "/v1/models":
            return {"data": [{"id": "qwen3.5-4b"}]}, None
        return dict(campaign.EXPECTED_MAPPED_PROVENANCE), None

    monkeypatch.setattr(campaign, "probe_json", probe)
    ready = campaign.availability()
    assert all(item["runnable"] for item in ready.values())

    monkeypatch.setattr(
        campaign,
        "probe_json",
        lambda base, path, timeout=5.0, api_key=None: ({"pair": "wrong"}, None),
    )
    bad = campaign.availability()
    assert bad["mapped_sup1k_s2_tok"]["runnable"] is False
    assert "pair" in bad["mapped_sup1k_s2_tok"]["probe"]["mismatches"]


def test_manifest_is_pinned_and_blocks_unproved_map(monkeypatch, tmp_path):
    monkeypatch.setattr(campaign, "REPORT", tmp_path)
    monkeypatch.delenv("TAU2_SOURCE_BASE_URL", raising=False)
    monkeypatch.delenv("TAU2_MAPPED_BASE_URL", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    doc = campaign.create()
    assert doc["tau2_revision"] == campaign.TAU_REV
    assert doc["benchmark"] == "text-v1"
    assert doc["availability"]["mapped_sup1k_s2_tok"]["runnable"] is False
    assert len([j for j in doc["jobs"] if j["scope"] == "smoke"]) == 9
    assert len([j for j in doc["jobs"] if j["scope"] == "full"]) == 3
    saved = json.loads((tmp_path / "manifests/campaign.json").read_text())
    assert saved["user_simulator"] == {"model": campaign.USER_MODEL, "seed": 300, "reasoning_effort": "low"}


def test_resume_skips_completed_jobs(monkeypatch, tmp_path):
    monkeypatch.setattr(campaign, "REPORT", tmp_path)
    (tmp_path / "manifests").mkdir(parents=True)
    (tmp_path / "logs").mkdir()
    jobs = [
        {"id": "smoke:receiver_native:airline", "scope": "smoke", "arm": "receiver_native",
         "runnable": True, "blocker": None, "argv": ["first"]},
        {"id": "smoke:receiver_native:retail", "scope": "smoke", "arm": "receiver_native",
         "runnable": True, "blocker": None, "argv": ["second"]},
    ]
    (tmp_path / "manifests/campaign.json").write_text(json.dumps({"jobs": jobs}))
    (tmp_path / "manifests/state.json").write_text(json.dumps({"completed": [jobs[0]["id"]], "blocked": []}))
    calls = []

    def fake_run(argv, **kwargs):
        calls.append(argv)
        return SimpleNamespace(returncode=0, stdout="ok")

    monkeypatch.setattr(campaign.subprocess, "run", fake_run)
    assert campaign.run("smoke", dry_run=False) == 0
    assert calls == [["second"]]
    state = json.loads((tmp_path / "manifests/state.json").read_text())
    assert state["completed"] == [jobs[0]["id"], jobs[1]["id"]]


def test_summary_aggregates_rewards(monkeypatch, tmp_path):
    monkeypatch.setattr(campaign, "REPORT", tmp_path)
    result = tmp_path / "results/smoke/receiver_native/airline/results.json"
    result.parent.mkdir(parents=True)
    result.write_text(json.dumps({"simulations": [
        {"reward_info": {"reward": 1}},
        {"reward_info": {"reward": 0}},
        {"reward_info": {"reward": 0.5}},
    ]}))
    summary = campaign.summarize()
    assert summary["result_files"] == [{
        "path": "results/smoke/receiver_native/airline/results.json",
        "count": 3,
        "mean_reward": 0.5,
    }]
    assert summary["smoke_aggregates"] == {
        "smoke/receiver_native": {"tasks": 3, "mean_reward": 0.5},
    }
    assert summary["full_aggregates"] == {}
    assert "0.5000" in (tmp_path / "REPORT.md").read_text()
    assert (tmp_path / "plots/tau2-full-scores.svg").is_file()
