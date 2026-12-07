"""Offline tests for splitting one budgeted sweep across two execution windows."""

import json
import sys

import pytest

from scripts import inkling_latency as latency
from tests.inkling.test_latency import config, item, run


def test_window_boundary_partitions_warmups_and_repeats():
    items = [dict(item(), id=str(n), input_ids=[0] * n) for n in (262144, 262145)]
    jobs = latency.schedule(items, repetitions=1, warmups=1, extra_repeats=6, seed=42)
    daytime = latency.select_window(jobs, "daytime")
    overnight = latency.select_window(jobs, "overnight")
    assert daytime + overnight == jobs
    assert {len(i['input_ids']) for i, _, _ in daytime} == {262144}
    assert {len(i['input_ids']) for i, _, _ in overnight} == {262145}
    assert sum(warmup for _, _, warmup in daytime) == 1
    assert sum(warmup for _, _, warmup in overnight) == 1
    assert len(daytime) + len(overnight) == 10


@pytest.fixture
def cli(tmp_path, monkeypatch):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config()))
    items_path = tmp_path / "items.jsonl"
    monkeypatch.setattr(latency, "DAYTIME_MAX_TOKENS", 3)

    def invoke(window, items, *extra):
        items_path.write_text(''.join(json.dumps(i) + '\n' for i in items))
        output = tmp_path / window
        window_args = [] if window == "default" else ["--window", window]
        monkeypatch.setattr(sys, "argv", ["inkling_latency.py", "--config", str(config_path),
                            "--items", str(items_path), "--output-dir", str(output),
                            *window_args, *extra])
        return latency.main(), output

    return invoke


def test_split_runs_match_full_requests_and_summary(cli, monkeypatch):
    monkeypatch.setattr(latency, "preflight", lambda *args: {"mock": True})

    def sample(arm, arm_config, prompt, timeout, **kwargs):
        return dict(run(), arm=arm, item_id=prompt['id'], context_tokens=len(prompt['input_ids']))

    monkeypatch.setattr(latency, "sample", sample)
    items = [item(), dict(item(), id="long", input_ids=[1, 2, 3, 4])]
    outputs = {}
    for window in ("all", "daytime", "overnight", "default"):
        code, path = cli(window, items, "--warmups", "1", "--extra-repeats", "6")
        assert code == 0
        outputs[window] = {
            "rows": [json.loads(line) for line in (path / "latency.jsonl").read_text().splitlines()],
            "run": json.loads((path / "run.json").read_text()),
            "summary": json.loads((path / "summary.json").read_text()),
        }

    def keys(rows):
        return [(r['item_id'], r['repetition'], r['warmup'], r['arm']) for r in rows]

    combined = outputs['daytime']['rows'] + outputs['overnight']['rows']
    planned = outputs['daytime']['run']['planned_trials'] + outputs['overnight']['run']['planned_trials']
    assert keys(combined) == keys(outputs['all']['rows'])
    assert len(set(keys(combined))) == len(combined)
    assert latency.summarize(combined, planned) == outputs['all']['summary']
    assert {o['run']['planned_requests_per_arm'] for o in outputs.values()} == {74}
    assert sum(outputs[w]['run']['selected_timing_requests_per_arm']
               for w in ('daytime', 'overnight')) == 10
    assert len({o['run']['items_sha256'] for o in outputs.values()}) == 1
    assert len({o['run']['config_sha256'] for o in outputs.values()}) == 1
    assert keys(outputs['default']['rows']) == keys(outputs['daytime']['rows'])
    assert outputs['default']['run']['window'] == "daytime"


def test_window_validates_full_budget_before_any_network(cli, monkeypatch):
    def forbidden(*args):
        pytest.fail("preflight must not run for invalid schedule")

    monkeypatch.setattr(latency, "preflight", forbidden)
    items = [item(), dict(item(), id="long", input_ids=[1, 2, 3, 4])]
    with pytest.raises(ValueError, match="exceeds 100"):
        cli("daytime", items, "--quality-items", "98", "--extra-repeats", "1")
    with pytest.raises(SystemExit, match="2"):
        cli("overnight", [item()])
