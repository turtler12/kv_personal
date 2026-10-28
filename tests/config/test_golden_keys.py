"""Key snapshot of the shipped configs: every (pair, recipe) resolved method / run_key / control_key, every eval's
result-key inputs, every model / pipeline / globals. A config refactor must leave ``golden_keys.json`` unchanged;
regenerate with ``KVT_WRITE_GOLDEN=1`` only when a key change is intended (deleted recipes / pipelines just drop out)."""

from __future__ import annotations

import json
import os
from pathlib import Path

from kvt import paths
from kvt.config.keys import control_key, h16, plain, result_globals, run_key
from kvt.config.load import load_evals, load_globals, load_models, load_pair, load_pipeline, recipe_table
from kvt.config.schema import ConfigError

GOLDEN = Path(__file__).with_name("golden_keys.json")
CONFIGS = paths.configs_dir()
PLACEHOLDER = {"source": "golden", "receiver": "golden"}


def _err(e: Exception) -> str:
    return f"error: {type(e).__name__}"


def _maps(pair: str, names: list[str], models: dict, rules: object) -> dict[str, object]:
    out: dict[str, object] = {}
    for name in names:
        try:
            p = load_pair(pair, maps=[name])
        except ConfigError as e:
            out[name] = _err(e)
            continue
        e = p.maps[name]
        m = e.method
        rk = run_key(method=m, source=models[p.source], receiver=models[p.receiver], docs_sha="golden",
                     stage2_inputs=None if m.stage2 is None else {"data": "golden"}, slot_schemes=PLACEHOLDER,
                     rules=rules)
        out[name] = {"method": h16(m), "run_key": rk, "evals": plain(e.evals), "task": e.task}
    return out


def _controls(pair: str, names: list[str], models: dict, rules: object) -> dict[str, object]:
    out: dict[str, object] = {}
    for name in names:
        try:
            p = load_pair(pair, controls=[name])
        except ConfigError as e:
            out[name] = _err(e)
            continue
        e = p.controls[name]
        ck = control_key(control=e.control, model=models[p.source], receiver=models[p.receiver], data_key="golden",
                         rules=rules)
        out[name] = {"control": h16(e.control), "control_key": ck, "evals": plain(e.evals), "task": e.task}
    return out


def snapshot() -> dict[str, object]:
    """The golden payload computed from the current ``configs/``."""
    rules, models, table = load_globals(), load_models(), recipe_table()
    pairs = sorted(p.stem for p in (CONFIGS / "pairs").glob("*.toml"))
    reg = load_evals()
    some = models["gemma-4-31b"].sampling      # one fixed model's profile: adding models moves no eval row
    evals = {i: {"protocol": h16(s.protocol()), "bench": s.bench, "dataset": s.dataset,
                 "globals": h16(rules.part(*result_globals(s), sampling=some))} for i, s in sorted(reg.evals.items())}
    pipes = {}
    for p in sorted([*(CONFIGS / "pipelines").glob("*.toml"), *(CONFIGS / "pipelines" / "archive").glob("*.toml")]):
        try:
            pipes[p.stem] = h16(load_pipeline(p))
        except ConfigError as e:
            pipes[p.stem] = _err(e)
    return {
        "globals": h16(rules),
        "models": {n: {"identity": h16(s.identity()), "train": h16(s.train_identity()), "sampling": h16(s.sampling)}
                   for n, s in sorted(models.items())},
        "evals": evals,
        "suites": {k: list(v) for k, v in sorted(reg.suites.items())},
        "pipelines": pipes,
        "maps": {p: _maps(p, sorted(table["maps"]), models, rules) for p in pairs},
        "controls": {p: _controls(p, sorted(table["controls"]), models, rules) for p in pairs},
    }


def test_config_keys_match_golden() -> None:
    got = json.loads(json.dumps(snapshot()))
    if os.environ.get("KVT_WRITE_GOLDEN"):
        GOLDEN.write_text(json.dumps(got, indent=1, sort_keys=True) + "\n")
    want = json.loads(GOLDEN.read_text())
    for section in want:
        if isinstance(want[section], dict):
            for k in sorted(set(want[section]) | set(got[section])):
                assert got[section].get(k) == want[section].get(k), f"{section}.{k} differs from golden_keys.json"
    assert got == want
