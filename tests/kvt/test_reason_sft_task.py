"""kvt/reason_sft.py task mode (1013 LoRA arm): settings come from the KVLingo task config, refusals, overwrite guard.

CPU only, no models (the training path itself is validated by the GPU smoke, owner decision)."""

import json
from pathlib import Path

import pytest

from kvt import reason_sft as S

ROOT = Path(__file__).resolve().parents[2]
CFG = {k: str(ROOT / "sweeps" / f"1013_task_{k}_kvlingo.json") for k in S.TASK_KEYS}


def _ns(*argv):
    """Parsed args exactly as main() parses them (main dispatches to fit_task; we stop before it)."""
    import argparse

    captured = {}

    def fake_fit(a: argparse.Namespace) -> int:
        captured["a"] = a
        return 0

    orig = S.fit_task
    S.fit_task = fake_fit
    try:
        assert S.main(list(argv)) == 0
    finally:
        S.fit_task = orig
    return captured["a"]


@pytest.mark.parametrize("key", S.TASK_KEYS)
def test_settings_from_config(key):
    raw = json.loads(Path(CFG[key]).read_text())
    a = _ns("--task", key, "--task-config", CFG[key], "--rank", "3", "--out", f"lora_r3_task_{key}")
    rc, cfg, hp = S.task_settings(a)
    lr = raw["learned"]
    assert rc.run_hash() == raw["run_hash"]
    for f in ("steps", "eff_batch", "lr", "weight_decay", "grad_clip", "warmup_frac", "init_std", "trace_tokens",
              "n_train", "n_heldout", "eval_every", "es_patience", "lr_schedule"):
        assert hp[f] == lr[f], f
    assert hp["es_min_delta"] == lr.get("es_min_delta", 0.0) and hp["seed"] == raw["seed"] == 0
    assert (hp["rank"], hp["alpha"], hp["warmup_steps"]) == (3, 3.0, 8)
    assert (cfg.steps, cfg.eff_batch, cfg.lr_schedule, cfg.stopping) == (160, 8, "constant", "early_stop")


def test_refusals():
    base = ["--task-config", CFG["bamboo"], "--rank", "3", "--out", "x"]
    with pytest.raises(SystemExit, match="config of task 'bamboo'"):
        S.task_settings(_ns("--task", "quality", *base))
    for extra in (["--lr", "1e-3"], ["--steps", "10"], ["--alpha", "6"], ["--eval-every", "1"]):
        with pytest.raises(SystemExit, match="not allowed under --task"):
            S.task_settings(_ns("--task", "bamboo", *base, *extra))
    with pytest.raises(SystemExit, match="!= the config's 67"):
        S.task_settings(_ns("--task", "bamboo", *base, "--n-train", "60"))
    a = _ns("--task", "bamboo", *base, "--n-train", "67", "--trace-tokens", "1024")  # agreeing copies are fine
    assert S.task_settings(a)[2]["n_train"] == 67
    _rc, cfg, hp = S.task_settings(_ns("--task", "bamboo", *base, "--smoke-steps", "3"))
    assert (cfg.steps, cfg.eval_every, hp["steps"], hp["eval_every"], hp["warmup_steps"]) == (3, 1, 3, 1, 1)
    with pytest.raises(SystemExit, match="without --task"):
        S.main(["--rank", "3", "--out", "x"])


def test_refuse_overwrite(monkeypatch, tmp_path):
    monkeypatch.setenv("KVT_REASON_MAPPER_ROOT", str(tmp_path))
    out, rec = S.lora_paths("lora_r3_task_bamboo")
    assert (out.name, rec.name) == ("lora_r3_task_bamboo.lora.safetensors", "lora_r3_task_bamboo.lora.json")
    S.refuse_overwrite("lora_r3_task_bamboo")  # nothing there: fine
    rec.write_text("{}")  # a record alone (e.g. selected step 0 = A) also blocks the name
    with pytest.raises(SystemExit, match="REFUSED"):
        S.refuse_overwrite("lora_r3_task_bamboo")
