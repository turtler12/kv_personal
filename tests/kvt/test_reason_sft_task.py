"""kvt/reason_sft.py task mode (1013 LoRA arm): settings come from the KVLingo task config, refusals, overwrite guard.

CPU only, no models (the training path itself is validated by the GPU smoke, owner decision)."""

import json
from pathlib import Path

import pytest

from kvt import reason_sft as S

ROOT = Path(__file__).resolve().parents[2]
CFG = {k: str(ROOT / "sweeps" / f"1013_task_{k}_kvlingo.json") for k in S.TASK_KEYS + S.GEN_TASK_KEYS}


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


def _settings(a):
    """task_settings; a thinking-off task's config digest needs its raw data (on the pod) -> skip without it."""
    try:
        return S.task_settings(a)
    except FileNotFoundError as e:
        if a.task in S.GEN_TASK_KEYS:
            pytest.skip(f"{a.task} raw data not here (run on the pod): {e}")
        raise


@pytest.mark.parametrize("key", S.TASK_KEYS + S.GEN_TASK_KEYS)
def test_settings_from_config(key):
    raw = json.loads(Path(CFG[key]).read_text())
    a = _ns("--task", key, "--task-config", CFG[key], "--rank", "3", "--out", f"lora_r3_task_{key}")
    rc, cfg, hp = _settings(a)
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


def test_gen_task_settings_match_kvlingo_task_maps():
    """Thinking-off generation tasks: T = the response budget, items / hash = the KVLingo task configs."""
    want = {"qmsum": ("4b3e9ddea946", 512, 1280, 100), "deveval": ("90962817986b", 1024, 454, 66)}
    for key, (h, t, n_tr, n_va) in want.items():
        rc, _cfg, hp = _settings(_ns("--task", key, "--task-config", CFG[key], "--rank", "32", "--out", "x"))
        assert (rc.run_hash(), hp["trace_tokens"], hp["n_train"], hp["n_heldout"]) == (h, t, n_tr, n_va)
    with pytest.raises(SystemExit, match="config of task 'qmsum'"):
        S.task_settings(_ns("--task", "deveval", "--task-config", CFG["qmsum"], "--rank", "3", "--out", "x"))


def test_lora_gen_jobs(monkeypatch):
    from kvt import reason as R
    from kvt import reason_benches  # noqa: F401
    from kvt import task_configs as T

    n = {"qmsum": 274, "deveval": 500}
    from dataclasses import replace

    for b in n:  # the eval-set size only (no dataset load)
        monkeypatch.setitem(R.REASON_BENCHES, b, replace(R.REASON_BENCHES[b], load=lambda b=b: [None] * n[b]))
    lines = T.lora_gen_jobs(["qmsum", "deveval"])
    ids = [ln.split("\t")[0] for ln in lines]
    assert ids == [f"lora_r{r}_task_{b}__{k}__1.7B-8B" for r in (3, 32) for b in ("qmsum", "deveval")
                   for k in ("fit", f"gen_{b}")]
    fit, ev = lines[0].split("\t"), lines[1].split("\t")
    assert "-m kvt.reason_sft --task qmsum --task-config sweeps/1013_task_qmsum_kvlingo.json --rank 3 " \
           "--out lora_r3_task_qmsum" in fit[2]
    assert fit[3] == "after=trace__qmsum__train__P1,trace__qmsum__val__P1 mem=80"
    assert ev[2].endswith("-m kvt.reason --bench qmsum --prefill 1.7B --decode 8B --arms A@lora:lora_r3_task_qmsum "
                          "--examples 274 --batch auto --seed 0 --retry-oob-from 512 --max-new 1024")
    assert ev[3] == "after=lora_r3_task_qmsum__fit__1.7B-8B"
    assert lines[3].split("\t")[2].endswith("--arms A@lora:lora_r3_task_deveval --examples 500 --batch auto "
                                             "--seed 0 --retry-oob-from 1024 --max-new 4096")
    with pytest.raises(ValueError, match="not a thinking-off"):
        T.lora_gen_jobs(["zebralogic"])
