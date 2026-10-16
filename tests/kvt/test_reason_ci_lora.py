"""The matched A + LoRA (task) arms in tools/reason_ci.py, tools/sweep1013_report.py and tools/plot_1013_p1.py.

CPU only, synthetic result files and LoRA fit records (no models, no datasets)."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import plot_1013_p1 as PLOT  # noqa: E402
import reason_ci as RC  # noqa: E402
import sweep1013_report as REP  # noqa: E402
import test_reason_ci as TRC  # noqa: E402
from test_reason_ci import _row, _setup, _write  # noqa: E402

bench = TRC.bench  # the synthetic result-root fixture

CFGS = {"1.7B-8B": {"kvlingo": {"generic": "rc-kv", "task:t": "rc-kvt"},
                    "heterofold": {"task:t": "rc-hft"},
                    "lora_r32": {"task:t": "lora:lora_r32_task_t"},
                    "lora_r3": {"task:t": "lora:lora_r3_task_t", "task:other": "lora:lora_r3_task_other"}}}


def _lora(root, bench_name, name, rows, max_new=4096, retry_of=None):
    st = {"bench": bench_name, "arm": f"A@lora:{name}", "version": "v1", "seed": 0, "max_new": max_new}
    if retry_of:
        st.update({"retry_of_max_new": retry_of, "context_cap": 32768})
    _write(root / bench_name / "1.7B-to-8B" / f"A@lora_{name}-{max_new}{retry_of or ''}.jsonl", st, rows)


def test_maps_from_cfgs_lora():
    maps = RC.maps_from_cfgs(CFGS, "1.7B-8B", "t_think")
    assert [(m.label, m.arm) for m in maps] == [
        ("KVLingo generic", "A->B@rc-kv"), ("HeteroFold task", "A->B@rc-hft"), ("KVLingo task", "A->B@rc-kvt"),
        ("A + LoRA r3 (task)", "A@lora:lora_r3_task_t"), ("A + LoRA r32 (task)", "A@lora:lora_r32_task_t")]
    assert [m.cfg for m in RC.maps_from_cfgs(CFGS, "1.7B-8B", None)] == ["rc-kv"]  # thinking off: generic only
    assert RC.norm_method("lora_r3") == RC.norm_method("LoRA r3") == "LoRA r3"
    with pytest.raises(ValueError, match="task-specific"):
        RC.maps_from_cfgs({"1.7B-8B": {"lora_r3": {"generic": "lora:x"}}}, "1.7B-8B", "t_think")


def test_lora_rows_contrasts_and_step0(bench, monkeypatch, tmp_path):
    its = _setup(bench)
    for cfg in ("rc-kvt", "rc-hft"):
        st = {"bench": "t_think", "arm": f"A->B@{cfg}", "version": "v1", "seed": 0, "max_new": 4096,
              "mapper_digest": "d"}
        _write(bench / "t_think" / "1.7B-to-8B" / f"{cfg}-4096.jsonl", st, [_row(it, ok=True) for it in its])
    _lora(bench, "t_think", "lora_r3_task_t", [_row(it, ok=i % 2 == 0) for i, it in enumerate(its)])
    monkeypatch.setenv("KVT_REASON_MAPPER_ROOT", str(tmp_path / "mappers"))
    (tmp_path / "mappers").mkdir()
    (tmp_path / "mappers" / "lora_r32_task_t.lora.json").write_text(json.dumps({"selected_step_0": "A",
                                                                                "es_best_step": 0}))
    maps = RC.maps_from_cfgs(CFGS, "1.7B-8B", "t_think")
    res = RC.analyze_think("t_think", "1.7B-8B", maps, examples=10, n_boot=300)
    rows = {r["label"]: r for r in res["rows"]}
    lo = rows["A + LoRA r3 (task)"]
    assert lo["kind"] == "lora" and lo["acc"]["est"] == pytest.approx(0.5) and "gap_closed" not in lo
    assert lo["outcomes_after"]["correct"] == 5 and lo["d_vs_A"]["est"] == pytest.approx(0.5 - 4 / 10)
    labels = [c["label"] for c in res["lora_contrasts"]]
    assert labels == ["LoRA r3 − A", "KVLingo task − LoRA r3", "HeteroFold task − LoRA r3"]  # r32 not evaluated
    assert res["lora_contrasts"][1]["stat"]["est"] == pytest.approx(0.5)
    pend = {p["label"]: p["status"] for p in res["pending"]}
    assert pend["A + LoRA r32 (task)"] == "selected step 0 = A (not evaluated)"
    md = "\n".join(RC.render(res))
    assert "| A + LoRA r3 (task) (`lora:lora_r3_task_t`) |" in md
    assert "| KVLingo task − LoRA r3 (A + LoRA arm; descriptive) |" in md
    assert "A + LoRA r32 (task) (`lora:lora_r32_task_t`) | selected step 0 = A (not evaluated)" in md
    line = REP._sum_line(res)
    assert "A + LoRA r3 (task) +0.100" in line and "KVLingo task − LoRA r3 +0.500" in line
    assert "A + LoRA r32 (task): selected step 0 = A" in line
    assert PLOT.ft_methods(res) == []  # the plot no longer draws LoRA arms (2026-10-16: A + FT (task) bars instead)
    # no LoRA entries: the old result shape (empty lora_contrasts, nothing extra rendered)
    old = RC.analyze_think("t_think", "1.7B-8B", maps[:3], examples=10, n_boot=300)
    assert old["lora_contrasts"] == [] and PLOT.ft_methods(old) == []
    assert "LoRA" not in "\n".join(RC.render(old))


def test_ft_arms_from_cfgs():
    cfgs = {"1.7B-8B": {"FT gold": {"task:t": "sft:g-ep1"}, "FT distill-8B": {"task:t": "sft:d-ep2"},
                        "kvlingo": {"generic": "rc-x", "task:t": "rc-y"}}}
    maps = RC.maps_from_cfgs(cfgs, "1.7B-8B", "t_think")
    ft = [m for m in maps if m.kind == "ft"]
    assert [(m.label, m.arm) for m in ft] == [("A + FT distill-8B (task)", "A@sft:d-ep2"), ("A + FT gold (task)", "A@sft:g-ep1")]
    res = {"rows": [{"kind": "ft", "method": "FT gold"}], "pending": [{"label": "A + FT distill-8B (task)", "arm": "A@sft:d-ep2"}]}
    assert PLOT.ft_methods(res) == ["FT distill-8B", "FT gold"]
    assert PLOT.ft_color("FT gold") != PLOT.ft_color("FT distill-8B")
    with pytest.raises(ValueError):
        RC.maps_from_cfgs({"1.7B-8B": {"FT gold": {"generic": "sft:g"}}}, "1.7B-8B", None)


def test_lora_card(monkeypatch, tmp_path):
    monkeypatch.setenv("KVT_REASON_MAPPER_ROOT", str(tmp_path))
    rec = {"args": {"rank": 3, "alpha": 3.0, "eff_batch": 8, "steps": 160, "lr": 3e-4, "lr_schedule": "constant",
                    "trace_tokens": 1024, "es_patience": 4, "eval_every": 5, "device": "cuda:0"},
           "task": "bamboo", "task_config_run_hash": "743302a6dd78", "n_params": 3268608, "es_best_step": 25,
           "es_stop_step": 45, "es_items_per_step": 8, "kl_step0": 0.61, "kl_selected": 0.42,
           "train_items_used": 66, "val_items_used": 7, "passes_per_item_cap": 1280 / 66, "wall_s": 1800.0,
           "gpu": "NVIDIA H200", "git_commit": "abcdef0123"}
    (tmp_path / "lora_r3_task_bamboo.lora.json").write_text(json.dumps(rec))
    c = REP.training_card("lora:lora_r3_task_bamboo", "1.7B-8B", task_bench="bamboo")
    assert (c["selected_step"], c["stop_step"], c["stage2_seen"], c["stage2_selected_seen"]) == (25, 45, 360, 200)
    assert c["wall"] == "30 min" and c["task"]["tiny"] and c["task"]["train_items"] == 66
    assert c["task"]["passes_per_item_cap"] == 19.39 and not c["selected_A"]
    table = "\n".join(REP.card_table([("LoRA r3 task:bamboo", c)]))
    assert "0.6100 → 0.4200" in table and "3,268,608 params" in table and "cuda:0 (NVIDIA H200)" in table
    (tmp_path / "lora_r32_task_bamboo.lora.json").write_text(json.dumps({**rec, "es_best_step": 0, "kl_selected": 0.61,
                                                                         "selected_step_0": "A"}))
    c0 = REP.training_card("lora:lora_r32_task_bamboo", "1.7B-8B", task_bench="bamboo")
    assert c0["selected_A"] and "**selected step 0 = A**" in "\n".join(REP.card_table([("LoRA r32", c0)]))
    assert REP.training_card("lora:missing", "1.7B-8B")["status"] == "pending (no LoRA fit record)"
