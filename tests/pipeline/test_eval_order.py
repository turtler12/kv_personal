"""Scheduling order of eval steps (``kvt.pipeline.dag.Dag.order``, user 2026-10-24): every screen before any full
pass, and within a phase the evals in the pipeline's eval (suite) order; steps of no eval (fits, answers) first."""

from __future__ import annotations

from pathlib import Path

from kvt.config.load import load_evals
from kvt.models.placement import Gpus
from kvt.pipeline.dag import load_context, plan

ROOT = Path(__file__).resolve().parents[2] / "configs" / "pipelines"


def test_screen8_runs_deveval_first_and_zebralogic_last() -> None:
    assert load_evals().suites["screen8"][0] == "deveval"
    assert load_evals().suites["screen8"][1:3] == ("ruler", "mrcr")
    assert load_evals().suites["screen8"][-1] == "zebralogic@on"


def test_eval_steps_follow_the_suite_order_screens_first() -> None:
    dag = plan(load_context(ROOT / "example.toml", gpus=Gpus.parse("8x141")))
    assert dag.eval_order
    rank = {e: i for i, e in enumerate(dag.eval_order)}
    seq = [(int(dag.steps[k].phase == "full"), rank[dag.steps[k].spec.args["eval"]])
           for k in dag.order(dag.steps) if "eval" in dag.steps[k].spec.args]
    assert seq == sorted(seq)
    first_eval = next(i for i, k in enumerate(dag.order(dag.steps)) if "eval" in dag.steps[k].spec.args)
    assert all("eval" not in dag.steps[k].spec.args for k in dag.order(dag.steps)[:first_eval])
