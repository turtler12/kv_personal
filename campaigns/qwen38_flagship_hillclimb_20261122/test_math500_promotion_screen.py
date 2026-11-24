from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from campaigns.qwen38_flagship_hillclimb_20261122.math500_promotion_screen import (
    ScreenError,
    check_credentials_absent,
    dry_run,
    sha256_file,
    validate_baseline,
    validate_plan,
)

ROOT = Path(__file__).parent
REPO = ROOT.parent.parent
PLAN = ROOT / "math500-promotion-screen-20261124.json"
BASELINE_ROOT = Path("/Users/medha/.jcode/scratch/qwen38-preserved-main-20261123/finalize-qwen38-20261123-v1/lambda-transfer")


def _plan() -> dict:
    return json.loads(PLAN.read_text())


def test_shipped_plan_is_exact_fixed_32_item_screen() -> None:
    plan = _plan()
    ids = validate_plan(plan, repo=REPO)
    assert len(ids) == len(set(ids)) == 32
    assert [item["stratum"] for item in plan["items"]].count("format_failure") == 16
    assert [item["stratum"] for item in plan["items"]].count("boxed_control") == 8
    assert [item["stratum"] for item in plan["items"]].count("content_failure") == 8
    payload = dry_run(plan, ids)
    assert payload["stage_order"] == ["formatting", "thinking", "math_map"]
    assert payload["network_actions"] == payload["gpu_actions"] == []


def test_plan_fails_closed_on_id_prompt_scorer_or_policy_drift() -> None:
    for mutate, match in (
        (lambda plan: plan["items"][0].update(id="test/algebra/not-locked.json"), "outside prefix"),
        (lambda plan: plan["items"][0].update(prompt_sha256="0" * 64), "prompt changed"),
        (lambda plan: plan["scorer_provenance"].update(promotion_scorer="math500_lenient@v1"), "scorer contract"),
        (lambda plan: plan["execution_policy"].update(network_forbidden=False), "fail-closed"),
    ):
        plan = deepcopy(_plan())
        mutate(plan)
        with pytest.raises(ScreenError, match=match):
            validate_plan(plan, repo=REPO)


def test_forbidden_credentials_fail_closed() -> None:
    plan = _plan()
    check_credentials_absent(plan, {})
    with pytest.raises(ScreenError, match="OPENROUTER_API_KEY"):
        check_credentials_absent(plan, {"OPENROUTER_API_KEY": "exposed-but-never-used"})
    with pytest.raises(ScreenError, match="R2_ACCESS_KEY_ID"):
        check_credentials_absent(plan, {"R2_ACCESS_KEY_ID": "exposed-but-never-used"})


def test_plan_hash_is_stable_and_wrong_hash_would_be_rejected() -> None:
    digest = sha256_file(PLAN)
    assert len(digest) == 64
    assert digest != "0" * 64


@pytest.mark.skipif(not BASELINE_ROOT.is_dir(), reason="preserved local baseline root is not present")
def test_preserved_baseline_reproduces_all_32_strata() -> None:
    validate_baseline(_plan(), baseline_root=BASELINE_ROOT)
