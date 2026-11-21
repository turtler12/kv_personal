from __future__ import annotations

import csv
import json

import pytest

from kvt.analysis.cache_trajectory_analyzer import analyze_trajectory, main, render_markdown


def _step(step: int, *, kl: float, js: float, logprob: float, entropy: float) -> dict:
    return {
        "step": step,
        "phase": "first_token" if step == 0 else "later_token",
        "position_id": 100 + step,
        "tokens_forced_before": step,
        "is_continuation_boundary": step == 0,
        "forced_token_id": 10 + step,
        "forced_token_text": f"t{step}",
        "logprob": logprob,
        "top_token_id": 10 + step,
        "top_token_text": f"t{step}",
        "entropy": entropy,
        "kl_reference_to_condition": kl,
        "js_divergence": js,
    }


def _condition(name: str, js: list[float], logprobs: list[float], entropies: list[float]) -> dict:
    return {
        "condition": {"name": name, "base": name if name in {"native", "mapped"} else "native", "patch": None},
        "steps": [
            _step(i, kl=value * 2, js=value, logprob=logprobs[i], entropy=entropies[i]) for i, value in enumerate(js)
        ],
    }


def _probe() -> dict:
    native = _condition("native", [0.0, 0.0, 0.0, 0.0], [-1.0, -2.0, -3.0, -4.0], [2.0, 2.1, 2.2, 2.3])
    mapped = _condition("mapped", [0.8, 0.3, 0.6, 0.2], [-2.0, -2.5, -3.2, -4.4], [3.0, 2.6, 2.9, 2.4])
    patch = _condition("full-v_pre", [0.4, 0.1, 0.3, 0.05], [-1.5, -2.2, -3.1, -4.1], [2.5, 2.2, 2.6, 2.35])
    return {
        "pair": "small_big",
        "map_name": "kvlingo",
        "map_run_key": "run",
        "eval_id": "eval",
        "sampling": {"sample": False},
        "condition_order": ["native", "mapped", "full-v_pre"],
        "items": [
            {
                "item_id": "C002",
                "references": [
                    {
                        "reference_condition": "native",
                        "seed": None,
                        "sampling": False,
                        "token_ids": [10, 11, 12, 13],
                        "conditions": [native, mapped, patch],
                    }
                ],
            }
        ],
    }


def test_summarizes_stepwise_metrics_effects_and_persistence() -> None:
    analysis = analyze_trajectory(_probe())
    summaries = {row["condition"]: row for row in analysis["summaries"]}
    mapped = summaries["mapped"]

    assert mapped["js_divergence_step_0"] == pytest.approx(0.8)
    assert mapped["js_divergence_area"] == pytest.approx(1.4)
    assert mapped["js_divergence_mean"] == pytest.approx(0.475)
    assert mapped["js_divergence_max"] == pytest.approx(0.8)
    assert mapped["js_divergence_max_step"] == 0
    assert mapped["js_divergence_persistence_fraction"] == pytest.approx(0.5)
    assert mapped["js_divergence_collapse_step"] == 1
    assert mapped["js_divergence_recovery_step"] == 2
    assert mapped["logprob_effect_step_0"] == pytest.approx(-1.0)
    assert mapped["entropy_effect_mean"] == pytest.approx(0.575)

    step = next(row for row in analysis["stepwise"] if row["condition"] == "mapped" and row["step"] == 1)
    assert step["logprob_effect_vs_reference"] == pytest.approx(-0.5)
    assert step["entropy_effect_vs_reference"] == pytest.approx(0.5)
    assert len(analysis["mapped_native_comparisons"]) == 4
    assert analysis["mapped_native_comparisons"][0]["mapped_minus_native_js_divergence"] == pytest.approx(0.8)
    json.dumps(analysis, allow_nan=False)


def test_zero_reference_effect_has_no_collapse_and_markdown_is_concise() -> None:
    analysis = analyze_trajectory(_probe())
    native = next(row for row in analysis["summaries"] if row["condition"] == "native")
    assert native["js_divergence_persistence_fraction"] == 0.0
    assert native["js_divergence_collapse_step"] is None
    assert native["js_divergence_recovery_step"] is None
    markdown = render_markdown(analysis)
    assert "# Cache trajectory summary" in markdown
    assert "`C002`" in markdown
    assert "trapezoidal" in markdown


def test_rejects_bad_threshold_duplicate_items_and_mismatched_steps() -> None:
    with pytest.raises(ValueError, match="collapse_fraction"):
        analyze_trajectory(_probe(), collapse_fraction=1.0)

    probe = _probe()
    probe["items"].append(probe["items"][0])
    with pytest.raises(ValueError, match="duplicate item_id"):
        analyze_trajectory(probe)

    probe = _probe()
    probe["items"][0]["references"][0]["conditions"][1]["steps"][1]["step"] = 9
    with pytest.raises(ValueError, match="contiguous"):
        analyze_trajectory(probe)


def test_rejects_misaligned_forced_continuations() -> None:
    probe = _probe()
    probe["items"][0]["references"][0]["conditions"][1]["steps"][2]["forced_token_id"] = 999
    with pytest.raises(ValueError, match="forced trajectory.*forced_token_id"):
        analyze_trajectory(probe)

    probe = _probe()
    probe["items"][0]["references"][0]["conditions"][1]["steps"][2]["position_id"] = 999
    with pytest.raises(ValueError, match="forced trajectory.*position_id"):
        analyze_trajectory(probe)

    probe = _probe()
    probe["items"][0]["references"][0]["token_ids"][2] = 999
    with pytest.raises(ValueError, match="token_ids do not match"):
        analyze_trajectory(probe)


def test_cli_writes_json_csvs_and_markdown(tmp_path) -> None:
    source = tmp_path / "trajectory.json"
    source.write_text(json.dumps(_probe()), encoding="utf-8")
    output = tmp_path / "analysis"

    assert main([str(source), "--output-dir", str(output)]) == 0
    assert json.loads((output / "analysis.json").read_text())["item_ids"] == ["C002"]
    with (output / "stepwise.csv").open(newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 12
    with (output / "summaries.csv").open(newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 3
    with (output / "mapped_native_comparisons.csv").open(newline="") as handle:
        assert len(list(csv.DictReader(handle))) == 4
    assert "JS persistence" in (output / "findings.md").read_text()
