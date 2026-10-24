import importlib.util
import json
import math
import sys
from pathlib import Path


ROOT = Path(__file__).parents[1]
FIXTURES = Path(__file__).parent / "fixtures"
SPEC = importlib.util.spec_from_file_location("q25_report_generate", ROOT / "generate.py")
assert SPEC and SPEC.loader
generate = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = generate
SPEC.loader.exec_module(generate)


def test_web_data_labels_missing_oom_negative_and_ttft():
    quality = json.loads((FIXTURES / "quality.json").read_text())
    performance = json.loads((FIXTURES / "performance.json").read_text())
    data = generate.build_web_data(quality, performance)

    assert data["schema_version"] == "q25-transfer-report-v1"
    assert "source prefill" in data["definitions"]["cold_e2e_ttft_ms"]
    assert "already paid" in data["definitions"]["sunk_source_ttft_ms"]
    assert any(row["status"] == "oom" and row["arm"] == "native-72b" for row in data["performance"])
    assert any(row["status"] == "missing" and row["context_length"] == 8192 for row in data["missing_points"])
    assert next(row for row in data["quality"] if row["mean_score"] == -0.1)["negative"] is True
    assert data["quality_deltas"][0]["negative"] is True
    transfer = next(row for row in data["joined_frontier"] if row["arm"] == "transfer-3b-72b" and row["context_length"] == 2048)
    assert transfer["cold_e2e_ttft_ms_p50"] == 15
    assert transfer["sunk_source_ttft_ms_p50"] == 5
    observations = data["observations"]
    assert next(r for r in observations["benchmark_wide_quality"] if r["baseline_arm"] == "native-72b")["outcome"] == "loss"
    assert observations["task_specific"][0]["outcome"] == "inconclusive"
    assert observations["task_specific"][0]["delta"] == -0.05
    assert next(r for r in observations["latency_crossover"] if r["baseline_arm"] == "native-7b" and r["metric"] == "sunk_source_ttft_ms")["first_transfer_not_slower_context"] == 2048
    assert next(r for r in observations["throughput_similarity"] if r["baseline_arm"] == "native-3b")["ratio"] == 0.96
    assert observations["ooms"] == [{"arm": "native-72b", "context_length": 2048, "reason": "CUDA out of memory"}]


def test_generate_is_stable_and_emits_all_figures(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    args = (FIXTURES / "quality.json", FIXTURES / "performance.json")
    generate.generate(*args, first, FIXTURES / "context.json", FIXTURES / "hidden.json")
    generate.generate(*args, second, FIXTURES / "context.json", FIXTURES / "hidden.json")

    assert (first / "web-data.json").read_bytes() == (second / "web-data.json").read_bytes()
    payload = json.loads((first / "web-data.json").read_text())
    expected = set(generate.FIGURES) | {"hidden_diagnostics"}
    assert set(payload["figures"]) == expected
    assert payload["context_quality"]["schema_version"] == "q25-context-quality-analysis-v1"
    assert payload["hidden_diagnostics"]["schema_version"] == "q25-hidden-state-diagnostics-v1"
    assert "ttft_speedup" in payload["figures"]
    assert "context_quality_f1" in payload["figures"]
    for name in expected:
        assert (first / f"{name}.png").read_bytes().startswith(b"\x89PNG")
        assert (first / f"{name}.pdf").read_bytes().startswith(b"%PDF")


def test_quality_ci_is_derived_from_scored_rows_and_profile_is_generated(tmp_path):
    quality = json.loads((FIXTURES / "quality.json").read_text())
    quality["aggregates"].append({"task": "quality", "arm": "native-7b", "n": 4, "mean_score": 0.5})
    quality["scored_rows"] = [
        {"case_id": f"quality:{index}", "task": "quality", "arm": "native-7b", "score": score}
        for index, score in enumerate((0.0, 0.0, 1.0, 1.0))
    ]
    data = generate.build_web_data(quality, json.loads((FIXTURES / "performance.json").read_text()))
    row = next(r for r in data["quality"] if r["task"] == "quality" and r["arm"] == "native-7b")
    margin = 1.96 * math.sqrt((1.0 / 3.0) / 4.0)
    assert math.isclose(row["ci95_low"], 0.5 - margin)
    assert math.isclose(row["ci95_high"], 0.5 + margin)

    output = tmp_path / "figures"
    made = generate.render_figures(data, output)
    assert "benchmark_profile" in made
    assert (output / "benchmark_profile.png").read_bytes().startswith(b"\x89PNG")
    assert (output / "benchmark_profile.pdf").read_bytes().startswith(b"%PDF")


def test_optional_inputs_are_not_fabricated(tmp_path):
    output = tmp_path / "report"
    payload = generate.generate(FIXTURES / "quality.json", FIXTURES / "performance.json", output)
    assert payload["context_quality"] is None
    assert payload["hidden_diagnostics"] is None
    assert "hidden_diagnostics" not in payload["figures"]
    assert "context_quality_f1" in payload["figures"]
    assert not (output / "hidden_diagnostics.png").exists()


def test_quality_csv_is_supported(tmp_path):
    path = tmp_path / "quality.csv"
    path.write_text(
        "record_type,task,arm,n,mean_score,contrast,baseline_arm,transfer_arm,n_pairs,delta,ci95_low,ci95_high,resamples,seed\n"
        "score,__overall__,native-3b,2,-0.2,,,,,,,,,\n"
        "delta,__overall__,,,,x,native-7b,transfer-3b-72b,2,-0.1,-0.2,0.0,100,7\n"
    )
    loaded = generate.load_quality(path)
    assert loaded["aggregates"][0]["mean_score"] == -0.2
    assert loaded["aggregates"][0]["ci95_low"] is None
    assert loaded["aggregates"][0]["ci95_high"] is None
    assert loaded["deltas"][0]["delta"] == -0.1
