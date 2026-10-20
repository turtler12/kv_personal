from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from tools import qwen_campaign_overnight as overnight
from tools import qwen_campaign_report as campaign_report


REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / "campaign" / "qwen35-qwen38-overnight-v1.json"


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _write_reason(path: Path, settings: dict[str, object], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    records = [{"settings": settings}, *rows]
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")


def _reason_row(item_id: str, correct: bool, *, text: str = "answer") -> dict[str, object]:
    return {
        "id": item_id,
        "text": text,
        "finished": True,
        "pred": "A" if correct else "B",
        "correct": correct,
        "outcome": "correct" if correct else "wrong",
        "looped": False,
    }


def test_manifest_dry_run_covers_frozen_protocol(tmp_path: Path, capsys) -> None:
    mapper = tmp_path / "mapper.safetensors"
    mapper.write_bytes(b"frozen mapper")
    run_root = tmp_path / "overnight"

    assert overnight.main([
        "--manifest", str(MANIFEST),
        "--mapper", str(mapper),
        "--run-root", str(run_root),
        "--repo", str(REPO),
        "--python", sys.executable,
        "--dry-run",
    ]) == 0

    plan = json.loads(capsys.readouterr().out)
    jobs = {job["id"]: job for job in plan["jobs"]}
    assert not run_root.exists()
    assert set(jobs) == {
        "quality_contract_m0", "quality_contract_m1024",
        "zebralogic_first_screen_m0", "zebralogic_first_screen_m1024",
        "deveval_screen_m0", "deveval_screen_m1024", "deveval_score",
        "ttft_xaxis_m0", "ttft_xaxis_m1024", "aggregate_report",
    }
    manifest = overnight.load_manifest(MANIFEST)
    aggregate = next(job for job in manifest["jobs"] if job["id"] == "aggregate_report")
    assert aggregate["always_run"] is True

    quality = jobs["quality_contract_m1024"]["command"]
    assert "evaluate-benchmark" in quality
    assert "quality_d50q10" in quality and "contractnli_d50q10" in quality
    assert quality[quality.index("--option-format") + 1] == "letters"
    assert quality[quality.index("--transfer-split") + 1] == "ctx"
    assert quality[quality.index("--native-window") + 1] == "1024"
    assert quality[quality.index("--mapper-file") + 1] == str(mapper.resolve())

    zebra = jobs["zebralogic_first_screen_m0"]["command"]
    assert zebra[zebra.index("--examples") + 1] == "50"
    assert zebra[zebra.index("--retry-oob-from") + 1] == "4096"
    assert zebra[zebra.index("--max-new") + 1] == "8192"

    deveval = jobs["deveval_screen_m0"]["command"]
    assert deveval[deveval.index("--examples") + 1] == "50"
    assert deveval[deveval.index("--retry-oob-from") + 1] == "1024"
    assert deveval[deveval.index("--max-new") + 1] == "4096"

    timing = jobs["ttft_xaxis_m1024"]["command"]
    for benchmark in ("needle2s_1k", "needle2s_8k", "needle2s_16k", "needle2s_32k"):
        assert benchmark in timing
    assert timing[timing.index("--warmups") + 1] == "10"
    assert timing[timing.index("--repetitions") + 1] == "30"
    assert timing[timing.index("--native-window") + 1] == "1024"


def test_recursive_append_globs_exclude_score_sidecars(tmp_path: Path) -> None:
    root = tmp_path / "reason"
    result = root / "deveval" / "nested" / "result.jsonl"
    score = root / "deveval" / "nested" / "result.scores.jsonl"
    result.parent.mkdir(parents=True)
    result.write_text("{}\n", encoding="utf-8")
    score.write_text("{}\n", encoding="utf-8")
    job = {
        "id": "score",
        "command": ["python", "score"],
        "append_globs": ["{reason_root}/deveval/**/*.jsonl"],
        "append_exclude_suffixes": [".scores.jsonl"],
    }

    expanded = overnight.expand_job(job, {"reason_root": str(root)})
    assert expanded["command"] == ["python", "score", str(result)]


def test_keep_going_runs_always_run_report_after_failure(tmp_path: Path) -> None:
    mapper = tmp_path / "mapper.bin"
    mapper.write_bytes(b"mapper")
    manifest = tmp_path / "manifest.json"
    _write_json(manifest, {
        "schema_version": overnight.MANIFEST_SCHEMA,
        "jobs": [
            {"id": "failed_screen", "command": [sys.executable, "-c", "raise SystemExit(7)"]},
            {
                "id": "report", "depends_on": ["failed_screen"], "always_run": True,
                "command": [sys.executable, "-c", 'import json; print(json.dumps({{"partial": True}}))'],
            },
        ],
    })
    run_root = tmp_path / "run"

    assert overnight.main([
        "--manifest", str(manifest), "--mapper", str(mapper), "--run-root", str(run_root),
        "--repo", str(REPO), "--keep-going",
    ]) == 7
    failed = json.loads((run_root / "runs" / "failed_screen.json").read_text(encoding="utf-8"))
    report = json.loads((run_root / "runs" / "report.json").read_text(encoding="utf-8"))
    assert failed["status"] == "failed"
    assert report["status"] == "completed"
    assert report["payload"] == {"partial": True}


def test_native_window_maps_only_early_tokens_then_replays_tail(monkeypatch) -> None:
    from kvt import arm

    calls: list[tuple[str, list[int]]] = []

    def bridge(_a, _b, _artifact, tokens, **_kwargs):
        values = tokens.tolist()[0]
        calls.append(("bridge", values))
        return ("mapped", values)

    def replay(_b, tokens, cache):
        values = tokens.tolist()[0]
        calls.append(("replay", values))
        return SimpleNamespace(cache=("replayed", cache, values))

    monkeypatch.setattr(arm, "bridged_prefix_cache", bridge)
    monkeypatch.setattr(arm, "run_on_prefix", replay)
    tokens = np.arange(8).reshape(1, 8)
    got = arm.bridged_prefix_with_native_window(
        object(), object(), object(), tokens, window=3, source_rope=None, target_rope=None,
    )
    assert calls == [("bridge", [0, 1, 2, 3, 4]), ("replay", [5, 6, 7])]
    assert got == ("replayed", ("mapped", [0, 1, 2, 3, 4]), [5, 6, 7])

    calls.clear()
    got = arm.bridged_prefix_with_native_window(
        object(), object(), object(), tokens, window=0, source_rope=None, target_rope=None,
    )
    assert calls == [("bridge", list(range(8)))]
    assert got == ("mapped", list(range(8)))


def test_explicit_mapper_label_and_timing_cli_are_reproducible(tmp_path: Path) -> None:
    from kvt.cli import build_parser
    from kvt.reason import explicit_mapper_arm

    mapper = tmp_path / "selected map.safetensors"
    mapper.write_bytes(b"version one")
    first = explicit_mapper_arm(mapper)
    assert first == explicit_mapper_arm(mapper)
    assert first.startswith("A->B@artifact:selected_map-")
    mapper.write_bytes(b"version two")
    assert explicit_mapper_arm(mapper) != first

    args = build_parser().parse_args([
        "timing", "--prefill", "qwen35-9B", "--decode", "qwen38-27B",
        "--benchmarks", "needle2s_1k", "--mapper-file", str(mapper), "--native-window", "1024",
    ])
    assert args.mapper_file == str(mapper)
    assert args.native_window == 1024
    assert args.calibration is None and args.map_method is None


def test_report_aggregates_quality_reasoning_ttft_and_digests(tmp_path: Path) -> None:
    run_root = tmp_path / "run"
    mapper = tmp_path / "mapper.safetensors"
    mapper.write_bytes(b"mapper artifact bytes")
    artifact = tmp_path / "generated.jsonl"
    artifact.write_text('{"row": 1}\n', encoding="utf-8")

    mapped_m0 = "A->B(ctx)@file:/mapper"
    mapped_m1024 = "A->B(ctx+win1024)@file:/mapper"
    quality_common = {"command": "evaluate-benchmark", "prefill": "qwen35-9B", "decode_names": ["qwen38-27B"]}
    _write_json(run_root / "runs" / "quality0.json", {
        "job": "quality_contract_m0", "arm": "M0", "status": "completed",
        "payload": {**quality_common, "rows": [{
            "benchmark": "quality_d50q10_abcd", "n": 4,
            "A->A": 0.5, "A->A_ci": [0.25, 0.75],
            "B->B": 1.0, "B->B_ci": [1.0, 1.0],
            mapped_m0: 0.75, f"{mapped_m0}_ci": [0.5, 1.0],
        }]},
        "artifacts": [{"path": str(artifact)}],
    })
    _write_json(run_root / "runs" / "quality1024.json", {
        "job": "quality_contract_m1024", "arm": "M1024", "status": "completed",
        "payload": {**quality_common, "rows": [{
            "benchmark": "quality_d50q10_abcd", "n": 4,
            mapped_m1024: 1.0, f"{mapped_m1024}_ci": [0.75, 1.0],
        }]},
        "artifacts": [],
    })

    def timing_payload(window_ms: float) -> dict[str, object]:
        items = []
        for index, mapped_ms in enumerate((8.0, 9.0, 10.0)):
            items.append({
                "id": f"n{index}", "native_A": 6.0 + index, "native_B": 12.0 + index,
                "A->B(ctx)": mapped_ms,
                "A->B(ctx)_parts": {"map": 2.0 + index, "B_native_window": window_ms},
            })
        return {"command": "timing", "suites": {"needle2s_8k": {"items": items}}}

    _write_json(run_root / "runs" / "timing0.json", {
        "job": "ttft_xaxis_m0", "arm": "M0", "status": "completed",
        "payload": timing_payload(0.17), "artifacts": [],
    })
    _write_json(run_root / "runs" / "timing1024.json", {
        "job": "ttft_xaxis_m1024", "arm": "M1024", "status": "completed",
        "payload": timing_payload(1.25), "artifacts": [],
    })

    for arm, settings in {
        "A": {"bench": "zebralogic", "native": "full", "model": "qwen35-9B"},
        "M0": {"bench": "zebralogic", "arm": "A->B@artifact:test", "native_window": 0},
        "M1024": {"bench": "zebralogic", "arm": "A->B@artifact:test", "native_window": 1024},
        "B": {"bench": "zebralogic", "native": "full", "model": "qwen38-27B"},
    }.items():
        _write_reason(
            run_root / "reason" / "zebralogic" / f"{arm}.jsonl",
            settings,
            [_reason_row("z0", True), _reason_row("z1", arm in {"M1024", "B"})],
        )

    deveval_path = run_root / "reason" / "deveval" / "pair" / "M0.jsonl"
    deveval_row = _reason_row("d0", False, text="completion text")
    _write_reason(
        deveval_path,
        {"bench": "deveval", "arm": "A->B@artifact:test", "native_window": 0},
        [deveval_row],
    )
    from kvt import gen_deveval

    score = {
        "id": "d0",
        "text_sha256": hashlib.sha256(b"completion text").hexdigest(),
        "arm_key": gen_deveval.arm_key(deveval_path),
        "scorer": gen_deveval.SCORER_VERSION,
        "kind": "ok",
        "result": "Pass",
        "pass": True,
    }
    deveval_path.with_name("M0.scores.jsonl").write_text(json.dumps(score) + "\n", encoding="utf-8")

    json_out = run_root / "report" / "report.json"
    markdown_out = run_root / "report" / "REPORT.md"
    assert campaign_report.main([
        "--run-root", str(run_root), "--mapper", str(mapper),
        "--json-out", str(json_out), "--markdown-out", str(markdown_out),
    ]) == 0

    report = json.loads(json_out.read_text(encoding="utf-8"))
    assert report["benchmarks"]["quality_d50q10"]["M1024"]["estimate"] == 1.0
    assert report["benchmarks"]["contractnli_d50q10"]["M0"]["status"] == "pending"
    assert report["benchmarks"]["zebralogic"]["M1024"]["ci95"] is not None
    assert report["benchmarks"]["deveval"]["M0"]["metric"] == "pass@1"
    assert report["benchmarks"]["deveval"]["M0"]["estimate"] == 1.0
    timing = {(row["prefix_tokens"], row["arm"]): row for row in report["ttft"]}
    assert timing[(8192, "M0")]["native_window_median_ms"]["estimate"] == 0.0
    assert timing[(8192, "M1024")]["native_window_median_ms"]["estimate"] == 1.25
    assert timing[(8192, "M1024")]["mapped_median_ms"]["ci95"] is not None
    assert timing[(32768, "M1024")]["status"] == "pending"
    assert report["mapper"]["sha256"] == hashlib.sha256(mapper.read_bytes()).hexdigest()
    digested = {row["path"] for row in report["artifacts"]}
    assert str(artifact.resolve()) in digested
    markdown = markdown_out.read_text(encoding="utf-8")
    assert "## Quality screens" in markdown
    assert "## TTFT x-axis" in markdown
    assert "## Artifact digests" in markdown
