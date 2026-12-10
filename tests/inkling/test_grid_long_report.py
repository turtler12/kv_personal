import copy
import json

import pytest

from scripts.inkling_grid_long_report import load, render


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def transfer(audit=False):
    return dict(uid="question", original_tokens=262144, original_input_ids_sha256="same-input",
                arm="cpu", source="mini6", projection="cpu-streamed", recipe="recipe-1",
                native_suffix=1025, small_native_prefix=32644, ttft_ms=4000, producer_ms=3500,
                audit_only=audit, proof=dict(nonce="nonce", ranks=[dict(
                    rank=r, nonce="nonce", request_id="request", weight_index_sha256="weights",
                    prefix_sha256="prefix", patch_ms=600, wait_and_setup_ms=3000,
                    audit=dict(compared=288, equal=288) if audit else None) for r in range(8)]))


def native(root, name, seconds, prompt_hash="same-input"):
    base = root / "results" / name
    write(base / "summary.json", dict(scope="native synchronous generate", native_chunk_tokens=8192,
                                      warmup=dict(tokens=262144, seconds=12)))
    write(base / "request.json", dict(uid="question", status="ok", call_seconds=seconds,
                                      prompt_tokens=262144, input_ids_sha256=prompt_hash))


def test_exact_hash_join_and_nonadditive_intervals(tmp_path):
    write(tmp_path / "ticket.json", dict(host="same-host"))
    native(tmp_path, "native-a", 12)
    native(tmp_path, "native-b", 10)
    native(tmp_path, "different-input", 1, "different")
    write(tmp_path / "results/transfer/summary.json", dict(complete=True, rows=[transfer()]))
    write(tmp_path / "results/audit/summary.json", dict(complete=True, rows=[transfer(True)]))
    write(tmp_path / "failed-status.json", dict(returncode=137))
    result = load([tmp_path])
    cell = next(c for c in result["cells"] if c["arm"] == "cpu")
    assert cell["speedup"] == 2.5
    assert cell["fastest_exact_prompt_native"].endswith("native-b")
    assert cell["n"] == 1 and cell["representative_phases_seconds"] == {}
    assert cell["rows"][0]["overlapping_diagnostics_seconds"]["producer"] == 3.5
    assert len(result["audits"]) == 1 and result["audits"][0]["exact"]
    assert len(result["errors"]) == 1 and len(result["warmups"]) == 3


def test_recipe_and_suffix_never_merge(tmp_path):
    write(tmp_path / "ticket.json", dict(host="same-host"))
    a = transfer()
    b, c = copy.deepcopy(a), copy.deepcopy(a)
    b["native_suffix"] = 65536
    c["recipe"] = "other-arithmetic"
    write(tmp_path / "results/run/summary.json", dict(rows=[a, b, c]))
    result = load([tmp_path])
    assert len(result["cells"]) == 3
    assert all(cell["speedup"] is None for cell in result["cells"])


def test_static_embedding_transport_is_explicit_and_never_merges(tmp_path):
    from scripts.inkling_grid_long_report import label

    write(tmp_path / "ticket.json", dict(host="same-host"))
    a, b = transfer(), transfer()
    b["embedding_source"] = "native-table"
    write(tmp_path / "results/run/summary.json", dict(rows=[a, b]))
    cells = load([tmp_path])["cells"]
    assert len(cells) == 2
    assert sum("exact static table" in label(c) for c in cells) == 1


@pytest.mark.parametrize("damage", ["missing-rank", "nonce", "audit"])
def test_reject_incomplete_or_mislabelled_receipts(tmp_path, damage):
    write(tmp_path / "ticket.json", dict(host="same-host"))
    row = transfer()
    if damage == "missing-rank":
        row["proof"]["ranks"].pop()
    elif damage == "nonce":
        row["proof"]["ranks"][0]["nonce"] = "stale"
    else:
        row["proof"]["ranks"][0]["audit"] = dict(compared=288, equal=288)
    write(tmp_path / "results/run/summary.json", dict(rows=[row]))
    with pytest.raises(ValueError):
        load([tmp_path])


def test_never_join_controls_from_another_host(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    write(a / "ticket.json", dict(host="host-a"))
    write(b / "ticket.json", dict(host="host-b"))
    native(a, "native", 12)
    write(b / "results/run/summary.json", dict(rows=[transfer()]))
    result = load([a, b])
    cell = next(c for c in result["cells"] if c["arm"] == "cpu")
    assert cell["speedup"] is None


def test_render_measured_rows_and_reject_empty_artifact(tmp_path):
    write(tmp_path / "ticket.json", dict(host="test-only"))
    native(tmp_path, "native", 12)
    write(tmp_path / "results/run/summary.json", dict(rows=[transfer()]))
    data = load([tmp_path])
    render(data, tmp_path / "report")
    assert (tmp_path / "report.png").stat().st_size > 1000
    assert (tmp_path / "report.svg").stat().st_size > 1000
    page = (tmp_path / "report.html").read_text()
    assert "Diagnostic intervals overlap" in page and "3.00×" in page
    with pytest.raises(ValueError, match="no completed"):
        render(dict(cells=[]), tmp_path / "empty")


def test_controller_failure_and_release_preserved_without_measurements(tmp_path):
    write(tmp_path / "ticket.json", dict(host="host"))
    write(tmp_path / "failure.json", dict(error="target gate failed"))
    write(tmp_path / "gpu-released.json", dict(reason="failed", gpu_pids=[]))
    result = load([tmp_path])
    assert not result["cells"]
    assert result["errors"][0]["status"]["error"] == "target gate failed"
    assert result["sources"][-1]["release"]["gpu_pids"] == []
