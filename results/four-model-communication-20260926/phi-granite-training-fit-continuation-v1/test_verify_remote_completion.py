from __future__ import annotations

import ast
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE_RUN = (HERE.parent /
    "phi-granite-training-fit-diagnostic-v1/retry-v2/retrieved-v1/h100/run-v1")


def remote_script() -> str:
    tree = ast.parse((HERE / "verify_remote_completion.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "code" for target in node.targets
        ):
            value = ast.literal_eval(node.value)
            assert isinstance(value, str)
            return value
    raise AssertionError("remote verifier script missing")


def test_verifier_matches_recorded_h100_dict_list_source_and_memory_schemas() -> None:
    training = json.loads((SOURCE_RUN / "recipient/training/pure_kl/adapter-before.json").read_text())
    evaluation = json.loads((SOURCE_RUN / "recipient/evaluation/pure_kl/adapter-before.json").read_text())
    captures = json.loads((SOURCE_RUN / "source/captures.json").read_text())
    memory = [json.loads(line) for line in
        (SOURCE_RUN / "recipient/evaluation/pure_kl/memory-observations.jsonl")
        .read_text().splitlines()]
    assert isinstance(training, dict) and training["finite"] is True
    assert isinstance(evaluation, list) and len(evaluation) == 2
    assert isinstance(captures, dict) and len(captures) == 16
    assert len(memory) == 16 and all(set(row) == {"candidate", "case_id", "case_index", "barrier"}
                                     for row in memory)
    assert all(isinstance(value, dict) and set(value["file"]) == {"path", "bytes", "sha256"}
               for value in captures.values())

    source = remote_script()
    compile(source, "remote-completion-verifier", "exec")
    assert "before=obj(training/'adapter-before.json')" in source
    assert "manifests_before=array(evaluation/'adapter-before.json')" in source
    assert "captures=obj(pathlib.Path(p['source_capture_index']['path']))" in source
    assert "assert len(progress)==1568" in source
    assert "row['continuation_step']==step and row['cumulative_step']==512+step" in source
    assert "valid_barrier(item['post_update_memory_barrier'])" in source
    assert "valid_barrier(item['post_case_memory_barrier'])" in source
    assert "resources(row['resources'],run_pid)" in source
    assert "row['unix']>=barrier['unix']" in source


def test_operator_pins_exact_frozen_candidate() -> None:
    source = (HERE / "verify_remote_completion.py").read_text()
    assert 'PROTOCOL_SHA = "40cef36c0080add402322f7075204a7e1d0c2f6468be87cca8c240140137774a"' in source
    assert 'ARCHIVE_SHA = "608f4b9013d0611b6c4904668a7ab6f8ba62e316031e59d6ae962190677d656d"' in source
    assert 'REMOTE = "ubuntu@192.222.52.111"' in source
    assert "protected==68068" in source
