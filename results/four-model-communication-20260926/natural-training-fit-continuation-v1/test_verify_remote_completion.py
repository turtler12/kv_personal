from __future__ import annotations

import ast
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE_RUN = HERE.parent / "natural-training-fit-diagnostic-v1/retrieved-v1/gh200/run-v1"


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


def test_verifier_matches_recorded_dict_list_and_reused_source_schemas() -> None:
    training = json.loads((SOURCE_RUN / "recipient/training/pure_kl/adapter-before.json").read_text())
    evaluation = json.loads((SOURCE_RUN / "recipient/evaluation/pure_kl/adapter-before.json").read_text())
    captures = json.loads((SOURCE_RUN / "source/captures.json").read_text())
    assert isinstance(training, dict) and training["finite"] is True
    assert isinstance(evaluation, list) and len(evaluation) == 2
    assert isinstance(captures, dict) and len(captures) == 16
    assert all(isinstance(value, dict) and set(value["file"]) == {"path", "bytes", "sha256"}
               for value in captures.values())

    source = remote_script()
    compile(source, "remote-completion-verifier", "exec")
    assert "before=obj(training/'adapter-before.json')" in source
    assert "manifests_before=array(evaluation/'adapter-before.json')" in source
    assert "captures=obj(pathlib.Path(p['source_capture_index']['path']))" in source
    assert "assert len(progress)==1568" in source
    assert "row['continuation_step']==step and row['cumulative_step']==512+step" in source
    assert "row['unix']>=barrier['unix']" in source


def test_operator_pins_remain_for_root_finalization() -> None:
    source = (HERE / "verify_remote_completion.py").read_text()
    assert 'PROTOCOL_SHA = "NOT_FROZEN"' in source
    assert 'ARCHIVE_SHA = "NOT_FROZEN"' in source
