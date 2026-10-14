from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

import pytest


SCRIPT = (
    Path(__file__).parents[1]
    / "results/paper-replication-20261008/collect_kvlingo_seed44.py"
)
SPEC = spec_from_file_location("collect_kvlingo_seed44", SCRIPT)
assert SPEC and SPEC.loader
COLLECT = module_from_spec(SPEC)
SPEC.loader.exec_module(COLLECT)


def complete_state() -> dict:
    return {
        "job_exit": {"exit_code": 0},
        "launch_error": None,
        "pipeline": {
            "complete": True,
            "spec_sha256": COLLECT.SOURCE_SPEC_SHA256,
            "phases": [
                {"name": "seed44-training", "exit_code": 0, "missing_outputs": []},
                {"name": "seed44-arc", "exit_code": 0, "missing_outputs": []},
            ],
        },
    }


def test_source_terminal_state_is_fail_closed() -> None:
    assert COLLECT.source_terminal_state(
        {"job_exit": None, "pipeline": None, "launch_error": None}
    ) == "waiting"
    assert COLLECT.source_terminal_state(complete_state()) == "ready"

    failed = complete_state()
    failed["pipeline"]["phases"][1]["exit_code"] = 2
    with pytest.raises(RuntimeError, match="phase failed"):
        COLLECT.source_terminal_state(failed)

    inconsistent = complete_state()
    inconsistent["pipeline"]["complete"] = False
    with pytest.raises(RuntimeError, match="without a complete pipeline"):
        COLLECT.source_terminal_state(inconsistent)

    with pytest.raises(RuntimeError, match="admission/launch failed"):
        COLLECT.source_terminal_state(
            {"job_exit": None, "pipeline": None, "launch_error": {"error": "busy"}}
        )


def test_tree_manifest_hashes_regular_files_and_rejects_symlinks(tmp_path: Path) -> None:
    root = tmp_path / "tree"
    root.mkdir()
    (root / "a.json").write_text(json.dumps({"ok": True}) + "\n")
    manifest = COLLECT.tree_manifest(root)
    assert set(manifest) == {"a.json"}
    assert manifest["a.json"]["bytes"] == (root / "a.json").stat().st_size

    (root / "link").symlink_to(root / "a.json")
    with pytest.raises(RuntimeError, match="non-regular"):
        COLLECT.tree_manifest(root)


def test_scp_from_uses_recursion_only_when_requested(tmp_path: Path) -> None:
    collector = COLLECT.Collector()
    commands = []
    collector.run = lambda command, **_kwargs: commands.append(command) or ""

    collector.scp_from(COLLECT.SOURCE_RUN, tmp_path / "run", recursive=True)
    collector.scp_from(f"{COLLECT.SOURCE_JOB}/exit.json", tmp_path / "exit.json")

    assert "-r" in commands[0]
    assert "-r" not in commands[1]
