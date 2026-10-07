"""CPU-only safety tests for the single-stage controller."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


_PATH = Path(__file__).with_name("run_stage.py")
_SPEC = importlib.util.spec_from_file_location("qwen_ministral_run_stage", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
import sys
sys.modules[_SPEC.name] = _MODULE
_SPEC.loader.exec_module(_MODULE)


def _root(tmp_path: Path) -> tuple[Path, Path, Path]:
    root = tmp_path / "campaign"
    source = root / "src-v004"
    source.mkdir(parents=True)
    (root / "runtime/bin").mkdir(parents=True)
    (root / "runtime/bin/python").write_text("python")
    (root / "bootstrap.json").write_text(json.dumps({"status": "complete"}))
    experiment = source / "experiment.py"
    experiment.write_text("print('stage')\n")
    digest = hashlib.sha256(experiment.read_bytes()).hexdigest()
    (source / "deployment.json").write_text(
        json.dumps({"version": "src-v004", "files": {"experiment.py": digest}})
    )
    checkpoint = root / "checkpoints/model.pt"
    checkpoint.parent.mkdir()
    checkpoint.write_text("checkpoint")
    return root, source, checkpoint


def _gpu_output(busy: str = "", protected_busy: bool = False):
    gpu_rows = "\n".join(f"{index}, GPU-{index}" for index in range(8))
    process_rows = []
    if busy:
        process_rows.append(f"GPU-{busy}, 991, python")
    if protected_busy:
        process_rows.append("GPU-4, 1234, protected-job")

    def output(command, text=True):
        assert text is True
        return gpu_rows if "--query-gpu=index,uuid" in command else "\n".join(process_rows)

    return output


class FakeChild:
    def __init__(self, returncode: int = 0, interrupt: bool = False):
        self.pid = 4321
        self.returncode = None
        self.final_returncode = returncode
        self.interrupt = interrupt
        self.terminated = False

    def wait(self):
        if self.interrupt:
            self.interrupt = False
            raise KeyboardInterrupt()
        self.returncode = self.final_returncode
        return self.returncode

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = -15


def _config(root: Path, checkpoint: Path, **updates):
    values = dict(
        root=root,
        source_version="src-v004",
        attempt_name="train-residual-001",
        phase="train",
        devices="0,1",
        checkpoint=checkpoint,
        mode="residual",
        steps=12,
        learning_rate=2e-4,
        split="dev",
        count=8,
        budgets=(16_384,),
        seed=7,
    )
    values.update(updates)
    return _MODULE.StageConfig(**values)


def test_success_records_command_pid_returncode_and_protects_other_gpus(tmp_path: Path) -> None:
    root, source, checkpoint = _root(tmp_path)
    shared = tmp_path / "shared.lock"
    shared.touch()
    child = FakeChild()
    calls = []

    def popen(command, **kwargs):
        calls.append((command, kwargs))
        return child

    receipt = _MODULE.run_stage(
        _config(root, checkpoint),
        shared_lock=shared,
        popen_factory=popen,
        check_output=_gpu_output(protected_busy=True),
    )

    assert receipt["stage"] == "complete"
    assert receipt["child_pid"] == 4321
    assert receipt["returncode"] == 0
    assert receipt["protected_devices"] == [4, 5, 6, 7]
    command, kwargs = calls[0]
    assert command[:3] == [str(root / "runtime/bin/python"), "-u", str(source / "experiment.py")]
    assert "--learning-rate" in command and "0.0002" in command
    assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "0,1"
    attempt = root / "runs/stages/train-residual-001"
    assert (attempt / "stage.log").exists()
    assert not (attempt / ".stage.log.tmp").exists()


def test_foreign_process_on_selected_pair_blocks_launch_but_gpu4_does_not(tmp_path: Path) -> None:
    root, _, checkpoint = _root(tmp_path)
    shared = tmp_path / "shared.lock"
    shared.touch()
    launched = False

    def popen(*args, **kwargs):
        nonlocal launched
        launched = True
        return FakeChild()

    with pytest.raises(_MODULE.StageFailure, match="foreign compute"):
        _MODULE.run_stage(
            _config(root, checkpoint),
            shared_lock=shared,
            popen_factory=popen,
            check_output=_gpu_output(busy="1", protected_busy=True),
        )
    assert launched is False


def test_duplicate_attempt_and_mutated_source_are_rejected(tmp_path: Path) -> None:
    root, source, checkpoint = _root(tmp_path)
    (root / "runs/stages/train-residual-001").mkdir(parents=True)
    with pytest.raises(_MODULE.StageFailure, match="already exists"):
        _MODULE.run_stage(_config(root, checkpoint), shared_lock=tmp_path / "missing")

    (source / "experiment.py").write_text("mutated\n")
    with pytest.raises(_MODULE.StageFailure, match="immutable source"):
        _MODULE.validate_config(
            _config(root, checkpoint, attempt_name="different-attempt")
        )


def test_paths_devices_and_phase_requirements_are_strict(tmp_path: Path) -> None:
    root, _, checkpoint = _root(tmp_path)
    outside = tmp_path / "outside.pt"
    outside.write_text("x")
    with pytest.raises(_MODULE.StageFailure, match="inside dedicated root"):
        _MODULE.validate_config(_config(root, outside))
    with pytest.raises(_MODULE.StageFailure, match="devices"):
        _MODULE.validate_config(_config(root, checkpoint, devices="4,5"))
    with pytest.raises(_MODULE.StageFailure, match="natural-bundle"):
        _MODULE.validate_config(
            _config(root, checkpoint, phase="evaluate-natural", natural_bundle=None)
        )


def test_cli_maps_all_single_stage_controls(tmp_path: Path) -> None:
    root, _, checkpoint = _root(tmp_path)
    bundle = root / "natural-data-v001"
    bundle.mkdir()
    config = _MODULE.parse_args(
        [
            "--root", str(root),
            "--source-version", "src-v004",
            "--unique-attempt-name", "natural-dev-001",
            "--phase", "evaluate-natural",
            "--devices", "2,3",
            "--checkpoint", str(checkpoint),
            "--mode", "joint",
            "--natural-bundle", str(bundle),
            "--steps", "32",
            "--lr", "0.00003",
            "--split", "dev",
            "--count", "64",
            "--budgets", "16384", "32768",
            "--seed", "99",
        ]
    )
    assert config.devices == "2,3"
    assert config.phase == "evaluate-natural"
    assert config.learning_rate == 3e-5
    assert config.budgets == (16_384, 32_768)
    assert config.training_budgets is None
    assert config.training_index_policy is None


def test_training_budgets_are_forwarded_independently_of_evaluation_budgets(
    tmp_path: Path,
) -> None:
    root, source, checkpoint = _root(tmp_path)
    config = _config(
        root,
        checkpoint,
        budgets=(2_048, 16_384, 32_768),
        training_budgets=(16_384, 32_768),
        training_index_policy="per-budget",
    )
    _, _, attempt = _MODULE.validate_config(config)
    command = _MODULE.build_command(config, root, source, attempt)

    budgets_at = command.index("--budgets")
    training_at = command.index("--training-budgets")
    policy_at = command.index("--training-index-policy")
    assert command[budgets_at + 1 : budgets_at + 4] == ["2048", "16384", "32768"]
    assert command[training_at + 1 : policy_at] == ["16384", "32768"]
    assert command[policy_at + 1 :] == ["per-budget"]


@pytest.mark.parametrize("values", [(), (16_384, 0), (-1,)])
def test_invalid_training_budget_cycles_are_rejected(
    tmp_path: Path, values: tuple[int, ...]
) -> None:
    root, _, checkpoint = _root(tmp_path)
    with pytest.raises(_MODULE.StageFailure, match="training-budgets"):
        _MODULE.validate_config(_config(root, checkpoint, training_budgets=values))


def test_training_budgets_are_rejected_for_evaluation_stage(tmp_path: Path) -> None:
    root, _, checkpoint = _root(tmp_path)
    with pytest.raises(_MODULE.StageFailure, match="only for the train"):
        _MODULE.validate_config(
            _config(
                root,
                checkpoint,
                phase="evaluate",
                training_budgets=(16_384, 32_768),
            )
        )


@pytest.mark.parametrize("policy", ["round-robin", "", "PER-BUDGET"])
def test_invalid_training_index_policies_are_rejected(
    tmp_path: Path, policy: str
) -> None:
    root, _, checkpoint = _root(tmp_path)
    with pytest.raises(_MODULE.StageFailure, match="training-index-policy"):
        _MODULE.validate_config(
            _config(root, checkpoint, training_index_policy=policy)
        )


def test_training_index_policy_is_rejected_for_evaluation_stage(tmp_path: Path) -> None:
    root, _, checkpoint = _root(tmp_path)
    with pytest.raises(_MODULE.StageFailure, match="only for the train"):
        _MODULE.validate_config(
            _config(
                root,
                checkpoint,
                phase="evaluate",
                training_index_policy="per-budget",
            )
        )


def test_child_failure_is_preserved_and_propagated(tmp_path: Path) -> None:
    root, _, checkpoint = _root(tmp_path)
    shared = tmp_path / "shared.lock"
    shared.touch()
    with pytest.raises(_MODULE.StageFailure, match="exit code 9"):
        _MODULE.run_stage(
            _config(root, checkpoint),
            shared_lock=shared,
            popen_factory=lambda *args, **kwargs: FakeChild(returncode=9),
            check_output=_gpu_output(),
        )
    status = json.loads(
        (root / "runs/stages/train-residual-001/status.json").read_text()
    )
    assert status["stage"] == "failed"
    assert status["returncode"] == 9


def test_interrupt_terminates_only_the_owned_child(tmp_path: Path) -> None:
    root, _, checkpoint = _root(tmp_path)
    shared = tmp_path / "shared.lock"
    shared.touch()
    child = FakeChild(interrupt=True)
    with pytest.raises(KeyboardInterrupt):
        _MODULE.run_stage(
            _config(root, checkpoint),
            shared_lock=shared,
            popen_factory=lambda *args, **kwargs: child,
            check_output=_gpu_output(),
        )
    assert child.terminated is True
    status = json.loads(
        (root / "runs/stages/train-residual-001/status.json").read_text()
    )
    assert status["stage"] == "interrupted"
    assert status["child_pid"] == child.pid
