"""Offline admission, provenance and target-only diagnostic worker tests."""

import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import bindings as B  # noqa: E402
import worker as W  # noqa: E402
import launch_diagnostic as L  # noqa: E402
import launch_transfer_lily as BASE  # noqa: E402


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def fixture_inputs(tmp_path):
    rows = []
    for i in range(7):
        rows.append(
            dict(
                id=f"longbench-v2:dev:case{i}",
                split="dev",
                budget=16384,
                task="longbench-v2",
                prefix="abc",
                suffix="question",
            )
        )
    write(tmp_path / "natural-data-v001/dev.json", rows)
    design = dict(
        cases=[
            dict(
                id=r["id"],
                case_hash=B.digest(r),
                budget=16384,
                forced_history=[4, 5] if i else [],
            )
            for i, r in enumerate(rows)
        ]
    )
    protocol = SimpleNamespace(prefix=lambda x: [1] + x, suffix=lambda x: x + [2])
    tokenizer = SimpleNamespace(encode=lambda text, **kwargs: [ord(c) for c in text])

    def encode(tok, text):
        return tok.encode(text), [(i, i + 1) for i in range(len(text))]

    return design, tokenizer, protocol, encode


def test_exact_seven_inputs_and_common_histories(tmp_path):
    design, tokenizer, protocol, encode = fixture_inputs(tmp_path)
    result = W.select_inputs(tmp_path, design, tokenizer, protocol, None, encode)
    assert len(result) == 7
    assert result[0]["forced_history"] == [] and result[-1]["forced_history"] == [4, 5]
    assert result[0]["prefix"] == [1, 97, 98, 99]
    assert result[0]["suffix"] == [ord(c) for c in "\n\nquestion"] + [2]
    assert "Give only" not in "".join(chr(c) for c in result[0]["suffix"])
    design["cases"][0]["case_hash"] = "0" * 64
    with pytest.raises(RuntimeError, match="frozen design"):
        W.select_inputs(tmp_path, design, tokenizer, protocol, None, encode)


def test_malformed_histories_and_duplicate_cases_refused(tmp_path):
    design, tokenizer, protocol, encode = fixture_inputs(tmp_path)
    design["cases"][0]["forced_history"] = [True]
    with pytest.raises(RuntimeError, match="token stream"):
        W.select_inputs(tmp_path, design, tokenizer, protocol, None, encode)
    design["cases"][0]["forced_history"] = []
    design["cases"][-1] = design["cases"][0]
    with pytest.raises(RuntimeError, match="distinct"):
        W.select_inputs(tmp_path, design, tokenizer, protocol, None, encode)


def test_save_full_float32_vectors_and_no_overwrite(tmp_path):
    vectors = [torch.arange(130001, dtype=torch.float32), torch.ones(130001)]
    path = tmp_path / "A.pt"
    receipt = W.save_vectors(path, vectors, torch)
    restored = torch.load(path, weights_only=True)
    assert receipt["vocabulary_sizes"] == [130001, 130001]
    assert all(torch.equal(a, b) for a, b in zip(vectors, restored))
    with pytest.raises(FileExistsError):
        W.save_vectors(path, vectors, torch)
    with pytest.raises(RuntimeError):
        W.save_vectors(
            tmp_path / "bad.pt", [torch.ones(4, dtype=torch.bfloat16)], torch
        )


def generated(config=None):
    config = config or dict(bindings_sha256="1" * 64, completion_audit_sha256="2" * 64)
    admission, supervisor = L.sources(
        BASE, config, "native-reconstruction-v001-lily-test"
    )
    namespace = {}
    exec(admission.rsplit("\nprint(json.dumps(admit(", 1)[0], namespace)
    return namespace, supervisor


def test_generated_launcher_preserves_locks_and_source_binding():
    namespace, supervisor = generated()
    assert namespace["FILES"] == B.SOURCE_FILES and namespace["ARCHIVE_SHA"] is None
    assert "cwd=root / 'native-reconstruction-diagnostic-v001'" in supervisor
    command = namespace["worker_command"](
        Path(BASE.ROOT), Path(BASE.ROOT) / "runs/test"
    )
    assert command[2].endswith("/native-reconstruction-diagnostic-v001/worker.py")
    assert command[3] == "run"
    assert "--admission" in command and "--bindings-sha256" in command
    assert namespace["UUIDS"] == BASE.UUIDS


def test_admission_passes_all_lock_fds_and_closes_only_parent_copies(
    tmp_path, monkeypatch
):
    namespace, supervisor = generated()
    namespace["verify_deployment"] = lambda root: None
    requested = []

    def acquire(paths):
        requested.extend(str(p) for p in paths)
        return [
            os.open(tmp_path / f"lock-{i}", os.O_CREAT | os.O_RDWR, 0o600)
            for i in range(4)
        ]

    namespace["acquire_locks"] = acquire
    namespace["verify_empty_gpus"] = lambda: dict(
        gpus=dict(enumerate(BASE.UUIDS)), compute_processes=[]
    )
    observed = []
    monkeypatch.setattr(
        namespace["subprocess"],
        "Popen",
        lambda *a, **kw: observed.append((a, kw)) or SimpleNamespace(pid=12345),
    )
    receipt = namespace["admit"](
        tmp_path, "native-reconstruction-v001-lily-test", supervisor
    )
    assert len(requested) == 4 and requested[-2:] == [
        "/tmp/onetriangle-gpu-0.lock",
        "/tmp/onetriangle-gpu-1.lock",
    ]
    assert receipt["lock_fds"] == list(observed[0][1]["pass_fds"])
    assert observed[0][1]["start_new_session"] is True
    for fd in receipt["lock_fds"]:
        with pytest.raises(OSError):
            os.fstat(fd)
    assert receipt["stage"] == "supervisor-started"


def test_busy_gpu_admission_preserves_failed_attempt(tmp_path):
    namespace, supervisor = generated()
    namespace["verify_deployment"] = lambda root: None
    namespace["acquire_locks"] = lambda paths: []

    def busy():
        raise RuntimeError("GPU compute processes present")

    namespace["verify_empty_gpus"] = busy
    with pytest.raises(RuntimeError, match="processes"):
        namespace["admit"](tmp_path, "native-reconstruction-v001-lily-test", supervisor)
    saved = json.loads(
        (
            tmp_path / "runs/native-reconstruction-v001-lily-test/launch-receipt.json"
        ).read_text()
    )
    assert saved["stage"] == "admission-failed" and saved["supervisor_pid"] is None
    with pytest.raises(FileExistsError):
        namespace["admit"](tmp_path, "native-reconstruction-v001-lily-test", supervisor)


def test_held_nonblocking_lock_is_not_stolen(tmp_path):
    import fcntl

    path = tmp_path / "lock"
    path.touch()
    with path.open("r+") as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            BASE.acquire_locks([path])


def test_changed_helper_shape_is_refused():
    with pytest.raises(RuntimeError, match="shape changed"):
        L.replace_once("abc", "missing", "x")


def paired_fixture(tmp_path):
    audit = dict(
        passed=True,
        development_only=True,
        final_outcomes_seen=False,
        source_files=B.SOURCE_FILES,
        arms={},
    )
    for arm in ("uniform", "fact-mixed"):
        t = "train-v007-lily-" + arm + "-test"
        e = "evaluate-v007-lily-" + arm + "-test"
        td = tmp_path / "runs" / t
        ed = tmp_path / "runs" / e
        for d in (td, ed):
            write(d / "supervisor-status.json", dict(stage="completed", returncode=0))
            write(d / "result/status.json", dict(stage="complete"))
            write(
                d / "launch-receipt.json",
                dict(stage="supervisor-started", files=B.SOURCE_FILES),
            )
        endpoint = td / "result/step-00128.pt"
        endpoint.write_bytes(b"endpoint-" + arm.encode())
        target_sha = B.sha_file(endpoint)
        write(
            td / "result/manifest.json",
            dict(
                args=dict(
                    phase="train",
                    cache_supervision_policy=arm,
                    steps=128,
                    seed=20261016,
                    calibration_cases=188,
                    training_budgets=[16384, 32768],
                    training_index_policy="per-budget",
                )
            ),
        )
        write(
            ed / "result/manifest.json",
            dict(
                args=dict(
                    phase="evaluate",
                    split="dev",
                    cases=24,
                    evaluation_start_index=12,
                    budgets=[16384, 32768],
                    checkpoint=str(endpoint),
                ),
                loaded_checkpoint=dict(sha256=target_sha),
            ),
        )
        (td / "result/training.jsonl").write_text(
            "".join(
                json.dumps(
                    dict(
                        step=i + 1,
                        budget=(16384, 32768)[i % 2],
                        case_id=B.expected_case_id(
                            "train", (16384, 32768)[i % 2], 188 + i // 2
                        ),
                    )
                )
                + "\n"
                for i in range(128)
            )
        )
        (ed / "result/dev-rows.jsonl").write_text(
            "".join(
                json.dumps(
                    dict(
                        id=B.expected_case_id("dev", b, i + 12),
                        budget=b,
                        arms={
                            a: {}
                            for a in (
                                "native",
                                "split-native",
                                "mapped",
                                "zero",
                                "wrong-source",
                                "no-context",
                                "source",
                            )
                        },
                        **({"latency": {"recorded": True}} if i < 8 else {}),
                    )
                )
                + "\n"
                for b in (16384, 32768)
                for i in range(24)
            )
        )
        row = dict(
            training_attempt=t, evaluation_attempt=e, fixed_endpoint_sha256=target_sha
        )
        for phase, d in [("training", td), ("evaluation", ed)]:
            row[phase + "_manifest_sha256"] = B.sha_file(d / "result/manifest.json")
            row[phase + "_rows_sha256"] = B.sha_file(
                d
                / "result"
                / ("training.jsonl" if phase == "training" else "dev-rows.jsonl")
            )
        audit["arms"][arm] = row
    path = tmp_path / "paired-v007-completion-audit.json"
    write(path, audit)
    return path, audit


def test_both_training_and_fresh_evaluations_are_required(tmp_path):
    path, audit = paired_fixture(tmp_path)
    assert L.verify_priority_gate(tmp_path, path, B.sha_file(path)) == audit
    e = tmp_path / "runs" / audit["arms"]["fact-mixed"]["evaluation_attempt"]
    write(e / "supervisor-status.json", dict(stage="running", returncode=None))
    with pytest.raises(RuntimeError, match="not complete"):
        L.verify_priority_gate(tmp_path, path, B.sha_file(path))


def test_best_checkpoint_and_modified_completion_receipt_refused(tmp_path):
    path, audit = paired_fixture(tmp_path)
    expected = B.sha_file(path)
    write(path, dict(audit, passed=False))
    with pytest.raises(RuntimeError, match="changed"):
        L.verify_priority_gate(tmp_path, path, expected)
    write(path, audit)
    ed = tmp_path / "runs" / audit["arms"]["uniform"]["evaluation_attempt"]
    manifest = json.loads((ed / "result/manifest.json").read_text())
    manifest["args"]["checkpoint"] = "best.pt"
    write(ed / "result/manifest.json", manifest)
    audit["arms"]["uniform"]["evaluation_manifest_sha256"] = B.sha_file(
        ed / "result/manifest.json"
    )
    write(path, audit)
    with pytest.raises(RuntimeError, match="fixed step128"):
        L.verify_priority_gate(tmp_path, path, B.sha_file(path))


def test_duplicate_local_intent_prevents_any_ssh(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "__file__", str(tmp_path / "launch_diagnostic.py"))
    for name in B.CODE_FILES:
        (tmp_path / name).write_text("test")
    write(
        tmp_path / "cpu-bindings.json",
        dict(code_files=B.exact_files(tmp_path, B.CODE_FILES)),
    )
    write(tmp_path / "launch-intent.json", dict(status="uncertain"))
    monkeypatch.setattr(
        L.subprocess, "run", lambda *a, **kw: pytest.fail("SSH must not run")
    )
    with pytest.raises(FileExistsError):
        L.main(
            [
                "--bindings-sha256",
                B.sha_file(tmp_path / "cpu-bindings.json"),
                "--completion-audit-sha256",
                "2" * 64,
            ]
        )


def test_bound_runtime_model_and_assets_cannot_be_substituted(tmp_path, monkeypatch):
    receipt = dict(
        version=B.VERSION,
        source_version="src-v007",
        target=B.TARGET,
        source_files=B.SOURCE_FILES,
        design_sha256=B.DESIGN_SHA,
        natural_input_sha256=B.NATURAL_SHA,
        cpu_preflight_passed=True,
        weights_loaded=False,
        gpu_work_performed=False,
        code_files={"worker.py": "x"},
        model_files={"model": "x"},
        runtime={"version": "x"},
    )
    path = tmp_path / "cpu-bindings.json"
    write(path, receipt)
    monkeypatch.setattr(B, "verify_static", lambda *a: None)
    monkeypatch.setattr(B, "exact_files", lambda *a: receipt["code_files"])
    monkeypatch.setattr(B, "model_fingerprint", lambda *a: {"model": "wrong"})
    with pytest.raises(RuntimeError, match="model bytes"):
        B.verify_bindings(tmp_path, tmp_path, path, B.sha_file(path))
    monkeypatch.setattr(B, "model_fingerprint", lambda *a: receipt["model_files"])
    monkeypatch.setattr(B, "runtime_fingerprint", lambda: {"version": "wrong"})
    with pytest.raises(RuntimeError, match="runtime bytes"):
        B.verify_bindings(tmp_path, tmp_path, path, B.sha_file(path))


def test_worker_failure_receipt_survives_without_cuda(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises(RuntimeError, match="visible GPUs"):
        W.run(
            tmp_path,
            tmp_path,
            tmp_path / "receipt",
            "a" * 64,
            tmp_path / "result",
            tmp_path / "admission",
        )
    status = json.loads((tmp_path / "result/status.json").read_text())
    assert status["stage"] == "failed" and not status["scientific_success"]


def test_preflight_does_not_accept_visible_cuda(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    with pytest.raises(RuntimeError, match="empty"):
        W.preflight(tmp_path, tmp_path, tmp_path / "receipt")


def mock_worker_runtime(tmp_path, monkeypatch, fail_leg=None):
    inputs = [
        dict(
            id=f"case{i}",
            case_hash="c" * 64,
            budget=16384,
            prefix=[1, 2],
            suffix=[3],
            forced_history=[4],
            input_sha256="d" * 64,
        )
        for i in range(7)
    ]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    write(tmp_path / "design.json", dict(cases=[]))
    output = tmp_path / "attempt/result"
    admission = tmp_path / "admission.json"
    write(
        admission,
        dict(
            stage="admitted",
            bindings_sha256="b" * 64,
            attempt="attempt",
            gpu_admission=dict(compute_processes=[]),
        ),
    )
    monkeypatch.setattr(W, "verify_inherited_locks", lambda *a: None)
    monkeypatch.setattr(
        B, "verify_bindings", lambda *a: dict(inputs=inputs, runtime={})
    )
    monkeypatch.setattr(
        W,
        "load_components",
        lambda *a: (None, SimpleNamespace(front=[1], back=[2]), None, None),
    )
    monkeypatch.setattr(W, "select_inputs", lambda *a: inputs)
    monkeypatch.setattr(W, "runtime_model_sha", lambda: B.RUNTIME_MODEL_SHA)
    monkeypatch.setattr(
        W, "frozen_evidence", lambda lm: dict(training=False, trainable_parameters=0)
    )
    import transformers

    monkeypatch.setattr(
        transformers.AutoModelForImageTextToText,
        "from_pretrained",
        lambda *a, **kw: SimpleNamespace(config=SimpleNamespace(to_dict=lambda: {})),
    )

    class LM:
        def __init__(self, model):
            self.wrapper = model

        def forward(self, ids, cache=None, **kwargs):
            return None, None

        def capture(self, ids):
            return {}

    monkeypatch.setitem(sys.modules, "modeling", SimpleNamespace(FrozenLM=LM))
    for name, value in [
        ("device_count", 2),
        ("max_memory_allocated", 123),
        ("max_memory_reserved", 456),
    ]:
        monkeypatch.setattr(torch.cuda, name, lambda *a, v=value: v)
    for name in ("reset_peak_memory_stats", "synchronize"):
        monkeypatch.setattr(torch.cuda, name, lambda *a: None)
    calls = []

    def trajectory(lm, first, cache, history):
        index = len(calls)
        calls.append(index)
        if fail_leg == index:
            raise RuntimeError("injected trajectory failure")
        return [torch.arange(9, dtype=torch.float32) for _ in range(len(history) + 1)]

    diag = SimpleNamespace(
        forced_trajectory=trajectory,
        tensor_difference=lambda a, b: dict(equal=torch.equal(a, b)),
    )

    def compare(lm, prefix, suffix, history):
        lm.forward(prefix + suffix)
        vectors = {
            leg: diag.forced_trajectory(lm, None, None, history) for leg in "ABCD"
        }
        return dict(
            forced_history=history, cache_comparisons=dict(B_C={"all_equal": True})
        ), vectors

    diag.run_comparison = compare
    monkeypatch.setitem(sys.modules, "diagnostic", diag)
    return output, admission, diag, trajectory


def test_worker_writes_all_four_legs_seven_cases_twice(tmp_path, monkeypatch):
    output, admission, diag, trajectory = mock_worker_runtime(tmp_path, monkeypatch)
    W.run(tmp_path, tmp_path, tmp_path / "bindings", "b" * 64, output, admission)
    status = json.loads((output / "status.json").read_text())
    assert (
        status["stage"] == "complete"
        and status["completed_comparisons"] == 14
        and status["completed_legs"] == 56
    )
    assert len(list(output.glob("case-*/?-logits.pt"))) == 56
    assert len(json.loads((output / "completed-comparisons.json").read_text())) == 14
    repeated = json.loads((output / "case-00-repeat-1/metrics.json").read_text())
    assert set(repeated["repeat_comparisons"]) == set("ABCD")
    assert repeated["peak_allocated_bytes"] == 123
    assert len((output / "forward-events.jsonl").read_text().splitlines()) == 14
    assert diag.forced_trajectory is trajectory


def test_worker_preserves_completed_legs_if_later_leg_crashes(tmp_path, monkeypatch):
    output, admission, diag, trajectory = mock_worker_runtime(
        tmp_path, monkeypatch, fail_leg=2
    )
    with pytest.raises(RuntimeError, match="injected trajectory"):
        W.run(tmp_path, tmp_path, tmp_path / "bindings", "b" * 64, output, admission)
    assert json.loads((output / "status.json").read_text())["stage"] == "failed"
    assert set(
        json.loads((output / "case-00-repeat-0/vector-receipts.json").read_text())
    ) == {"A", "B"}
    assert (output / "case-00-repeat-0/A-logits.pt").is_file()
    assert diag.forced_trajectory is trajectory


def test_modified_shared_admission_helper_is_refused(monkeypatch):
    monkeypatch.setattr(L, "BASE_LAUNCHER_SHA", "0" * 64)
    with pytest.raises(RuntimeError, match="shared admission helper changed"):
        generated()


@pytest.mark.parametrize(
    "change", ["remove_required", "add_outside_subset", "missing_control"]
)
def test_timing_subset_and_controls_follow_immutable_v007_panel(tmp_path, change):
    path, audit = paired_fixture(tmp_path)
    row = audit["arms"]["uniform"]
    rows_path = tmp_path / "runs" / row["evaluation_attempt"] / "result/dev-rows.jsonl"
    rows = [json.loads(line) for line in rows_path.read_text().splitlines()]
    assert len([r for r in rows if "latency" in r]) == 16
    assert L.verify_priority_gate(tmp_path, path, B.sha_file(path)) == audit
    if change == "remove_required":
        rows[0].pop("latency")
    elif change == "add_outside_subset":
        rows[8]["latency"] = {"recorded": True}
    else:
        rows[8]["arms"].pop("source")
    rows_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    row["evaluation_rows_sha256"] = B.sha_file(rows_path)
    write(path, audit)
    with pytest.raises(RuntimeError, match="controls|timings"):
        L.verify_priority_gate(tmp_path, path, B.sha_file(path))


@pytest.mark.parametrize(
    "entries",
    [
        [
            "pkg/__init__.py",
            "pkg/lib/libcuda.so",
            "pkg/lib/libcuda.so.12",
            "pkg/lib/libcudnn.so.9",
            "pkg/README.txt",
        ],
        ["pkg/lib/libcudnn.so.9", "pkg/lib/libcuda.so.12.4"],
    ],
)
def test_runtime_fingerprint_hashes_versioned_libraries_in_mixed_and_native_only_packages(
    tmp_path, monkeypatch, entries
):
    for index, entry in enumerate(entries):
        path = tmp_path / entry
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"binary-{index}".encode())
    distribution = SimpleNamespace(
        metadata={"Name": "nvidia-test"},
        version="1.2.3",
        files=entries,
        locate_file=lambda entry: tmp_path / entry,
    )
    monkeypatch.setattr(B, "PACKAGES", ("nvidia-test",))
    monkeypatch.setattr(B.importlib.metadata, "distributions", lambda: [distribution])
    monkeypatch.setattr(B.importlib.metadata, "distribution", lambda name: distribution)
    fingerprint = B.runtime_fingerprint()
    expected = {e: B.sha_file(tmp_path / e) for e in entries if not e.endswith(".txt")}
    assert fingerprint["executable_files"]["nvidia-test"] == expected
    versioned = next(e for e in entries if ".so." in e)
    (tmp_path / versioned).write_bytes(b"changed versioned CUDA library")
    assert B.runtime_fingerprint() != fingerprint
