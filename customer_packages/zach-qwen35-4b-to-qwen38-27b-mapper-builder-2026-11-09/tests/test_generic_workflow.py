from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest

from mapper_builder import generic_workflow as workflow
from mapper_builder.generic_workflow import (
    INITIALIZER_DIGEST,
    INITIALIZER_FORMAT,
    finalize_output,
    inspect_initializer,
    prepare,
    verify_plan,
)
from test_core import checkpoint


def initializer(path: Path, *, format: str = INITIALIZER_FORMAT, digest: str = INITIALIZER_DIGEST) -> Path:
    artifact = {"source": {}, "receiver": {}, "n_target_layers": 1, "layers": [], "meta": {}}
    metadata = {"format": format, "digest": digest, "artifact_json": json.dumps(artifact)}
    header = json.dumps({
        "__metadata__": metadata,
        "placeholder": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
    }, separators=(",", ":")).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\0\0\0\0")
    return path


def engine(tmp_path: Path) -> Path:
    root = tmp_path / "engine"
    (root / "kvt" / "maps").mkdir(parents=True)
    (root / "kvt" / "pipeline").mkdir(parents=True)
    (root / "kvt" / "fit.py").write_text("# generic engine\n")
    (root / "kvt" / "maps" / "artifact.py").write_text("FORMAT = 'kvt-slotmap-v1'\n")
    (root / "kvt" / "pipeline" / "dag.py").write_text(
        "from __future__ import annotations\n\n"
        "def fit(self, pair, name):\n"
        "        if s1 is not None and s1.stats == \"moments\":\n"
        "            deps.append(self.stats(pair, self.moments_map(pair, name, s1.target_cov), s1.target_cov))\n"
        "            self.check_moments_device(pair, m, src, tgt, where)\n"
    )
    model = root / "configs" / "models" / "qwen3.8-27b.toml"
    model.parent.mkdir(parents=True)
    model.write_text('hf_id = "Qwen/Qwen3.8-27B"\ntokenizer_id = "Qwen/Qwen3.8-27B"\n')
    (model.parent / "qwen3.5-4b.toml").write_text('hf_id = "Qwen/Qwen3.5-4B"\nhf_cache = "shm"\n')
    methods = root / "configs" / "methods"
    methods.mkdir(parents=True)
    (methods / "_tasks.toml").write_text(
        "[deveval]\nbench = \"deveval_source\"\ndocs_train = 73\ndocs_select = 9\n"
        "items_train = 195\nitems_heldout = 26\ntrace_tokens = 1024\n"
        "[marker]\nbench = \"marker_routing\"\ndocs_train = 64\ndocs_select = 32\n"
        "items_train = 64\nitems_heldout = 32\ntrace_tokens = 8\n"
    )
    (methods / "kvlingo-task.toml").write_text(
        "[stage2.optim]\nsteps = 160\nwarmup_steps = 8\n"
    )
    (root / "configs" / "recipes.toml").write_text(
        '[maps."task_{task}"]\npreset = "kvlingo-task"\ntasks = ["deveval"]\n'
    )
    workflow.ENGINE_SHA256.clear()
    workflow.ENGINE_SHA256.update({
        relative: workflow._sha256(root / relative)
        for relative in ("kvt/fit.py", "kvt/maps/artifact.py", "kvt/pipeline/dag.py")
    })
    return root


def task_json(path: Path) -> Path:
    path.write_text(json.dumps({
        "docs": [
            {"doc_id": "train-1", "context": "private calibration context", "split": "train"},
            {"doc_id": "val-1", "context": "held-out context", "split": "val"},
        ],
        "train": [{"id": "item-1", "doc_id": "train-1", "question": "Train?", "answer": "A"}],
        "val": [{"id": "item-2", "doc_id": "val-1", "question": "Validate?", "answer": "B"}],
    }))
    return path


def namespace(tmp_path: Path) -> argparse.Namespace:
    target = checkpoint(tmp_path)
    return argparse.Namespace(
        engine_root=engine(tmp_path), target_checkpoint=target,
        initializer=initializer(tmp_path / "slotmap.safetensors"),
        task_json=task_json(tmp_path / "frozen-task.json"), task_name="deveval",
        output_dir=tmp_path / "out", hot_root=None, durable_root=None,
        offline=True, execute=False, plan_gpus="2x80",
        steps=20, trace_tokens=16, effective_batch=4,
    )


def test_accepts_real_generic_initializer_metadata(tmp_path):
    result = inspect_initializer(initializer(tmp_path / "map.safetensors"))
    assert result == {"format": INITIALIZER_FORMAT, "digest": INITIALIZER_DIGEST}


def test_rejects_legacy_initializer_format(tmp_path):
    path = initializer(tmp_path / "legacy.safetensors", format="qwen35-hybrid-v1")
    with pytest.raises(ValueError, match="legacy qwen35-hybrid-v1"):
        inspect_initializer(path)


def test_rejects_wrong_generic_digest(tmp_path):
    path = initializer(tmp_path / "wrong.safetensors", digest="0" * 16)
    with pytest.raises(ValueError, match="required"):
        inspect_initializer(path)


def test_prepare_materialized_target_task_and_stage1_override(tmp_path):
    ns = namespace(tmp_path)
    prepared = prepare(ns, environ={"PATH": "/usr/bin"})
    assert prepared.installed_task_json.read_bytes() == ns.task_json.read_bytes()
    assert prepared.installed_task_json.name == "deveval_source-v1.json"
    assert prepared.env["KVT_STAGE1_MAP_OVERRIDE"] == str(ns.initializer.resolve())
    assert prepared.env["KVT_STAGE1_MAP_OVERRIDE_DIGEST"] == INITIALIZER_DIGEST
    assert prepared.command[-2:] == ("--only", "fit")
    assert 'maps = ["task_deveval"]' in prepared.pipeline.read_text()
    assert 'evals = ["deveval@on"]' in prepared.pipeline.read_text()
    model = (prepared.configs / "models" / "qwen3.8-27b.toml").read_text()
    assert str(ns.target_checkpoint.resolve()) in model
    patched_dag = (prepared.engine_root / "kvt" / "pipeline" / "dag.py").read_text()
    assert 'and not stage1_override' in patched_dag
    assert 'stage1_override = os.environ.get("KVT_STAGE1_MAP_OVERRIDE")' in patched_dag
    assert "private calibration context" not in prepared.pipeline.read_text()
    task_recipe = (prepared.configs / "methods" / "_tasks.toml").read_text()
    assert 'bench = "deveval_source"' in task_recipe
    assert "docs_train = 1" in task_recipe
    assert "items_heldout = 1" in task_recipe
    assert "trace_tokens = 16" in task_recipe
    optimizer = (prepared.configs / "methods" / "kvlingo-task.toml").read_text()
    assert "steps = 20" in optimizer
    assert "warmup_steps = 1" in optimizer
    assert "eff_batch = 4" in optimizer


def test_generated_plan_has_fit_and_no_stats(tmp_path):
    prepared = prepare(namespace(tmp_path), environ={})
    calls = []

    def runner(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(
            returncode=0,
            stdout="fit-qwen3.5-4b__qwen3.8-27b/task_deveval\npaid OpenRouter steps: 0 (0 rows)\n",
        )

    output = verify_plan(prepared, gpus="2x80", runner=runner)
    assert "fit-" in output
    assert "--plan" in calls[0][0]
    only = calls[0][0].index("--only")
    assert calls[0][0][only:only + 2] == ("--only", "fit")
    assert calls[0][1]["env"]["KVT_STAGE1_MAP_OVERRIDE_DIGEST"] == INITIALIZER_DIGEST


def test_generated_plan_rejects_stats_dependency(tmp_path):
    prepared = prepare(namespace(tmp_path), environ={})

    def runner(command, **kwargs):
        return SimpleNamespace(returncode=0, stdout="stats-qwen/stage1\nfit-qwen/task\n")

    with pytest.raises(RuntimeError, match="stage-1 stats"):
        verify_plan(prepared, gpus="2x80", runner=runner)


def test_generated_plan_rejects_paid_api_steps(tmp_path):
    prepared = prepare(namespace(tmp_path), environ={})

    def runner(command, **kwargs):
        return SimpleNamespace(
            returncode=0,
            stdout="fit-qwen/task\npaid OpenRouter steps: 1 (10 rows)\n",
        )

    with pytest.raises(RuntimeError, match="paid API"):
        verify_plan(prepared, gpus="2x80", runner=runner)


def test_prepare_rejects_unsupported_task_name(tmp_path):
    ns = namespace(tmp_path)
    ns.task_name = "customer-secret"
    with pytest.raises(ValueError, match="task-name"):
        prepare(ns, environ={})


def test_marker_recipe_rejects_non_binary_answer(tmp_path):
    ns = namespace(tmp_path)
    ns.task_name = "marker"
    data = json.loads(ns.task_json.read_text())
    data["val"][0]["answer"] = "C"
    ns.task_json.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="exactly 'A' or 'B'"):
        prepare(ns, environ={})


def test_marker_recipe_is_added_and_uses_internal_bench_name(tmp_path):
    ns = namespace(tmp_path)
    ns.task_name = "marker"
    data = json.loads(ns.task_json.read_text())
    data["bench"] = "marker"
    ns.task_json.write_text(json.dumps(data))
    prepared = prepare(ns, environ={})
    assert prepared.installed_task_json.name == "marker-v1.json"
    assert prepared.installed_task_json.with_name("marker_routing-v1.json").is_file()
    recipes = (prepared.configs / "recipes.toml").read_text()
    assert 'tasks = ["deveval", "marker"]' in recipes
    assert 'maps = ["task_marker"]' in prepared.pipeline.read_text()
    assert 'evals = ["marker@off"]' in prepared.pipeline.read_text()


def test_taskdata_bench_name_rejects_path_traversal(tmp_path):
    ns = namespace(tmp_path)
    data = json.loads(ns.task_json.read_text())
    data["bench"] = "../private"
    ns.task_json.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="safe non-empty taskdata name"):
        prepare(ns, environ={})


def test_rejects_task_item_with_unknown_document(tmp_path):
    ns = namespace(tmp_path)
    data = json.loads(ns.task_json.read_text())
    data["val"][0]["doc_id"] = "missing"
    ns.task_json.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="unknown doc_id"):
        prepare(ns, environ={})


def test_finalize_copies_stable_customer_outputs(tmp_path):
    ns = namespace(tmp_path)
    prepared = prepare(ns, environ={})
    run = prepared.hot_root / "maps" / workflow.PAIR / "abc123"
    run.mkdir(parents=True)
    (run / "map.safetensors").write_bytes(b"refined-map")
    (run / "record.json").write_text(json.dumps({
        "pair": workflow.PAIR,
        "map_name": "task_deveval",
        "run_key": "abc123",
        "digest": "refined-digest",
    }))
    manifest = finalize_output(prepared, ns.initializer)
    assert (prepared.output_dir / "mapper.safetensors").read_bytes() == b"refined-map"
    assert json.loads((prepared.output_dir / "mapper-record.json").read_text())["run_key"] == "abc123"
    assert manifest["output"]["digest"] == "refined-digest"
    assert manifest["task_profile"] == {
        "docs_train": 1, "docs_select": 1, "items_train": 1, "items_heldout": 1,
    }
