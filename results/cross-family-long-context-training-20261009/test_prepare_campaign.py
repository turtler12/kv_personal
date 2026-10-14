from __future__ import annotations

import copy
import importlib.util
import json
import os
import random
import shutil
import sys
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


campaign = load("tested_prepare_campaign", HERE / "prepare_campaign.py")
toy = load("preparation_toy", HERE / "test_prepare_cases.py")


def dump(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")


@pytest.fixture
def bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "bundle"
    folder.mkdir()
    for name in ("prepare_campaign.py", "prepare_cases.py"):
        shutil.copyfile(HERE / name, folder / name)
    shutil.copyfile(REPO / "research/router/research/real_kv_transfer/cross_family_prefill.py", folder / "cross_family_prefill.py")
    manifest = folder / "deployment-manifest.json"
    dump(manifest, {"version": campaign.SOURCE_VERSION, "files": {name: campaign.sha(folder / name) for name in campaign.SOURCE_FILES}})
    monkeypatch.setattr(campaign, "__file__", str(folder / "prepare_campaign.py"))
    return manifest


@pytest.fixture
def models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path]:
    public: dict[str, Any] = {}
    for which, (repository, revision, capacity) in campaign.MODELS.items():
        folder = tmp_path / which
        folder.mkdir()
        files = {"config.json": {"max_position_embeddings": capacity, "rope_scaling": None},
                 "generation_config.json": {"eos_token_id": [1, 2]},
                 "tokenizer.json": {"toy": True}, "tokenizer_config.json": {"toy": True}}
        files.update({"special_tokens_map.json": {}} if which == "source" else {"merges.txt": {}, "vocab.json": {}})
        for name, value in files.items():
            dump(folder / name, value)
        public[which] = {"repository": repository, "revision": revision,
                         "files": [{"file": name, "sha256": campaign.sha(folder / name)} for name in files]}
    path = tmp_path / "public.json"
    dump(path, public)
    monkeypatch.setattr(campaign, "PUBLIC_MANIFEST_SHA256", campaign.sha(path))
    return path, tmp_path / "source", tmp_path / "target"


def test_verified_original_generator_has_no_model_imports_or_global_rng_changes(bundle: Path) -> None:
    files = campaign.verify_sources(bundle, campaign.sha(bundle))
    before = random.getstate()
    helper, generator = campaign.load_helpers(bundle.parent)
    bases = campaign.fixed_bases(helper, generator, toy.Tokenizer())
    assert files["cross_family_prefill.py"] == campaign.GENERATOR_SHA256
    assert random.getstate() == before
    assert {split: len(rows) for split, rows in bases.items()} == {"smoke": 2, "train": 64, "development": 64, "final": 64}
    assert {split: {row["generation_seed"] for row in rows} for split, rows in bases.items()} == {
        "smoke": {202610091}, "train": {202610092}, "development": {202610093}, "final": {202610094}}
    identities = [base[key] for rows in bases.values() for base in rows for key in ("original_identity", "wrong_identity")]
    assert len(identities) == len(set(identities)) == 388
    assert all(row["filler_placement"] == index % 3 for rows in bases.values() for index, row in enumerate(rows))


def test_source_drift_and_wrong_origin_refuse(bundle: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    original_sha = campaign.sha(bundle)
    monkeypatch.setattr(campaign, "__file__", str(HERE / "prepare_campaign.py"))
    with pytest.raises(ValueError, match="origin"):
        campaign.verify_sources(bundle, original_sha)
    monkeypatch.setattr(campaign, "__file__", str(bundle.parent / "prepare_campaign.py"))
    (bundle.parent / "prepare_cases.py").write_text("raise RuntimeError('untrusted')")
    with pytest.raises(ValueError, match="source bytes"):
        campaign.verify_sources(bundle, original_sha)
    with pytest.raises(ValueError, match="bytes differ"):
        campaign.load_helpers(bundle.parent)


def test_public_model_snapshot_file_eos_and_runtime_config_binding(models: tuple[Path, Path, Path]) -> None:
    public, source, target = models
    binding = campaign.verify_model_files(public, source, target, [1, 2])
    assert binding["target"]["original_max_position_embeddings"] == 32768
    assert campaign.RUNTIME_TARGET == {"max_position_embeddings": 65536, "rope_scaling": {
        "type": "yarn", "factor": 2.0, "original_max_position_embeddings": 32768}}
    with pytest.raises(ValueError, match="EOS"):
        campaign.verify_model_files(public, source, target, [2, 1])
    (target / "tokenizer.json").write_text("changed")
    with pytest.raises(ValueError, match="bytes"):
        campaign.verify_model_files(public, source, target, [1, 2])


def test_unpinned_tokenizer_sidecar_refuses(models: tuple[Path, Path, Path]) -> None:
    public, source, target = models
    dump(target / "added_tokens.json", {"unbound-token": 42})
    with pytest.raises(ValueError, match="sidecar"):
        campaign.verify_model_files(public, source, target, [1, 2])


@pytest.mark.parametrize("kind", ["repository", "revision", "duplicate_tokenizer"])
def test_snapshot_metadata_refuses_coherent_wrong_identity(models: tuple[Path, Path, Path], monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    public, source, target = models
    value = campaign.read(public)
    if kind == "duplicate_tokenizer":
        value["target"]["files"].append(copy.deepcopy(value["target"]["files"][0]))
    else:
        value["target"][kind] = "wrong"
    dump(public, value)
    monkeypatch.setattr(campaign, "PUBLIC_MANIFEST_SHA256", campaign.sha(public))
    with pytest.raises(ValueError):
        campaign.verify_model_files(public, source, target, [1, 2])


def test_private_writes_have_complete_four_context_geometry_and_safe_summary(bundle: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    helper, generator = campaign.load_helpers(bundle.parent)
    fixed = campaign.fixed_bases(helper, generator, toy.Tokenizer())
    # Smaller fixed samples/budgets exercise real padding and serialization.
    monkeypatch.setattr(campaign, "fixed_bases", lambda *args: {split: rows[:1] for split, rows in fixed.items()})
    monkeypatch.setattr(campaign, "BUDGETS", (512, 640, 768, 896, 1024))
    proxy = SimpleNamespace(**vars(helper))
    proxy.extend_training_base = lambda base, budget, placement, source, target: helper._extend_training_base(
        base, budget, placement, source, target, source_capacity=2048, target_capacity=1024)
    output = tmp_path / "output"
    output.mkdir()
    identities, artifacts, summary = campaign.write_cases(output, proxy, generator, toy.Tokenizer(), toy.Tokenizer(), [1, 2])
    assert len(identities) == 4
    assert set(artifacts) == {f"private/{split}-cases.jsonl" for split in campaign.SPLITS}
    assert all(value["contexts"] == 20 and value["questions"] == 160 for value in summary.values())
    for relative, digest in artifacts.items():
        assert campaign.sha(output / relative) == digest
        rows = [json.loads(line) for line in (output / relative).read_text().splitlines()]
        assert len(rows) == 20
        assert len({(row["bucket"], row["context_name"]) for row in rows}) == 20
        assert all(len(row["questions"]) == 8 for row in rows)
    serialized = json.dumps({"identities": identities, "summary": summary})
    assert "What color" not in serialized and "The cedar box" not in serialized


def _run_fixture(bundle: Path, models: tuple[Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    for key, value in {"CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(campaign, "load_tokenizers", lambda *args: (toy.Tokenizer(), toy.Tokenizer()))
    def write_stub(output: Path, *args: Any, **kwargs: Any) -> tuple[list[Any], dict[str, str], dict[str, Any]]:
        (output / "private").mkdir()
        files = {}
        for split in campaign.SPLITS:
            path = output / "private" / f"{split}-cases.jsonl"
            path.write_text("fixture\n")
            files[str(path.relative_to(output))] = campaign.sha(path)
        return [], files, {}
    monkeypatch.setattr(campaign, "write_cases", write_stub)
    public, source, target = models
    return dict(output=tmp_path / "run", source_manifest=bundle, source_manifest_sha256=campaign.sha(bundle),
                public_manifest=public, source_model=source, target_model=target, eos_ids=[1, 2])


def test_exclusive_success_is_pending_freshness_and_rehashes_inputs(bundle: Path, models: tuple[Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    kwargs = _run_fixture(bundle, models, tmp_path, monkeypatch)
    prior = sys.dont_write_bytecode
    result = campaign.run(**kwargs)
    output = kwargs["output"]
    assert result["status"] == "prepared_pending_freshness" and result["training_admissible"] is False
    assert result["projection_sha256"] == campaign.sha(output / "projection.json")
    assert sys.dont_write_bytecode == prior
    with pytest.raises(ValueError, match="new canonical"):
        campaign.run(**kwargs)
    assert not (output / "FAILED.json").exists()


def test_failure_receipt_preserves_attempt_without_private_error_text(bundle: Path, models: tuple[Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    kwargs = _run_fixture(bundle, models, tmp_path, monkeypatch)
    def fail(*args: Any, **kwargs: Any) -> Any:
        raise ValueError("private prefix or answer must not be emitted")
    monkeypatch.setattr(campaign, "write_cases", fail)
    prior = sys.dont_write_bytecode
    with pytest.raises(ValueError, match="private prefix"):
        campaign.run(**kwargs)
    failure = (kwargs["output"] / "FAILED.json").read_text()
    assert "private prefix" not in failure
    assert "error_sha256" in failure and not (kwargs["output"] / "DONE.json").exists()
    assert sys.dont_write_bytecode == prior
    with pytest.raises(ValueError, match="new canonical"):
        campaign.run(**kwargs)


def test_changed_public_bytes_during_preparation_cannot_finish(bundle: Path, models: tuple[Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    kwargs = _run_fixture(bundle, models, tmp_path, monkeypatch)
    original = campaign.write_cases
    def changed(*args: Any, **kwargs: Any) -> Any:
        result = original(*args, **kwargs)
        (models[2] / "tokenizer.json").write_text("changed after load")
        return result
    monkeypatch.setattr(campaign, "write_cases", changed)
    with pytest.raises(ValueError, match="bytes"):
        campaign.run(**kwargs)
    assert (kwargs["output"] / "FAILED.json").exists()
    assert not (kwargs["output"] / "DONE.json").exists()


def test_cpu_environment_refusal_precedes_output_creation(bundle: Path, models: tuple[Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    kwargs = _run_fixture(bundle, models, tmp_path, monkeypatch)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(ValueError, match="CUDA"):
        campaign.run(**kwargs)
    assert not kwargs["output"].exists()


def test_training_admission_rejects_missing_attestation_and_private_drift(tmp_path: Path) -> None:
    (tmp_path / "private").mkdir()
    artifacts = {}
    for split in campaign.SPLITS:
        path = tmp_path / "private" / f"{split}-cases.jsonl"
        path.write_text("data")
        artifacts[str(path.relative_to(tmp_path))] = campaign.sha(path)
    projection, done = tmp_path / "projection.json", tmp_path / "DONE.json"
    dump(tmp_path / "config.json", {"fixture": True})
    config_sha = campaign.sha(tmp_path / "config.json")
    dump(projection, {"config_sha256": config_sha, "source_manifest_sha256": "b" * 64})
    dump(done, {"schema_version": campaign.SCHEMA, "status": "prepared_pending_freshness", "training_admissible": False,
                "projection_sha256": campaign.sha(projection), "private_artifacts_sha256": artifacts,
                "config_sha256": config_sha, "source_manifest_sha256": "b" * 64})
    attestation = {"schema_version": campaign.FRESHNESS_SCHEMA, "validation_passed": True,
                   "auditor_sha256": "a" * 64, "historical_union_sha256": campaign.HISTORICAL_UNION_SHA256,
                   "extension_generation_audit_sha256": campaign.EXTENSION_AUDIT_SHA256,
                   "excluded_identities": 2326, "fresh_identities": 388, "historical_overlap": 0,
                   "config_sha256": config_sha, "fresh_preparation_source_manifest_sha256": "b" * 64,
                   "projection_sha256": campaign.sha(projection), "preparation_done_sha256": campaign.sha(done)}
    campaign.verify_freshness_attestation(attestation, projection, done, "a" * 64)
    with pytest.raises(ValueError, match="untrusted"):
        campaign.verify_freshness_attestation({}, projection, done, "a" * 64)
    (tmp_path / "private/train-cases.jsonl").write_text("tampered")
    with pytest.raises(ValueError, match="cases changed"):
        campaign.verify_freshness_attestation(attestation, projection, done, "a" * 64)


def test_ordered_parallel_window_is_bounded_and_never_retries() -> None:
    class Pool:
        pending = 0
        maximum = 0
        submitted: list[int] = []

        def submit(self, function: Any, task: Any) -> Any:
            self.pending += 1
            self.maximum = max(self.maximum, self.pending)
            self.submitted.append(task[1])
            def result() -> Any:
                self.pending -= 1
                return task[1]
            return SimpleNamespace(result=result)
    pool = Pool()
    tasks = [({}, index, 0) for index in range(25)]
    assert list(campaign.ordered_contexts(pool, tasks, 3)) == list(range(25))
    assert pool.maximum == 6 and pool.pending == 0 and pool.submitted == list(range(25))


def test_real_spawn_pool_loads_each_worker_tokenizer_locally_and_preserves_order(bundle: Path, tmp_path: Path) -> None:
    driver = tmp_path / "spawn_driver.py"
    driver.write_text(f'''import sys, multiprocessing, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, {str(HERE)!r})
import prepare_campaign as campaign
from test_prepare_cases import Tokenizer, base_fixture
def initialize(folder):
    campaign.load_tokenizers = lambda *args: (Tokenizer(), Tokenizer())
    campaign.initialize_worker(Path(folder), Path('/unused/source'), Path('/unused/target'), [1])
if __name__ == '__main__':
    tasks = [(base_fixture(), 8192, placement) for placement in (0, 2)]
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn'),
                             initializer=initialize, initargs=({str(bundle.parent)!r},)) as pool:
        rows = list(campaign.ordered_contexts(pool, tasks, 2))
    assert [group[0]['filler_placement'] for group in rows] == [0, 2]
    assert all(len(group) == 4 for group in rows)
    assert rows[0][0]['original_identity'] == rows[1][0]['original_identity']
    print(json.dumps({{'groups': len(rows), 'contexts': sum(map(len, rows))}}))
''')
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    result = subprocess.run([sys.executable, str(driver)], capture_output=True, text=True, env=environment, timeout=60, check=True)
    assert json.loads(result.stdout) == {"groups": 2, "contexts": 8}


def test_cli_failure_output_is_hash_only(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    arguments = ["prepare_campaign.py", "--output", "/new", "--source-manifest", "/source", "--public-manifest", "/public",
                 "--source-model", "/source-model", "--target-model", "/target-model", "--source-manifest-sha256", "a" * 64, "--eos-id", "1"]
    monkeypatch.setattr(sys, "argv", arguments)
    def fail(**kwargs: Any) -> Any:
        raise ValueError("sensitive prefix text")
    monkeypatch.setattr(campaign, "run", fail)
    with pytest.raises(SystemExit) as caught:
        campaign.main()
    assert caught.value.code == 1
    output = capsys.readouterr().err
    assert "sensitive prefix" not in output and json.loads(output)["error_type"] == "ValueError"
