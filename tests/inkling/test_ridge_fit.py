"""Small synthetic CPU fixtures test the estimator, never benchmark results."""

import copy
import json
import sys
from collections import Counter

import pytest
import torch

from scripts import inkling_ridge_fit as ridge


def write_manifest(path, manifest):
    manifest["manifest_sha256"] = ridge.digest({k: v for k, v in manifest.items() if k != "manifest_sha256"})
    path.write_text(json.dumps(manifest))


def save_ref(root, name, data):
    path = root / name
    torch.save(data, path)
    return {"path": name, "sha256": ridge.file_digest(path)}


@pytest.fixture
def captures(tmp_path):
    rng = torch.Generator().manual_seed(73)
    manifest = {"format": ridge.FORMAT,
                "provenance": {"mini": {"model": "Mini", "revision": "fixture-mini"},
                               "small": {"model": "Small", "revision": "fixture-small"},
                               "tokenizer": {"id": "shared", "revision": "fixture-tokenizer"},
                               "capture": {"revision": "fixture-capture", "precision": "float32"}},
                "documents": [], "maps": []}
    xs, ys = {}, {}
    for visit in range(2):
        manifest["maps"].append({"id": f"{visit}.cached_k", "state": "cached_k",
                                 "source_visits": [visit, 1 - visit], "target_visit": visit, "shards": []})
    for i in range(2):
        doc_id = f"doc-{i}"
        tokens = torch.arange(11) + i
        pos = torch.tensor([0, 2, 5, 10], dtype=torch.int64)
        embeddings = torch.randn(4, 2, 2, generator=rng)
        embeddings[0, 1] = 0
        text_sha = ridge.digest(doc_id)
        shared = {"document_id": doc_id, "text_sha256": text_sha,
                  "mini_input_ids": tokens, "small_input_ids": tokens.clone(),
                  "positions": pos, "embeddings": embeddings}
        ref = save_ref(tmp_path, f"{doc_id}.pt", shared)
        manifest["documents"].append({"id": doc_id, "split": "train", "text_sha256": text_sha, "shared": ref})
        for spec in manifest["maps"]:
            mini = torch.randn(4, 2, 3, generator=rng)
            small = torch.randn(4, 2, generator=rng)
            paired = {"document_id": doc_id, "map_id": spec["id"], "shared_sha256": ref["sha256"],
                      "state": spec["state"], "source_visits": spec["source_visits"],
                      "target_visit": spec["target_visit"], "mini_positions": pos,
                      "small_positions": pos.clone(), "mini": mini, "small": small}
            state_ref = save_ref(tmp_path, f"{doc_id}.{spec['id']}.pt", paired)
            spec["shards"].append({"document_id": doc_id, **state_ref})
            xs.setdefault(spec["id"], []).append(torch.cat((mini.flatten(1), embeddings.flatten(1)), 1).double())
            ys.setdefault(spec["id"], []).append(small.double())
    path = tmp_path / "features.json"
    write_manifest(path, manifest)
    return path, manifest, xs, ys


def test_streamed_fit_matches_direct_ridge_and_resumes(captures, tmp_path, monkeypatch):
    path, manifest, xs, ys = captures
    output = tmp_path / "ridge"
    first = ridge.fit(path, output, map_ids=["0.cached_k"], batch_rows=1)
    assert not first["complete"]
    first_hash = first["maps"]["0.cached_k"]["sha256"]
    result = ridge.fit(path, output, batch_rows=3)
    assert result["complete"] and len(result["maps"]) == 2
    assert result["maps"]["0.cached_k"]["sha256"] == first_hash
    for spec in manifest["maps"]:
        saved = torch.load(output / f"{spec['id']}.pt", weights_only=True)
        x, y = torch.cat(xs[spec["id"]]), torch.cat(ys[spec["id"]])
        expected = torch.linalg.solve(x.T @ x + 0.01 * torch.eye(x.shape[1], dtype=torch.float64), x.T @ y)
        torch.testing.assert_close(saved["W"].double(), expected, rtol=1e-6, atol=1e-7)
        sse = float((x @ saved["W"].double() - y).square().sum())
        assert saved["training"]["training_sse"] == pytest.approx(sse, abs=1e-10)
        assert saved["training"]["training_rows"] == 8
        assert not saved["W"].requires_grad
        assert saved["metadata"]["lambda_scale"] == "sum"
    monkeypatch.setattr(ridge, "fit_map", lambda *args: pytest.fail("completed maps must not refit"))
    assert ridge.fit(path, output) == result


def test_manifest_tampering_and_different_resume_refused(captures, tmp_path):
    path, manifest, _, _ = captures
    output = tmp_path / "ridge"
    ridge.fit(path, output)
    manifest["provenance"]["capture"]["revision"] = "changed"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="provenance digest"):
        ridge.fit(path, output)
    write_manifest(path, manifest)
    with pytest.raises(ValueError, match="different manifest"):
        ridge.fit(path, output)


def test_shard_digest_tampering_refused(captures, tmp_path):
    path, manifest, _, _ = captures
    state_path = path.parent / manifest["maps"][0]["shards"][0]["path"]
    with state_path.open("ab") as stream:
        stream.write(b"tampering")
    with pytest.raises(ValueError, match="shard digest mismatch"):
        ridge.fit(path, tmp_path / "ridge")


@pytest.mark.parametrize("fault,match", [
    ("small_positions", "token alignment"), ("mini_input_ids", "token IDs differ"),
    ("document_id", "document identity"), ("state", "quantity/visit"),
    ("source_visits", "quantity/visit"), ("shared_sha256", "capture provenance"),
    ("embeddings", "previous embedding"), ("mini", "non-finite"),
])
def test_alignment_and_quantity_guards(captures, tmp_path, fault, match):
    path, manifest, _, _ = captures
    doc, spec = manifest["documents"][0], manifest["maps"][0]
    ref = spec["shards"][0]
    shared = torch.load(path.parent / doc["shared"]["path"], weights_only=True)
    paired = torch.load(path.parent / ref["path"], weights_only=True)
    if fault == "small_positions":
        paired[fault][1] += 1
    elif fault == "mini_input_ids":
        shared[fault][1] += 1
    elif fault == "embeddings":
        shared[fault][0, 1] = 1
    elif fault == "mini":
        paired[fault][0, 0, 0] = float("nan")
    elif fault == "source_visits":
        paired[fault] = [5, 6]
    else:
        paired[fault] = "wrong"
    # Re-pin files so tests exercise semantic validation, not only hash checking.
    doc["shared"] = save_ref(path.parent, doc["shared"]["path"], shared)
    if fault != "shared_sha256":
        paired["shared_sha256"] = doc["shared"]["sha256"]
    ref.update(save_ref(path.parent, ref["path"], paired))
    write_manifest(path, manifest)
    with pytest.raises(ValueError, match=match):
        ridge.fit(path, tmp_path / "ridge")


def test_training_selection_separation(captures, tmp_path):
    path, manifest, _, _ = captures
    heldout = {"id": "heldout", "split": "eval", "text_sha256": ridge.digest("heldout")}
    manifest["documents"].append(heldout)  # No held-out feature file needed.
    write_manifest(path, manifest)
    assert ridge.fit(path, tmp_path / "ridge")["complete"]
    manifest["documents"][0]["split"] = "selection"
    write_manifest(path, manifest)
    with pytest.raises(ValueError, match="only training"):
        ridge.validate_manifest(manifest)
    manifest["documents"][0]["split"] = "train"
    heldout["text_sha256"] = manifest["documents"][0]["text_sha256"]
    write_manifest(path, manifest)
    with pytest.raises(ValueError, match="duplicate document text"):
        ridge.validate_manifest(manifest)


def test_duplicate_rows_and_invalid_map_ids_refused(captures):
    _, original, _, _ = captures
    manifest = copy.deepcopy(original)
    manifest["maps"][0]["shards"].append(manifest["maps"][0]["shards"][0])
    manifest["manifest_sha256"] = ridge.digest({k: v for k, v in manifest.items() if k != "manifest_sha256"})
    with pytest.raises(ValueError, match="duplicate document shard"):
        ridge.validate_manifest(manifest)
    manifest = copy.deepcopy(original)
    manifest["maps"][0]["id"] = "../escape"
    manifest["manifest_sha256"] = ridge.digest({k: v for k, v in manifest.items() if k != "manifest_sha256"})
    with pytest.raises(ValueError, match="map id"):
        ridge.validate_manifest(manifest)


def test_modified_checkpoint_refused(captures, tmp_path):
    path, _, _, _ = captures
    output = tmp_path / "ridge"
    ridge.fit(path, output)
    checkpoint_path = output / "0.cached_k.pt"
    checkpoint = torch.load(checkpoint_path, weights_only=True)
    checkpoint["W"][0, 0] += 1
    torch.save(checkpoint, checkpoint_path)
    with pytest.raises(ValueError, match="checkpoint digest mismatch"):
        ridge.fit(path, output)


def test_shared_files_hashed_once_across_maps(captures, tmp_path, monkeypatch):
    path, manifest, _, _ = captures
    calls = Counter()
    original = ridge.file_digest

    def counted(file):
        calls[file.resolve()] += 1
        return original(file)

    monkeypatch.setattr(ridge, "file_digest", counted)
    ridge.fit(path, tmp_path / "ridge", device="cpu")
    for doc in manifest["documents"]:
        assert calls[(path.parent / doc["shared"]["path"]).resolve()] == 1


def test_hash_cache_detects_changed_capture(captures):
    path, manifest, _, _ = captures
    ref = manifest["documents"][0]["shared"]
    verified = {}
    ridge.load_shard(path.parent, ref, verified)
    with (path.parent / ref["path"]).open("ab") as stream:
        stream.write(b"changed after initial verification")
    with pytest.raises(ValueError, match="shard digest mismatch"):
        ridge.load_shard(path.parent, ref, verified)


def test_output_directory_rejects_concurrent_writer_and_releases_lock(captures, tmp_path):
    path, _, _, _ = captures
    output = tmp_path / "ridge"
    output.mkdir()
    with ridge.output_lock(output):
        with pytest.raises(ValueError, match="one writer per directory"):
            ridge.fit(path, output, map_ids=["0.cached_k"])
        assert not (output / "index.json").exists()
    with pytest.raises(RuntimeError, match="interrupted"):
        with ridge.output_lock(output):
            raise RuntimeError("interrupted")
    assert ridge.fit(path, output)["complete"]


def test_unavailable_cuda_is_not_silently_replaced_by_cpu(captures, tmp_path, monkeypatch):
    path, _, _, _ = captures
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="CUDA is unavailable"):
        ridge.fit(path, tmp_path / "ridge", device="cuda:0")
    assert not (tmp_path / "ridge").exists()
    with pytest.raises(ValueError, match="cpu or cuda"):
        ridge.training_device("mps")


def test_cli_explicit_cpu(captures, tmp_path, monkeypatch, capsys):
    path, _, _, _ = captures
    output = tmp_path / "ridge"
    monkeypatch.setattr(sys, "argv", ["inkling_ridge_fit", "--manifest", str(path), "--output", str(output),
                                     "--device", "cpu", "--batch-rows", "2", "--map", "0.cached_k"])
    ridge.main()
    assert json.loads(capsys.readouterr().out) == {"maps_saved": 1, "complete": False}
    checkpoint = torch.load(output / "0.cached_k.pt", weights_only=True)
    assert checkpoint["W"].device.type == "cpu"
    assert checkpoint["training"]["fit_device"] == "cpu"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable; CPU tests do not validate GPU execution")
def test_cuda_matches_cpu_and_checkpoint_resumes_on_cpu(captures, tmp_path):
    path, manifest, _, _ = captures
    cpu, gpu = tmp_path / "cpu", tmp_path / "gpu"
    ridge.fit(path, cpu, batch_rows=2, device="cpu")
    gpu_index = ridge.fit(path, gpu, batch_rows=2, device="cuda:0")
    for spec in manifest["maps"]:
        cpu_map = torch.load(cpu / f"{spec['id']}.pt", weights_only=True)
        gpu_map = torch.load(gpu / f"{spec['id']}.pt", weights_only=True)
        assert gpu_map["W"].device.type == "cpu"
        assert gpu_map["metadata"] == cpu_map["metadata"]
        torch.testing.assert_close(gpu_map["W"], cpu_map["W"], rtol=1e-5, atol=1e-6)
    assert ridge.fit(path, gpu, device="cpu") == gpu_index
