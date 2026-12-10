import hashlib
import json
from pathlib import Path

import pytest

from scripts.inkling_confirmation_run import save
from scripts.inkling_official_retain import preserve
from scripts.inkling_score_candidate import plan_digest


def fixture(root):
    folder = root / "task/chunk"
    job = dict(uid="ruler@off:exposed", source_artifact="source", head_artifact="head")
    for role, artifact in [("mini", "source"), ("small", "head")]:
        (folder / role).mkdir(parents=True)
        save(folder / role / "engine.json", {"identity": "actual"})
        for rank in range(8):
            (folder / role / f"{artifact}.rank{rank}.pt").write_bytes(b"captured tensor")
    (folder / "mini/source.embeddings.pt").write_bytes(b"actual embedding")
    refs = []
    for rank in range(8):
        p = folder / "aux/shards" / f"{rank}.pt"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"actual auxiliary")
        refs.append(dict(path=str(Path("/result") / p.relative_to(root))))
    save(folder / "aux" / (plan_digest(job["uid"]) + ".json"), dict(ranks=refs))
    save(folder / "plan.json", dict(items=[job]))
    return folder, job


def test_retained_capture_survives_primary_scratch_cleanup(tmp_path):
    root = tmp_path / "run"
    folder, job = fixture(root)
    out = tmp_path / "retained"
    result, added = preserve(root, folder, job, out, 1 << 20)
    assert result["status"] == "retained" and added > 0
    original = folder / "mini/source.rank0.pt"
    retained = out / "files" / original.relative_to(root)
    assert original.stat().st_ino == retained.stat().st_ino
    original.unlink()
    assert retained.read_bytes() == b"captured tensor"


def test_budget_skip_does_not_modify_primary_or_create_tensor_copies(tmp_path):
    root = tmp_path / "run"
    folder, job = fixture(root)
    out = tmp_path / "retained"
    before = (folder / "mini/source.rank0.pt").stat().st_nlink
    result, added = preserve(root, folder, job, out, 0)
    assert result["status"] == "skipped_budget" and added == 0
    assert (folder / "mini/source.rank0.pt").stat().st_nlink == before
    assert not out.exists()


def test_evaluation_retention_excludes_gold_plan_and_reuses_verified_inode_receipts(tmp_path, monkeypatch):
    import scripts.inkling_official_retain as module

    root = tmp_path / "run"
    folder, job = fixture(root)
    for role in ["mini", "small"]:
        for path in (folder / role).glob("*.rank*.pt"):
            save(path.with_suffix(".json"), dict(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    cap_path = folder / "aux" / (plan_digest(job["uid"]) + ".json")
    cap = json.loads(cap_path.read_text())
    for ref in cap["ranks"]:
        path = root / Path(ref["path"]).relative_to("/result")
        ref.update(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    save(cap_path, cap)
    original_sha = module.sha

    def metadata_and_embedding_only(path):
        assert path.suffix != ".pt" or path.name.endswith(".embeddings.pt")
        return original_sha(path)

    monkeypatch.setattr(module, "sha", metadata_and_embedding_only)
    output = tmp_path / "evaluation-only"
    result, _ = preserve(root, folder, job, output, 1 << 20, evaluation_only=True)
    assert result["purpose"] == "official_evaluation_only"
    assert "training" in result["prohibited_uses"]
    assert not (output / "files/task/chunk/plan.json").exists()
    assert all(ref["sha256"] for ref in result["files"])


def test_completed_primary_cleanup_is_a_recoverable_missing_capture(tmp_path):
    root = tmp_path / "run"
    folder, job = fixture(root)
    for path in (folder / "mini").glob("*.pt"):
        path.unlink()
    save(folder / "backed-up.json", {"qa_sha256": "verified"})
    with pytest.raises(FileNotFoundError, match="verified primary archive"):
        preserve(root, folder, job, tmp_path / "retained", 1 << 20, evaluation_only=True)
