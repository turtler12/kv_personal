from pathlib import Path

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
