import json

import pytest

from kvt_vllm.inkling_pilot import freeze_plan
from scripts.inkling_fixed_blocks_official_prepare import inventory, roots


def fixture(tmp_path):
    retained = tmp_path / "retained"
    (retained / "records").mkdir(parents=True)
    jobs = [dict(uid=f"ruler@off:{i}", generation=dict(max_tokens=2048)) for i in range(100)]
    refs = []
    for name in ("mini/source.rank0.pt", "small/head.rank0.pt", "mini/source.embeddings.pt"):
        path = retained / "files" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture")
        refs.append(dict(path=str(path.relative_to(retained)), bytes=7, sha256="checked during actual mapping"))
    for job in jobs:
        (retained / "records" / (job["uid"] + ".json")).write_text(
            json.dumps(
                dict(
                    uid=job["uid"],
                    job=job,
                    files=refs,
                    status="retained",
                    purpose="official_evaluation_only",
                    prohibited_uses=["training", "calibration", "development selection"],
                )
            )
        )
    return retained, freeze_plan(dict(items=jobs))


def test_inventory_preserves_all_original_jobs_and_evaluation_only_scope(tmp_path):
    retained, plan = fixture(tmp_path)
    rows = inventory(retained, plan)
    assert len(rows) == 100
    assert roots(rows["ruler@off:0"], retained) == (retained / "files/mini", retained / "files/small")
    assert rows["ruler@off:0"]["job"]["generation"] == dict(max_tokens=2048)


def test_inventory_rejects_missing_membership_or_changed_budget(tmp_path):
    retained, plan = fixture(tmp_path)
    path = retained / "records/ruler@off:0.json"
    row = json.loads(path.read_text())
    row["job"]["generation"]["max_tokens"] = 32
    path.write_text(json.dumps(row))
    with pytest.raises(AssertionError):
        inventory(retained, plan)
    path.unlink()
    with pytest.raises(AssertionError):
        inventory(retained, plan)


def test_partial_rank_retry_preserves_existing_evidence(tmp_path):
    from scripts.inkling_fixed_blocks_official_prepare import unused_artifact

    (tmp_path / "cache.rank0.pt").write_bytes(b"partial")
    (tmp_path / "cache-retry1.rank0.json").write_text("{}")
    assert unused_artifact(tmp_path, "cache") == "cache-retry2"
    assert (tmp_path / "cache.rank0.pt").read_bytes() == b"partial"
    assert unused_artifact(tmp_path, "fresh") == "fresh"
