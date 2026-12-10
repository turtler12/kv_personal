import pytest

from scripts.inkling_confirmation_run import save, sha
from scripts.inkling_official_dispatch import LeaseUnavailable, check_gpu_lease


def test_lease_requires_owner_config_time_and_clean_gpu_window(tmp_path):
    config = {"official_gpu_lease": str(tmp_path / "lease.json")}
    save(tmp_path / "config.json", config)
    with pytest.raises(LeaseUnavailable):
        check_gpu_lease(config, tmp_path, now=10)
    good = dict(
        scope="inkling-official-batch8",
        owner="floor_timing",
        config_sha256=sha(tmp_path / "config.json"),
        not_before=5,
        expires_at=20,
        services_stopped=True,
    )
    for bad in [
        dict(good, owner="other"),
        dict(good, config_sha256="foreign"),
        dict(good, services_stopped=False),
        dict(good, expires_at=10),
        dict(good, not_before=11),
    ]:
        save(tmp_path / "lease.json", bad)
        with pytest.raises(LeaseUnavailable):
            check_gpu_lease(config, tmp_path, now=10)
    save(tmp_path / "lease.json", good)
    assert check_gpu_lease(config, tmp_path, now=10) == good
