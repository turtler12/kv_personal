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


def test_official_prefill_chunks_reach_engine_without_changing_default(tmp_path):
    from types import SimpleNamespace

    from kvt_vllm.inkling_pilot import engine_kwargs

    args = SimpleNamespace(
        tp=8,
        batch_tokens=1024,
        max_model_len=None,
        model=str(tmp_path),
        revision="frozen",
        gpu_memory_utilization=0.96,
        engine_config=None,
    )
    plan = dict(items=[dict(boundary=dict(input_ids=list(range(10))), generation=dict(max_tokens=32))])
    assert engine_kwargs(args, tmp_path, plan)["max_num_batched_tokens"] == 1024
    for chunk in (2048, 8192):
        args.batch_tokens = chunk
        assert engine_kwargs(args, tmp_path, plan)["max_num_batched_tokens"] == chunk
    args.batch_tokens = 8193
    with pytest.raises(ValueError, match="prefill chunks"):
        engine_kwargs(args, tmp_path, plan)
