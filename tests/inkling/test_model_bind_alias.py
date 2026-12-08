from kvt_vllm.inkling_map import same_model_directory


def test_only_actual_same_directory_satisfies_runtime_alias(tmp_path):
    model = tmp_path / "model"
    alias = tmp_path / "mounted"
    other = tmp_path / "different"
    model.mkdir()
    other.mkdir()
    alias.symlink_to(model, target_is_directory=True)
    assert same_model_directory(str(alias), str(model))
    assert not same_model_directory(str(other), str(model))
    assert not same_model_directory(str(tmp_path / "missing"), str(model))


def test_alias_config_requires_both_exact_recorded_digests(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    from kvt_vllm.inkling_map import digest, matching_config_hash

    old, new = str(tmp_path / "original"), str(tmp_path / "mounted")
    (tmp_path / "original").mkdir()
    (tmp_path / "mounted").symlink_to(old, target_is_directory=True)
    current = {"width": 32, "_name_or_path": new}
    provider = SimpleNamespace(get_config=lambda *a, **k: SimpleNamespace(to_dict=lambda: dict(current)))
    monkeypatch.setitem(sys.modules, "vllm.transformers_utils.config", provider)
    saved = {"model": old, "config_sha256": digest({**current, "_name_or_path": old})}
    live = {"model": new, "model_revision": "frozen", "config_sha256": digest(current)}
    assert matching_config_hash(saved, live)
    assert not matching_config_hash({**saved, "config_sha256": "different"}, live)
    assert not matching_config_hash(saved, {**live, "config_sha256": "different"})
