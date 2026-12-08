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
