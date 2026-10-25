"""Round-3 iteration caches (CPU): the stage-2 examples of a fit are built once per content.

* ``kvt.fit.stage2_data`` on the tiny e2e selfstudy recipe: the second call (and a call from a new plan context, as
  the next ``kvt run``) reads ``_hot/tokcache/examples-<key>.npz`` without running the builder and returns data
  equal to the built one (every example field, sha, kind, inputs key, notes);
* a stage-2 knob that is not a data field (lr) keeps the key; the answer rows' content and a data field (n_train)
  change it;
* a commit-pinned tokenizer is fingerprinted once per pod (plan checks);
* ``kvt`` points torch's Inductor compile cache at hot disk.
"""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import pytest

from kvt.config.keys import plain
from kvt.evals import benches
from tests.e2e import e2e_util as E

GQA = E.PAIRS["gqa"]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("tiny")


def _tree(root: Path, tiny: Path, monkeypatch: pytest.MonkeyPatch):  # noqa: ANN202
    from kvt.pipeline.dag import load_context, plan

    monkeypatch.setenv("KVT_HOT", str(root / "hot"))
    monkeypatch.setenv("KVT_DURABLE", str(root / "durable"))
    monkeypatch.setitem(benches.BENCHES, "tinybench", E.FakeBench(name="tinybench", eval_items=E.bench_items()))
    E.fake_openrouter(monkeypatch)
    pipe = E.build_tree(root, tiny)
    ctx = load_context(pipe, root=pipe.parent.parent)
    E.run_all(plan(ctx), [], kinds=("weights", "answers"))
    return pipe


def test_stage2_examples_cached_by_content(tmp_path: Path, tiny: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kvt import fit, paths
    from kvt.pipeline.dag import load_context

    pipe = _tree(tmp_path, tiny, monkeypatch)
    builds: list[int] = []
    real = fit._build_stage2_data
    monkeypatch.setattr(fit, "_build_stage2_data", lambda fi: builds.append(1) or real(fi))
    fi = fit.fit_inputs(load_context(pipe, root=pipe.parent.parent), GQA, "kvl")
    built = fit.stage2_data(fi)
    assert builds == [1] and list(paths.tokcache_dir().glob("examples-*.npz"))
    for again in (fit.stage2_data(fi),
                  fit.stage2_data(fit.fit_inputs(load_context(pipe, root=pipe.parent.parent), GQA, "kvl"))):
        assert builds == [1]
        assert again.train == built.train and again.heldout == built.heldout
        assert (again.sha, again.kind, again.inputs_key) == (built.sha, built.kind, built.inputs_key)
        assert again.notes == plain(built.notes)

    key = fit._examples_key(fi)
    s2 = fi.method.stage2
    lr = replace(fi.method, stage2=replace(s2, optim=replace(s2.optim, lr=s2.optim.lr * 10)))
    assert fit._examples_key(replace(fi, method=lr)) == key
    fewer = replace(fi.method, stage2=replace(s2, data=replace(s2.data, n_train=s2.data.n_train - 1)))
    assert fit._examples_key(replace(fi, method=fewer)) != key
    rows = paths.hot(paths.answers_rows_rel(fi.answers.receiver, fi.answers.answers_key))
    rows.write_bytes(rows.read_bytes() + b"\n")
    assert fit._examples_key(fi) != key


def test_compile_cache_on_hot_disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kvt import cli, paths

    monkeypatch.setenv("KVT_HOT", str(tmp_path / "hot"))
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path / "tmp"))   # restored at teardown
    cli.main(["list", "steps"])
    assert os.environ["TORCHINDUCTOR_CACHE_DIR"] == str(paths.hot_only() / cli.COMPILE_CACHE)


def test_tokenizer_fingerprint_memo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kvt.config.load import load_models
    from kvt.models import registry
    from kvt.pipeline import dag

    spec = load_models()["qwen3-1.7b"]
    try:
        want = registry.tokenizer_fingerprint(registry.load_tokenizer(spec, local_files_only=True))
    except Exception:  # noqa: BLE001
        pytest.skip("the pinned Qwen3 tokenizer is not cached here")
    monkeypatch.setenv("KVT_HOT", str(tmp_path / "hot"))
    loads: list[int] = []
    real = registry.load_tokenizer
    monkeypatch.setattr(registry, "load_tokenizer", lambda *a, **k: loads.append(1) or real(*a, **k))
    assert dag.tokenizer_fingerprint(spec) == want and loads == [1]
    assert dag.tokenizer_fingerprint(spec) == want and loads == [1]          # a new process: read from hot disk
