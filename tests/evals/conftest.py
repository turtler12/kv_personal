"""Fixtures of tests/evals.

* ``roots``: fresh ``KVT_HOT`` / ``KVT_DURABLE`` temp roots.
* ``data_hot``: a hot root whose eval data pins point at this node's caches (``~/.cache/huggingface/kvt-raw`` and the
  ``datasets`` cache), so the real loaders run offline; the legacy LongBench v2 token counts (same Qwen3-1.7B
  tokenizer revision) seed the token cache. Skips when the caches are absent (golden checks then run on the pod).
* ``qwen_tok``: the Qwen3-1.7B tokenizer from the local HF hub cache (tokenizer files only; the legacy goldens'
  length-filter tokenizer: the filter itself was removed 2026-10-23).
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

import pytest  # noqa: E402

from kvt.evals.benches import sources  # noqa: E402

HF_HOME = Path.home() / ".cache" / "huggingface"
RAW = HF_HOME / "kvt-raw"
DATASETS = HF_HOME / "datasets"
LB2_LEGACY = RAW / "longbench2" / "2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9" / "prefill_tokens-70d244cc86cc.json"


@pytest.fixture
def roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    hot = tmp_path / "hot"
    hot.mkdir()
    monkeypatch.setenv("KVT_HOT", str(hot))
    monkeypatch.setenv("KVT_DURABLE", str(tmp_path / "durable"))
    return hot


@pytest.fixture(scope="session")
def data_hot(tmp_path_factory: pytest.TempPathFactory) -> Path:
    if not RAW.is_dir() or not DATASETS.is_dir():
        pytest.skip("eval data caches not on this node (golden checks run on the pod)")
    hot = tmp_path_factory.mktemp("hot")
    (hot / "data").mkdir()
    (hot / "data" / sources.RAW_PIN).symlink_to(RAW)
    (hot / "data" / sources.HF_PIN).symlink_to(DATASETS)
    return hot


@pytest.fixture
def data_env(data_hot: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("KVT_HOT", str(data_hot))
    monkeypatch.setenv("KVT_DURABLE", str(tmp_path / "durable"))
    return data_hot


@pytest.fixture(scope="session")
def qwen_tok():
    from h_evals_util import tokenizer

    return tokenizer("qwen3-1.7b")


@pytest.fixture
def seeded_tokcache(data_env: Path, qwen_tok) -> None:  # noqa: ANN001
    """The legacy LongBench v2 prefill counts (Qwen3-1.7B @ 70d244cc86cc, the legacy filter tokenizer) as the cache."""
    path = data_env / "_hot" / "tokcache" / f"longbench2_28k-prefill-{sources.tokenizer_digest(qwen_tok)}.json"
    if not path.exists() and LB2_LEGACY.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(LB2_LEGACY, path)
