"""Stage-1 docs per tokenizer in the shipped configs (rule of 2026-10-21) and the untouched stage-2 prompt set.

* every current (non-legacy) generic map of the Qwen, Mistral and GLM pairs takes 32768-token docs from the pool built
  with ITS OWN tokenizer (``configs/pools/generic-mix-v1.toml`` builds); no pair remaps the length; the legacy entries keep the recipe they
  were fitted with (31500 / 31488 tokens on the Qwen-cut pool) and their run keys;
* ``generic-selfstudy-v1`` (stage 2) is byte-for-byte what it was: TOML bytes, assembled prompts and ``prompt_sha``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from kvt import paths
from kvt.config.load import load_model, load_pair, load_prompts, read_toml, to_dict
from kvt.data.pool import load_rule

POOLS = load_rule().builds
CANONICAL = {"qwen3-1.7b__qwen3-8b": "generic-mix-v1", "ministral-3b__mistral-128b": "generic-mix-v1-mistral-128b",
             "glm4.7-flash__glm5.3": "generic-mix-v1-glm5.3"}
LEGACY = {("ministral-3b__mistral-128b", "legacy_sup1k_nu16_bos"): ("rc-fdbb2bdf6ef3", 31500),
          ("ministral-3b__mistral-128b", "legacy_sup1k"): ("rc-f6d4a0544319", 31500),
          ("ministral-3b__mistral-128b", "legacy_sup1k_nu16"): ("rc-534afba18e33", 31500),
          ("glm4.7-flash__glm5.3", "legacy_sup1k"): ("rc-0d2800dd76de", 31488),
          ("glm4.7-flash__glm5.3", "legacy_sup1k_nu16"): ("rc-76cf888b3325", 31488)}


@pytest.mark.parametrize("pair", sorted(CANONICAL))
def test_current_maps_use_their_tokenizers_pool_at_32768(pair: str) -> None:
    p = load_pair(pair)
    pool = CANONICAL[pair]
    assert set(POOLS) == set(CANONICAL.values())
    assert "stage1_context_len" not in read_toml(paths.configs_dir() / "pairs" / f"{pair}.toml")
    current = {n: e for n, e in p.maps.items()     # the generic maps (task maps read task docs)
               if e.legacy_run_key is None and n != "smoke" and e.method.stage1.docs.source == "pool"}
    assert {"sup1k"} <= set(current)
    for name, e in current.items():
        docs = e.method.stage1.docs
        assert (docs.source, docs.name, docs.context_len, docs.n_train, docs.n_select) == ("pool", pool, 32768, 200,
                                                                                         32), name
    assert "smoke" not in p.maps or p.maps["smoke"].method.stage1.docs.name == pool


@pytest.mark.parametrize("pair", sorted(CANONICAL))
def test_the_pool_tokenizer_is_the_pairs(pair: str) -> None:
    """The pool's counting tokenizer tokenizes like both models of the pair (fingerprint: the Qwen3 pairs use
    different repos for one tokenizer). Needs the tokenizer files in the local HF cache."""
    from huggingface_hub import constants

    from kvt.models.registry import load_tokenizer, tokenizer_fingerprint

    p = load_pair(pair)
    try:
        fps = {m: tokenizer_fingerprint(load_tokenizer(load_model(m), cache_dir=constants.HF_HUB_CACHE,
                                                       local_files_only=True))
               for m in (POOLS[CANONICAL[pair]], p.source, p.receiver)}
    except OSError:
        pytest.skip("tokenizer files not in the local HF cache")
    assert len(set(fps.values())) == 1, fps


@pytest.mark.parametrize(("pair", "name"), sorted(LEGACY))
def test_legacy_entries_keep_their_recipe(pair: str, name: str) -> None:
    key, length = LEGACY[(pair, name)]
    e = load_pair(pair).maps[name]
    assert e.legacy_run_key == key
    docs = e.method.stage1.docs
    assert (docs.name, docs.context_len) == ("generic-mix-v1", length)
    rc = paths.repo_root() / "scratchpads" / "cleanup" / "legacy_rc"
    hits = [f for f in rc.glob("*.json") if json.loads(f.read_text()).get("run_hash") == key.removeprefix("rc-")]
    for f in hits:
        assert json.loads(f.read_text())["base"]["context_len"] == length


def test_no_pair_remaps_the_stage1_length() -> None:
    for f in sorted((paths.configs_dir() / "pairs").glob("*.toml")):
        assert "stage1_context_len" not in read_toml(f), f.name


# generic-selfstudy-v1 exactly as before the per-tokenizer pools (2026-10-21)
REF = Path.home() / "kvt_data_ref" / "kvt" / "reasoning_corpus" / "generic-selfstudy-v1.jsonl"


def test_selfstudy_prompt_set_is_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from kvt.data.prompts import contexts_from_legacy, load_prompt_set
    from kvt.models.chat import for_spec
    from kvt.store.atomic import sha256_bytes

    toml = paths.configs_dir() / "prompts" / "generic-selfstudy-v1.toml"
    assert hashlib.sha256(toml.read_bytes()).hexdigest() == TOML_SHA256
    if not REF.exists():
        pytest.skip(f"{REF} not on this node")
    monkeypatch.setenv("KVT_HOT", str(tmp_path / "hot"))
    monkeypatch.setenv("KVT_DURABLE", str(tmp_path / "durable"))
    cfg = load_prompts("generic-selfstudy-v1")
    legacy = [json.loads(x) for x in REF.read_bytes().split(b"\n") if x.strip()]
    head = for_spec(load_model("qwen3-8b")).head
    rows = contexts_from_legacy(cfg, legacy, head)
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
    assert sha256_bytes(payload) == CONTEXTS_SHA256
    base = tmp_path / "hot" / paths.data_rel(cfg.contexts.pin)
    base.mkdir(parents=True)
    (base / cfg.contexts.file).write_bytes(payload)
    (base / "MANIFEST.json").write_text(json.dumps({
        "pin": cfg.contexts.pin, "provenance": to_dict(cfg.provenance), "source": "test",
        "files": [{"path": cfg.contexts.file, "size": len(payload), "sha256": sha256_bytes(payload)}]}))
    pset = load_prompt_set("generic-selfstudy-v1")
    assert pset.sha == PROMPT_SHA and len(pset.rows) == 1380
    assert [head + r.context + r.instruction for r in pset.rows] == [r["prefix"] for r in legacy]


TOML_SHA256 = "277154eb59f17e3e9a4206e443c5e0ec1693cd7210b41cef807c5d952dc7ad67"
CONTEXTS_SHA256 = "edd6509046fc345f24f2ac9af300b8bb5b1c142226ff65022b330d4daa493de4"
PROMPT_SHA = "7ddff239c36d1cb5"
