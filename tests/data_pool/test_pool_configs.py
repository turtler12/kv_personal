"""Stage-1 docs per tokenizer in the shipped configs (rule of 2026-10-21) and the untouched stage-2 prompt set.

* every generic pool recipe (``configs/recipes.toml``), resolved for the Qwen, Mistral and GLM pairs, takes 32768-token
  docs from the pool built with THAT PAIR's tokenizer (``configs/pools/generic-mix-v1.toml`` builds; the pair's
  ``map_override``); no pair remaps the length;
* ``generic-selfstudy-v1`` (stage 2) is byte-for-byte what it was: TOML bytes, assembled prompts and ``prompt_sha``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from kvt import paths
from kvt.config.load import load_model, load_pair, load_prompts, read_toml, recipe_table, to_dict
from kvt.data.pool import load_rule

V3 = load_rule("generic-mix-v4").builds
POOLS = {**load_rule("generic-mix-v1").builds, **load_rule("generic-mix-v2").builds, **load_rule("generic-mix-v3").builds, **V3}
# lily-merge track C: the Qwen3 pairs keep generic-mix-v1 (its v2 build is byte-identical); every other pair its own
# generic-mix-v2 build (chat units in its receiver's format; Qwen3.8 = the Qwen3.5 build: one tokenizer, one render)
# D43 (2026-10-24): every pair its own generic-mix-v4 build (v3 + the junk-filtered units v2) (+ the multichat family; Qwen3.8 its own build).
CANONICAL = {"qwen3-1.7b__qwen3-8b": "generic-mix-v4-qwen3", "ministral-3b__mistral-128b": "generic-mix-v4-mistral-128b",
             "glm4.7-flash__glm5.3": "generic-mix-v4-glm5.3-v2", "qwen3.5-0.8b__qwen3.5-4b": "generic-mix-v4-qwen3.5",
             "qwen3.5-2b__qwen3.5-4b": "generic-mix-v4-qwen3.5", "qwen3.5-2b__qwen3.5-9b": "generic-mix-v4-qwen3.5",
             "qwen3.5-2b__qwen3.5-27b": "generic-mix-v4-qwen3.5", "qwen3.5-2b__qwen3.8-27b": "generic-mix-v4-qwen3.8",
             "qwen3.8-27b__arete-27b": "generic-mix-v4-qwen3.8", "arete-27b__qwen3.8-27b": "generic-mix-v4-qwen3.8",
             "gemma-4-e2b__gemma-4-31b": "generic-mix-v4-gemma4"}
LEGACY = {"generic-mix-v4-glm5.3"}                # effort High; GLM-5.3 now renders Max (its -v2 build)
GENERIC = ("sup1k", "sup1k_nu16", "smoke")
"""The generic pool recipes (task recipes read task docs; the method smokes are 0.6B-pair recipes)."""


@pytest.mark.parametrize("pair", sorted(CANONICAL))
def test_current_maps_use_their_tokenizers_pool_at_32768(pair: str) -> None:
    assert set(V3) - LEGACY == set(CANONICAL.values())       # every other v4 build serves a pair
    assert set(GENERIC) <= set(recipe_table()["maps"])
    p = load_pair(pair, maps=GENERIC)
    pool = CANONICAL[pair]
    for name in ("sup1k", "sup1k_nu16"):
        docs = p.maps[name].method.stage1.docs
        assert (docs.source, docs.name, docs.context_len, docs.n_train, docs.n_select) == ("pool", pool, 32768, 200,
                                                                                         32), name
    assert p.maps["smoke"].method.stage1.docs.name == pool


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


def test_pool_cli_needs_an_explicit_rule(capsys: pytest.CaptureFixture[str]) -> None:
    """lily-merge 2026-10-23 (decision 4): no default rule (and so no default tokenizer) for a pool build."""
    from kvt.data.pool import main

    for argv in (["build", "generic-mix-v1", "--cache-dir", "/nonexistent"], ["pin-units", "/nonexistent"]):
        with pytest.raises(SystemExit) as e:
            main(argv)
        assert e.value.code == 2 and "--rule" in capsys.readouterr().err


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
