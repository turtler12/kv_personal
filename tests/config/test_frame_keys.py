"""``DocSetConfig.frame`` is key-neutral at its default: the Gemma pair's existing recipes keep their method hash,
run_key and stats_key (goldens computed on branch gemma4 before the field existed, docs_sha fixed at "0" * 16), and
the recipe sup1k_nu15_frame differs from sup1k_nu15 in that one field only."""

from __future__ import annotations

from kvt.config.keys import h16, plain, run_key, stats_key
from kvt.config.load import load_globals, load_model, load_pair
from kvt.models.registry import adapter_class

PAIR = "gemma-4-e2b__gemma-4-31b"
DOCS_SHA = "0" * 16
# recipe -> (h16(method), h16(method.stage1.docs), run_key, stats_key (groups = ())) on branch gemma4 @ faefa36f
GOLDEN = {"sup1k": ("be94046c6836dbdf", "8165f767fcfe2cb2", "13b230c5ae9e2ccc", "d498167fd82b588f"),
          "sup1k_nu15": ("2f4e53f7104c3698", "8165f767fcfe2cb2", "9fc37809aaf8f904", "d498167fd82b588f"),
          "sup1k_nu15_ctx": ("0b03ce7de0a6d9d0", "8165f767fcfe2cb2", "2ab08a2ed3eb0d13", "d498167fd82b588f")}


def _keys(name: str) -> tuple[str, str, str, str]:
    pair = load_pair(PAIR, maps=(name,))
    src, rcv = load_model(pair.source), load_model(pair.receiver)
    m = pair.maps[name].method
    schemes = {"source": adapter_class(src.adapter).SLOT_SCHEME, "receiver": adapter_class(rcv.adapter).SLOT_SCHEME}
    rules = load_globals()
    rk = run_key(method=m, source=src, receiver=rcv, docs_sha=DOCS_SHA,
                 stage2_inputs=None if m.stage2 is None else {"x": DOCS_SHA}, slot_schemes=schemes, rules=rules)
    sk = stats_key(source=src, receiver=rcv, docs_sha=DOCS_SHA, stride=m.stage1.docs.stride,
                   context_len=m.stage1.docs.context_len, groups=(), target_cov=True, scheme="s",
                   slot_schemes=schemes, rules=rules)
    return h16(m), h16(m.stage1.docs), rk, sk


def test_existing_gemma_keys_unchanged() -> None:
    for name, want in GOLDEN.items():
        assert _keys(name) == want, name


def test_frame_recipe_is_one_knob() -> None:
    pair = load_pair(PAIR, maps=("sup1k_nu15", "sup1k_nu15_frame"))
    base, framed = (plain(pair.maps[n].method) for n in ("sup1k_nu15", "sup1k_nu15_frame"))
    assert pair.maps["sup1k_nu15_frame"].method.stage1.docs.frame == "user_turn"
    assert framed["stage1"]["docs"].pop("frame") == "user_turn" and framed == base
    assert _keys("sup1k_nu15_frame")[2] != GOLDEN["sup1k_nu15"][2]
