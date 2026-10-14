from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


SCRIPT = (
    Path(__file__).parents[1]
    / "results/paper-replication-20261008/audit_kvlingo_arc_overlap.py"
)
SPEC = spec_from_file_location("audit_kvlingo_arc_overlap", SCRIPT)
assert SPEC and SPEC.loader
AUDIT = module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


def test_normalize_nfkc_casefold_punctuation_and_whitespace() -> None:
    assert AUDIT.normalize("  ＨÉLLO—World!\nA\tB  ") == "héllo world a b"


def test_aho_matcher_respects_padded_token_boundaries() -> None:
    matcher = AUDIT.AhoCorasick([" cat ", "which gas is blue "])

    assert matcher.find(" concatenate ") == {}
    assert set(matcher.find(" a cat and which gas is bluetoday ")) == {0}
    assert set(matcher.find(" a cat and which gas is blue ")) == {0, 1}
