"""The shipped migration manifest (``kvt/migrate/legacy.toml``) agrees with ``configs/``: every pair, map, control,
eval, model and answer set it names exists, legacy-keyed maps carry their manifest id, recipes name answer sets of
their own receiver, spot-check arms are arms of their pair, and the FineWeb-based generic bars are gone (SPEC 10)."""

from __future__ import annotations

from kvt.config.load import load_evals, load_models, load_pair
from kvt.config.schema import SelfStudyData
from kvt.migrate.spec import DEFAULT_MANIFEST, load_manifest


def test_manifest_matches_configs() -> None:
    man = load_manifest()
    models, evals = load_models(), load_evals()
    assert set(man.models) <= set(models)
    assert set(man.benches) <= set(evals.evals)
    sets = {a.name: a for a in man.answers}
    for a in man.answers:
        pair = load_pair(a.pair)
        assert a.receiver == pair.receiver
    for s in man.studies:
        pair = load_pair(s.pair)
        for name, src in s.maps.items():
            entry = pair.maps[name]
            assert entry.legacy_run_key in (None, src.id), name
            if src.trained:   # trained under another identity: only reachable through its legacy key
                assert entry.legacy_run_key == src.id, name
            if src.answers is not None:
                assert sets[src.answers].receiver == pair.receiver
            if entry.method.stage2 is not None and isinstance(entry.method.stage2.data, SelfStudyData):
                assert src.answers is not None or any("not migrated" in n for n in src.notes), \
                    f"{s.pair}/{name}: a self-study recipe names its answer set (or notes why it cannot)"
        assert set(s.controls) <= set(pair.controls)
    for st in man.stats:
        assert st.map in load_pair(st.pair).maps
    for sp in man.spots:
        pair = load_pair(sp.pair)
        kind, _, name = sp.arm.partition(":")
        assert sp.eval in evals.evals and (kind != "map" or name in pair.maps), sp


def test_fineweb_bars_dropped() -> None:
    assert "fineweb" not in DEFAULT_MANIFEST.read_text().lower()
