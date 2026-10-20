"""The shipped migration manifest (``kvt/migrate/legacy.toml``) agrees with ``configs/``: every pair, map, control,
eval, model and answer set it names exists, legacy-keyed maps carry their trained identity, recipes name answer sets
of their own receiver."""

from __future__ import annotations

from kvt.config.load import load_evals, load_models, load_pair
from kvt.config.schema import KLDistillConfig, SelfStudyData
from kvt.migrate.spec import load_manifest


def test_manifest_matches_configs() -> None:
    man = load_manifest()
    models, evals = load_models(), load_evals()
    assert set(man.models) <= set(models)
    assert set(man.benches) <= set(evals.evals)
    sets = {a.name: a for a in man.answers}
    for a in man.answers:
        pair = load_pair(a.pair)
        assert a.receiver == pair.receiver and a.map in pair.maps
        s2 = pair.maps[a.map].method.stage2
        assert isinstance(s2, KLDistillConfig) and isinstance(s2.data, SelfStudyData)
    for s in man.studies:
        pair = load_pair(s.pair)
        for name, src in s.maps.items():
            entry = pair.maps[name]
            assert (entry.legacy_run_key is not None) == bool(src.trained), name
            if entry.legacy_run_key is not None:
                assert src.legacy_run_hash == entry.legacy_run_key
            if src.answers is not None:
                assert sets[src.answers].receiver == pair.receiver
            if entry.method.stage2 is not None and isinstance(entry.method.stage2.data, SelfStudyData):
                assert src.answers is not None, f"{s.pair}/{name}: a self-study recipe names its answer set"
        assert set(s.controls) <= set(pair.controls)
    for st in man.stats:
        assert st.map in load_pair(st.pair).maps
    for p in man.plots:
        if p.kind == "pair":
            pair = load_pair(str(p.pair))
            assert set(p.maps) <= set(pair.maps) and set(p.controls) <= set(pair.controls)
        else:
            for r in p.receivers:
                assert str(p.map) in load_pair(f"{p.source}__{r}").maps
