"""Validate replay membership, frozen-scale controls and historical reproduction."""
import json
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent
summary = json.loads((root / 'summary.json').read_text())
rows = json.loads((root / 'rows.json').read_text())
geometry = json.loads(Path('/Users/medha/Desktop/yc/kv_cache-inkling/docs/inkling/figures/mini-small-kv-geometry.json').read_text())
assert summary['complete'] and len(rows) == 432
assert len({(r['document'], r['visit'], r['variant']) for r in rows}) == 432
assert len({r['document'] for r in rows}) == 6
assert {r['visit'] for r in rows} == set(range(6, 49, 6))
assert {(r['queries'], r['sampled_keys']) for r in rows} == {(128, 512)}
for visit in range(6, 49, 6):
    historical = geometry['readout_mean_by_visit'][str(visit)]['both']
    actual = mean(r['readout_relative_mse'] for r in rows if r['visit'] == visit and r['variant'] == 'baseline')
    assert abs(actual - historical) < 1e-6
for doc in {r['document'] for r in rows}:
    for visit in range(6, 49, 6):
        cell = {r['variant']: r for r in rows if r['document'] == doc and r['visit'] == visit}
        assert cell['native']['attention_kl'] == cell['native']['readout_relative_mse'] == 0
        assert cell['baseline']['attention_kl'] == cell['value_scaled']['attention_kl']
        assert cell['key_scaled']['attention_kl'] == cell['both_scaled']['attention_kl']
        if visit == 6:
            assert cell['baseline']['readout_relative_mse'] == cell['key_scaled']['readout_relative_mse']
            assert cell['value_scaled']['readout_relative_mse'] == cell['both_scaled']['readout_relative_mse']
for arm, historical_arm in [('key_only_control','deployed'),('key_only_scaled_control','deployed_query_scaled')]:
    for metric in ['attention_kl','readout_relative_mse']:
        assert abs(summary['variants'][arm][metric] - geometry['key_geometry']['summary']['test'][historical_arm][metric]) < 1e-6
print('PASS: 432 unique rows; native identity; causal-query shape; scalar isolation; visit-six identity; original baseline and key-only historical reproduction within 1e-6.')
