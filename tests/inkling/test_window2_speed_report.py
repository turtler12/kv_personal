import json

import pytest

from scripts.inkling_window2_speed_report import aggregate, load


def test_components_come_from_actual_median_trial():
    rows = [dict(uid=str(i), status='ok', seconds=t, prompt_sha256=str(i),
                 phases_seconds={'first': a, 'second': t-a})
            for i, (t,a) in enumerate([(3,2.9),(2,.1),(4,2)])]
    cell = aggregate(rows)
    assert cell['median_seconds'] == 3
    assert cell['representative_uid'] == '0'
    assert cell['representative_phases_seconds'] == pytest.approx({'first':2.9,'second':.1})
    assert sum(cell['representative_phases_seconds'].values()) == 3


def test_aggregation_rejects_failed_rows():
    with pytest.raises(ValueError):
        aggregate([dict(status='error')])


def test_speedup_requires_exact_prompt_hashes(tmp_path):
    def save(run, rows):
        p = tmp_path/'results'/run
        p.mkdir(parents=True)
        (p/'summary.json').write_text(json.dumps(dict(complete=True, records=rows)))
    def row(arm, sha, ms):
        return dict(uid=sha, arm=arm, status='ok', prompt_tokens=65536,
                    original_input_ids_sha256=sha, client_ttft_ms=ms,
                    phases_ms={'receiver_to_first_token':ms})
    save('nominee-65536-n3',[row('mapped','a',100),row('native-small','b',200)])
    cells = load(tmp_path)['cells']
    assert cells[0]['paired_native_speedup'] is None
    save('second',[row('mapped','a',100),row('native-small','a',200)])
    cells = load(tmp_path)['cells']
    assert next(c for c in cells if c['run']=='second' and c['arm']=='mapped')['paired_native_speedup']==2


def test_rejects_nonadditive_phases(tmp_path):
    p = tmp_path/'results'/'bad'
    p.mkdir(parents=True)
    (p/'summary.json').write_text(json.dumps(dict(records=[dict(status='ok',arm='mapped',
        client_ttft_ms=100, phases_ms={'one':200})])))
    with pytest.raises(ValueError, match='exceed'):
        load(tmp_path)
