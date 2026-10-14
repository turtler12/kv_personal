import importlib.util
import json
from pathlib import Path
import sys


module_path = Path(__file__).parents[1] / 'research/paper_replication/run_pipeline.py'
spec = importlib.util.spec_from_file_location('paper_pipeline', module_path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_failure_stops_dependent_phase_and_records_evidence(tmp_path):
    marker = tmp_path / 'should-not-run'
    config = {'phases': [
        {'name': 'train', 'command': [sys.executable, '-c', 'raise SystemExit(7)']},
        {'name': 'eval', 'command': [sys.executable, '-c', f'open({str(marker)!r}, "w").close()']},
    ]}
    path = tmp_path / 'spec.json'
    path.write_text(json.dumps(config))
    assert module.run(path, tmp_path / 'out') == 7
    assert not marker.exists()
    state = json.loads((tmp_path / 'out/pipeline.json').read_text())
    assert state['phases'][0]['exit_code'] == 7
    assert len(state['phases']) == 1


def test_success_without_required_artifact_is_failure(tmp_path):
    config = {'phases': [{'name': 'train', 'command': [sys.executable, '-c', 'pass'],
                         'required_outputs': [str(tmp_path / 'missing.pt')]}]}
    path = tmp_path / 'spec.json'
    path.write_text(json.dumps(config))
    assert module.run(path, tmp_path / 'out') == 1
    state = json.loads((tmp_path / 'out/pipeline.json').read_text())
    assert state['phases'][0]['missing_outputs']
    assert not state.get('complete')
