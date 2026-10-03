import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time


def test_real_detached_dispatch_returns_and_rejects_duplicate(tmp_path):
    spec = importlib.util.spec_from_file_location('coverage_dispatch', Path(__file__).with_name('dispatch_fit.py'))
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    marker = tmp_path / 'innocuous-monitor-finished.txt'
    body = f"from pathlib import Path\nPath({str(marker)!r}).write_text('finished')\n"
    code = module.detached_monitor_entrypoint(body, str(tmp_path))
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=10, check=True)
    receipt = json.loads(result.stdout)
    assert receipt['monitor_dispatched'] is True
    assert receipt['experiment_completion_inferred'] is False
    assert receipt['monitor_pid'] > 0
    for _ in range(100):
        if marker.exists():
            break
        time.sleep(0.01)
    assert marker.read_text() == 'finished'
    assert (tmp_path / 'run-v1.monitor.py').read_text() == body
    repeated = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=10)
    assert repeated.returncode != 0
    assert 'FileExistsError' in repeated.stderr
