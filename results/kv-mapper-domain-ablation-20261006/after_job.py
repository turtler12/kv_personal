"""Start one task-owned GPU queue only after its prerequisite succeeds."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

ROOT = Path('/home/ubuntu/kv-domain-ablation-20261006')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dependency', required=True)
    parser.add_argument('--queue', type=Path, required=True)
    parser.add_argument('--sha256', required=True)
    args = parser.parse_args()
    if not args.dependency.replace('-', '').isalnum():
        raise ValueError('invalid dependency')
    if args.queue.resolve().parent != ROOT or hashlib.sha256(args.queue.read_bytes()).hexdigest() != args.sha256:
        raise ValueError('invalid queue path/hash')
    status_path = ROOT / 'jobs' / args.dependency / 'status.json'
    deadline = time.monotonic() + 14400
    while time.monotonic() < deadline:
        if status_path.exists():
            phase = json.loads(status_path.read_text()).get('phase')
            if phase == 'complete':
                time.sleep(1)
                subprocess.run(['python3', str(ROOT/'remote_supervisor.py'),
                    '--queue', str(args.queue), '--sha256', args.sha256], check=True)
                return
            if phase in ('failed', 'interrupted'):
                raise RuntimeError('prerequisite did not succeed: '+phase)
        time.sleep(5)
    raise TimeoutError('prerequisite did not complete within four hours')

if __name__ == '__main__':
    main()
