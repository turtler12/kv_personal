"""Bounded local-only CPU runner; prepares grouping evidence, never model cases."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sqlite3
import subprocess
import sys
import time
import traceback

import grouping

HERE = Path(__file__).resolve().parent
GIB = 1024 ** 3
LIMITS = dict(cpus=2, rss_bytes=8 * GIB, address_space_bytes=8 * GIB,
              output_disk_bytes=8 * GIB, wall_seconds=3600, finalization_reserve_seconds=120)


class ResourceStop(RuntimeError):
    pass


def write_json(path, value):
    temporary = Path(str(path) + '.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def file_hash(path, check=lambda: None):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(1024 * 1024):
            check()
            digest.update(block)
    return digest.hexdigest()


def verify_bundle(expected):
    protocol_path = HERE / 'protocol.json'
    grouping.require(file_hash(protocol_path) == expected, 'reviewed protocol SHA256 mismatch')
    protocol = json.loads(protocol_path.read_text())
    for name, checksum in protocol['implementation_sha256'].items():
        grouping.require(Path(name).name == name and file_hash(HERE / name) == checksum, 'immutable implementation changed: ' + name)
    for relative, checksum in protocol['parent_bindings'].items():
        grouping.require(file_hash(HERE / relative) == checksum, 'frozen parent input changed: ' + relative)
    grouping.require(protocol['limits'] == LIMITS, 'frozen resource limits mismatch')
    return protocol


def fingerprint(bindings, check=lambda: None, *, verify_expected=True):
    database = Path(bindings['database']['path'])
    grouping.require(database.is_absolute(), 'absolute input database path required')
    journal = {str(database) + suffix: Path(str(database) + suffix).exists()
               for suffix in ('-journal', '-wal', '-shm')}
    grouping.require(not any(journal.values()), 'input SQLite must be closed and have no journal/WAL/SHM')
    files, seen = {}, set()
    for item in [bindings['database'], *bindings['sidecars']]:
        path = Path(item['path'])
        grouping.require(path.is_absolute() and not path.is_symlink() and path.is_file(), 'input must be an absolute regular file')
        resolved = str(path.resolve())
        grouping.require(resolved not in seen, 'duplicate input binding')
        seen.add(resolved)
        checksum = file_hash(path, check)
        files[resolved] = dict(sha256=checksum, size_bytes=path.stat().st_size)
        if verify_expected:
            grouping.require(checksum == item['sha256'], 'input file changed: ' + str(path))
    return dict(files=files, sqlite_sidecars_absent=journal)


class Budget:
    def __init__(self, output, started):
        self.output, self.started, self.last_disk = Path(output), started, 0.

    def check(self, pending_disk=0, finalizing=False):
        elapsed = time.monotonic() - self.started
        cutoff = LIMITS['wall_seconds'] - (0 if finalizing else LIMITS['finalization_reserve_seconds'])
        if elapsed >= cutoff:
            raise ResourceStop('wall-clock bound reached')
        # Linux reports ru_maxrss in KiB; worker admission refuses other platforms.
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 >= LIMITS['rss_bytes']:
            raise ResourceStop('RSS cap reached')
        now = time.monotonic()
        if pending_disk or now - self.last_disk >= .5:
            self.last_disk = now
            occupied = sum(p.stat().st_size for p in self.output.rglob('*') if p.is_file())
            if occupied + pending_disk + 64 * 1024 ** 2 >= LIMITS['output_disk_bytes']:
                raise ResourceStop('output/scratch disk cap reached (64 MiB receipt reserve)')


def restrict_worker():
    grouping.require(sys.platform.startswith('linux') and hasattr(os, 'sched_setaffinity'), 'bounded production runner requires Linux CPU affinity')
    allowed = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, allowed[:LIMITS['cpus']])
    for kind, bound in ((resource.RLIMIT_AS, LIMITS['address_space_bytes']),
                        (resource.RLIMIT_RSS, LIMITS['rss_bytes']),
                        (resource.RLIMIT_FSIZE, LIMITS['output_disk_bytes']),
                        (resource.RLIMIT_CPU, LIMITS['wall_seconds'])):
        resource.setrlimit(kind, (bound, bound))

    def deny_network(event, args):
        if event.startswith('socket.') or event in ('subprocess.Popen', 'os.system', 'os.posix_spawn'):
            raise PermissionError('network and child process operations forbidden in grouping worker')
    sys.addaudithook(deny_network)


def worker(config):
    restrict_worker()
    output = Path(config['output_dir'])
    budget = Budget(output, config['started_monotonic'])
    bindings, before, after, db = None, None, None, None
    receipt = dict(status='failed', input_unchanged_verified=False, final_split_created=False,
                   model_cases_emitted=False, gpu_work_performed=False, network_work_performed=False)
    try:
        protocol = verify_bundle(config['protocol_sha256'])
        grouping.require(config['bindings_sha256'] == protocol['input_bindings_sha256'], 'input inventory differs from frozen protocol')
        raw = Path(config['bindings']).read_bytes()
        grouping.require(grouping.sha(raw) == config['bindings_sha256'], 'reviewed input bindings changed')
        bindings = json.loads(raw)
        grouping.require(type(bindings.get('sidecars')) is list and bool(bindings['sidecars']), 'explicit source policy/metadata sidecar bindings required')
        before = fingerprint(bindings, budget.check)
        write_json(output / 'input-before.json', before)
        database = Path(bindings['database']['path']).resolve()
        grouping.require(database != output and output not in database.parents and database.parent != output,
                         'input database must be outside fresh output directory')
        db = sqlite3.connect(database.as_uri() + '?mode=ro&immutable=1', uri=True)
        db.execute('PRAGMA query_only=ON')
        db.execute('PRAGMA cache_size=-16384')
        db.set_progress_handler(lambda: (budget.check() or 0), 10000)
        helpers = grouping.pinned_helpers(HERE.parent / 'nq-prefix-eligibility-v003')
        result = grouping.audit_database(db, output, helpers, check=budget.check)
        result.update(protocol_sha256=config['protocol_sha256'], bindings_sha256=config['bindings_sha256'],
                      input_fingerprint=before)
        write_json(output / 'grouping-result.pending.json', result)
        receipt.update(status='complete', source_records=result['source_records'],
                       exact_near_duplicate_edges=result['exact_near_duplicate_edges'])
    except BaseException as exc:
        receipt.update(status='resource_stopped' if isinstance(exc, (ResourceStop, MemoryError)) else 'failed',
                       error=type(exc).__name__ + ': ' + str(exc), traceback=traceback.format_exc()[-8192:])
    finally:
        if db is not None:
            db.close()
        try:
            if bindings is not None:
                after = fingerprint(bindings, lambda: budget.check(finalizing=True), verify_expected=False)
                write_json(output / 'input-after.json', after)
            receipt['input_unchanged_verified'] = before is not None and before == after
        except BaseException as exc:
            receipt.update(input_unchanged_verified=False, finalization_error=type(exc).__name__ + ': ' + str(exc))
        if not receipt['input_unchanged_verified']:
            receipt['status'] = 'failed'
        receipt.update(elapsed_seconds=time.monotonic() - config['started_monotonic'],
                       max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                       protocol_sha256=config['protocol_sha256'], bindings_sha256=config['bindings_sha256'])
        if receipt['status'] == 'complete':
            try:
                result_sha = file_hash(output / 'grouping-result.pending.json', lambda: budget.check(finalizing=True))
                budget.check(finalizing=True)
                (output / 'grouping-result.pending.json').replace(output / 'grouping-result.json')
                receipt['grouping_result_sha256'] = result_sha
            except BaseException as exc:
                receipt.update(status='failed', finalization_error=type(exc).__name__ + ': ' + str(exc))
        write_json(output / 'worker-status.json', receipt)
    return 0 if receipt['status'] == 'complete' else 1


def supervise(args):
    # Fresh directory prevents overwrite/retry and preserves partial artifacts.
    started = time.monotonic()
    output = args.output_dir.resolve()
    output.mkdir(parents=False, exist_ok=False)
    config = dict(output_dir=str(output), bindings=str(args.bindings.resolve()), bindings_sha256=args.bindings_sha256,
                  protocol_sha256=args.protocol_sha256, started_monotonic=started)
    write_json(output / 'execution.json', config)
    receipt = dict(status='failed', limits=LIMITS, final_split_created=False,
                   model_cases_emitted=False, started_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
    child = None
    try:
        verify_bundle(args.protocol_sha256)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', HIP_VISIBLE_DEVICES='', OMP_NUM_THREADS='2',
                   MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false',
                   SQLITE_TMPDIR=str(output), TMPDIR=str(output), PYTHONDONTWRITEBYTECODE='1')
        with (output / 'worker.log').open('xb') as log:
            child = subprocess.Popen([sys.executable, '-u', str(HERE / 'run_audit.py'), '--worker', str(output / 'execution.json')],
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=env,
                                     start_new_session=True)
            receipt.update(status='running', worker_pid=child.pid)
            write_json(output / 'supervisor-status.json', receipt)
            remaining = max(0, LIMITS['wall_seconds'] - (time.monotonic() - started))
            try:
                code = child.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                code = child.wait()
                receipt['error'] = 'hard 3600-second wall limit killed worker; preserved partial artifacts, no completion claim'
            receipt.update(status='complete' if code == 0 else 'failed', returncode=code)
    except BaseException as exc:
        receipt.update(status='failed', error=type(exc).__name__ + ': ' + str(exc))
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
    receipt.update(elapsed_seconds=time.monotonic() - started)
    write_json(output / 'supervisor-status.json', receipt)
    print(json.dumps(receipt))
    return 0 if receipt['status'] == 'complete' else 1


def main():
    if len(sys.argv) == 3 and sys.argv[1] == '--worker':
        return worker(json.loads(Path(sys.argv[2]).read_text()))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bindings', required=True, type=Path)
    parser.add_argument('--bindings-sha256', required=True)
    parser.add_argument('--protocol-sha256', required=True)
    parser.add_argument('--output-dir', required=True, type=Path)
    return supervise(parser.parse_args())


if __name__ == '__main__':
    raise SystemExit(main())
