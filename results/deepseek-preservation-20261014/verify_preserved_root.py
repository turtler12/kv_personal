#!/usr/bin/env python3
"""Verify a quiesced, allowlisted research tree against its fixed private backup.

Default: verification only. --delete-verified unlinks only verified files/links
AFTER the entire nonexcluded tree passes. Never follows links or removes retained
files. A partial deletion after an I/O failure is possible; its verified backups
and manifest remain. Quiescence is an operator assertion, not a filesystem lock.
"""
import argparse
import contextlib
import concurrent.futures
import datetime
import errno
import fnmatch
import hashlib
import json
import os
from pathlib import Path
import socket
import stat
import subprocess
import threading

BASE = Path('/lambda/nfs/host-deepseek-flash/preserved-deepseek-host-20261014')
VOLUME = '8bda2cef-42ed-4795-95a0-2521e0ed8885'
HOST = '209-20-157-40'
ALLOWLIST = frozenset('/home/ubuntu/' + name for name in (
    'dense-latent-replication-20261008', 'onetriangle-model-images-20261010',
    'batch-token-experiment-20260823T204217Z', 'deepseek_fullkv_image',
    'deepseek_latency_campaign', 'onetriangle-qwen-generalization-20261004',
    'onetriangle-inference-endpoint-20261007', 'deepseek-gateway-65321b3',
    'qwen-ministral-long-context-20261007', 'musique-structured-calibration-v1',
    'onetriangle-recovery', 'dense-kv-ablation-20261009', 'deepseek_fullkv_patch',
    'deepseek_kv_transfer_campaign', 'deepseek_ssm_campaign',
    'batch-token-32768-experiment-20260823T210551Z', 'dense-ladder-20261008',
    'cross-family-scale72-20261003', 'apps',
)) | frozenset({'/opt/deepseek-gateway'})
# These are always retained, even if explicitly requested or found in the backup.
PROTECTED_NAMES = {'.ssh', '.cloudflared', '.jupyter', 'authorized_keys',
                   'credentials', 'credentials.json', 'token', 'stored_tokens',
                   'id_rsa', 'id_ed25519', 'id_ecdsa', '.bashrc', '.profile',
                   '.bash_logout', '.zshrc'}
PROTECTED_GLOBS = ('.env', '.env.*', '*.env', '*.pem', '*.key')


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def signature(st):
    return (st.st_dev, st.st_ino, st.st_mode, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def no_symlink_ancestors(path, include_leaf=False):
    path = Path(path)
    for p in reversed((path,) + tuple(path.parents) if include_leaf else tuple(path.parents)):
        s = p.lstat()
        if stat.S_ISLNK(s.st_mode):
            raise ValueError('Symlink path component: ' + str(p))
        if p != path and not stat.S_ISDIR(s.st_mode):
            raise ValueError('Nondirectory path component: ' + str(p))


def mount_paths():
    # mountinfo paths use octal escaping, independent of whitespace in filenames.
    import re
    def unescape(s):
        return re.sub(r'\\([0-7]{3})', lambda m: chr(int(m.group(1), 8)), s)
    return {unescape(line.split()[4]) for line in Path('/proc/self/mountinfo').read_text().splitlines()}


def reject_nested_mounts(root, mounts):
    r = str(root)
    if any(m == r or m.startswith(r + '/') for m in mounts):
        raise ValueError('Mount at or below source root: ' + r)


def is_excluded(relative, source, exclusions):
    if any(part in PROTECTED_NAMES or any(fnmatch.fnmatchcase(part, p) for p in PROTECTED_GLOBS)
           for part in relative.parts):
        return 'protected_credential_or_baseline'
    absolute = source / relative
    if any(absolute == x or x in absolute.parents for x in exclusions):
        return 'explicit_exclusion'
    return None


def load_exclusions(path, source):
    if path is None:
        return frozenset()
    no_symlink_ancestors(path, include_leaf=True)
    values = json.loads(Path(path).read_text())
    if not isinstance(values, list) or any(not isinstance(x, str) for x in values):
        raise ValueError('Exclusions must be a JSON array of exact absolute paths')
    result = set()
    for value in values:
        p = Path(value)
        if not p.is_absolute() or '..' in p.parts or str(p) != value:
            raise ValueError('Noncanonical exclusion path')
        if p == source:
            raise ValueError('Cannot exclude the entire source root')
        if source in p.parents:
            result.add(p)
        elif not any(Path(root) == p or Path(root) in p.parents for root in ALLOWLIST):
            raise ValueError('Exclusion outside research allowlist')
    return frozenset(result)


def inventory(source, exclusions=frozenset()):
    """Read-only tree inventory; links are entries, never traversed."""
    source = Path(source)
    no_symlink_ancestors(source, include_leaf=True)
    if not stat.S_ISDIR(source.lstat().st_mode):
        raise ValueError('Source is not a directory')
    device = source.lstat().st_dev
    records = []
    def walk(directory):
        for p in sorted(directory.iterdir()):
            rel = p.relative_to(source)
            s = p.lstat()
            reason = is_excluded(rel, source, exclusions)
            kind = ('symlink' if stat.S_ISLNK(s.st_mode) else 'file' if stat.S_ISREG(s.st_mode)
                    else 'directory' if stat.S_ISDIR(s.st_mode) else 'unsupported')
            record = {'relative': str(rel), 'kind': kind, 'signature': signature(s)}
            if reason:
                record.update(status='excluded', reason=reason)
            elif s.st_dev != device:
                raise ValueError('Filesystem boundary in source: ' + str(p))
            elif kind == 'symlink':
                record['target'] = os.readlink(p)
            records.append(record)
            if kind == 'directory' and not reason:
                walk(p)
    walk(source)
    return records


@contextlib.contextmanager
def parent_descriptor(path):
    """Open every ancestor with O_NOFOLLOW; pin parent across leaf operations."""
    path = Path(path)
    if not path.is_absolute() or '..' in path.parts:
        raise ValueError('Expected canonical absolute path')
    fd = os.open('/', os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in path.parts[1:-1]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def hash_stable(path, expected):
    no_symlink_ancestors(path)
    with parent_descriptor(path) as parent:
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=parent)
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or signature(before) != tuple(expected):
            raise ValueError('File changed before hashing: ' + str(path))
        h = hashlib.sha256()
        while True:
            chunk = os.read(fd, 8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
        if signature(os.fstat(fd)) != tuple(expected) or signature(path.lstat()) != tuple(expected):
            raise ValueError('File changed during hashing: ' + str(path))
        return h.hexdigest()
    finally:
        os.close(fd)


def verify_tree(source, destination, records, workers=8):
    """Read-only verifier, also usable with isolated temporary test trees."""
    cache, lock = {}, threading.Lock()
    def verify(record):
        row = dict(record)
        if row.get('status') == 'excluded':
            return row
        p, q = source / row['relative'], destination / row['relative']
        try:
            no_symlink_ancestors(p)
            no_symlink_ancestors(q)
            if signature(p.lstat()) != tuple(row['signature']):
                raise ValueError('Source metadata changed')
            target_stat = q.lstat()
            row['backup_signature'] = signature(target_stat)
            if row['kind'] == 'file':
                if not stat.S_ISREG(target_stat.st_mode) or target_stat.st_size != row['signature'][3]:
                    raise ValueError('Backup type/size mismatch')
                key = tuple(row['signature'])
                with lock:
                    creator = key not in cache
                    if creator:
                        cache[key] = concurrent.futures.Future()
                    future = cache[key]
                if creator:
                    try:
                        future.set_result(hash_stable(p, key))
                    except Exception as exc:
                        future.set_exception(exc)
                row['sha256'] = future.result()
                # A cached digest is valid only while this hardlink has the same inode/version.
                if signature(p.lstat()) != key:
                    raise ValueError('Hardlink changed during verification')
                row['backup_sha256'] = hash_stable(q, row['backup_signature'])
                if row['sha256'] != row['backup_sha256']:
                    raise ValueError('SHA256 mismatch')
            elif row['kind'] == 'symlink':
                if not stat.S_ISLNK(target_stat.st_mode) or os.readlink(q) != row['target']:
                    raise ValueError('Symlink target mismatch')
                if os.readlink(p) != row['target']:
                    raise ValueError('Source symlink changed')
            elif row['kind'] == 'directory':
                if not stat.S_ISDIR(target_stat.st_mode):
                    raise ValueError('Backup directory missing or wrong type')
            else:
                raise ValueError('Unsupported source object')
            row['status'] = 'verified'
        except Exception as exc:
            row.update(status='mismatch', error=str(exc))
        return row
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, max(1, workers))) as pool:
        return list(pool.map(verify, records))


def predelete_check(source, destination, records, exclusions):
    if any(r.get('status') not in ('verified', 'excluded') for r in records):
        raise ValueError('Unexpected verification mismatch: no deletion allowed')
    fresh = {r['relative']: r for r in inventory(source, exclusions)}
    if set(fresh) != {r['relative'] for r in records}:
        raise ValueError('Source entry set changed: no deletion allowed')
    for row in records:
        if row['status'] == 'excluded':
            continue
        now = fresh[row['relative']]
        if tuple(now['signature']) != tuple(row['signature']):
            raise ValueError('Source changed after verification: ' + row['relative'])
        q = destination / row['relative']
        no_symlink_ancestors(q)
        if signature(q.lstat()) != tuple(row['backup_signature']):
            raise ValueError('Backup changed after verification: ' + row['relative'])


def delete_verified(source, destination, records, exclusions, audit):
    """Unlink only verified entries after a global fail-closed preflight."""
    predelete_check(source, destination, records, exclusions)
    removed = 0
    for row in records:
        if row['status'] != 'verified' or row['kind'] == 'directory':
            continue
        rel = Path(row['relative'])
        if is_excluded(rel, source, exclusions):
            raise ValueError('Protected entry reached deletion')
        p, q = source / rel, destination / rel
        no_symlink_ancestors(p)
        no_symlink_ancestors(q)
        # An earlier unlink of a sibling hardlink can legitimately change ctime.
        # Never exempt ordinary writes: a changed ctime requires a fresh digest.
        unlink_signature = signature(p.lstat())
        if unlink_signature[:5] != tuple(row['signature'])[:5]:
            raise ValueError('Source changed before unlink: ' + str(p))
        if unlink_signature != tuple(row['signature']):
            if row['kind'] != 'file' or hash_stable(p, unlink_signature) != row['sha256']:
                raise ValueError('Source content/ctime changed before unlink: ' + str(p))
        if signature(q.lstat()) != tuple(row['backup_signature']):
            raise ValueError('Backup changed before unlink: ' + str(q))
        if row['kind'] == 'symlink' and (os.readlink(p) != row['target'] or os.readlink(q) != row['target']):
            raise ValueError('Symlink changed before unlink')
        with parent_descriptor(p) as parent:
            leaf = os.stat(p.name, dir_fd=parent, follow_symlinks=False)
            if signature(leaf) != unlink_signature:
                raise ValueError('Source changed at unlink boundary')
            os.unlink(p.name, dir_fd=parent)
        removed += 1
        audit({'action': 'unlink_verified', 'relative': row['relative'], 'sha256': row.get('sha256')})
    for row in sorted(records, key=lambda r: len(Path(r['relative']).parts), reverse=True):
        if row['status'] != 'verified' or row['kind'] != 'directory':
            continue
        p = source / row['relative']
        no_symlink_ancestors(p, include_leaf=True)
        if p.lstat().st_ino != row['signature'][1] or p.lstat().st_dev != row['signature'][0]:
            raise ValueError('Directory replaced before rmdir')
        try:
            with parent_descriptor(p) as parent:
                leaf = os.stat(p.name, dir_fd=parent, follow_symlinks=False)
                if leaf.st_ino != row['signature'][1] or not stat.S_ISDIR(leaf.st_mode):
                    raise ValueError('Directory changed at rmdir boundary')
                os.rmdir(p.name, dir_fd=parent)
            audit({'action': 'rmdir_empty', 'relative': row['relative']})
        except OSError as exc:
            if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST):
                raise
    # Keep the allowlisted root itself, even if empty.
    return removed


def validate_cli_boundaries(source, destination, marker):
    if str(source) not in ALLOWLIST or '..' in source.parts:
        raise ValueError('Source is outside immutable allowlist')
    expected = BASE / 'files' / str(source).lstrip('/')
    if destination != expected:
        raise ValueError('Destination must be fixed archive/files/sourcepath')
    if socket.gethostname() != HOST:
        raise ValueError('Wrong host')
    for p in (source, destination, BASE, BASE / 'control', marker):
        no_symlink_ancestors(p, include_leaf=True)
    mounts = mount_paths()
    reject_nested_mounts(source, mounts)
    reject_nested_mounts(destination, mounts)
    reject_nested_mounts(BASE / 'control', mounts)
    if source.stat().st_dev == destination.stat().st_dev:
        raise ValueError('Backup must be on separate mounted filesystem')
    mount = json.loads(subprocess.check_output(['findmnt', '-J', '-T', str(BASE)]))['filesystems'][0]
    if mount['source'] != VOLUME or mount['target'] != str(BASE.parent) or mount['fstype'] != 'virtiofs':
        raise ValueError('Unexpected backup mount identity')
    ms = marker.lstat()
    if not stat.S_ISREG(ms.st_mode) or ms.st_mode & 0o077 or ms.st_uid not in (0, source.stat().st_uid):
        raise ValueError('Quiescence marker must be private regular file owned by root/source owner')
    m = json.loads(marker.read_text())
    if m.get('writers_quiesced') is not True or m.get('hostname') != HOST or str(source) not in m.get('roots', []):
        raise ValueError('Missing explicit quiescence assertion for source')
    return signature(ms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--destination', type=Path, help='Must equal fixed archive/files/sourcepath')
    parser.add_argument('--exclusions', type=Path, help='JSON array of exact absolute paths; excluded entries are always retained')
    parser.add_argument('--delete-verified', action='store_true')
    args = parser.parse_args()
    source = args.source
    destination = args.destination or BASE / 'files' / str(source).lstrip('/')
    marker = BASE / 'control' / 'writers-quiesced.json'
    marker_sig = validate_cli_boundaries(source, destination, marker)
    exclusions = load_exclusions(args.exclusions, source)
    os.umask(0o077)
    tag = hashlib.sha256(str(source).encode()).hexdigest()[:16]
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    control = BASE / 'control'
    manifest = control / f'verify-{tag}-{stamp}.jsonl'
    summary_path = control / f'verify-{tag}-status.json'
    summary = {'source': str(source), 'destination': str(destination), 'started_utc': utc(),
               'delete_requested': args.delete_verified, 'manifest': str(manifest), 'phase': 'verifying'}
    def save():
        temp = control / f'.verify-{tag}-{stamp}.tmp'
        with temp.open('w') as stream:
            json.dump(summary, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(summary_path)
    save()
    try:
        records = verify_tree(source, destination, inventory(source, exclusions))
        with manifest.open('x') as stream:
            for row in records:
                stream.write(json.dumps(row) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        summary.update(verified=sum(r['status'] == 'verified' for r in records),
                       excluded=sum(r['status'] == 'excluded' for r in records),
                       mismatched=sum(r['status'] == 'mismatch' for r in records))
        if summary['mismatched']:
            raise ValueError('Root has unexpected mismatches; originals retained')
        # Recheck namespace, mount and marker immediately before optional mutation.
        if validate_cli_boundaries(source, destination, marker) != marker_sig:
            raise ValueError('Quiescence marker changed')
        if args.delete_verified:
            journal = control / f'unlink-{tag}-{stamp}.jsonl'
            summary.update(phase='deleting_verified', deletion_journal=str(journal))
            save()
            with journal.open('x', buffering=1) as stream:
                def audit(event):
                    stream.write(json.dumps(event) + '\n')
                    stream.flush()
                    os.fsync(stream.fileno())
                summary['unlinked'] = delete_verified(source, destination, records, exclusions, audit)
            summary['phase'] = 'verified_files_removed_exclusions_retained'
        else:
            predelete_check(source, destination, records, exclusions)
            summary['phase'] = 'verified_only_no_deletion'
        summary['ended_utc'] = utc()
        save()
        print(json.dumps(summary))
        return 0
    except Exception as exc:
        summary.update(phase='failed_no_further_deletion', error=str(exc), ended_utc=utc())
        save()
        print(json.dumps(summary))
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
