"""Local temporary-tree tests only; never invokes the production CLI."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

spec = importlib.util.spec_from_file_location('preserve', Path(__file__).with_name('verify_preserved_root.py'))
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)


class VerificationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        # Resolve macOS /var -> /private/var before testing strict ancestor checks.
        base = Path(self.tmp.name).resolve()
        self.source, self.backup = base / 'source', base / 'backup'
        self.source.mkdir()
        self.backup.mkdir()

    def pair(self, rel, content=b'preserve me'):
        for root in (self.source, self.backup):
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(content)

    def verify(self, exclusions=frozenset()):
        return v.verify_tree(self.source, self.backup, v.inventory(self.source, exclusions))

    def test_verify_only_changes_nothing(self):
        self.pair('nested/model.pt')
        rows = self.verify()
        self.assertTrue(all(r['status'] == 'verified' for r in rows))
        self.assertEqual((self.source / 'nested/model.pt').read_bytes(), b'preserve me')

    def test_deletes_only_verified_leaves_and_empty_directories(self):
        self.pair('nested/model.pt')
        rows = self.verify()
        journal = []
        self.assertEqual(v.delete_verified(self.source, self.backup, rows, frozenset(), journal.append), 1)
        self.assertFalse((self.source / 'nested').exists())
        self.assertTrue(self.source.is_dir())
        self.assertTrue((self.backup / 'nested/model.pt').exists())

    def test_one_mismatch_blocks_every_unlink(self):
        self.pair('good.pt')
        self.pair('bad.pt')
        (self.backup / 'bad.pt').write_bytes(b'bad version')
        rows = self.verify()
        with self.assertRaises(ValueError):
            v.delete_verified(self.source, self.backup, rows, frozenset(), lambda _: None)
        self.assertTrue((self.source / 'good.pt').exists())

    def test_same_size_hash_mismatch_blocks(self):
        self.pair('a', b'aaa')
        (self.backup / 'a').write_bytes(b'bbb')
        self.assertEqual(self.verify()[0]['status'], 'mismatch')

    def test_missing_backup_blocks(self):
        (self.source / 'a').write_bytes(b'a')
        self.assertEqual(self.verify()[0]['status'], 'mismatch')

    def test_explicit_and_credential_exclusions_survive(self):
        self.pair('dir/good')
        (self.source / 'dir/.env').write_bytes(b'secret-like fixture')
        (self.source / 'dir/omit').write_bytes(b'not backed up')
        exclusions = frozenset({self.source / 'dir/omit'})
        rows = self.verify(exclusions)
        v.delete_verified(self.source, self.backup, rows, exclusions, lambda _: None)
        self.assertTrue((self.source / 'dir/.env').exists())
        self.assertTrue((self.source / 'dir/omit').exists())
        self.assertTrue((self.source / 'dir').is_dir())

    def test_symlink_compares_target_and_unlinks_without_dereference(self):
        outside = self.source.parent / 'outside'
        outside.write_bytes(b'keep')
        for root in (self.source, self.backup):
            (root / 'link').symlink_to(outside)
        rows = self.verify()
        v.delete_verified(self.source, self.backup, rows, frozenset(), lambda _: None)
        self.assertEqual(outside.read_bytes(), b'keep')
        self.assertTrue((self.backup / 'link').is_symlink())

    def test_symlink_target_mismatch_blocks(self):
        (self.source / 'link').symlink_to('a')
        (self.backup / 'link').symlink_to('b')
        self.assertEqual(self.verify()[0]['status'], 'mismatch')

    def test_backup_symlink_ancestor_is_rejected(self):
        (self.source / 'dir').mkdir()
        (self.source / 'dir/a').write_bytes(b'a')
        (self.backup / 'dir').symlink_to(self.source / 'dir')
        self.assertTrue(any(r['status'] == 'mismatch' for r in self.verify()))

    def test_mutation_after_verify_blocks_all_deletion(self):
        self.pair('good')
        rows = self.verify()
        (self.source / 'new').write_bytes(b'new writer')
        with self.assertRaises(ValueError):
            v.delete_verified(self.source, self.backup, rows, frozenset(), lambda _: None)
        self.assertTrue((self.source / 'good').exists())

    def test_backup_replaced_after_verify_blocks(self):
        self.pair('good')
        rows = self.verify()
        (self.backup / 'good').unlink()
        (self.backup / 'good').write_bytes(b'preserve me')
        with self.assertRaises(ValueError):
            v.delete_verified(self.source, self.backup, rows, frozenset(), lambda _: None)

    def test_hardlinks_hash_source_once_and_delete_safely(self):
        self.pair('a')
        os.link(self.source / 'a', self.source / 'b')
        os.link(self.backup / 'a', self.backup / 'b')
        real = v.hash_stable
        with mock.patch.object(v, 'hash_stable', wraps=real) as hashed:
            rows = self.verify()
        source_calls = [c for c in hashed.call_args_list if self.source in c.args[0].parents]
        self.assertEqual(len(source_calls), 1)
        self.assertEqual(v.delete_verified(self.source, self.backup, rows, frozenset(), lambda _: None), 2)

    def test_same_size_write_with_restored_mtime_during_deletion_is_retained(self):
        self.pair('a', b'first')
        self.pair('z', b'original')
        rows = self.verify()
        before = (self.source / 'z').stat()
        def hostile_writer(event):
            if event['relative'] == 'a':
                (self.source / 'z').write_bytes(b'modified')
                os.utime(self.source / 'z', ns=(before.st_atime_ns, before.st_mtime_ns))
        with self.assertRaises(ValueError):
            v.delete_verified(self.source, self.backup, rows, frozenset(), hostile_writer)
        self.assertEqual((self.source / 'z').read_bytes(), b'modified')
        self.assertEqual((self.backup / 'z').read_bytes(), b'original')

    def test_replaced_symlink_ancestor_during_deletion_cannot_touch_outside(self):
        self.pair('a', b'first')
        self.pair('z/keep', b'inside')
        outside = self.source.parent / 'outside'
        outside.mkdir()
        (outside / 'keep').write_bytes(b'outside')
        rows = self.verify()
        def hostile_writer(event):
            if event['relative'] == 'a':
                (self.source / 'z').rename(self.source.parent / 'moved')
                (self.source / 'z').symlink_to(outside)
        with self.assertRaises((ValueError, OSError)):
            v.delete_verified(self.source, self.backup, rows, frozenset(), hostile_writer)
        self.assertEqual((outside / 'keep').read_bytes(), b'outside')
        self.assertEqual((self.source.parent / 'moved/keep').read_bytes(), b'inside')
        with self.assertRaises(OSError):
            with v.parent_descriptor(self.source / 'z/keep'):
                self.fail('O_NOFOLLOW must reject the replaced ancestor')

    def test_mount_and_cli_scope_guards(self):
        with self.assertRaises(ValueError):
            v.reject_nested_mounts(self.source, {str(self.source / 'mounted')})
        with self.assertRaises(ValueError):
            v.validate_cli_boundaries(Path('/home/ubuntu'), self.backup, self.source / 'marker')
        with self.assertRaises(ValueError):
            v.validate_cli_boundaries(Path(next(iter(v.ALLOWLIST))), self.backup, self.source / 'marker')

    def test_unsupported_fifo_is_not_deleted(self):
        os.mkfifo(self.source / 'fifo')
        rows = self.verify()
        self.assertEqual(rows[0]['status'], 'mismatch')

    def test_exclusion_cannot_hide_entire_root(self):
        p = self.source.parent / 'excluded.json'
        p.write_text(json.dumps([str(self.source)]))
        with self.assertRaises(ValueError):
            v.load_exclusions(p, self.source)


if __name__ == '__main__':
    unittest.main()
