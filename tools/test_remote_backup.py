"""Offline streaming, interrupted upload, layout, mutation, and restoration checks."""

import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import backup_queue as queue
import backup_run as backup
import remote_backup as remote
from test_backup_run import MemoryGitHub


@contextlib.contextmanager
def local_worker(host, root, mode, **parameters):
    """Exercise the actual dependency-free SSH program through local pipes."""
    process = subprocess.Popen(
        [sys.executable, "-c", remote.remote_program()],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        process.stdin.write(backup.encoded({"root": root, "mode": mode, **parameters}))
        process.stdin.close()
        yield process.stdout
        error = process.stderr.read().decode()
        if process.wait() != 0:
            raise backup.BackupError(error)
    finally:
        process.stdout.close()
        process.stderr.close()
        if process.poll() is None:
            process.kill()
            process.wait()


class RemoteTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        self.root = self.base / "run"
        self.root.mkdir()
        (self.root / "z").mkdir()
        (self.root / "a").mkdir()
        (self.root / "a/x").write_bytes(b"weights" * 2000)
        (self.root / "a.txt").write_text("sort order")
        (self.root / "execute").write_text("#!/bin/sh\n")
        (self.root / "execute").chmod(0o755)
        (self.root / ".env").write_text("fixture credential")
        (self.root / ".git").mkdir()
        (self.root / ".git/config").write_text("fixture secret")
        self.github = MemoryGitHub()
        self.addCleanup(patch.stopall)
        patch.object(remote, "remote_pipe", side_effect=local_worker).start()
        patch.object(remote, "DISK_RESERVE", 0).start()
        self.quiet = contextlib.redirect_stdout(io.StringIO())
        self.quiet.__enter__()
        self.addCleanup(self.quiet.__exit__, None, None, None)

    def publish(self):
        return remote.publish(
            "fixture", str(self.root), "test", self.base, self.github, 4096
        )

    def test_adaptive_chunk_size_boundaries_without_large_files(self):
        slots = backup.MAX_RELEASE_ASSETS - 1
        default = backup.DEFAULT_CHUNK_SIZE
        maximum = backup.MAX_CHUNK_SIZE
        mib = 1024**2
        self.assertEqual(backup.choose_chunk_size(0), default)
        self.assertEqual(backup.choose_chunk_size(slots * default), default)
        self.assertEqual(backup.choose_chunk_size(slots * default + 1), default + mib)
        self.assertEqual(backup.choose_chunk_size(slots * maximum), maximum)
        self.assertEqual(backup.choose_chunk_size(slots * maximum + 1), maximum)
        for estimate in (300 * 1024**3, 500 * 1024**3, 1000 * 1024**3):
            chunk = backup.choose_chunk_size(estimate)
            self.assertLessEqual((estimate + chunk - 1) // chunk, slots)
            self.assertLessEqual(chunk, maximum)

    def test_manifest_accepts_maximum_chunk_but_rejects_larger(self):
        item = {
            "path": "run-files.tar",
            "mode": 0o600,
            "sha256": "0" * 64,
            "bytes": backup.MAX_CHUNK_SIZE,
            "chunks": [{"sha256": "0" * 64, "bytes": backup.MAX_CHUNK_SIZE}],
        }
        manifest = {
            "format": backup.FORMAT,
            "repository": backup.REPOSITORY,
            "directories": [],
            "files": [item],
        }
        backup.validate_manifest(manifest)
        item["bytes"] += 1
        item["chunks"][0]["bytes"] += 1
        with self.assertRaisesRegex(backup.BackupError, "Invalid chunk"):
            backup.validate_manifest(manifest)

    def test_adaptive_publish_and_restore_with_reduced_threshold(self):
        with (
            patch.object(backup, "DEFAULT_CHUNK_SIZE", 4096),
            patch.object(backup, "MAX_RELEASE_ASSETS", 3),
            patch.object(
                self.github,
                "release",
                side_effect=lambda tag: (
                    dict(self.github.saved_release)
                    if self.github.saved_release
                    else None
                ),
            ),
        ):
            manifest = remote.publish(
                "fixture", str(self.root), "test", self.base, self.github
            )
            self.assertGreater(manifest["chunk_bytes"], 4096)
            backup.restore("test", self.base / "adaptive-restored", self.github)
        with tarfile.open(self.base / "adaptive-restored/run-files.tar") as archive:
            self.assertEqual(archive.extractfile("a/x").read(), b"weights" * 2000)

    def test_auto_retry_honors_original_explicit_chunk_boundaries(self):
        original = self.publish()
        with patch.object(
            remote, "preflight", side_effect=AssertionError("Must honor saved manifest")
        ):
            resumed = remote.publish(
                "fixture", str(self.root), "test", self.base, self.github
            )
        self.assertEqual(resumed, original)

    def test_resume_restore_and_bounded_staging(self):
        observed = []
        original = self.github.upload

        def upload(release, path, kind, digest, size, known):
            observed.append(sum(p.stat().st_size for p in path.parent.iterdir()))
            return original(release, path, kind, digest, size, known)

        self.github.upload = upload
        self.github.fail_after = 2
        with self.assertRaisesRegex(backup.BackupError, "Interrupted"):
            self.publish()
        self.assertTrue(self.github.saved_release["draft"])
        self.assertFalse(list(self.base.glob("kv-remote-chunk-*")))
        self.github.fail_after = None
        manifest = self.publish()
        uploads = self.github.uploads
        self.assertEqual(self.publish(), manifest)
        self.assertEqual(uploads, self.github.uploads)
        self.assertLessEqual(max(observed), 4096 + len(backup.encoded(manifest)))
        output = self.base / "restored"
        backup.restore("test", output, self.github)
        with tarfile.open(output / "run-files.tar") as archive:
            self.assertEqual(
                set(archive.getnames()), {"a", "z", "a/x", "a.txt", "execute"}
            )
            self.assertEqual(archive.extractfile("a/x").read(), b"weights" * 2000)
            self.assertEqual(archive.getmember("execute").mode, 0o755)
            self.assertTrue(archive.getmember("z").isdir())
        self.assertEqual(manifest["excluded_paths"], [".env", ".git"])

    def test_source_change_after_inspection_blocks_publication(self):
        def mutate(kind):
            if kind == "manifest":
                (self.root / "a/x").write_bytes(b"different")

        self.github.after_upload = mutate
        with self.assertRaises(backup.BackupError):
            self.publish()
        self.assertTrue(self.github.saved_release["draft"])
        self.github.after_upload = None
        with self.assertRaisesRegex(backup.BackupError, "Different snapshot"):
            self.publish()

    def test_new_file_during_upload_blocks_publication(self):
        def mutate(kind):
            if kind == "chunk":
                (self.root / "new-file").write_text("new")

        self.github.after_upload = mutate
        with self.assertRaises(backup.BackupError):
            self.publish()
        self.assertTrue(self.github.saved_release["draft"])

    def test_changed_bytes_same_size_and_mtime_rejected(self):
        def mutate(kind):
            if kind == "manifest":
                target = self.root / "a/x"
                original = target.stat()
                target.write_bytes(b"changed" * 2000)
                os.utime(target, ns=(original.st_atime_ns, original.st_mtime_ns))

        self.github.after_upload = mutate
        with self.assertRaises(backup.BackupError):
            self.publish()
        self.assertTrue(self.github.saved_release["draft"])

    def test_symlink_and_ancestor_symlink_rejected(self):
        (self.root / "outside").symlink_to(self.base)
        with self.assertRaisesRegex(backup.BackupError, "Symlink"):
            remote.preflight("fixture", str(self.root))
        (self.root / "outside").unlink()
        alias = self.base / "alias"
        alias.symlink_to(self.root)
        with self.assertRaisesRegex(backup.BackupError, "without symlinks"):
            remote.preflight("fixture", str(alias / "a"))

    def test_asset_capacity_and_local_disk_fail_before_draft(self):
        with patch.object(backup, "MAX_RELEASE_ASSETS", 1):
            with self.assertRaisesRegex(backup.BackupError, "1,000"):
                self.publish()
        self.assertIsNone(self.github.saved_release)
        with patch.object(
            remote.shutil, "disk_usage", return_value=type("Usage", (), {"free": 1})()
        ):
            with self.assertRaisesRegex(backup.BackupError, "free disk"):
                self.publish()
        self.assertIsNone(self.github.saved_release)

    def test_preflight_and_reduced_thresholds(self):
        info = remote.preflight("fixture", str(self.root))
        self.assertEqual(info["bytes"], 14020)
        self.assertTrue(remote.should_stream(info, 10**9, threshold=100))
        self.assertTrue(remote.should_stream(info, 100, threshold=10**9, reserve=0))
        self.assertFalse(remote.should_stream(info, 10**9, threshold=10**9, reserve=0))

    def test_queue_routes_large_jobs_and_persists_layout(self):
        job = {"tag": "large", "host": "fixture", "source": str(self.root)}
        state = self.base / "state"
        state.mkdir()
        with (
            patch.object(queue, "STATE", state),
            patch.object(backup, "GitHub", return_value=self.github),
            patch.object(self.github, "release", return_value=None),
            patch.object(remote, "should_stream", return_value=True),
            patch.object(remote, "publish") as publish,
            patch.object(queue, "remote_mirror") as mirror,
        ):
            queue.process(job)
            publish.assert_called_once()
            mirror.assert_not_called()
        with (
            patch.object(queue, "STATE", state),
            patch.object(remote, "should_stream", return_value=False),
        ):
            self.assertEqual(queue.remote_layout(job, state / "absent"), "stream")

    def test_legacy_mirror_low_disk_fails_without_rsync(self):
        state = self.base / "state"
        spool = state / "remote-staging/legacy"
        spool.mkdir(parents=True)
        (spool / "partial").write_bytes(b"safe")
        job = {"tag": "legacy", "host": "fixture", "source": str(self.root)}
        with (
            patch.object(queue, "STATE", state),
            patch.object(remote, "should_stream", return_value=True),
            patch.object(queue, "remote_mirror") as mirror,
        ):
            with self.assertRaisesRegex(ValueError, "legacy mirrored retry"):
                queue.process(job)
            mirror.assert_not_called()
        self.assertEqual((spool / "partial").read_bytes(), b"safe")

    def test_small_remote_job_keeps_original_mirror_path(self):
        state = self.base / "state"
        state.mkdir()
        job = {"tag": "small", "host": "fixture", "source": str(self.root)}
        with (
            patch.object(queue, "STATE", state),
            patch.object(backup, "GitHub", return_value=self.github),
            patch.object(self.github, "release", return_value=None),
            patch.object(remote, "should_stream", return_value=False),
        ):
            self.assertEqual(queue.remote_layout(job, state / "absent"), "mirror")

    def test_mutation_during_first_hash_pass_rejected(self):
        snapshot = backup.inventory(self.root)
        sink = remote.TarDigest(4096)
        original = sink.write
        changed = False

        def write(data):
            nonlocal changed
            if not changed:
                changed = True
                (self.root / "a/x").write_bytes(b"changed")
            return original(data)

        sink.write = write
        with self.assertRaisesRegex(backup.BackupError, "Source changed"):
            remote.write_tar(self.root, snapshot, sink)

    def test_truncated_remote_stream_never_publishes(self):
        @contextlib.contextmanager
        def truncated(host, root, mode, **parameters):
            if mode == "stream":
                yield io.BytesIO(b"short")
            else:
                with local_worker(host, root, mode, **parameters) as stream:
                    yield stream

        with patch.object(remote, "remote_pipe", side_effect=truncated):
            with self.assertRaisesRegex(backup.BackupError, "truncated"):
                self.publish()
        self.assertTrue(self.github.saved_release["draft"])

    def test_existing_stream_manifest_recovers_lost_layout_receipt(self):
        self.publish()
        state = self.base / "state"
        state.mkdir()
        job = {"tag": "test", "host": "fixture", "source": str(self.root)}
        with (
            patch.object(queue, "STATE", state),
            patch.object(backup, "GitHub", return_value=self.github),
            patch.object(remote, "should_stream", return_value=False),
        ):
            self.assertEqual(queue.remote_layout(job, state / "absent"), "stream")
            receipt = json.loads((state / "remote-layout/test.json").read_bytes())
            self.assertEqual(receipt["mode"], "stream")


if __name__ == "__main__":
    unittest.main()
