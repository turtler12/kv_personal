"""Exercise the failure and detection cases used by the login worker."""

import argparse
import os
import tarfile
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import backup_queue as queue
import backup_run
from completed_runs import completed


class QueueTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        state = patch.object(queue, "STATE", self.base / "state")
        state.start()
        self.addCleanup(state.stop)
        github = patch.object(backup_run, "GitHub")
        github.start()
        self.addCleanup(github.stop)
        self.conn = queue.database()
        self.addCleanup(self.conn.close)
        self.root = self.base / "runs"
        self.root.mkdir()
        self.stamp = time.time_ns() - 300_000_000_000

    def mark(self, relative, name, text):
        folder = self.root / relative
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / name
        path.write_text(text)
        os.utime(path, ns=(self.stamp, self.stamp))
        return folder

    def test_discovers_only_complete_project_outputs(self):
        valid = self.mark("inkling-a/ridge", "index.json", '{"complete":true}')
        ready = self.mark("inkling-b/answers", ".kv-backup-ready", "")
        self.mark("inkling-b/pending", "complete.json", '{"complete":false}')
        self.mark("other-project/run", "complete.json", "{}")
        self.mark("inkling-a/half-written", "complete.json", "{")
        fresh = self.mark("inkling-a/new", "complete.json", "{}")
        (fresh / "complete.json").touch()
        (self.root / "inkling-a/link").symlink_to(self.root / "other-project")
        self.assertEqual(
            completed(self.root, ["inkling-*"], self.stamp - 1),
            [(str(valid), self.stamp), (str(ready), self.stamp)],
        )

    def test_discovery_does_not_reset_receipt(self):
        self.mark("run", "complete.json", "{}")
        self.conn.execute(
            "INSERT INTO watches VALUES(?,?,?,?,?)", (str(self.root), "", "[]", 0, "")
        )
        self.assertEqual(queue.discover(self.conn), 0)
        self.conn.execute("UPDATE jobs SET status='verified'")
        self.assertEqual(queue.discover(self.conn), 0)
        rows = self.conn.execute("SELECT status FROM jobs").fetchall()
        self.assertEqual([row[0] for row in rows], ["verified"])

    def test_conflicting_tag_does_not_replace_source_and_failure_retries(self):
        first = self.mark("a", "complete.json", "{}")
        second = self.mark("b", "complete.json", "{}")
        args = argparse.Namespace(tag="sample", ssh="", root=str(first))
        queue.enqueue(self.conn, args)
        args.root = str(second)
        with self.assertRaises(ValueError):
            queue.enqueue(self.conn, args)
        with patch.object(queue, "process", side_effect=OSError("offline")):
            self.assertEqual(queue.drain(self.conn), 1)
        self.assertEqual(
            tuple(self.conn.execute("SELECT source,status FROM jobs").fetchone()),
            (str(first.resolve()), "retry"),
        )
        with patch.object(queue, "process", return_value="remote release"):
            self.assertEqual(queue.drain(self.conn), 0)
        self.assertEqual(
            self.conn.execute("SELECT status FROM jobs").fetchone()[0], "verified"
        )

    def test_public_destination_blocks_new_work(self):
        with (
            patch.object(
                backup_run, "GitHub", side_effect=backup_run.DestinationError("public")
            ),
            patch.object(queue.subprocess, "run") as notify,
            patch.object(queue, "process") as process,
        ):
            self.assertEqual(queue.drain(self.conn), 1)
            self.assertEqual(queue.drain(self.conn), 1)
            process.assert_not_called()
            self.assertLessEqual(notify.call_count, 1)
            self.assertEqual(
                self.conn.execute("SELECT detail FROM destination").fetchone()[0],
                "public",
            )

    def test_tar_is_deterministic_and_respects_source_exclusions(self):
        folder = self.mark("small/empty", ".kv-backup-ready", "")
        (folder / ".kv-backup-ready").unlink()
        source = folder.parent
        (source / "weights").write_bytes(b"sample payload")
        (source / ".env").write_text("test fixture")
        snapshot = backup_run.inventory(source)
        first = self.base / "first.tar"
        second = self.base / "second.tar"
        queue.make_tar(source, snapshot, first)
        queue.make_tar(source, snapshot, second)
        self.assertEqual(first.read_bytes(), second.read_bytes())
        with tarfile.open(first) as archive:
            self.assertEqual(archive.getnames(), ["empty", "weights"])
            self.assertEqual(archive.extractfile("weights").read(), b"sample payload")


if __name__ == "__main__":
    unittest.main()
