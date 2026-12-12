"""Offline regression tests for interrupted and verified run backups."""

import contextlib
import hashlib
import io
from pathlib import Path
import tempfile
import tarfile
import unittest
from unittest.mock import Mock, patch

import requests

import backup_run as backup


class Response:
    def __init__(self, value, status_code=200):
        self.value = value
        self.status_code = status_code

    def json(self):
        return self.value


class MemoryGitHub:
    def require_private(self):
        pass

    find_asset = staticmethod(backup.GitHub.find_asset)

    def __init__(self):
        self.saved_release = None
        self.stored = []
        self.payloads = {}
        self.uploads = 0
        self.fail_after = None
        self.after_upload = None
        self.corrupt_download = False

    def obtain_release(self, tag, digest):
        body = backup.FORMAT + "\nManifest SHA256 " + digest
        if self.saved_release is None:
            self.saved_release = {
                "draft": True,
                "body": body,
                "url": "release",
                "html_url": "private-release",
                "assets_url": "assets",
                "upload_url": "upload",
            }
        if self.saved_release["body"] != body:
            raise backup.BackupError("Different snapshot")
        return dict(self.saved_release)

    def release(self, tag):
        return dict(self.saved_release) if self.saved_release else None

    def assets(self, release):
        return [dict(asset) for asset in self.stored]

    def upload(self, release, path, kind, digest, size, known):
        asset = self.find_asset(self.stored, kind, digest, size)
        if asset:
            return asset
        if self.fail_after is not None and self.uploads >= self.fail_after:
            raise backup.BackupError("Interrupted upload")
        data = path.read_bytes()
        assert hashlib.sha256(data).hexdigest() == digest
        name = kind + "-" + digest + "-attempt"
        asset = {
            "name": name,
            "digest": "sha256:" + digest,
            "size": size,
            "state": "uploaded",
            "url": name,
        }
        self.payloads[name] = data
        self.stored.append(asset)
        known.append(asset)
        self.uploads += 1
        if self.after_upload:
            self.after_upload(kind)
        return asset

    def request(self, method, url, **kwargs):
        assert method == "PATCH"
        self.saved_release["draft"] = False
        return Response(dict(self.saved_release))

    def download(self, asset, path):
        data = self.payloads[asset["name"]]
        if self.corrupt_download and asset["name"].startswith("chunk-"):
            data = b"wrong"
        path.write_bytes(data)


class BackupTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.base = Path(self.temporary.name)
        self.root = self.base / "run"
        self.root.mkdir()
        self.github = MemoryGitHub()
        self.quiet = contextlib.redirect_stdout(io.StringIO())
        self.quiet.__enter__()

    def tearDown(self):
        self.quiet.__exit__(None, None, None)
        self.temporary.cleanup()

    def publish(self):
        return backup.publish(self.root, "run-test", chunk_size=4, github=self.github)

    def test_resume_and_full_restore_with_deduplicated_chunks(self):
        (self.root / "empty-directory").mkdir()
        (self.root / "nested").mkdir()
        (self.root / "nested" / "weights.pt").write_bytes(b"abcdefghabcd")
        (self.root / "empty.bin").touch()
        (self.root / "script.sh").write_bytes(b"abcd")
        (self.root / "script.sh").chmod(0o755)
        self.github.fail_after = 2
        with self.assertRaises(backup.BackupError):
            self.publish()
        self.assertTrue(self.github.saved_release["draft"])
        self.github.fail_after = None
        manifest = self.publish()
        self.assertFalse(self.github.saved_release["draft"])
        # Manifest plus the two distinct four-byte blocks.
        self.assertEqual(self.github.uploads, 3)
        self.assertEqual(self.publish(), manifest)
        output = self.base / "restored"
        backup.restore("run-test", output, github=self.github)
        self.assertEqual((output / "nested/weights.pt").read_bytes(), b"abcdefghabcd")
        self.assertEqual((output / "empty.bin").read_bytes(), b"")
        self.assertTrue((output / "empty-directory").is_dir())
        self.assertEqual((output / "script.sh").stat().st_mode & 0o777, 0o755)

    def test_changed_source_keeps_draft_and_prevents_reuse(self):
        source = self.root / "model.pt"
        source.write_bytes(b"abcdefgh")

        def change(kind):
            if kind == "chunk":
                source.write_bytes(b"changed!")
                self.github.after_upload = None

        self.github.after_upload = change
        with self.assertRaises(backup.BackupError):
            self.publish()
        self.assertTrue(self.github.saved_release["draft"])
        with self.assertRaisesRegex(backup.BackupError, "Different snapshot"):
            self.publish()

    def test_new_file_during_upload_blocks_publication(self):
        (self.root / "weights.pt").write_bytes(b"abcdefgh")
        self.github.after_upload = lambda kind: (self.root / "new.txt").write_text(
            "new"
        )
        with self.assertRaisesRegex(backup.BackupError, "Source changed"):
            self.publish()
        self.assertTrue(self.github.saved_release["draft"])

    def test_known_credentials_excluded_and_links_refused(self):
        (self.root / ".git").mkdir()
        (self.root / ".git/config").write_text("credential")
        (self.root / ".env").write_text("credential")
        (self.root / "weights.pt").write_bytes(b"data")
        manifest = self.publish()
        self.assertEqual(manifest["excluded_paths"], [".env", ".git"])
        outside = self.base / "outside"
        outside.write_text("private")
        (self.root / "link").symlink_to(outside)
        with self.assertRaisesRegex(backup.BackupError, "Symlink"):
            self.publish()

    def test_corrupt_download_leaves_empty_destination(self):
        (self.root / "weights.pt").write_bytes(b"abcdefgh")
        self.publish()
        output = self.base / "restore"
        output.mkdir()
        self.github.corrupt_download = True
        with self.assertRaisesRegex(backup.BackupError, "checksum"):
            backup.restore("run-test", output, github=self.github)
        self.assertEqual(list(output.iterdir()), [])

    def test_missing_remote_chunk_blocks_publication(self):
        (self.root / "weights.pt").write_bytes(b"data")
        original_assets = self.github.assets
        calls = 0

        def lose_chunk(release):
            nonlocal calls
            calls += 1
            assets = original_assets(release)
            return (
                [asset for asset in assets if not asset["name"].startswith("chunk-")]
                if calls > 1
                else assets
            )

        self.github.assets = lose_chunk
        with self.assertRaisesRegex(backup.BackupError, "required chunk"):
            self.publish()
        self.assertTrue(self.github.saved_release["draft"])

    def test_malicious_restore_paths_and_collisions_rejected(self):
        (self.root / "weights.pt").write_bytes(b"data")
        manifest, _ = backup.inspect_source(self.root, 4)
        manifest["files"][0]["path"] = "../outside"
        with self.assertRaises(backup.BackupError):
            backup.validate_manifest(manifest)
        manifest["files"][0]["path"] = "parent"
        manifest["directories"] = [{"path": "parent/child", "mode": 0o755}]
        with self.assertRaisesRegex(backup.BackupError, "also an archive directory"):
            backup.validate_manifest(manifest)

    def test_auto_sizes_local_file_and_retains_retry_boundaries(self):
        source = self.root / "large.tar"
        source.write_bytes(b"weights" * 2000)
        with (
            patch.object(backup, "DEFAULT_CHUNK_SIZE", 4096),
            patch.object(backup, "MAX_RELEASE_ASSETS", 3),
        ):
            original = backup.publish(source, "auto-file", github=self.github)
        self.assertGreater(original["chunk_bytes"], 4096)
        with patch.object(
            backup,
            "choose_chunk_size",
            side_effect=AssertionError("Use original boundaries"),
        ):
            self.assertEqual(
                backup.publish(source, "auto-file", github=self.github), original
            )
        backup.restore("auto-file", self.base / "restored", github=self.github)
        self.assertEqual(
            (self.base / "restored/large.tar").read_bytes(), source.read_bytes()
        )

    def test_single_file_root(self):
        source = self.root / "weights.pt"
        source.write_bytes(b"data")
        backup.publish(source, "single", chunk_size=4, github=self.github)
        backup.restore("single", self.base / "restored", github=self.github)
        self.assertEqual((self.base / "restored/weights.pt").read_bytes(), b"data")

    def test_lost_upload_response_resumes_from_remote_digest(self):
        github = object.__new__(backup.GitHub)
        github.require_private = Mock()
        stored = []
        path = self.base / "chunk"
        path.write_bytes(b"data")
        digest = backup.checksum(path)

        class Session:
            def post(self, url, params, headers, data, timeout):
                stored.append(
                    {
                        "name": params["name"],
                        "digest": "sha256:" + digest,
                        "size": 4,
                        "state": "uploaded",
                    }
                )
                raise requests.ConnectionError("response lost")

        github.session = Session()
        github.assets = lambda release: list(stored)
        with patch.object(backup.time, "sleep"):
            result = github.upload(
                {"draft": True, "upload_url": "upload"}, path, "chunk", digest, 4, []
            )
        self.assertEqual(result["digest"], "sha256:" + digest)
        self.assertEqual(len(stored), 1)

    def test_hidden_draft_found_on_second_list_page_without_creation(self):
        github = object.__new__(backup.GitHub)
        github.require_private = Mock()
        github.session = Mock()
        digest = "a" * 64
        draft = {
            "id": 101,
            "tag_name": "run-test",
            "draft": True,
            "body": backup.FORMAT + "\nManifest SHA256 " + digest,
        }
        visited = []

        def request(method, url, **kwargs):
            if "/releases/tags/" in url:
                return Response({}, status_code=404)
            page = kwargs["params"]["page"]
            visited.append(page)
            if page == 1:
                return Response(
                    [{"id": i, "tag_name": "other-" + str(i)} for i in range(100)]
                )
            return Response([draft])

        github.request = request
        self.assertEqual(github.obtain_release("run-test", digest), draft)
        self.assertEqual(visited, [1, 2])
        github.session.post.assert_not_called()

    def test_ambiguous_drafts_are_refused(self):
        github = object.__new__(backup.GitHub)
        github.require_private = Mock()
        github.session = Mock()

        def request(method, url, **kwargs):
            if "/releases/tags/" in url:
                return Response({}, status_code=404)
            return Response(
                [{"id": 1, "tag_name": "run-test"}, {"id": 2, "tag_name": "run-test"}]
            )

        github.request = request
        with self.assertRaisesRegex(backup.BackupError, "Multiple releases"):
            github.obtain_release("run-test", "a" * 64)
        github.session.post.assert_not_called()

    def test_creation_with_lost_response_is_not_repeated(self):
        github = object.__new__(backup.GitHub)
        github.require_private = Mock()
        github.session = Mock()
        github.release = Mock(return_value=None)
        github.session.post.side_effect = requests.ConnectionError("response lost")
        with patch.object(backup.time, "sleep"):
            with self.assertRaisesRegex(backup.BackupError, "could not be confirmed"):
                github.obtain_release("run-test", "a" * 64)
        self.assertEqual(github.session.post.call_count, 1)

    def test_lost_creation_response_resumes_visible_draft(self):
        github = object.__new__(backup.GitHub)
        github.require_private = Mock()
        github.session = Mock()
        digest = "a" * 64
        draft = {
            "id": 7,
            "draft": True,
            "body": backup.FORMAT + "\nManifest SHA256 " + digest,
        }
        github.release = Mock(side_effect=[None, draft])
        github.session.post.side_effect = requests.ConnectionError("response lost")
        with patch.object(backup.time, "sleep"):
            self.assertEqual(github.obtain_release("run-test", digest), draft)
        self.assertEqual(github.session.post.call_count, 1)

    def test_private_repo_identity_is_required_for_each_write(self):
        for meta in [
            {
                "private": False,
                "id": backup.REPOSITORY_ID,
                "full_name": backup.REPOSITORY,
            },
            {"private": True, "id": 1, "full_name": backup.REPOSITORY},
        ]:
            github = object.__new__(backup.GitHub)
            github.session = Mock()
            response = Mock(status_code=200)
            response.json.return_value = meta
            github.session.request.return_value = response
            with self.assertRaises(backup.BackupError):
                github.request(
                    "PATCH", "https://example.test/release", json={"draft": False}
                )
            self.assertEqual(
                [call.args[0] for call in github.session.request.call_args_list],
                ["GET"],
            )
            github.session.post.assert_not_called()

    def test_asset_limit_fails_before_creating_release(self):
        (self.root / "weights.pt").write_bytes(b"abcdefghijkl")
        with patch.object(backup, "MAX_RELEASE_ASSETS", 3):
            with self.assertRaisesRegex(backup.BackupError, "Pack the finished run"):
                self.publish()
        self.assertIsNone(self.github.saved_release)
        self.assertEqual(self.github.uploads, 0)

    def test_existing_starter_assets_count_toward_limit(self):
        (self.root / "weights.pt").write_bytes(b"data")
        self.github.stored = [
            {"name": "unfinished-1", "state": "starter"},
            {"name": "unfinished-2", "state": "starter"},
        ]
        with patch.object(backup, "MAX_RELEASE_ASSETS", 3):
            with self.assertRaisesRegex(backup.BackupError, "insufficient space"):
                self.publish()
        self.assertEqual(self.github.uploads, 0)
        self.assertTrue(self.github.saved_release["draft"])

    def test_tar_file_can_be_published_and_restored(self):
        (self.root / "weights.pt").write_bytes(b"data")
        packed = self.base / "run.tar"
        with tarfile.open(packed, "w") as archive:
            archive.add(self.root / "weights.pt", arcname="weights.pt")
        backup.publish(packed, "tar-run", github=self.github)
        backup.restore("tar-run", self.base / "restored", github=self.github)
        self.assertEqual(
            backup.checksum(packed), backup.checksum(self.base / "restored/run.tar")
        )


if __name__ == "__main__":
    unittest.main()
