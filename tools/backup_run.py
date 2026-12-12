#!/usr/bin/env python3
"""Back up a finished run to private GitHub Releases and restore verified bytes.

Requires Python 3.10+ and requests. Authenticate through GH_TOKEN, GITHUB_TOKEN,
or the local Git credential helper. Supply a new tag for each finished snapshot.
Interrupted uploads can be resumed with the same tag and identical source tree.
A root may also be a prepared .tar file. Pack runs with many small files first
when their unique chunks plus manifest would exceed 1,000 release assets.
"""

import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import tempfile
import time
import uuid

import requests

REPOSITORY = "turtler12/kv_personal"
REPOSITORY_ID = 1493069180
API = "https://api.github.com/repos/" + REPOSITORY
FORMAT = "kv-run-backup-v1"
BLOCK_SIZE = 4 * 1024 * 1024
DEFAULT_CHUNK_SIZE = 256 * 1024 * 1024
MAX_CHUNK_SIZE = 1920 * 1024 * 1024
MAX_RELEASE_ASSETS = 1000
EXCLUDED_DIRECTORIES = {".git", ".ssh", ".aws", ".gnupg"}
EXCLUDED_FILES = {
    ".env",
    ".netrc",
    ".npmrc",
    ".pypirc",
    "credentials",
    "credentials.json",
    "rclone.conf",
    "id_rsa",
    "id_ed25519",
    "id_ecdsa",
}


class BackupError(RuntimeError):
    pass


class DestinationError(BackupError):
    pass


def encoded(value):
    return (json.dumps(value, sort_keys=True, indent=2) + "\n").encode()


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(BLOCK_SIZE), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(info):
    return (
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
        info.st_mode,
    )


def excluded(name, is_directory):
    if is_directory:
        return name in EXCLUDED_DIRECTORIES
    return (
        name in EXCLUDED_FILES
        or name.endswith((".pem", ".key"))
        or name.startswith(".env.")
        or name.endswith("_CREDENTIALS.env")
    )


def inventory(root):
    """Return deterministic paths and fingerprints, without following symlinks."""
    files, directories, skipped = {}, [], []

    def visit(path, relative):
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode):
            raise BackupError(
                "Symlink requires an explicit regular-file snapshot: " + str(path)
            )
        is_directory = stat.S_ISDIR(info.st_mode)
        if excluded(path.name, is_directory):
            skipped.append(relative)
            return
        if is_directory:
            if relative:
                directories.append(
                    {"path": relative, "mode": stat.S_IMODE(info.st_mode) & 0o777}
                )
            for child in sorted(path.iterdir()):
                visit(child, (PurePosixPath(relative) / child.name).as_posix())
        elif stat.S_ISREG(info.st_mode):
            files[relative] = fingerprint(info)
        else:
            raise BackupError("Unsupported file type: " + str(path))

    visit(root, "" if root.is_dir() else root.name)
    return files, directories, skipped


@contextlib.contextmanager
def source_file(root, relative, expected):
    """Open each path component without following links, then verify identity."""
    base = root if root.is_dir() else root.parent
    descriptor = os.open(base, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        components = PurePosixPath(relative).parts
        for component in components[:-1]:
            next_descriptor = os.open(
                component,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                dir_fd=descriptor,
            )
            os.close(descriptor)
            descriptor = next_descriptor
        file_descriptor = os.open(
            components[-1], os.O_RDONLY | os.O_NOFOLLOW, dir_fd=descriptor
        )
    finally:
        os.close(descriptor)
    with os.fdopen(file_descriptor, "rb") as stream:
        if fingerprint(os.fstat(stream.fileno())) != expected:
            raise BackupError("Source changed: " + relative)
        yield stream
        if fingerprint(os.fstat(stream.fileno())) != expected:
            raise BackupError("Source changed while reading: " + relative)


def inspect_source(root, chunk_size):
    before = inventory(root)
    files = []
    for relative, identity in before[0].items():
        chunks, total_digest = [], hashlib.sha256()
        with source_file(root, relative, identity) as stream:
            while True:
                chunk_digest, size = hashlib.sha256(), 0
                while size < chunk_size:
                    block = stream.read(min(BLOCK_SIZE, chunk_size - size))
                    if not block:
                        break
                    size += len(block)
                    chunk_digest.update(block)
                    total_digest.update(block)
                if not size:
                    break
                chunks.append({"sha256": chunk_digest.hexdigest(), "bytes": size})
        files.append(
            {
                "path": relative,
                "bytes": identity[2],
                "sha256": total_digest.hexdigest(),
                "mode": stat.S_IMODE(identity[5]) & 0o777,
                "chunks": chunks,
            }
        )
    if inventory(root) != before:
        raise BackupError(
            "Source tree changed during inspection. Retry after the run finishes."
        )
    manifest = {
        "format": FORMAT,
        "repository": REPOSITORY,
        "chunk_bytes": chunk_size,
        "files": files,
        "directories": before[1],
        "excluded_paths": before[2],
    }
    return manifest, before


def credential():
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if token:
        return token
    result = subprocess.run(
        ["git", "credential", "fill"],
        input="protocol=https\nhost=github.com\npath=" + REPOSITORY + ".git\n\n",
        capture_output=True,
        text=True,
        timeout=30,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
    )
    fields = dict(
        line.split("=", 1) for line in result.stdout.splitlines() if "=" in line
    )
    if result.returncode or not fields.get("password"):
        raise BackupError(
            "GitHub authentication is unavailable. Configure the Git credential helper or GH_TOKEN."
        )
    return fields["password"]


class GitHub:
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Authorization": "Bearer " + credential(),
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            }
        )
        self.require_private()

    def require_private(self):
        repo = self.request("GET", API, params={"kv_check": str(time.time_ns())}).json()
        if repo.get("id") != REPOSITORY_ID or repo.get("full_name") != REPOSITORY:
            raise DestinationError(
                "Backup destination identity changed. Upload paused."
            )
        if repo.get("private") is not True:
            raise DestinationError("Backup destination is public. Upload paused.")

    def request(self, method, url, allowed=(200,), **kwargs):
        for attempt in range(6):
            try:
                if method in {"PATCH", "POST", "PUT", "DELETE"}:
                    self.require_private()
                response = self.session.request(method, url, timeout=(20, 90), **kwargs)
                if response.status_code in allowed:
                    return response
                if response.status_code not in (408, 429, 500, 502, 503, 504):
                    raise BackupError(
                        "GitHub request failed with HTTP " + str(response.status_code)
                    )
                response.close()
            except requests.RequestException:
                pass
            time.sleep(min(30, 2**attempt))
        raise BackupError(
            "GitHub request failed after retries. Run the same command to resume."
        )

    def release(self, tag):
        # GitHub's by-tag endpoint can return 404 for an accessible draft.
        response = self.request(
            "GET",
            API + "/releases/tags/" + requests.utils.quote(tag, safe=""),
            allowed=(200, 404),
        )
        matches = {}
        if response.status_code == 200:
            release = response.json()
            matches[release["id"]] = release
        for page in range(1, 10001):
            batch = self.request(
                "GET", API + "/releases", params={"per_page": 100, "page": page}
            ).json()
            for release in batch:
                if release["tag_name"] == tag:
                    matches[release["id"]] = release
            if len(matches) > 1:
                raise BackupError(
                    "Multiple releases use this tag. Resolve the duplicate drafts before resuming."
                )
            if len(batch) < 100:
                return next(iter(matches.values()), None)
        raise BackupError("Release pagination exceeded its limit.")

    def obtain_release(self, tag, manifest_digest):
        marker = FORMAT + "\nManifest SHA256 " + manifest_digest
        creation_attempted = False
        for attempt in range(6):
            release = self.release(tag)
            if release:
                if (release.get("body") or "").split("\n\n", 1)[0] != marker:
                    raise BackupError(
                        "This tag belongs to a different snapshot. Supply a new tag."
                    )
                return release
            # After an ambiguous POST failure, only poll. Repeating creation can
            # produce a second draft while GitHub's release list catches up.
            if creation_attempted:
                time.sleep(min(30, 2**attempt))
                continue
            creation_attempted = True
            self.require_private()
            try:
                response = self.session.post(
                    API + "/releases",
                    json={
                        "tag_name": tag,
                        "target_commitish": "repository-recovery",
                        "name": tag,
                        "draft": True,
                        "body": marker
                        + "\n\nVerified completed-run backup. Restore with tools/backup_run.py restore --tag "
                        + tag
                        + " --output NEW_DIRECTORY.",
                    },
                    timeout=(20, 90),
                )
                if response.status_code == 201:
                    return response.json()
                if response.status_code not in (422, 500, 502, 503, 504):
                    raise BackupError(
                        "Release creation failed with HTTP " + str(response.status_code)
                    )
            except requests.RequestException:
                pass
            time.sleep(min(30, 2**attempt))
        raise BackupError(
            "Release creation could not be confirmed. Check the release list before retrying this tag."
        )

    def assets(self, release):
        result = []
        for page in range(1, 10001):
            batch = self.request(
                "GET", release["assets_url"], params={"per_page": 100, "page": page}
            ).json()
            result.extend(batch)
            if len(batch) < 100:
                return result
        raise BackupError("Asset pagination exceeded its limit.")

    @staticmethod
    def find_asset(assets, kind, digest, size=None):
        prefix = kind + "-" + digest + "-"
        for asset in assets:
            if (
                asset["name"].startswith(prefix)
                and asset.get("state") == "uploaded"
                and asset.get("digest") == "sha256:" + digest
                and (size is None or asset["size"] == size)
            ):
                return asset
        return None

    def upload(self, release, path, kind, digest, size, known):
        found = self.find_asset(known, kind, digest, size)
        if found:
            return found
        if not release["draft"]:
            raise BackupError("Published release is missing verified data.")
        for attempt in range(6):
            if attempt:
                known[:] = self.assets(release)
                found = self.find_asset(known, kind, digest, size)
                if found:
                    return found
            if len(known) >= MAX_RELEASE_ASSETS:
                raise BackupError(
                    "Release has reached 1,000 assets. A new packed or split snapshot is required."
                )
            # Unique attempt names avoid deleting a concurrent or interrupted upload.
            name = (
                kind
                + "-"
                + digest
                + "-"
                + uuid.uuid4().hex
                + (".json" if kind == "manifest" else ".bin")
            )
            self.require_private()
            try:
                with path.open("rb") as stream:
                    response = self.session.post(
                        release["upload_url"].split("{", 1)[0],
                        params={"name": name},
                        headers={
                            "Content-Type": "application/octet-stream",
                            "Content-Length": str(size),
                        },
                        data=stream,
                        timeout=(20, 900),
                    )
                if response.status_code == 201:
                    asset = response.json()
                    if not self.find_asset([asset], kind, digest, size):
                        raise BackupError(
                            "Uploaded data failed GitHub checksum verification."
                        )
                    known.append(asset)
                    return asset
                if response.status_code not in (408, 429, 500, 502, 503, 504):
                    raise BackupError(
                        "Asset upload failed with HTTP " + str(response.status_code)
                    )
            except requests.RequestException:
                pass
            time.sleep(min(30, 2**attempt))
        raise BackupError("Upload interrupted. Run the same command to resume.")

    def download(self, asset, path):
        for attempt in range(6):
            try:
                with self.session.get(
                    asset["url"],
                    headers={"Accept": "application/octet-stream"},
                    stream=True,
                    timeout=(20, 90),
                ) as response:
                    response.raise_for_status()
                    digest, size = hashlib.sha256(), 0
                    with path.open("wb") as stream:
                        for block in response.iter_content(BLOCK_SIZE):
                            stream.write(block)
                            size += len(block)
                            digest.update(block)
                if (
                    size == asset["size"]
                    and "sha256:" + digest.hexdigest() == asset["digest"]
                ):
                    return
            except requests.RequestException:
                pass
            time.sleep(min(30, 2**attempt))
        raise BackupError("Download failed checksum verification after retries.")


def choose_chunk_size(tar_estimate):
    """Round up to MiB boundaries, reserving one release asset for the manifest."""
    slots = MAX_RELEASE_ASSETS - 1
    if slots < 1:
        raise BackupError("No release capacity remains for archive chunks.")
    required = (tar_estimate + slots - 1) // slots
    mib = 1024**2
    rounded = ((required + mib - 1) // mib) * mib
    # The estimate includes conservative PAX overhead. At the ceiling, inspect
    # actual bytes before deciding whether this source really needs splitting.
    return min(MAX_CHUNK_SIZE, max(DEFAULT_CHUNK_SIZE, rounded))


def previous_chunk_size(github, tag, scratch=None, archive_format=None):
    """Preserve an existing snapshot's boundaries even if sizing rules change."""
    release = github.release(tag)
    if not release:
        return None
    match = re.match(
        r"^" + FORMAT + r"\nManifest SHA256 ([0-9a-f]{64})(?:\n|$)",
        release.get("body", ""),
    )
    if not match:
        raise BackupError("This tag belongs to another backup. Use a new tag.")
    asset = github.find_asset(github.assets(release), "manifest", match[1])
    if not asset:
        return None
    with tempfile.TemporaryDirectory(
        prefix="kv-backup-manifest-", dir=scratch
    ) as directory:
        path = Path(directory) / "manifest.json"
        github.download(asset, path)
        manifest = json.loads(path.read_bytes())
    validate_manifest(manifest)
    if (
        archive_format
        and manifest.get("remote_archive", {}).get("format") != archive_format
    ):
        raise BackupError("This tag uses a different backup layout. Use a new tag.")
    return manifest["chunk_bytes"]


def publish(root, tag, chunk_size=None, github=None):
    if root.is_symlink():
        raise BackupError("Supply the actual source path, not a symlink.")
    root = root.resolve(strict=True)
    github = github or GitHub()
    if chunk_size is None:
        chunk_size = previous_chunk_size(github, tag)
        if chunk_size is None:
            chunk_size = (
                choose_chunk_size(root.stat().st_size)
                if root.is_file()
                else DEFAULT_CHUNK_SIZE
            )
    if type(chunk_size) is not int or not 0 < chunk_size <= MAX_CHUNK_SIZE:
        raise BackupError("Invalid chunk size.")
    manifest, snapshot = inspect_source(root, chunk_size)
    required_chunks = {
        (chunk["sha256"], chunk["bytes"])
        for item in manifest["files"]
        for chunk in item["chunks"]
    }
    if len(required_chunks) + 1 > MAX_RELEASE_ASSETS:
        raise BackupError(
            "Snapshot needs %d release assets; GitHub allows 1,000. "
            "Pack the finished run into a .tar and pass that file as --root, "
            "or split it into separate tagged snapshots." % (len(required_chunks) + 1)
        )
    data = encoded(manifest)
    manifest_digest = hashlib.sha256(data).hexdigest()
    release = github.obtain_release(tag, manifest_digest)
    assets = github.assets(release)
    required_assets = [("manifest", manifest_digest, len(data))]
    required_assets.extend(("chunk", digest, size) for digest, size in required_chunks)
    missing_assets = sum(
        github.find_asset(assets, kind, digest, size) is None
        for kind, digest, size in required_assets
    )
    if len(assets) + missing_assets > MAX_RELEASE_ASSETS:
        raise BackupError(
            "Existing draft assets leave insufficient space below GitHub's 1,000-asset limit. "
            "Use a new tag with a packed or split snapshot."
        )
    with tempfile.TemporaryDirectory(prefix="kv-run-backup-") as directory:
        scratch = Path(directory)
        manifest_path = scratch / "manifest.json"
        manifest_path.write_bytes(data)
        github.upload(
            release, manifest_path, "manifest", manifest_digest, len(data), assets
        )
        chunk_path = scratch / "chunk.bin"
        for index, item in enumerate(manifest["files"], 1):
            with source_file(root, item["path"], snapshot[0][item["path"]]) as stream:
                for chunk in item["chunks"]:
                    if github.find_asset(
                        assets, "chunk", chunk["sha256"], chunk["bytes"]
                    ):
                        stream.seek(chunk["bytes"], 1)
                        continue
                    remaining = chunk["bytes"]
                    digest = hashlib.sha256()
                    with chunk_path.open("wb") as output:
                        while remaining:
                            block = stream.read(min(BLOCK_SIZE, remaining))
                            if not block:
                                raise BackupError(
                                    "Source became truncated: " + item["path"]
                                )
                            output.write(block)
                            digest.update(block)
                            remaining -= len(block)
                    if digest.hexdigest() != chunk["sha256"]:
                        raise BackupError("Source content changed: " + item["path"])
                    github.upload(
                        release,
                        chunk_path,
                        "chunk",
                        chunk["sha256"],
                        chunk["bytes"],
                        assets,
                    )
                    chunk_path.unlink()
            print(
                "Verified file %d/%d %s"
                % (index, len(manifest["files"]), item["path"]),
                flush=True,
            )
    if inventory(root) != snapshot:
        raise BackupError(
            "Source changed during upload. Draft retained. Publish the finished tree with a new tag."
        )
    assets = github.assets(release)
    verify_assets(manifest, manifest_digest, len(data), assets, github)
    if release["draft"]:
        release = github.request(
            "PATCH", release["url"], json={"draft": False, "make_latest": "false"}
        ).json()
    if release["draft"]:
        raise BackupError("Release remains a draft.")
    github.require_private()
    print("Published verified backup " + release["html_url"], flush=True)
    if manifest["excluded_paths"]:
        print(
            "Credential/Git paths excluded and recorded in manifest: "
            + ", ".join(manifest["excluded_paths"])
        )
    return manifest


def verify_assets(manifest, digest, size, assets, github):
    if not github.find_asset(assets, "manifest", digest, size):
        raise BackupError("Manifest asset is unavailable or differs.")
    for item in manifest["files"]:
        for chunk in item["chunks"]:
            if not github.find_asset(assets, "chunk", chunk["sha256"], chunk["bytes"]):
                raise BackupError("A required chunk is unavailable or differs.")


def safe_relative(value):
    path = PurePosixPath(value)
    if (
        not value
        or value == "."
        or path.is_absolute()
        or ".." in path.parts
        or "\\" in value
        or path.as_posix() != value
    ):
        raise BackupError("Invalid archive path.")
    return path


def validate_manifest(manifest):
    if manifest.get("format") != FORMAT or manifest.get("repository") != REPOSITORY:
        raise BackupError("Unsupported backup manifest.")
    names = set()
    for item in manifest["directories"] + manifest["files"]:
        safe_relative(item["path"])
        if item["path"] in names:
            raise BackupError("Duplicate archive path.")
        names.add(item["path"])
        if type(item["mode"]) is not int or not 0 <= item["mode"] <= 0o777:
            raise BackupError("Invalid file permissions.")
    file_names = {item["path"] for item in manifest["files"]}
    for name in names:
        if any(
            parent.as_posix() in file_names for parent in PurePosixPath(name).parents
        ):
            raise BackupError("A file is also an archive directory.")
    for item in manifest["files"]:
        if not re.fullmatch(r"[0-9a-f]{64}", item["sha256"]):
            raise BackupError("Invalid file checksum.")
        if type(item["bytes"]) is not int or item["bytes"] < 0:
            raise BackupError("Invalid file size.")
        for chunk in item["chunks"]:
            if (
                not re.fullmatch(r"[0-9a-f]{64}", chunk["sha256"])
                or type(chunk["bytes"]) is not int
                or not 0 < chunk["bytes"] <= MAX_CHUNK_SIZE
            ):
                raise BackupError("Invalid chunk metadata.")
        if sum(chunk["bytes"] for chunk in item["chunks"]) != item["bytes"]:
            raise BackupError("Chunk sizes differ from file size.")


def restore(tag, output, github=None):
    if output.is_symlink():
        raise BackupError("Output cannot be a symlink.")
    output = output.absolute()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise BackupError("Restore output must be new or empty.")
    github = github or GitHub()
    release = github.release(tag)
    if not release or release["draft"]:
        raise BackupError("A published backup was not found for this tag.")
    match = re.match(
        r"^" + FORMAT + r"\nManifest SHA256 ([0-9a-f]{64})(?:\n|$)",
        release.get("body", ""),
    )
    if not match:
        raise BackupError("Release is not a completed-run backup.")
    digest = match.group(1)
    assets = github.assets(release)
    asset = github.find_asset(assets, "manifest", digest)
    if not asset:
        raise BackupError("Verified manifest is missing.")
    output.parent.mkdir(parents=True, exist_ok=True)
    # Restore into a sibling first. Interrupted restores leave the destination empty.
    with tempfile.TemporaryDirectory(
        prefix=".kv-run-restore-", dir=output.parent
    ) as temporary:
        scratch = Path(temporary)
        manifest_path = scratch / "manifest.json"
        github.download(asset, manifest_path)
        manifest = json.loads(manifest_path.read_bytes())
        validate_manifest(manifest)
        verify_assets(manifest, digest, manifest_path.stat().st_size, assets, github)
        restored = scratch / "files"
        restored.mkdir()
        for item in manifest["directories"]:
            restored.joinpath(*safe_relative(item["path"]).parts).mkdir(
                parents=True, exist_ok=True
            )
        chunk_path = scratch / "chunk.bin"
        for item in manifest["files"]:
            target = restored.joinpath(*safe_relative(item["path"]).parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                for chunk in item["chunks"]:
                    asset = github.find_asset(
                        assets, "chunk", chunk["sha256"], chunk["bytes"]
                    )
                    github.download(asset, chunk_path)
                    with chunk_path.open("rb") as source:
                        for block in iter(lambda: source.read(BLOCK_SIZE), b""):
                            stream.write(block)
                    chunk_path.unlink()
            if (
                target.stat().st_size != item["bytes"]
                or checksum(target) != item["sha256"]
            ):
                raise BackupError("Restored file checksum differs: " + item["path"])
            target.chmod(item["mode"])
        for item in reversed(manifest["directories"]):
            restored.joinpath(*safe_relative(item["path"]).parts).chmod(item["mode"])
        if output.exists():
            if output.is_symlink() or any(output.iterdir()):
                raise BackupError("Restore destination changed during download.")
            output.rmdir()
        restored.rename(output)
    print(
        "Restored and verified %d files into %s" % (len(manifest["files"]), output),
        flush=True,
    )
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    publish_parser = commands.add_parser(
        "publish", help="Publish a completed run. Retry identical arguments to resume."
    )
    publish_parser.add_argument("--tag", required=True)
    publish_parser.add_argument("--root", type=Path, required=True)
    restore_parser = commands.add_parser(
        "restore", help="Restore and verify a published backup."
    )
    restore_parser.add_argument("--tag", required=True)
    restore_parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", args.tag):
        parser.error(
            "Tag must contain 1–128 letters, digits, dots, underscores or hyphens."
        )
    try:
        if args.command == "publish":
            publish(args.root, args.tag)
        else:
            restore(args.tag, args.output)
    except (BackupError, OSError, ValueError, subprocess.SubprocessError) as error:
        parser.exit(1, "Backup error: " + str(error) + "\n")


if __name__ == "__main__":
    main()
