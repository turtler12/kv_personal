"""Export the verified local image tags and the accepted 72B mapper privately."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


manifest_path, destination, mapper_path = map(Path, sys.argv[1:])
manifest = json.loads(manifest_path.read_text())
tags = []
for row in manifest["images"]:
    tag = row["tags"][0]
    actual = subprocess.check_output(
        ["sudo", "-n", "docker", "image", "inspect", tag, "--format", "{{.Id}}"],
        text=True,
    ).strip()
    if actual != row["local_image_id"]:
        raise SystemExit(f"Image changed: {tag}")
    tags.append(tag)

expected_mapper = "6862f4c1a5b83dfe325a73ba066155d4b8ba02c0af4d4667dcfe47124f03cad2"
if digest(mapper_path) != expected_mapper:
    raise SystemExit("Accepted mapper checksum mismatch")
destination.mkdir(mode=0o700, parents=True, exist_ok=False)
archive = destination / "onetriangle-model-images-20261010.tar"
partial = archive.with_suffix(".tar.partial")
with partial.open("xb") as output:
    partial.chmod(0o600)
    subprocess.run(["sudo", "-n", "docker", "image", "save", *tags], stdout=output, check=True)
partial.rename(archive)
mapper_copy = destination / "llama8b-to-qwen72b-step512.pt"
with mapper_path.open("rb") as source, mapper_copy.open("xb") as target:
    mapper_copy.chmod(0o600)
    shutil.copyfileobj(source, target, length=8 * 1024 * 1024)
if digest(mapper_copy) != expected_mapper:
    raise SystemExit("Copied mapper checksum mismatch")
receipt = {
    "images": manifest["images"],
    "registry_published": False,
    "archive": {"path": str(archive), "bytes": archive.stat().st_size, "sha256": digest(archive)},
    "mapper": {"path": str(mapper_copy), "bytes": mapper_copy.stat().st_size, "sha256": expected_mapper},
    "note": "Private local export on the build host. Base model weights are not included.",
}
(destination / "export-manifest.json").write_text(json.dumps(receipt, indent=2) + "\n")
print(json.dumps(receipt, indent=2))
