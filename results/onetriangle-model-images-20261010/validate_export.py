"""Read the Docker archive and verify its five tags and executable image content."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile


manifest_path, archive_path = map(Path, sys.argv[1:])
expected = json.loads(manifest_path.read_text())["images"]
expected_tags = {row["tags"][0] for row in expected}
verified = []
with tarfile.open(archive_path, "r:") as archive:
    entries = json.load(archive.extractfile("manifest.json"))
    actual_tags = {tag for entry in entries for tag in entry["RepoTags"]}
    assert actual_tags == expected_tags, (actual_tags, expected_tags)
    for row in expected:
        tag = row["tags"][0]
        entry = next(item for item in entries if tag in item["RepoTags"])
        data = archive.extractfile(entry["Config"]).read()
        config = json.loads(data)
        image = json.loads(subprocess.check_output(
            ["sudo", "-n", "docker", "image", "inspect", tag], text=True
        ))[0]
        assert image["Id"] == row["local_image_id"], tag
        assert config["rootfs"]["diff_ids"] == image["RootFS"]["Layers"], tag
        assert config["config"] == image["Config"], tag
        assert config["architecture"] == image["Architecture"], tag
        assert config["os"] == image["Os"], tag
        verified.append({
            "tag": tag,
            "local_image_id": image["Id"],
            "archive_config_sha256": hashlib.sha256(data).hexdigest(),
            "complete_runtime_config_equal": True,
            "complete_rootfs_layers_equal": True,
            "platform_equal": True,
        })

result = {"archive": str(archive_path), "verified_images": verified, "passed": True}
output = archive_path.parent / "archive-validation.json"
output.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
