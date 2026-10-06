"""Build a small code-only deployment bundle; exclude model weights and secrets."""

from pathlib import Path
import hashlib
import json
import tarfile

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/onetriangle-qwen-studio-20261003"
if __name__ == "__main__":
    files = sorted((ROOT / "research/router/research/real_kv_transfer").glob("*.py"))
    files += [
        ROOT / p
        for p in ["research/router/__init__.py", "research/router/research/__init__.py"]
    ]
    files += sorted((ROOT / "demos/onetriangle-transfer").glob("*.py"))
    files += [ROOT / "demos/onetriangle-transfer/index.html", OUT / "datasets.json"]
    manifest = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in files
    }
    OUT.mkdir(exist_ok=True)
    (OUT / "deployment-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    with tarfile.open(OUT / "deployment.tar.gz", "w:gz") as tar:
        for path in files:
            tar.add(path, arcname=str(path.relative_to(ROOT)))
    print(
        json.dumps(
            {
                "files": len(files),
                "bundle_bytes": (OUT / "deployment.tar.gz").stat().st_size,
            }
        )
    )
