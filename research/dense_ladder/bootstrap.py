"""Download pinned public checkpoints without acquiring a GPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

from .registry import NODES
from dense_latent_replication.train import write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--reuse', type=Path)
    p.add_argument('--nodes', nargs='+', default=list(NODES))
    args = p.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    os.environ['HF_HOME'] = str(args.root / 'model-cache')
    from huggingface_hub import HfApi, snapshot_download
    api = HfApi()
    reuse = json.loads(args.reuse.read_text()) if args.reuse else {}
    dest = args.root / 'models.json'
    records = json.loads(dest.read_text()) if dest.exists() else {}
    for name in args.nodes:
        node = NODES[name]
        old = records.get(node.model_id, reuse.get(node.model_id, {}))
        print(json.dumps(dict(event='model_start', node=name, time=time.time())), flush=True)
        if old.get('revision') == node.revision and Path(old.get('path', '')).is_dir():
            record = {**old, **node.record(), 'reused_read_only': True}
        else:
            path = snapshot_download(node.model_id, revision=node.revision,
                allow_patterns=['*.json', '*.safetensors', '*.model', '*.txt', '*.jinja'],
                max_workers=8)
            record = {**node.record(), 'path': path, 'reused_read_only': False}
        # Verify every actual weight byte against the pinned official LFS hash.
        # Reused snapshots are read only; this manifest never changes theirs.
        info = api.model_info(node.model_id, revision=node.revision, files_metadata=True)
        audits = []
        for file in info.siblings:
            if not file.rfilename.endswith('.safetensors'):
                continue
            path = Path(record['path']) / file.rfilename
            digest = hashlib.sha256()
            with path.open('rb') as handle:
                for block in iter(lambda: handle.read(8 << 20), b''):
                    digest.update(block)
            expected = file.lfs.sha256 if file.lfs else None
            if not expected or digest.hexdigest() != expected:
                raise ValueError(f'checkpoint SHA256 mismatch: {node.model_id}/{file.rfilename}')
            audits.append(dict(file=file.rfilename, sha256=expected, bytes=path.stat().st_size))
        if not audits:
            raise ValueError(f'no verified weights: {name}')
        record['weights'] = audits
        records[node.model_id] = record
        write_json(dest, records)
        print(json.dumps(dict(event='model_verified', node=name, time=time.time())), flush=True)
    write_json(args.root / 'models-complete.json', {'nodes': args.nodes, 'time': time.time()})


if __name__ == '__main__':
    main()
