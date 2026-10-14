"""Download only pinned public assets for the frozen public benchmark."""
import hashlib
import json
from pathlib import Path
from huggingface_hub import snapshot_download, hf_hub_download

ROOT = Path('/home/ubuntu/kv-public-benchmarks-20261012')
assets = {}
for name, model, revision in [
    ('source', 'NousResearch/Meta-Llama-3.1-8B-Instruct', 'd10aef7999a2b5ba950ab3974312feeedbfe0b77'),
    ('target', 'Qwen/Qwen2.5-72B-Instruct', '1793d8dc84ca3da170f80213bdb82b082f9a65c0'),
]:
    print('Downloading', name, model, flush=True)
    assets[name] = snapshot_download(model, revision=revision, cache_dir=str(ROOT/'models'),
        allow_patterns=['*.json', '*.safetensors', '*.model', '*.txt', '*.tiktoken'], max_workers=8)
for name, repo, revision, filename, expected in [
    ('longbench_v1', 'THUDM/LongBench', '5e628be450b7e67fb7ae6e201bd6d8f7056f7672', 'data.zip', 'cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64'),
    ('longbench_v2', 'THUDM/LongBench-v2', '2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9', 'data.json', '15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2'),
]:
    print('Downloading', name, flush=True)
    path = hf_hub_download(repo, filename, repo_type='dataset', revision=revision, cache_dir=str(ROOT/'datasets'))
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if digest != expected:
        raise RuntimeError(f'{name} hash mismatch: {digest}')
    assets[name] = path
(ROOT/'assets.json').write_text(json.dumps(assets, indent=2)+'\n')
print('ASSETS_READY', json.dumps(assets), flush=True)
