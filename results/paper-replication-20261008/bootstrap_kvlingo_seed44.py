"""Stage the existing third KV-Lingo seed on the released replication host."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time


ROOT = Path('/home/ubuntu/kv-paper-replication-20261008')
STAGING = ROOT / 'staging-kvlingo-seed44-v001'
BASE = ROOT / 'runtime'
OVERLAY = ROOT / 'runtime-kvlingo'


def run(argv, **kwargs):
    return subprocess.run(argv, check=True, text=True, **kwargs)


def status(phase, **fields):
    value = {'phase': phase, 'time': time.time(), 'pid': os.getpid(), **fields}
    path = STAGING / 'setup-status.json'
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)
    print(json.dumps(value), flush=True)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    identity = json.loads((STAGING / 'identity.json').read_text())
    for entry in identity['files']:
        source = STAGING / entry['relative']
        assert source.stat().st_size == entry['bytes']
        assert digest(source) == entry['sha256']
        relative = entry['relative'].replace('src-v005/', 'kvlingo-src-v005/').replace(
            'benchmark-v003/', 'kvlingo-benchmark-v003/')
        destination = ROOT / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            assert digest(destination) == entry['sha256'], str(destination)
        else:
            temporary = destination.with_suffix(destination.suffix + '.staging')
            shutil.copyfile(source, temporary)
            temporary.replace(destination)
    status('frozen-files-verified')
    if not (OVERLAY / 'bin/python').exists():
        run([str(BASE / 'bin/python'), '-m', 'venv', str(OVERLAY)])
    python = str(OVERLAY / 'bin/python')
    purelib = Path(run([python, '-c',
                       "import sysconfig;print(sysconfig.get_paths()['purelib'])"],
                      capture_output=True).stdout.strip())
    base_purelib = run([str(BASE / 'bin/python'), '-c',
                       "import sysconfig;print(sysconfig.get_paths()['purelib'])"],
                      capture_output=True).stdout.strip()
    (purelib / 'base-runtime.pth').write_text(base_purelib + '\n')
    status('installing-isolated-version-overrides')
    run([python, '-m', 'pip', 'install', '--no-deps', '--ignore-installed',
         'transformers==4.57.3', 'huggingface-hub==0.36.0', 'tokenizers==0.22.2'])
    environment = {**os.environ, 'HF_HUB_DISABLE_PROGRESS_BARS': '1',
                   'TOKENIZERS_PARALLELISM': 'false'}
    probe = run([python, '-c',
                 "import importlib.metadata,json,torch,transformers,huggingface_hub,tokenizers;"
                 "print(json.dumps({'versions':{n:importlib.metadata.version(n) for n in "
                 "('torch','transformers','huggingface-hub','tokenizers','numpy','datasets','accelerate')},"
                 "'torch_cuda':torch.version.cuda,'cuda_initialized':torch.cuda.is_initialized(),"
                 "'transformers_path':transformers.__file__,'hub_path':huggingface_hub.__file__,"
                 "'tokenizers_path':tokenizers.__file__}))"], capture_output=True, env=environment)
    probe = json.loads(probe.stdout)
    assert probe['versions'] == identity['versions'], probe
    assert probe['cuda_initialized'] is False
    for key in ('transformers_path', 'hub_path', 'tokenizers_path'):
        assert probe[key].startswith(str(OVERLAY) + '/')
    (STAGING / 'runtime-verification.json').write_text(json.dumps(probe, indent=2) + '\n')
    status('runtime-verified', runtime=probe)
    models = {
        'Qwen/Qwen3-0.6B': 'c1899de289a04d12100db370d81485cdf75e47ca',
        'Qwen/Qwen3-1.7B': '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e',
    }
    download = (
        "import json;from huggingface_hub import snapshot_download;"
        f"models={models!r};records={{}};"
        f"expected=json.load(open({str(STAGING / 'model-identities.json')!r}));"
        "\nfor (name,revision),label in zip(models.items(),('source','target')):\n"
        " path=snapshot_download(name,revision=revision,max_workers=8,allow_patterns="
        "[item['path'] for item in expected[label]['files']])\n"
        " records[name]={'revision':revision,'path':path}\n"
        "print(json.dumps(records))"
    )
    status('downloading-pinned-public-models')
    completed = run([python, '-c', download], capture_output=True, env=environment)
    records = json.loads(completed.stdout)
    (STAGING / 'models.json').write_text(json.dumps(records, indent=2) + '\n')
    verify_models = (
        "import json,sys;from pathlib import Path;"
        f"sys.path.insert(0,{str(ROOT / 'kvlingo-benchmark-v003')!r});"
        "from benchmark_arc import directory_identity;"
        f"expected=json.load(open({str(STAGING / 'model-identities.json')!r}));"
        "actual={key:directory_identity(Path(value['resolved_path'])) "
        "for key,value in expected.items()};assert actual==expected;"
        "print(json.dumps({'all_model_files_identical':True,'models':actual}))"
    )
    verified = run([python, '-c', verify_models], capture_output=True, env=environment)
    (STAGING / 'model-identity-verification.json').write_text(verified.stdout)
    status('complete', runtime=probe, models=records)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        status('failed', error=repr(error))
        raise
