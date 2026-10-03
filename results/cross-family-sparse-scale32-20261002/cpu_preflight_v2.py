"""Validate frozen source, checkpoint geometry and data without GPU allocation."""
from pathlib import Path
import hashlib
import json
import torch
from router.research.real_kv_transfer import cross_family_sparse_experiment as experiment
from router.research.real_kv_transfer.cross_family_speed_experiments import (
    load_original_protocol, validate_checkpoint, validate_requested_runtime,
    validate_mapper_state_dimensions, _target_device_map, validate_disjoint_final_cases,
)
from router.research.real_kv_transfer.cross_family_prefill import CacheTranslator

root = Path('/home/ubuntu/cross-family-sparse-scale32-20261002')
old = Path('/home/ubuntu/cross-family-scale-20261001/campaign-32b-recovery-v1/32b-full-expandable-l6')
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
bindings = json.loads((root / 'protocol-bindings-v2.json').read_text())
assert sha(root / 'protocol-bindings-v2.json') == 'ca4f12ef0cf9599b4a3e3cd730957ce86f8b742b3472bb23e74880d8940d5c9b'
assert sha(root / 'src-v2/manifest.json') == bindings['deployment_manifest_sha256']
manifest = json.loads((root / 'src-v2/manifest.json').read_text())
for relative, digest in manifest.items():
    assert sha(root / 'src-v2' / relative) == digest, relative
config = json.loads((old / 'config.json').read_text())
args = experiment._parser().parse_args([
    '--source', config['source'], '--target', config['target'],
    '--checkpoint', str(old / 'best.pt'), '--original-manifest', str(old),
    '--prior-final-cases', '/home/ubuntu/cross-family-speed-20261002/final-cases.json',
    '--final-cases', str(root / 'final-cases.json'), '--output', str(root / 'comparison-v2'),
    '--expected-step', '512', '--target-first-gpu-layers', '6', '--layer-chunk-size', '8',
    '--target-revision', '9216db5781bf21249d130ec9da846c4624c16137',
])
protocol = load_original_protocol(old)
checkpoint, digest = validate_checkpoint(args.checkpoint, protocol, expected_step=512)
assert digest == bindings['checkpoint_sha256']
validate_requested_runtime(args, protocol, checkpoint)
configs = experiment._variant_configs(args.layer_chunk_size)
assert configs['dense']['layer_chunk_size'] == configs['sparse']['layer_chunk_size'] == 8
assert {k for k in configs['dense'] if configs['dense'][k] != configs['sparse'][k]} == {'alignment_mode'}
source_config = json.loads((args.source / 'config.json').read_text())
target_config = json.loads((args.target / 'config.json').read_text())
assert source_config['num_hidden_layers'] == 32 and target_config['num_hidden_layers'] == 64
assert target_config['model_type'] == 'qwen3' and source_config['model_type'] == 'llama'
def width(c):
    return 2 * c['num_key_value_heads'] * c.get('head_dim', c['hidden_size'] // c['num_attention_heads'])
with torch.device('meta'):
    mapper = CacheTranslator(32, width(source_config), 64, width(target_config), 64)
validate_mapper_state_dimensions(mapper, checkpoint['state_dict'])
placement = _target_device_map(args, target_layers=64)
assert sum(placement[f'model.layers.{i}'] == 'cuda:0' for i in range(64)) == 6
assert sha(root / 'final-cases.json') == bindings['final_sha256']
cases = json.loads((root / 'final-cases.json').read_text())
validate_disjoint_final_cases(cases, protocol)
experiment.validate_additional_final_exclusion(cases, json.loads(Path(args.prior_final_cases).read_text()))
assert len(cases) == 256 and not torch.cuda.is_initialized()
result = {'passed': True, 'source_files': len(manifest), 'checkpoint_sha256': digest,
          'step': 512, 'source_layers': 32, 'target_layers': 64, 'source_width': width(source_config),
          'target_width': width(target_config), 'target_first_gpu_layers': 6,
          'final_cases': len(cases), 'layer_chunk_size': args.layer_chunk_size, 'cuda_initialized': torch.cuda.is_initialized(),
          'torch': torch.__version__, 'placement': placement}
with (root / 'cpu-preflight-v2.json').open('x') as stream:
    json.dump(result, stream, indent=2)
print(json.dumps({k:v for k,v in result.items() if k != 'placement'}))
