"""Bind a scoring-only correction before inference without repeating selection."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys

root = Path('/home/ubuntu/kv-public-benchmarks-20261012')
current = root / 'source/research/public_cross_family_benchmark.py'
old = root / 'preparation-evaluator.py'

def functions(path):
    return {n.name: ast.dump(n, include_attributes=False)
            for n in ast.parse(path.read_text()).body if isinstance(n, ast.FunctionDef)}

before, after = functions(old), functions(current)
changed = [name for name in before if before[name] != after.get(name)]
assert set(changed) <= {'score', 'summarize'}, changed
assert not (root / 'evaluation-v1').exists(), 'No amendment after inference starts'
sys.path.insert(0, str(root / 'source/research'))
spec = importlib.util.spec_from_file_location('final_benchmark', current)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
original = root / 'prepared-v2'
manifest, cases = module.load_frozen(original / 'manifest.json')
assert all(manifest['source_code_sha256'][key] == value
           for key, value in module.source_hashes().items()
           if key != 'research/public_cross_family_benchmark.py')
dest = root / 'prepared-final'
dest.mkdir()
for filename in ('cases.jsonl', 'admissions.jsonl'):
    shutil.copyfile(original / filename, dest / filename)
manifest['preparation_source_code_sha256'] = manifest['source_code_sha256']
manifest['source_code_sha256'] = module.source_hashes()
manifest['scoring_amendment_before_inference'] = {
    'original_manifest_sha256': hashlib.sha256((original/'manifest.json').read_bytes()).hexdigest(),
    'changed_existing_functions': changed,
    'reason': 'Reject prose/ambiguous MCQ outputs; report invalid answers explicitly.',
    'selection_and_prompts_unchanged': True,
    'inference_started': False,
}
module.write_new_json(dest / 'manifest.json', manifest)
module.load_frozen(dest / 'manifest.json')
print(json.dumps({'counts':manifest['counts'], 'eligible':manifest['eligible_counts'],
    'manifest_sha256':hashlib.sha256((dest/'manifest.json').read_bytes()).hexdigest()}))
