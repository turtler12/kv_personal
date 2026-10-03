"""Collect completed JSON/log evidence with a size-audited 160 MiB bound."""
import json
from pathlib import Path
import operate

ROOT = Path(__file__).resolve().parent
measured = json.loads((ROOT / 'metadata-size-preflight-v1.json').read_text())
assert measured['contains_tensors'] is False
assert measured['file_count'] == 274
assert measured['total_bytes'] == 131322894
assert 100 * 1024**2 < measured['total_bytes'] < 160 * 1024**2
# Keep all installed hash, path, suffix, traversal and tensor-exclusion checks.
operate.MAX_METADATA_BYTES = 160 * 1024**2
operate.collect('h100')
