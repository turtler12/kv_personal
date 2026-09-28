"""End-to-end sender and two fresh receiver processes; mechanics only."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

out = Path(__file__).resolve().parent
root = out.parents[1]
base = [str(root / 'research/kv-transfer/.venv/bin/python'), '-u', '-m']
shared = ['--manifest', str(out / 'candidate-v3-frozen-local.json'), '--device', 'mps', '--dtype', 'float16', '--research']
sender = out / 'mps-sender-cli-v1'
commands = [('sender', base + ['router.research.real_kv_transfer.mesh_sender'] + shared + [
    '--path', 'qwen3', 'phi3', '--checkpoint', str(out / 'mps-qwen-phi-train-v2/best.pt'),
    '--case', str(out / 'sender-cli-case-v1.json'), '--output', str(sender), '--max-new-tokens', '8'])]
receivers = [out / ('mps-receiver-cli-v1-' + str(i)) for i in range(2)]
for i, receiver in enumerate(receivers):
    commands.append(('receiver-' + str(i), base + ['router.research.real_kv_transfer.mesh_receiver'] + shared + [
        '--message', str(sender / 'cache-message.pt'), '--request', str(sender / 'receiver-request.json'), '--output', str(receiver)]))
for name, command in commands:
    print(name, flush=True)
    with (out / ('sender-receiver-cli-v1-' + name + '.log')).open('x') as log:
        subprocess.run(command, cwd=root, env={**os.environ, 'PYTHONPATH': str(root / 'research')}, stdout=log, stderr=subprocess.STDOUT, check=True)
s = json.loads((sender / 'sender-result.json').read_text())
reports = [json.loads((p / 'result.json').read_text()) for p in receivers]
assert len({s['producer_process_id'], *(r['process_id'] for r in reports)}) == 3
for r in reports:
    assert s['final_cache_sha256'] == r['loaded_cache_sha256']
    assert all(not call['used_native_prefix'] for call in r['forward_trace'])
    assert r['forward_trace'][0]['input_tokens'] == r['suffix_tokens']
assert reports[0]['first_logits_sha256'] == reports[1]['first_logits_sha256']
assert reports[0]['token_ids'] == reports[1]['token_ids']
assert reports[0]['terminated'] == reports[1]['terminated']
result = {'mechanics_passed': True, 'quality_certified': False, 'path': ['qwen3','phi3'],
          'process_ids': [s['producer_process_id'], *(r['process_id'] for r in reports)],
          'cache_sha256': s['final_cache_sha256'], 'first_logits_sha256': reports[0]['first_logits_sha256'],
          'suffix_tokens': reports[0]['suffix_tokens'], 'prefix_tokens': reports[0]['prefix_tokens'],
          'response': reports[0]['response'], 'gold': 'peach',
          'exclusion': 'transport-case-v1.json is excluded from qualification; proof establishes byte/logit/token reproducibility, not quality'}
(out / 'sender-receiver-cli-v1-result.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result), flush=True)
