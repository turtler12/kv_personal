#!/usr/bin/env python3
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TAU = ROOT / 'qwen-tau2-n100-retry2'

out = {'status': 'active', 'phases': {}}
for phase in ('pilot', 'full'):
    phase_dir = TAU / phase
    domains = {}
    all_rewards = []
    infra_errors = 0
    observed = 0
    if phase_dir.exists():
        for result in sorted(phase_dir.rglob('results.json')):
            domain = result.parts[-3] if len(result.parts) >= 3 else result.parent.name
            data = json.loads(result.read_text())
            rewards = []
            errors = 0
            for sim in data.get('simulations', []):
                observed += 1
                reward = (sim.get('reward_info') or {}).get('reward')
                if isinstance(reward, (int, float)):
                    rewards.append(float(reward))
                    all_rewards.append(float(reward))
                termination = str(sim.get('termination_reason') or sim.get('termination') or '')
                error = str(sim.get('error') or '')
                if 'infrastructure' in termination.lower() or 'infrastructure' in error.lower():
                    errors += 1
                    infra_errors += 1
            domains[domain] = {
                'observed': len(data.get('simulations', [])),
                'scored': len(rewards),
                'passed': sum(r > 0 for r in rewards),
                'accuracy': sum(rewards) / len(rewards) if rewards else None,
                'infrastructure_errors': errors,
            }
    out['phases'][phase] = {
        'observed': observed,
        'scored': len(all_rewards),
        'passed': sum(r > 0 for r in all_rewards),
        'accuracy': sum(all_rewards) / len(all_rewards) if all_rewards else None,
        'infrastructure_errors': infra_errors,
        'domains': domains,
    }

pilot = out['phases']['pilot']
if out['phases']['full']['observed'] >= 100:
    out['status'] = 'complete'
elif pilot['observed'] >= 15:
    out['status'] = 'pilot_passed' if pilot['accuracy'] >= 0.30 and pilot['infrastructure_errors'] <= max(1, pilot['observed']//5) else 'pilot_stopped'
elif (TAU / 'STOPPED').exists():
    out['status'] = 'pilot_stopped'

(ROOT / 'qwen_tau2_progress.json').write_text(json.dumps(out, indent=2, sort_keys=True) + '\n')
print(json.dumps(out, indent=2, sort_keys=True))
