#!/usr/bin/env python3
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
default_tau = ROOT / 'inputs' / 'tau2-results'
if not default_tau.exists():
    default_tau = ROOT / 'qwen-tau2-n100-retry2'
TAU = Path(os.environ.get('TAU2_RESULTS_ROOT', default_tau))
if not TAU.exists():
    raise SystemExit(f'Tau2 results root does not exist: {TAU}')

out = {'status': 'active', 'phases': {}}
phase_simulations = {}
for phase in ('pilot', 'full', 'repair'):
    phase_dir = TAU / phase
    domains = {}
    all_rewards = []
    infra_errors = 0
    observed = 0
    simulations = {}
    if phase_dir.exists():
        for result in sorted(phase_dir.rglob('results.json')):
            domain = result.parts[-3] if len(result.parts) >= 3 else result.parent.name
            data = json.loads(result.read_text())
            rewards = []
            errors = 0
            domain_observed = 0
            for sim in data.get('simulations', []):
                observed += 1
                domain_observed += 1
                task_id = str(sim.get('task_id'))
                simulations[(domain, task_id)] = sim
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
                'observed': domain_observed,
                'scored': len(rewards),
                'passed': sum(r > 0 for r in rewards),
                'accuracy': sum(rewards) / len(rewards) if rewards else None,
                'infrastructure_errors': errors,
            }
    phase_simulations[phase] = simulations
    out['phases'][phase] = {
        'observed': observed,
        'scored': len(all_rewards),
        'passed': sum(r > 0 for r in all_rewards),
        'accuracy': sum(all_rewards) / len(all_rewards) if all_rewards else None,
        'infrastructure_errors': infra_errors,
        'domains': domains,
    }

# A successful repair replaces the corresponding infrastructure-excluded full
# observation. It never increases the scheduled N=100 denominator.
combined = dict(phase_simulations['full'])
repaired_task_ids = []
for key, sim in phase_simulations['repair'].items():
    reward = (sim.get('reward_info') or {}).get('reward')
    if isinstance(reward, (int, float)) and key in combined:
        combined[key] = sim
        repaired_task_ids.append(key[1])

combined_domains = {}
combined_rewards = []
combined_infra = 0
for (domain, _task_id), sim in combined.items():
    rec = combined_domains.setdefault(
        domain, {'observed': 0, 'rewards': [], 'infrastructure_errors': 0}
    )
    rec['observed'] += 1
    reward = (sim.get('reward_info') or {}).get('reward')
    if isinstance(reward, (int, float)):
        rec['rewards'].append(float(reward))
        combined_rewards.append(float(reward))
    termination = str(sim.get('termination_reason') or sim.get('termination') or '')
    error = str(sim.get('error') or '')
    if 'infrastructure' in termination.lower() or 'infrastructure' in error.lower():
        rec['infrastructure_errors'] += 1
        combined_infra += 1
out['combined_full'] = {
    'observed': len(combined),
    'scored': len(combined_rewards),
    'passed': sum(r > 0 for r in combined_rewards),
    'accuracy': sum(combined_rewards) / len(combined_rewards) if combined_rewards else None,
    'infrastructure_errors': combined_infra,
    'repaired_scored': len(repaired_task_ids),
    'repaired_task_ids': sorted(repaired_task_ids, key=int),
    'domains': {
        domain: {
            'observed': rec['observed'],
            'scored': len(rec['rewards']),
            'passed': sum(r > 0 for r in rec['rewards']),
            'accuracy': sum(rec['rewards']) / len(rec['rewards']) if rec['rewards'] else None,
            'infrastructure_errors': rec['infrastructure_errors'],
        }
        for domain, rec in sorted(combined_domains.items())
    },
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
