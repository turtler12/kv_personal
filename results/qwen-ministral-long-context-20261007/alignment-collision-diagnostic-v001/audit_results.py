"""Incremental, independent CPU audit of the fixed collision diagnostic panel.

No diagnostic/operator/model imports. Tensor files load weights_only on CPU.
"""
from __future__ import annotations
import argparse
from bisect import bisect_right
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import traceback

PLAN_SHA = '2ef028ff0e0b463518acbe8783ad775fdbcd7ad106e47b7cab3b75951f13ea6c'
DESIGN_SHA = 'd17c031e19c4f9ba315cc25d7e333937bd8a221903f2ee0029c54e76a1b58857'
DEPLOYMENT_SHA = '1e6b227842a35391c26e54a4c78ddcac7a0ce12dc6b341a429cc034d1dc7fb02'
ARMS = ('full-native', 'reconstructed-native', 'collision-projected-native')
BUDGETS = (16384, 32768)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            result.update(chunk)
    return result.hexdigest()


def digest(value, compact=False):
    kwargs = dict(sort_keys=True)
    if compact:
        kwargs.update(separators=(',', ':'), ensure_ascii=False)
    return hashlib.sha256(json.dumps(value, allow_nan=False, **kwargs).encode()).hexdigest()


def read(path):
    def reject(value):
        raise ValueError('nonfinite JSON: ' + value)
    require(Path(path).is_file() and not Path(path).is_symlink(), 'missing/nonregular JSON: ' + str(path))
    return json.loads(Path(path).read_bytes(), parse_constant=reject)


def normalized(text):
    return ' '.join(text.strip().strip('"\'`').rstrip('.').split())


def cpu_only():
    """CLI entry blocks CUDA initialization, network connects and child processes."""
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    def blocked(*args, **kwargs):
        raise RuntimeError('CPU audit forbids CUDA/model/network/subprocess operations')
    def guard(event, args):
        if event in ('socket.connect', 'socket.getaddrinfo', 'subprocess.Popen', 'os.system'):
            blocked()
        if event == 'import' and args[0].split('.')[0] in ('transformers','huggingface_hub','diffusers','accelerate','sentence_transformers'):
            blocked()
    sys.addaudithook(guard)
    import torch
    require(not torch.cuda.is_initialized(), 'CUDA was already initialized')
    torch.cuda._lazy_init = blocked
    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    return torch


def tensor_hash(value):
    """Hash values, geometry and dtype; torch serialization bytes may differ."""
    import torch
    if isinstance(value, torch.Tensor):
        require(value.device.type == 'cpu', 'non-CPU tensor')
        h = hashlib.sha256(str((str(value.dtype), tuple(value.shape))).encode())
        h.update(value.contiguous().view(torch.uint8).numpy())
        return h.hexdigest()
    if isinstance(value, dict):
        return digest({key: tensor_hash(child) for key, child in sorted(value.items())})
    return digest(value)


class Artifacts:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.files = {}

    def path(self, item):
        relative = Path(item['path'])
        require(not relative.is_absolute() and '..' not in relative.parts, 'artifact path escapes panel')
        path = self.root / relative
        require(path.resolve().is_relative_to(self.root) and path.is_file() and not path.is_symlink(), 'missing/unsafe artifact: ' + str(path))
        require(sha(path) == item['sha256'], 'artifact hash differs: ' + str(path))
        if 'bytes' in item:
            require(path.stat().st_size == item['bytes'], 'artifact size differs')
        self.files[str(relative)] = dict(sha256=item['sha256'], bytes=path.stat().st_size)
        return path

    def tensor(self, item):
        import torch
        path = self.path(item)
        require(path.stat().st_size <= 256 * 1024**2, 'single tensor artifact exceeds bounded schema')
        return torch.load(path, map_location='cpu', weights_only=True)


def groups_for(inputs):
    alignment, front = inputs['alignment'], inputs['front_length']
    require(type(front) is int and 0 <= front < len(inputs['prefix_ids']), 'invalid prologue')
    require(len(alignment) == len(inputs['prefix_ids']) - front, 'alignment length differs')
    require(all(type(i) is int and 0 <= i < inputs['source_content'] for i in alignment), 'invalid alignment index')
    require(all(a <= b for a, b in zip(alignment, alignment[1:])), 'nonmonotone alignment')
    groups = []
    for index, source in enumerate(alignment, front):
        if not groups or groups[-1]['source_index'] != source:
            groups.append(dict(source_index=source, positions=[]))
        groups[-1]['positions'].append(index)
    facts = set(inputs['fact_token_positions'])
    return [dict(g, size=len(g['positions']), fact_positions=sorted(set(g['positions']) & facts)) for g in groups]


def check_inputs(entry, case, design_entry):
    require(all(entry[k] == design_entry[k] for k in ('id', 'budget', 'task', 'case_sha256')), 'derivation case identity differs')
    require(digest(case) == entry['case_sha256'] and case['split'] == 'dev', 'original case bytes/content differs')
    x = entry['inputs']
    require(x['case_id'] == case['id'] and x['case_sha256'] == digest(case)
            and x['budget'] == case['budget'] and x['task'] == case['task'], 'input identity differs')
    for key, value in [('input_sha256', x), ('alignment_sha256', x['alignment']), ('source_prefix_sha256', entry['source_prefix_ids']), ('target_prefix_sha256', x['prefix_ids']), ('suffix_sha256', x['suffix_ids'])]:
        require(entry[key] == digest(value), 'token stream hash differs: ' + key)
    for ids in (x['prefix_ids'], x['suffix_ids'], x['answer_ids'], entry['source_prefix_ids']):
        require(ids and all(type(i) is int and i >= 0 for i in ids), 'invalid token IDs')
    require(x['eos_ids'] == [2] and 2 not in x['answer_ids'], 'expected-answer/EOS IDs changed')
    require(x['front_length'] == 2 and x['prefix_ids'][:2] == [1, 3] and x['suffix_ids'][-1] == 4, 'target framing differs')
    require(entry['source_prefix_ids'][:3] == [151644, 872, 198], 'source framing differs')
    source, target = entry['source_offsets'], entry['target_offsets']
    require(len(source) == x['source_content'] == len(entry['source_prefix_ids']) - 3 and len(target) == len(x['prefix_ids']) - 2, 'offset/token dimensions differ')
    for offsets in (source, target):
        require(all(len(o) == 2 and all(type(n) is int for n in o) and 0 <= o[0] <= o[1] <= len(case['prefix']) for o in offsets), 'invalid offsets')
        require(all(a[0] <= b[0] and a[1] <= b[1] for a, b in zip(offsets, offsets[1:])), 'nonmonotone offsets')
    # Frozen synthetic panel is ASCII: no hidden NFC consumption metadata is needed.
    require(case['prefix'].isascii(), 'non-ASCII offsets need unretained NFC certificates')
    by_end = {end: i for i, (_, end) in enumerate(source)}
    shared = sorted(set(by_end) & {end for _, end in target})
    aligned = [by_end[shared[bisect_right(shared, end) - 1]] if bisect_right(shared, end) else 0 for _, end in target]
    require(aligned == x['alignment'], 'shared-boundary alignment differs')
    facts = [dict(char_start=f['char_start'], char_end=f['char_end'], token_positions=[2+i for i, (a,b) in enumerate(target) if a < f['char_end'] and b > f['char_start']]) for f in case['fact_positions']]
    require(facts == entry['fact_spans'] and x['fact_token_positions'] == sorted({p for f in facts for p in f['token_positions']}), 'fact intersections differ')
    total = len(x['prefix_ids']) + len(x['suffix_ids']) + 64
    require(total == entry['target_total_with_reserve'] <= case['budget'] and len(entry['source_prefix_ids']) <= 40960, 'context limit differs')
    return groups_for(x)


def collision_tensor(payload, groups, front, metrics):
    import torch
    indices = [i for i,g in enumerate(groups) if g['size'] > 1]
    positions = [p for i in indices for p in groups[i]['positions']]
    require(payload['group_indices'].dtype == torch.int64 and payload['group_indices'].tolist() == indices, 'collision group index tensor differs')
    require(payload['target_positions'].dtype == torch.int64 and payload['target_positions'].tolist() == positions, 'collision positions tensor differs')
    rows, bf16 = payload['native_rows'], payload['means_bf16']
    saved = payload.get('means_fp32')  # v001 only; v002 removes this redundant serialization.
    require(set(payload) in ({'native_rows','means_bf16','group_indices','target_positions'},
                             {'native_rows','means_fp32','means_bf16','group_indices','target_positions'}), 'unknown collision payload layout')
    require(rows.dtype == bf16.dtype == torch.bfloat16, 'collision dtype differs')
    require(rows.ndim == bf16.ndim == 2 and rows.shape == (len(positions), bf16.shape[1]) and len(bf16) == len(indices), 'collision tensor geometry differs')
    require(all(bool(torch.isfinite(v).all()) for v in (rows,bf16)), 'nonfinite collision tensor')
    sizes = [groups[i]['size'] for i in indices]
    # Explicit groups, independent of the author's segment_reduce/repeat_interleave.
    parts = rows.split(sizes) if sizes else []
    recomputed = torch.stack([part.float().sum(0) / len(part) for part in parts]) if parts else bf16.float()
    if saved is not None:
        require(saved.dtype == torch.float32 and saved.shape == bf16.shape and torch.equal(recomputed, saved), 'FP32 collision means differ')
    require(torch.equal(recomputed.to(torch.bfloat16), bf16), 'single BF16 cast differs')
    prefix = front + sum(g['size'] for g in groups)
    require(metrics['shape'] == [prefix, rows.shape[1]] and metrics['left_dtype'] == metrics['right_dtype'] == 'torch.bfloat16' and metrics['finite'] is True, 'projection metric geometry differs')
    require(metrics['unchanged_noncollisions'] is True, 'prologue/singleton preservation receipt missing')
    deltas = [part.float() - bf16[i].float() for i,part in enumerate(parts)]
    maximum = max((float(d.abs().max()) for d in deltas), default=0.)
    square_sum = sum(float(d.double().square().sum()) for d in deltas)
    rms = math.sqrt(square_sum / (prefix * rows.shape[1]))
    require(maximum == metrics['max_abs'] and metrics['equal'] == (maximum == 0), 'projection maximum/equality differs')
    # Reporting FP64 audit RMS avoids confusing platform reductions with changed means.
    return dict(value_sha256=tensor_hash(payload), groups=len(indices), collision_rows=len(positions),
                fp32_means_retained=saved is not None, fp32_means_exact=True if saved is not None else None,
                recomputed_fp32_sha256=tensor_hash(recomputed), bf16_cast_exact=True, max_abs=maximum, audit_rms_fp64=rms,
                recorded_rms=metrics['rms'], rms_difference=rms-metrics['rms'], preservation_receipt=True)


def flatten(value):
    require(isinstance(value, list), 'actual positions missing')
    return [n for row in value for n in row] if value and isinstance(value[0], list) else value


def check_position(record, actual):
    values = flatten(actual)
    require(values and all(type(x) is int for x in values), 'position vector invalid')
    require(record['count'] == len(values) and record['first'] == values[0] and record['last'] == values[-1]
            and record['contiguous'] == (values == list(range(values[0],values[0]+len(values))))
            and record['sha256'] == digest(values, compact=True), 'actual position summary/hash differs')
    return values


def compact(value):
    if isinstance(value, dict):
        return {k:compact(v) for k,v in value.items() if k != 'actual' and not k.endswith('_actual')}
    if isinstance(value, list):
        return [compact(v) for v in value]
    return value


def check_trace(events, lengths, starts, prefix):
    decoders = [e for e in events if e['kind'] == 'decoder']
    require([e['input_length'] for e in decoders] == lengths and len(starts) == len(decoders), 'actual forward sequence differs')
    index = 0
    for event in events:
        if event['kind'] == 'cache_rope':
            require(check_position(event['positions'], event['positions']['actual']) == list(range(prefix)), 'reconstructed cache RoPE positions differ')
            continue
        require(event['kind'] == 'decoder', 'unknown trace event')
        length, start = lengths[index], starts[index]
        index += 1
        require(event['cache_before'] == start and event['cache_after'] == start+length and event['use_cache'] is True and event['returned'] is True, 'actual cache length/start differs')
        expected = list(range(start,start+length))
        for key in ('cache_position','position_ids'):
            require(check_position(event[key],event[key+'_actual']) == expected, 'actual decoder positions differ')
        require(event['rotary_positions'], 'rotary trace missing')
        for r in event['rotary_positions']:
            require(check_position(r,r['actual']) == expected, 'actual rotary positions differ')
    return True


def difference(a,b):
    import torch
    require(a.shape == b.shape and bool(torch.isfinite(a).all() and torch.isfinite(b).all()), 'invalid compared logits')
    a,b=a.float(),b.float()
    delta=a-b
    cosine=float(torch.nn.functional.cosine_similarity(a.reshape(1,-1),b.reshape(1,-1)))
    return dict(max_abs=float(delta.abs().max()), rms=float(delta.square().mean().sqrt()), cosine=cosine, equal=torch.equal(a,b))


def native_gate(a,b,metrics):
    failures=[]
    if a['token_ids'] != b['token_ids']: failures.append('greedy_ids_differ')
    if not(a['ended'] is True and b['ended'] is True): failures.append('native_or_split_did_not_reach_eos')
    if a['ended'] != b['ended']: failures.append('eos_termination_differs')
    if metrics['cosine'] < .999: failures.append('first_logit_cosine_below_0.999')
    if metrics['max_abs'] > .5: failures.append('first_logit_max_abs_above_0.5')
    if a.get('generation_error') or b.get('generation_error'): failures.append('generation_error')
    return dict(passed=not failures,failures=failures,raw_cosine=metrics['cosine'],raw_maxabs=metrics['max_abs'])


def frozen(record):
    require(record['training'] is False and record['training_module_count'] == 0 and record['trainable_parameters'] == 0 and record['total_parameters'] == 13945031680
            and record['devices'] == ['cuda:1'] and record['floating_dtypes'] == ['torch.bfloat16'] and record['source_model_loaded'] is False, 'frozen metadata differs')


def audit_case(directory, inputs, case, artifacts, groups):
    import torch
    result=read(directory/'metrics.json')
    require(result['status']=='complete' and all(result[k]==inputs[k] for k in ('case_id','repeat','budget','task','case_sha256')), 'case completion/identity differs')
    require(read(directory/'inputs.json')==inputs, 'case token streams differ from CPU derivation')
    require(set(result['arms'])==set(ARMS), 'diagnostic arms missing')
    frozen(result['frozen_before']); frozen(result['frozen_after'])
    require(result['frozen_before']==result['frozen_after'], 'frozen metadata changed')
    prefix,suffix=len(inputs['prefix_ids']),len(inputs['suffix_ids'])
    expected=inputs['answer_ids']+[2]
    require(result['forced_expected_token_ids']==expected, 'forced expected history differs')
    firsts,forceds,arms={},{},{}
    for arm in ARMS:
        row=result['arms'][arm]
        require(read(directory/(arm+'-metrics.json'))==row, 'arm/case metrics disagree')
        ids=row['token_ids']
        require(ids and len(ids)<=64 and all(type(i) is int and 0<=i<131072 for i in ids) and type(row['ended']) is bool and row['ended']==(ids[-1]==2) and 2 not in ids[:-1], 'greedy EOS envelope invalid')
        require(row['generation_error'] is None and row['exact']==(normalized(row['text'])==normalized(case['answer'])), 'original exact score/error differs')
        require(row['forced_expected_token_ids']==expected, 'arm forced history differs')
        first,forced_logits=artifacts.tensor(row['first_logits']),artifacts.tensor(row['forced_logits'])
        require(first.dtype==forced_logits.dtype==torch.float32 and list(first.shape)==[131072] and list(forced_logits.shape)==[len(expected),131072], 'logit shape/dtype differs')
        require(bool(torch.isfinite(first).all() and torch.isfinite(forced_logits).all()) and torch.equal(first,forced_logits[0]) and int(first.argmax())==ids[0], 'first/forced finite/argmax evidence differs')
        forced_logprobs=forced_logits.log_softmax(-1)[torch.arange(len(expected)),expected].tolist()
        trace=artifacts.tensor(row['actual_trace'])
        require(compact(trace['greedy'])==row['greedy_trace'] and compact(trace['forced'])==row['forced_trace'], 'actual/compact trace differs')
        initial=([prefix+suffix] if arm==ARMS[0] else [prefix,suffix] if arm==ARMS[1] else [suffix])
        lengths=initial+[1]*(len(ids)-int(row['ended']))
        starts=([0] if arm==ARMS[0] else [0,prefix] if arm==ARMS[1] else [prefix])+list(range(prefix+suffix,prefix+suffix+len(ids)-int(row['ended'])))
        check_trace(trace['greedy'],lengths,starts,prefix)
        check_trace(trace['forced'],[1]*len(inputs['answer_ids']),list(range(prefix+suffix,prefix+suffix+len(inputs['answer_ids']))),prefix)
        require(row['greedy_forward_lengths']==lengths and row['forced_forward_lengths']==[1]*len(inputs['answer_ids']), 'recorded forward lengths differ')
        require(all(row[k]['passed'] is True for k in ('greedy_position_integrity','forced_position_integrity','forward_length_integrity')), 'recorded trace integrity failed')
        arms[arm]=dict(exact=row['exact'],ended=row['ended'],token_ids=ids,text=row['text'],
                       first_value_sha256=tensor_hash(first),forced_value_sha256=tensor_hash(forced_logits),trace_value_sha256=tensor_hash(trace),
                       forced_logprobs=forced_logprobs,forced_logprob_differences=[x-y for x,y in zip(forced_logprobs,row['forced_token_logprob'],strict=True)])
        firsts[arm],forceds[arm]=first,forced_logits
        del trace
    comparison=difference(firsts[ARMS[0]],firsts[ARMS[1]])
    gate=native_gate(result['arms'][ARMS[0]],result['arms'][ARMS[1]],comparison)
    recorded=result['native_integrity']
    require(gate['passed']==recorded['passed'] and gate['failures']==recorded['failures'], 'native gate disagreement from actual vectors')
    require(comparison['max_abs']==recorded['first_logit_max_abs']
            and recorded['greedy_ids_equal']==(result['arms'][ARMS[0]]['token_ids']==result['arms'][ARMS[1]]['token_ids']), 'native metric/greedy receipt differs')
    forced_comparisons={}
    for a,b in ((ARMS[0],ARMS[1]),(ARMS[1],ARMS[2])):
        values=[difference(x,y) for x,y in zip(forceds[a],forceds[b],strict=True)]
        saved=result['logit_comparisons'][a+'__'+b]
        require(len(saved)==len(values), 'forced comparison count differs')
        for i,(actual,recorded_metric) in enumerate(zip(values,saved,strict=True)):
            require(recorded_metric['expected_token_index']==i and recorded_metric['shape']==[131072]
                    and recorded_metric['finite'] is True and recorded_metric['equal']==actual['equal']
                    and recorded_metric['max_abs']==actual['max_abs'], 'forced maximum/equality receipt differs')
        forced_comparisons[a+'__'+b]=[dict(expected_token_index=i,**m,recorded=saved[i]) for i,m in enumerate(values)]
    del firsts,forceds
    mapping=read(directory/'collision-map.json')
    indices=[i for i,g in enumerate(groups) if g['size']>1]
    require(mapping==dict(groups=groups,collision_group_indices=indices,collision_target_positions=[p for i in indices for p in groups[i]['positions']],prologue_length=inputs['front_length']), 'collision map/fact intersections differ')
    projection=result['projection']
    require(read(directory/'projection-metrics.json')==projection and projection['map']==mapping, 'projection receipts differ')
    require({(m['kind'],m['layer']) for m in projection['per_layer']}=={(k,i) for k in ('k','v') for i in range(40)} and len(projection['per_layer'])==80, 'KV/layer coverage differs')
    layers=[]
    for metric in projection['per_layer']:
        require(metric['shape']==[prefix,1024], 'raw layer shape differs')
        payload=artifacts.tensor(metric['artifact'])
        row=collision_tensor(payload,groups,inputs['front_length'],metric)
        layers.append(dict(kind=metric['kind'],layer=metric['layer'],**row))
        del payload
    cache=result['genuine_vs_reconstructed_cache']
    require(cache==read(directory/'native-cache-comparison.json') and len(cache['layers'])==40, 'native cache receipt missing/different')
    changed=[m['layer'] for m in cache['layers'] if not m['key']['equal'] or not m['value']['equal']]
    require(cache['all_equal']==(not changed) and cache['first_differing_layer']==(changed[0] if changed else None), 'native cache receipt inconsistent')
    return dict(case_id=inputs['case_id'],repeat=inputs['repeat'],budget=inputs['budget'],task=inputs['task'],arms=arms,
                native_gate=gate,recorded_native_gate=recorded,first_logit_metrics=comparison,forced_comparisons=forced_comparisons,
                collisions=layers,collision_group_count=len(indices),fact_collision_positions=sorted({p for i in indices for p in groups[i]['fact_positions']}),
                native_cache_equality_receipt=cache['all_equal'],actual_positions_verified=True,frozen_metadata_verified=True)


def conclusions(rows):
    losses={str(b):[0,0] for b in BUDGETS}
    repeats=[]
    for case_id in sorted({r['case_id'] for r in rows}):
        pair=sorted([r for r in rows if r['case_id']==case_id],key=lambda r:r['repeat'])
        require(len(pair)==2 and [r['repeat'] for r in pair]==[0,1], 'repeat pair missing/duplicate')
        a,b=pair
        outputs=all(all(a['arms'][arm][k]==b['arms'][arm][k] for k in ('exact','ended','token_ids','first_value_sha256','forced_value_sha256')) for arm in ARMS)
        traces=all(a['arms'][arm]['trace_value_sha256']==b['arms'][arm]['trace_value_sha256'] for arm in ARMS)
        raw={(r['kind'],r['layer']):r['value_sha256'] for r in a['collisions']}=={(r['kind'],r['layer']):r['value_sha256'] for r in b['collisions']}
        repeats.append(dict(case_id=case_id,output_and_logit_values_equal=outputs,actual_trace_values_equal=traces,collision_values_equal=raw))
        if a['task'] in ('lookup','composition'):
            for row in pair:
                losses[str(row['budget'])][row['repeat']]+=int(row['arms'][ARMS[1]]['exact'] and not row['arms'][ARMS[2]]['exact'])
    stable=all(r['output_and_logit_values_equal'] for r in repeats)
    supported=[b for b,counts in losses.items() if min(counts)>=2]
    label=('material-contribution-both-budgets' if len(supported)==2 else 'material-contribution-one-budget' if supported else 'mechanism-downranked' if all(sum(v)==0 for v in losses.values()) else 'inconclusive')
    if not stable: label='inconclusive-nonreproducible'
    return dict(hard_case_losses=losses,all_repeats_equal=stable,descriptive_conclusion=label,repeat_value_checks=repeats)


def check_feasibility(rows, recorded):
    """Count retained tensor elements independently from the original alignments."""
    geometry=dict(num_hidden_layers=40,num_key_value_heads=8,head_dim=128,vocab_size=131072)
    details=[]
    for row in rows:
        groups=groups_for(row['inputs'])
        collisions=[g for g in groups if g['size']>1]
        count=sum(g['size'] for g in collisions)
        # Two repeats, K/V, forty layers, 1024 BF16 scalars per token.
        per_position=2*2*40*1024*2
        details.append(dict(case_id=row['id'],native_collision_rows=count,collision_groups=len(collisions),
            native_rows_bytes=count*per_position,projected_bf16_means_bytes=len(collisions)*per_position,
            first_and_forced_logits_bytes=2*3*(len(row['inputs']['answer_ids'])+2)*131072*4,
            removed_redundant_fp32_means_bytes=len(collisions)*per_position*2))
    payload=sum(d['native_rows_bytes']+d['projected_bf16_means_bytes']+d['first_and_forced_logits_bytes'] for d in details)
    total=payload+2*1024**3
    expected=dict(format='collision-native-rows-and-bf16-means-v002',target_geometry=geometry,
        repeats=2,kv_kinds=2,arms=3,bf16_bytes=2,logit_dtype_bytes=4,cases=details,
        required_tensor_bytes=payload,overhead_reserve_bytes=2*1024**3,required_with_reserve_bytes=total,
        limit_bytes=16*1024**3,fits=total<=16*1024**3,
        old_layout_tensor_bytes=payload+sum(d['removed_redundant_fp32_means_bytes'] for d in details))
    require(recorded==expected,'artifact feasibility estimate differs')
    require(expected['fits'],'artifact estimate exceeds fixed 16GiB limit')
    return expected


def audit(attempt, design_path, case_file):
    torch=cpu_only()
    attempt=Path(attempt).resolve(); output=attempt/'result'; panel=output/'panel'
    design=read(design_path)
    require(sha(design_path)==DESIGN_SHA and design['plan_sha256']==PLAN_SHA, 'frozen design/plan differs')
    if case_file is None: case_file=design['remote_case_file']
    case_file=Path(case_file)
    require(sha(case_file)==design['case_file_sha256'], 'complete original case file differs')
    originals=[json.loads(line) for line in case_file.read_text().splitlines() if line.strip()]
    require(len(originals)==48 and len({c['id'] for c in originals})==48 and all(c['split']=='dev' for c in originals), 'original DEV48 file invalid')
    by_id={c['id']:c for c in originals}
    worker,launch,supervisor,progress=[read(p) for p in (output/'worker-receipt.json',attempt/'launch-receipt.json',attempt/'supervisor-status.json',output/'panel-progress.json')]
    require(supervisor['stage']=='completed' and supervisor['returncode']==0 and worker['status']=='completed' and progress['status']=='completed', 'attempt incomplete')
    require(worker['stage']==launch['operation']=='gpu' and worker['deployment_sha256']==launch['deployment_sha256']==DEPLOYMENT_SHA, 'GPU/deployment binding differs')
    require(worker['source_weights_loaded'] is False and worker['training_updates']==0 and worker['final_evaluated'] is False, 'diagnostic scope differs')
    derivation=read(output/'derivation.json')
    require(sha(output/'derivation.json')==worker['derivation_sha256']==launch['derivation_sha256'] and derivation['design_sha256']==DESIGN_SHA and derivation['case_file_sha256']==sha(case_file), 'derivation binding differs')
    require(all(derivation[k] is False for k in ('models_loaded','source_weights_loaded','cuda_initialized','final_evaluated','cases_dropped')) and derivation['training_updates']==0 and not derivation['failures'], 'CPU derivation scope differs')
    require(len(derivation['cases'])==12 and len(progress['cases'])==24 and derivation['status']=='complete', 'complete panel/derivation count differs')
    feasibility=check_feasibility(derivation['cases'],derivation['artifact_feasibility'])
    frozen_before,frozen_after=read(output/'frozen-before.json'),read(output/'frozen-after.json')
    frozen(frozen_before);frozen(frozen_after);require(frozen_before==frozen_after,'attempt frozen state changed')
    artifacts=Artifacts(panel)
    rows=[]
    expected_paths=set()
    for repeat in (0,1):
        for entry,expected in zip(derivation['cases'],design['cases'],strict=True):
            case=by_id[expected['id']]
            groups=check_inputs(entry,case,expected)
            inputs=dict(entry['inputs'],repeat=repeat)
            directory=panel/('repeat-'+str(repeat))/case['id']
            expected_paths.add(directory/'metrics.json')
            compact_row=next(c for c in progress['cases'] if c['case_id']==case['id'] and c['repeat']==repeat)
            require(artifacts.path(compact_row['metrics'])==directory/'metrics.json' and compact_row['status']=='completed', 'progress case receipt differs')
            rows.append(audit_case(directory,inputs,case,artifacts,groups))
    require(set(panel.glob('repeat-*/*/metrics.json'))==expected_paths, 'extra/replaced case outcomes')
    summary=conclusions(rows)
    for key in ('hard_case_losses','all_repeats_equal','descriptive_conclusion'):
        require(summary[key]==progress['summary'][key], 'recorded descriptive conclusion differs: '+key)
    require(not torch.cuda.is_initialized(),'audit initialized CUDA')
    return dict(status='complete',audit_integrity_passed=True,cases=rows,case_repeats_audited=24,artifact_feasibility=feasibility,
                summary=summary,native_failures=[dict(case_id=r['case_id'],repeat=r['repeat'],gate=r['native_gate']) for r in rows if not r['native_gate']['passed']],
                input_sha256={str(p):sha(p) for p in (Path(design_path),case_file,output/'derivation.json',output/'panel-progress.json',output/'worker-receipt.json',attempt/'launch-receipt.json',attempt/'supervisor-status.json')},
                artifact_sha256=artifacts.files,auditor_sha256=sha(__file__),cuda_initialized=False,models_loaded=False,network_used=False,
                final_evaluated=False,scientific_success=False,privileged_target_cache_intervention=True,deployable_translator=False,task_quality_upper_bound=False,
                limitations=['Prologue/singletons and genuine/reconstructed full-cache equality have hash-bound receipts; original noncollision rows/full caches were not retained for independent tensor equality.',
                             'Frozen metadata is checked; parameter bytes and .grad tensors are not retained. The bound core checks no populated gradients, but this audit cannot repeat that dynamic check.',
                             'Token streams and ASCII offsets are hash-bound and alignment is independently reconstructed. Exact scoring uses recorded decoded text: this audit does not independently prove token IDs decode to that text or retokenize gold answers. Tokenizer assets/identities are validated separately by the bound CPU operator; actual first-logit argmax is checked.',
                             'FP32 forced logprob/logit reduction differences are reported; native gate verdict disagreement fails closed. FP32 group means are independently recomputed; retained BF16 casts require exact equality. Optional v001 FP32 mean artifacts also require exact equality.'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt-dir',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--design',default=str(Path(__file__).with_name('design.json')))
    parser.add_argument('--case-file')
    args=parser.parse_args()
    destination=Path(args.output)
    require(not destination.exists(),'audit output already exists')
    try:
        report=audit(args.attempt_dir,args.design,args.case_file)
        exit_code=0
    except Exception:
        report=dict(status='failed',audit_integrity_passed=False,error=traceback.format_exc(),auditor_sha256=sha(__file__),scientific_success=False,final_evaluated=False)
        exit_code=1
    with destination.open('x') as stream:
        json.dump(report,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(status=report['status'],audit_integrity_passed=report['audit_integrity_passed'])))
    return exit_code


if __name__=='__main__':
    raise SystemExit(main())
