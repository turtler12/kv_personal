"""Complete translation metadata after successful scaling and verified generation."""
import copy
import json
from pathlib import Path
import shutil

from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_transfer import digest, file_digest, verify_ranks
from scripts.inkling_official_inventory import read, save, sha

root=Path('/experiment')
parent=read(root/'baseline/mapping.json')
plan=read(root/'plan.json')
jobs={j['uid']:j for j in plan['items']}
originals={r['uid']:r for r in plan['quality']['ledger']['items']}
queue=read(root/'queue/queue.json')
audit=[]
for case in queue['cases']:
    if case['name'] in ('native-small','baseline'):continue
    folder=root/'queue'/case['root']/case['name']
    mapping=read(folder/'mapping.json')
    backup=root/'metadata-recovery'/case['name']
    backup.mkdir(parents=True,exist_ok=True)
    shutil.copy2(folder/'mapping.json',backup/'original-mapping.json')
    for uid,item in mapping['items'].items():
        item['translation']=copy.deepcopy(parent['items'][uid]['translation'])
        item['translation'].update(parent_mapper_sha256=item['translation']['mapper_sha256'],
            mapper_sha256=mapping['mapper_digest'],scalar_variant=case['name'])
    save(folder/'mapping.json',mapping)
    save(root/case['name']/'mapping.json',mapping)
    case['mapping_sha256']=sha(folder/'mapping.json')
    for path in (folder/'responses/mapped').glob('*.json'):
        record=read(path)
        assert record['status']=='error' and record['error']=="KeyError('translation')"
        shutil.copy2(path,backup/path.name)
        uid=record['uid'];job=jobs[uid];item=mapping['items'][uid]
        receipts=record['load_receipts']
        assert sorted(r['rank'] for r in receipts)==list(range(8))
        ranks=verify_ranks(root/'queue/small',item['artifact'],record['identity'],job['prefix_length'],
            digest(job['boundary']['input_ids'][:job['prefix_length']]),8)
        by_rank={r['rank']:r for r in ranks}
        for r in receipts:
            assert r['rank_sha256']==by_rank[r['rank']]['sha256']
            assert r['prefill_complete'] and r['artifact']==item['artifact']
            assert r['native_tokens_observed']==len(job['boundary']['input_ids'])-job['prefix_length']
        assert record['raw_generation']['token_ids']==record['response']['raw_output_ids']
        assert record['actual_input_ids']==job['boundary']['input_ids']
        assert record['response']['input_ids_sha256']==job['boundary']['input_ids_sha256']
        boundary=job['boundary']
        record['response']['transfer']=dict(mapper_digest=mapping['mapper_digest'],
            source_revision=item['translation']['source_identity']['model_revision'],
            target_revision=record['identity']['model_revision'],
            target_native_context_tokens=pilot.recomputed_context_tokens(boundary,originals[uid],mapping_entry=item),
            **{k:boundary[k] for k in ('mapped_context_tokens','native_head_tokens','native_suffix_tokens',
                'input_ids_sha256','prompt_sha256','rendered_prompt_sha256')})
        record['mapping_receipt']=item
        record.update(status='ok',metadata_recovery=dict(original_error=record.pop('error'),
            original_record_sha256=file_digest(backup/path.name),validated_rank_files=8,
            reason='Generation, parsing and physical load verification succeeded before missing source translation metadata. Completed the canonical transfer record from the frozen source mapper metadata.'))
        save(path,record)
        audit.append(dict(uid=uid,variant=case['name'],raw_token_count=len(record['raw_generation']['token_ids']),
            validated_rank_files=8,original_record_sha256=file_digest(backup/path.name),repaired_record_sha256=file_digest(path)))
save(root/'queue/queue.json',queue)
save(root/'metadata-recovery/audit.json',audit)
print('Completed metadata for',len(audit),'saved generations, preserving raw outputs.')
