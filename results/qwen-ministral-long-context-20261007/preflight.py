"""CPU validation against the real pinned tokenizers and model configuration."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from transformers import AutoConfig, AutoTokenizer, MistralCommonBackend
from chat_protocol import ChatProtocol
from data import generate_case
from tokenization import encode_with_offsets, boundary_alignment

SOURCE = '/dev/shm/onetriangle-qwen-cache/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    target_path = json.loads((Path(args.root) / 'target-path.json').read_text())['path']
    source = AutoTokenizer.from_pretrained(SOURCE, local_files_only=True)
    target = MistralCommonBackend.from_pretrained(target_path, local_files_only=True)
    sc, tc = AutoConfig.from_pretrained(SOURCE), AutoConfig.from_pretrained(target_path)
    sp, tp = ChatProtocol.build(source), ChatProtocol.build(target)
    rows = []
    for budget in (2048, 16384, 32768):
        for i in range(12):
            case = generate_case('dev', i, budget, target, task=('lookup', 'composition', 'prose')[i % 3], reserve=160)
            for wrong in (False, True):
                document = case['wrong_prefix'] if wrong else case['prefix']
                si, so = encode_with_offsets(source, document)
                ti, to = encode_with_offsets(target, document)
                alignment = boundary_alignment(so, to)
                assert len(alignment) == len(ti)
                assert all(0 <= x < len(si) for x in alignment)
                question = '\n\n' + case['suffix'] + '\nGive only the exact answer, with no explanation.'
                suffix = tp.suffix(target.encode(question, add_special_tokens=False))
                assert len(tp.prefix(ti)) + len(suffix) + 64 <= budget
                assert len(sp.prefix(si)) <= sc.max_position_embeddings
                assert target.decode(ti, skip_special_tokens=False) == document
                rows.append(dict(id=case['id'], wrong=wrong, budget=budget,
                                 source_tokens=len(sp.prefix(si)), target_tokens=len(tp.prefix(ti)),
                                 target_total_reserved=len(tp.prefix(ti)) + len(suffix) + 64))
    output = dict(passed=True, source_config=sc.to_dict(), target_config=tc.to_dict(),
                  source_front=sp.front, source_back=sp.back, target_front=tp.front,
                  target_back=tp.back, cases=rows,
                  token_stream='Explicitly segmented document and question IDs; identical in native and mapped arms.')
    Path(args.output).write_text(json.dumps(output, indent=2))
    print(json.dumps(dict(passed=True, cases=len(rows), max_source_tokens=max(x['source_tokens'] for x in rows))))


if __name__ == '__main__':
    main()
