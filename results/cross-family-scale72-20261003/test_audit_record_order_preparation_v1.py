from __future__ import annotations

import importlib.util
import copy
import json
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest


SCRIPT = Path(__file__).with_name("audit_record_order_preparation_v1.py")


def module() -> Any:
    spec = importlib.util.spec_from_file_location("length_adaptation_audit_tested", SCRIPT)
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


class Tokenizer:
    eos_token_id = 99
    pad_token_id = 0

    def encode(self, value: str, *, add_special_tokens: bool) -> list[int]:
        assert add_special_tokens is False
        return [len(part) for part in value.split()]


def cases() -> list[dict[str, Any]]:
    return [
        {"id": f"case-{index}", "base_id": f"base-{index:03d}", "prefix": f"fact {index}"}
        for index in range(128)
    ]


def test_independent_seeds_preserve_assignment_but_change_order():
    value = module()
    assert value.SCHEMA == "scale72-record-order-preparation-audit/v1"
    first = value._expected_order(cases(), Tokenizer(), 17, 18)
    second = value._expected_order(cases(), Tokenizer(), 17, 19)
    assert first != second
    assert sorted(first) == sorted(second)
    assert len({row[0] for row in first}) == 128
    assert {length: sum(row[1] == length for row in first) for length in value.LENGTHS} == {
        length: 32 for length in value.LENGTHS
    }


def test_context_checks_all_eight_answer_eos_labels(monkeypatch):
    torch = pytest.importorskip("torch")
    value = module()
    tokenizer = Tokenizer()
    prefix = "a b c d e f g h "
    context = {
        "prefix": prefix,
        "wrong_prefix": prefix,
        "source_tokens": 8,
        "target_prefix_tokens": 8,
    }

    class Data:
        @staticmethod
        def token_hash(ids):
            return value.hash_json(ids)

        @staticmethod
        def expand_questions(_):
            return [{"suffix": " q ", "answer": "x", "wrong_answer": "y"} for _ in range(8)]

    context.update(
        source_token_hash=value.hash_json([1] * 8),
        target_token_hash=value.hash_json([1] * 8),
        wrong_source_token_hash=value.hash_json([1] * 8),
        wrong_target_token_hash=value.hash_json([1] * 8),
    )

    class Scale:
        @staticmethod
        def pack_teacher_forcing(_tokenizer, questions, device, eos):
            assert len(questions) == 2 and device == "cpu"
            return {"input_ids": torch.tensor([[1, 1], [1, 1]]),
                    "attention_mask": torch.ones((2, 2), dtype=torch.long),
                    "labels": torch.tensor([[1, eos], [1, eos]])}

    source_len, target_len, labels = value._check_context(
        context, tokenizer, tokenizer, Data, Scale, tokenizer.eos_token_id
    )
    assert source_len == target_len == 8
    assert labels == [[1, 99]] * 8


def test_context_rejects_bad_eos_label():
    torch = pytest.importorskip("torch")
    value = module()
    tokenizer = Tokenizer()
    ids = [1] * 8
    context = {
        "prefix": "a b c d e f g h ", "wrong_prefix": "a b c d e f g h ",
        "source_tokens": 8, "target_prefix_tokens": 8,
        "source_token_hash": value.hash_json(ids), "target_token_hash": value.hash_json(ids),
        "wrong_source_token_hash": value.hash_json(ids),
        "wrong_target_token_hash": value.hash_json(ids),
    }

    class Data:
        token_hash = staticmethod(value.hash_json)
        expand_questions = staticmethod(lambda _: [{"suffix": " q ", "answer": "x", "wrong_answer": "y"}] * 8)

    class Scale:
        pack_teacher_forcing = staticmethod(
            lambda *_: {"labels": torch.tensor([[-100, 1, 98]])}
        )

    with pytest.raises(ValueError, match="answer/EOS"):
        value._check_context(context, tokenizer, tokenizer, Data, Scale, 99)


def neighbor_fixture(colors: list[str], *, collide: bool = False):
    torch = pytest.importorskip("torch")
    names = [f"box{index}" for index in range(8)]
    prefix = " ".join(
        f"The {name} box is {color}." for name, color in zip(names, colors, strict=True)
    )

    class Data:
        @staticmethod
        def expand_questions(_):
            return [
                {
                    "suffix": f" What color is the {name} box? Answer: ",
                    "answer": color,
                }
                for name, color in zip(names, colors, strict=True)
            ]

    class ColorTokenizer:
        @staticmethod
        def encode(text, *, add_special_tokens):
            assert add_special_tokens is False
            return [len(part) for part in text.split()]

    color_ids = {color: 7 if collide else index + 10 for index, color in enumerate(set(colors))}

    class Scale:
        @staticmethod
        def pack_teacher_forcing(_tokenizer, questions, device, eos):
            assert device == "cpu" and len(questions) == 1
            return {"labels": torch.tensor([[-100, color_ids[questions[0]["answer"]], eos]])}

    return {"prefix": prefix}, Data, ColorTokenizer(), Scale


def test_neighbor_record_audits_first_same_color_and_boundary_hashes():
    value = module()
    context, data, tokenizer, scale = neighbor_fixture(
        ["red", "red", "blue", "green", "green", "yellow", "black", "white"]
    )
    record, collisions = value._neighbor_context_record(
        update=3,
        base_id="base-3",
        context_name="counterfactual",
        context=context,
        tokenizer=tokenizer,
        eos=99,
        data=data,
        scale=scale,
    )
    assert collisions == 0
    assert record["eligible_count"] == 5
    assert record["skipped_first_count"] == 1
    assert record["skipped_same_color_count"] == 2
    assert len(record["ordered_pairs_sha256"]) == 64
    assert record["base_id_sha256"] == value.hashlib.sha256(b"base-3").hexdigest()
    assert "base_id" not in record


def test_neighbor_record_rejects_distinct_color_token_collision():
    value = module()
    context, data, tokenizer, scale = neighbor_fixture(
        ["red", "blue", "green", "yellow", "black", "white", "orange", "purple"],
        collide=True,
    )
    with pytest.raises(ValueError, match="distinct neighbor colors"):
        value._neighbor_context_record(
            update=1,
            base_id="base-1",
            context_name="original",
            context=context,
            tokenizer=tokenizer,
            eos=99,
            data=data,
            scale=scale,
        )


def test_neighbor_record_rejects_nonadjacent_color_token_collision():
    torch = pytest.importorskip("torch")
    value = module()
    colors = ["red", "blue", "green", "yellow", "black", "white", "orange", "purple"]
    context, data, tokenizer, _ = neighbor_fixture(colors)
    color_ids = {color: index + 10 for index, color in enumerate(colors)}
    color_ids["green"] = color_ids["red"]

    class NonAdjacentCollisionScale:
        @staticmethod
        def pack_teacher_forcing(_tokenizer, questions, device, eos):
            return {"labels": torch.tensor([[-100, color_ids[questions[0]["answer"]], eos]])}

    with pytest.raises(ValueError, match="distinct neighbor colors"):
        value._neighbor_context_record(
            update=1,
            base_id="base-1",
            context_name="original",
            context=context,
            tokenizer=tokenizer,
            eos=99,
            data=data,
            scale=NonAdjacentCollisionScale,
        )


def test_neighbor_record_requires_nonzero_eligible_pairs():
    value = module()
    context, data, tokenizer, scale = neighbor_fixture(["red"] * 8)
    with pytest.raises(ValueError, match="no eligible"):
        value._neighbor_context_record(
            update=1,
            base_id="base-1",
            context_name="original",
            context=context,
            tokenizer=tokenizer,
            eos=99,
            data=data,
            scale=scale,
        )


def test_neighbor_record_rejects_negative_without_answer_eos_pair():
    torch = pytest.importorskip("torch")
    value = module()
    context, data, tokenizer, _ = neighbor_fixture(
        ["red", "blue", "green", "yellow", "black", "white", "orange", "purple"]
    )

    class BadScale:
        @staticmethod
        def pack_teacher_forcing(_tokenizer, questions, device, eos):
            assert device == "cpu" and len(questions) == 1
            return {"labels": torch.tensor([[-100, 12, eos, eos]])}

    with pytest.raises(ValueError, match="one token followed by EOS"):
        value._neighbor_context_record(
            update=1,
            base_id="base-1",
            context_name="counterfactual",
            context=context,
            tokenizer=tokenizer,
            eos=99,
            data=data,
            scale=BadScale,
        )


def test_write_is_exclusive(tmp_path):
    value = module()
    path = tmp_path / "audit.json"
    value.write_exclusive(path, {"ok": True})
    assert json.loads(path.read_text()) == {"ok": True}
    with pytest.raises(FileExistsError):
        value.write_exclusive(path, {"ok": False})


def test_completed_actual_metadata_and_schedule_hash_receipt(monkeypatch):
    """Never fetch the private schedule; exercise its already audited hash binding."""
    target = module()
    evidence = Path(__file__).parent / "remote-evidence"
    schedule = evidence / "neighbor-margin-v1/prepare/schedule.json"
    frozen_hash = target.read(evidence / "neighbor-margin-v1/prepare/DONE.json")["schedule_sha256"]
    original_sha = target.sha
    monkeypatch.setattr(target, "sha", lambda path: frozen_hash if path == schedule else original_sha(path))
    policy = {field: target.sha(evidence / relative)
              for field, relative in target.EVIDENCE_POLICY_PATHS.items()}
    policy["lower_lr_schedule_sha256"] = frozen_hash
    result = target.check_completed_evidence(evidence, policy)
    assert result["hybrid_audit_sha256"] == "2700a4c730e037079c3405f6b99e354b7f12ff56d9f57b658fcfa63b95d2d185"
    policy["hybrid_cpu_exit_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="evidence hash differs"):
        target.check_completed_evidence(evidence, policy)


def sibling(name):
    path = SCRIPT.with_name(name)
    spec = importlib.util.spec_from_file_location(name.removesuffix('.py') + '_audit_test', path)
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def test_independent_policy_contract_matches_producer():
    auditor, trainer = module(), sibling('train_record_order_v1.py')
    for field in ('OBJECTIVE_POLICY', 'AUGMENTATION_POLICY', 'TRAINING_DATA_POLICY',
                  'EVIDENCE_POLICY_PATHS'):
        assert getattr(auditor, field) == getattr(trainer, field)
    assert len(auditor.EVIDENCE_POLICY_PATHS) == 45
    assert auditor.OBJECTIVE_POLICY['ce_questions_per_update'] == 32
    assert not any('attention' in key for key in auditor.OBJECTIVE_POLICY)


def test_permutations_independently_match_frozen_algorithm_and_preserve_global_rng(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    auditor, objective = module(), sibling('record_order_objective_v1.py')
    state = random.getstate()
    for index in range(128):
        identity = auditor.hash_json(['synthetic-training-identity', index])
        permutation, draws = auditor._permutation_record(identity)
        assert (permutation, draws) == objective.deterministic_permutation_record(identity)
        assert sorted(permutation) == list(range(8))
        assert all(slot != index for slot, index in enumerate(permutation))
        assert all(right != left + 1 for left, right in zip(permutation, permutation[1:]))
        assert 1 <= draws <= 100000
    assert random.getstate() == state


@pytest.mark.parametrize('permutation', [
    list(range(8)), [1, 2, 3, 4, 5, 6, 7, 0], [7, 6, 5, 4, 3, 2, 1, 1],
    [7, 6, 5, 4, 3, 2, 1], [7, 6, 5, 4, 3, 2, 1, False],
])
def test_invalid_permutations_cannot_be_admitted(permutation):
    with pytest.raises(ValueError, match='derangement'):
        module()._check_permutation(permutation)


def test_permutation_draw_bound_refuses_without_fallback(monkeypatch):
    value = module()
    calls = []

    class NeverValid:
        def __init__(self, seed):
            assert isinstance(seed, int)

        def shuffle(self, indices):
            assert indices == list(range(8))
            calls.append(None)

    monkeypatch.setattr(value.random, 'Random', NeverValid)
    with pytest.raises(ValueError, match='fixed draw bound'):
        value._permutation_record('0' * 64)
    assert len(calls) == 100000


def record_order_fixture():
    value = module()
    training_path = SCRIPT.parents[2] / 'research/router/research/real_kv_transfer/cross_family_training.py'
    spec = importlib.util.spec_from_file_location('record_order_audit_real_packer', training_path)
    assert spec and spec.loader
    packer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(packer)

    class WordTokenizer:
        eos_token_id = 99
        pad_token_id = 0

        def __init__(self):
            self.words = {}

        def encode(self, text, *, add_special_tokens):
            assert add_special_tokens is False
            return [self.words.setdefault(word, len(self.words) + 100) for word in text.split()]

    tokenizer = WordTokenizer()
    colors = ['red', 'blue', 'green', 'yellow', 'orange', 'purple', 'black', 'white']
    facts = [f'The name{index} box is {color}.' for index, color in enumerate(colors)]
    prefix = 'System\n' + '\n'.join(facts[:4]) + '\n fixed filler\n' + '\n'.join(facts[4:]) + '\n'
    wrong_prefix = prefix.replace('name0 box is red', 'name0 box is blue').replace('name1 box is blue', 'name1 box is red')

    def identity(text):
        return value.hashlib.sha256(json.dumps(sorted(value.FACT.findall(text))).encode()).hexdigest()

    def questions(cases):
        expanded = []
        for case in cases:
            wrong = dict(value.FACT.findall(case['wrong_prefix']))
            for question in packer.enumerate_training_questions(case):
                name = value.QUESTION.search(question['suffix']).group(1)
                expanded.append({**question, 'wrong_answer': wrong[name]})
        return expanded

    data = SimpleNamespace(identity=identity, token_hash=value.hash_json, expand_questions=questions)

    def refresh(cases, source, target):
        for case in cases:
            src, wrong_src = [source.encode(case[key], add_special_tokens=False) for key in ('prefix', 'wrong_prefix')]
            tgt, wrong_tgt = [target.encode(case[key], add_special_tokens=False) for key in ('prefix', 'wrong_prefix')]
            case.update(source_tokens=len(src), target_prefix_tokens=len(tgt),
                        source_token_hash=value.hash_json(src), target_token_hash=value.hash_json(tgt),
                        wrong_source_token_hash=value.hash_json(wrong_src), wrong_target_token_hash=value.hash_json(wrong_tgt))

    def counterfactual(case, source, target):
        swapped = {**case, 'id': case['id'] + '-counterfactual',
                   'prefix': case['wrong_prefix'], 'wrong_prefix': case['prefix'],
                   'answer': case['wrong_answer'], 'wrong_answer': case['answer'],
                   'original_identity': case['wrong_identity'], 'wrong_identity': case['original_identity']}
        refresh([swapped], source, target)
        return swapped

    scale72 = SimpleNamespace(_refresh_length_case_metadata=refresh,
                              _counterfactual_training_case=counterfactual,
                              expand_questions=questions, identity=identity)
    case = {'id': 'synthetic-train-only', 'base_id': 'base-0', 'prefix': prefix,
            'wrong_prefix': wrong_prefix, 'suffix': 'What color is the name0 box? Answer: ',
            'answer': 'red', 'wrong_answer': 'blue',
            'original_identity': identity(prefix), 'wrong_identity': identity(wrong_prefix)}
    refresh([case], tokenizer, tokenizer)
    item = {'case': case, 'counterfactual': counterfactual(case, tokenizer, tokenizer),
            'base_id': case['base_id'], 'update': 1, 'assigned_length': case['target_prefix_tokens']}
    return value, item, tokenizer, data, scale72, packer


def test_independent_context_and_metadata_reconstruction_matches_producer(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    value, item, tokenizer, data, scale72, packer = record_order_fixture()
    trainer = sibling('train_record_order_v1.py')
    original = copy.deepcopy(item)
    permutation, draws = value._permutation_record(item['case']['original_identity'])
    contexts = value._rebuild_contexts(item, permutation, tokenizer, tokenizer, scale72, data)
    assert contexts == trainer.build_contexts(item, tokenizer, tokenizer, scale72)
    assert item == original
    assert value._augmentation_record(item, contexts, permutation, draws) == trainer.prepare_augmentation_record(item, contexts, permutation, draws)
    checked = [value._check_context(context, tokenizer, tokenizer, data, packer, 99) for context in contexts]
    assert len({(src, tgt) for src, tgt, _ in checked}) == 1
    assert sum(len(labels) for _, _, labels in checked) == 32
    assert sum(len(pair) for _, _, labels in checked for pair in labels) == 64
    negatives = [value._neighbor_context_record(update=1, base_id='base-0', context_name=name,
                 context=context, tokenizer=tokenizer, eos=99, data=data, scale=packer)[0]
                 for name, context in zip(value.CONTEXTS, contexts, strict=True)]
    assert len(negatives) == 4 and sum(row['skipped_first_count'] for row in negatives) == 4
    assert negatives[0]['ordered_pairs_sha256'] != negatives[2]['ordered_pairs_sha256']


@pytest.mark.parametrize('field', ['input_ids', 'attention_mask', 'labels'])
def test_exact_production_packer_geometry_is_mandatory(field):
    value, item, tokenizer, data, _, packer = record_order_fixture()

    def corrupt(*args):
        batch = packer.pack_teacher_forcing(*args)
        batch[field][0, 0] = 9
        return batch

    with pytest.raises(ValueError, match='answer/EOS supervision'):
        value._check_context(item['case'], tokenizer, tokenizer, data,
                             SimpleNamespace(pack_teacher_forcing=corrupt), 99)


def test_original_parent_initialization_is_independently_bound():
    value = module()
    root = SCRIPT.parent / 'remote-evidence'
    policy = value.read(SCRIPT.with_name('attention-response-policy-v1.json'))
    config = value.read(root / 'attention-response-v1/config.json')
    value._check_parent_initialization(root, policy, config)
    config['parent_checkpoint_sha256'] = 'e3cd9dc2f4485a951609fb607d727861af0faba8d324b62bae9c15416613f3eb'
    with pytest.raises(ValueError, match='original V13 step1024'):
        value._check_parent_initialization(root, policy, config)
