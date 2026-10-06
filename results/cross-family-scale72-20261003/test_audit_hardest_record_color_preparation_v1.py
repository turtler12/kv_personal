from __future__ import annotations

import importlib.util
import copy
import json
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest


SCRIPT = Path(__file__).with_name("audit_hardest_record_color_preparation_v1.py")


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
    assert value.SCHEMA == "scale72-hardest-record-color-preparation-audit/v1"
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


def hardest_fixture(colors: list[str], *, collide: bool = False):
    torch = pytest.importorskip("torch")
    names = [f"box{index}" for index in range(8)]
    prefix = " ".join(f"The {name} box is {color}." for name, color in zip(names, colors, strict=True))
    class Data:
        @staticmethod
        def expand_questions(_):
            return [{"suffix": f" What color is the {name} box? Answer: ", "answer": color}
                    for name, color in zip(names, colors, strict=True)]
    class ColorTokenizer:
        color_ids = {color: 7 if collide else index + 10 for index, color in enumerate(sorted(set(colors)))}
        def encode(self, text, *, add_special_tokens):
            assert add_special_tokens is False
            return [self.color_ids.get(part, len(part) + 100) for part in text.split()]
    class Scale:
        @staticmethod
        def pack_teacher_forcing(tokenizer, questions, device, eos):
            assert device == "cpu" and len(questions) == 1
            question = questions[0]
            suffix = tokenizer.encode(question["suffix"], add_special_tokens=False)
            answer = tokenizer.encode(question["answer"], add_special_tokens=False)
            return {"input_ids": torch.tensor([suffix + answer], dtype=torch.long),
                    "attention_mask": torch.ones((1, len(suffix) + 1), dtype=torch.long),
                    "labels": torch.tensor([[-100] * (len(suffix) - 1) + answer + [eos]], dtype=torch.long)}
    return {"prefix": prefix}, Data, ColorTokenizer(), Scale


def hardest_record(value, fixture):
    context, data, tokenizer, scale = fixture
    return value._hardest_context_record(update=3, base_id="base-3", context_name="counterfactual",
                                         context=context, tokenizer=tokenizer, eos=99, data=data, scale=scale)


def test_hardest_candidates_include_first_and_same_neighbor_and_deduplicate_colors():
    value = module()
    colors = ["red", "red", "blue", "green", "green", "yellow", "black", "white"]
    fixture = hardest_fixture(colors)
    record, collisions = hardest_record(value, fixture)
    assert collisions == 0 and record["eligible_count"] == 8
    assert record["total_negatives"] == 40 and record["min_negatives"] == record["max_negatives"] == 5
    assert set(record) == {"update", "base_id_sha256", "context", "eligible_count", "total_negatives",
                           "min_negatives", "max_negatives", "ordered_candidates_sha256"}
    _, data, tokenizer, _ = fixture
    ordered = []
    for index, question in enumerate(data.expand_questions([])):
        gold_id = tokenizer.color_ids[colors[index]]
        ids = sorted(token_id for color, token_id in tokenizer.color_ids.items() if color != colors[index])
        ordered.append([3, "base-3", "counterfactual", index, gold_id, ids,
                        value.hash_json(tokenizer.encode(question["suffix"], add_special_tokens=False))])
    assert record["ordered_candidates_sha256"] == value.hash_json(ordered)
    assert record["base_id_sha256"] == value.hashlib.sha256(b"base-3").hexdigest()


def test_hardest_rejects_distinct_color_token_collision():
    value = module()
    with pytest.raises(ValueError, match="distinct record colors"):
        hardest_record(value, hardest_fixture(["red", "blue", "green", "yellow", "black", "white", "orange", "purple"], collide=True))


def test_hardest_rejects_no_nongold_candidates():
    value = module()
    with pytest.raises(ValueError, match="no nongold candidates"):
        hardest_record(value, hardest_fixture(["red"] * 8))


@pytest.mark.parametrize("invalid_id", [99, -1, True, 1.0])
def test_record_color_token_cannot_be_eos_or_invalid(invalid_id):
    value = module()
    fixture = hardest_fixture(["red", "blue"] * 4)
    fixture[2].color_ids["blue"] = invalid_id
    with pytest.raises(ValueError, match="one token"):
        hardest_record(value, fixture)


def test_every_nongold_suffix_boundary_is_checked():
    value = module()
    fixture = hardest_fixture(["red", "red", "blue", "green", "green", "yellow", "black", "white"])
    tokenizer = fixture[2]
    original = tokenizer.encode
    def crossed(text, *, add_special_tokens):
        if "box0 box?" in text and text.endswith("blue"):
            return [888]
        return original(text, add_special_tokens=add_special_tokens)
    tokenizer.encode = crossed
    with pytest.raises(ValueError, match="suffix boundary"):
        hardest_record(value, fixture)


@pytest.mark.parametrize("field", ["input_ids", "attention_mask", "labels"])
def test_every_candidate_requires_exact_production_packing(field):
    value = module()
    context, data, tokenizer, scale = hardest_fixture(["red", "blue"] * 4)
    def corrupt(*args):
        batch = scale.pack_teacher_forcing(*args)
        batch[field][0, -1] = 9
        return batch
    with pytest.raises(ValueError, match="production packing"):
        hardest_record(value, (context, data, tokenizer, SimpleNamespace(pack_teacher_forcing=corrupt)))


def test_candidate_sets_require_active_question_order():
    value = module()
    context, data, tokenizer, scale = hardest_fixture(["red", "blue"] * 4)
    reordered = SimpleNamespace(expand_questions=lambda rows: list(reversed(data.expand_questions(rows))))
    with pytest.raises(ValueError, match="active fact order"):
        hardest_record(value, (context, reordered, tokenizer, scale))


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
    private_hashes = {
        schedule: frozen_hash,
        evidence / "record-order-v1/prepare/schedule.json": target.read(evidence / "record-order-v1/prepare/DONE.json")["schedule_sha256"],
        evidence / "record-order-v1/prepare/record-order-augmentations.json": target.read(evidence / "record-order-v1/config.json")["record_order_augmentations_sha256"],
    }
    monkeypatch.setattr(target, "sha", lambda path: private_hashes[path] if path in private_hashes else original_sha(path))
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
    auditor, trainer = module(), sibling('train_hardest_record_color_v1.py')
    for field in ('OBJECTIVE_POLICY', 'AUGMENTATION_POLICY', 'TRAINING_DATA_POLICY',
                  'EVIDENCE_POLICY_PATHS'):
        assert getattr(auditor, field) == getattr(trainer, field)
    assert len(auditor.EVIDENCE_POLICY_PATHS) == 53
    assert auditor.OBJECTIVE_POLICY['ce_questions_per_update'] == 32
    assert not any('attention' in key for key in auditor.OBJECTIVE_POLICY)


def test_permutations_independently_match_frozen_algorithm_and_preserve_global_rng(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPT.parent))
    auditor, objective = module(), sibling('hardest_record_color_objective_v1.py')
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
    trainer = sibling('train_hardest_record_color_v1.py')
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
    negatives = [value._hardest_context_record(update=1, base_id='base-0', context_name=name,
                 context=context, tokenizer=tokenizer, eos=99, data=data, scale=packer)[0]
                 for name, context in zip(value.CONTEXTS, contexts, strict=True)]
    assert len(negatives) == 4 and sum(row['eligible_count'] for row in negatives) == 32
    assert negatives[0]['ordered_candidates_sha256'] != negatives[2]['ordered_candidates_sha256']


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


@pytest.mark.parametrize("name", ["schedule.json", "record-order-augmentations.json", "record-order-augmentation-audit.json"])
def test_prior_record_order_preparation_requires_exact_bytes(tmp_path, name):
    value = module()
    current = tmp_path / "hardest-record-color-v1/prepare"
    previous = tmp_path / "record-order-v1/prepare"
    current.mkdir(parents=True)
    previous.mkdir(parents=True)
    for artifact in ("schedule.json", "record-order-augmentations.json", "record-order-augmentation-audit.json"):
        (current / artifact).write_text('{"fixture":1}\n')
        (previous / artifact).write_bytes((current / artifact).read_bytes())
    args = (tmp_path, current / "schedule.json", current / "record-order-augmentations.json", current / "record-order-augmentation-audit.json")
    hashes = value._check_prior_preparation_bytes(*args)
    assert len(hashes) == 3
    # A semantically identical JSON reserialization must still be rejected.
    (current / name).write_text('{"fixture": 1}\n')
    with pytest.raises(ValueError, match="bytes changed"):
        value._check_prior_preparation_bytes(*args)


def test_negative_aggregate_exact_questions_and_candidate_counts():
    value = module()
    row, _ = hardest_record(value, hardest_fixture(["red", "blue"] * 4))
    records = [{**row, "update": step, "context": context} for step in range(1, 129) for context in value.CONTEXTS]
    aggregate = value._negative_audit(records, "a" * 64)
    assert aggregate["eligible_questions"] == aggregate["total_negatives"] == 4096
    assert aggregate["min_eligible_per_context"] == aggregate["max_eligible_per_context"] == 8
    assert aggregate["total_contexts"] == 512 and aggregate["updates"] == 128
    assert aggregate["contexts_without_eligible_questions"] == aggregate["distinct_string_token_collisions"] == 0
    assert aggregate["hardest_color_negatives_sha256"] == "a" * 64


def config_delta_fixture(tmp_path, monkeypatch):
    """Use the actual predecessor config and current producer; never read a schedule."""
    auditor, trainer = module(), sibling("train_hardest_record_color_v1.py")
    evidence = SCRIPT.parent / "remote-evidence"
    prior_path = tmp_path / "record-order-v1/config.json"
    prior_path.parent.mkdir()
    prior_path.write_bytes((evidence / "record-order-v1/config.json").read_bytes())
    prior = auditor.read(prior_path)
    policy_path = tmp_path / "hardest-record-color-src-v1/policy.json"
    policy_path.parent.mkdir()
    policy_path.write_text('{"fixture":true}\n')
    negatives = tmp_path / "hardest-color-negatives.json"
    negative_audit = tmp_path / "hardest-color-negative-audit.json"
    negatives.write_text("[]\n")
    negative_audit.write_text("{}\n")
    bindings = {key: prior[key] for key in (
        "assignment_seed", "order_seed", "base_to_length_assignment_sha256", "update_order_sha256",
    )}
    monkeypatch.setattr(trainer, "_schedule_bindings", lambda *_: dict(bindings))
    config = trainer._config(
        {"candidate": auditor.CAMPAIGN, "seed": prior["seed"],
         "parent_length_adaptation_schedule_sha256": prior["predecessor_schedule_sha256"],
         "lower_lr_schedule_sha256": prior["lower_lr_schedule_sha256"],
         "neighbor_margin_schedule_sha256": prior["neighbor_margin_schedule_sha256"]},
        auditor.read(evidence / "campaign-v13/config.json"), policy_path, [],
        hardest_color_negatives_sha256=auditor.sha(negatives),
        hardest_color_negative_audit_sha256=auditor.sha(negative_audit),
        record_order_augmentations_sha256=prior["record_order_augmentations_sha256"],
        record_order_augmentation_audit_sha256=prior["record_order_augmentation_audit_sha256"],
    )
    return auditor, config, policy_path, negatives, negative_audit


def test_actual_config_allows_only_enumerated_candidate_delta(tmp_path, monkeypatch):
    auditor, config, *paths = config_delta_fixture(tmp_path, monkeypatch)
    comparison = auditor._check_config_delta(tmp_path, config, *paths)
    assert comparison["all_other_keys_and_values_identical"] is True
    assert comparison["changed_keys"] == [
        "candidate", "objective_policy", "policy_path", "policy_sha256", "schema_version",
    ]
    assert comparison["added_keys"] == ["hardest_color_negative_audit_sha256", "hardest_color_negatives_sha256"]
    assert comparison["removed_keys"] == ["neighbor_negative_audit_sha256", "neighbor_negatives_sha256"]
    assert comparison["prior_config_sha256"] == "c1a468265c3c8241c66c8b15676d3512546bb05ba31b5f5ccf584ea9abc260c5"


@pytest.mark.parametrize("field,value", [
    ("target_precision", "float32"), ("dtype", "float32"),
    ("target_device_map", {"model.layers.0": 0}), ("rank", 32), ("rank", 64.0),
    ("unknown_metadata_sha256", "0" * 64), ("source", "/different/model"),
    ("target", "/different/model"), ("policy_path", "/unbound/policy.json"),
    ("hardest_color_negatives_sha256", "0" * 64),
])
def test_normalized_config_rejects_unrelated_or_unbound_changes(tmp_path, monkeypatch, field, value):
    auditor, config, *paths = config_delta_fixture(tmp_path, monkeypatch)
    config[field] = value
    with pytest.raises(ValueError, match="normalized comparison config"):
        auditor._check_config_delta(tmp_path, config, *paths)


@pytest.mark.parametrize("field", ["target", "augmentation", "hardest_color_negatives_sha256"])
def test_normalized_config_rejects_missing_fields(tmp_path, monkeypatch, field):
    auditor, config, *paths = config_delta_fixture(tmp_path, monkeypatch)
    del config[field]
    with pytest.raises(ValueError, match="config keys"):
        auditor._check_config_delta(tmp_path, config, *paths)


@pytest.mark.parametrize("field", ["augmentation", "optimizer_policy", "objective_policy"])
def test_normalized_config_checks_nested_types_and_exact_objective(tmp_path, monkeypatch, field):
    auditor, config, *paths = config_delta_fixture(tmp_path, monkeypatch)
    config[field] = {**config[field], "unknown_option": True}
    with pytest.raises(ValueError, match="config value"):
        auditor._check_config_delta(tmp_path, config, *paths)


def test_normalized_config_binds_predecessor_and_rejects_bool_integer_substitution(tmp_path, monkeypatch):
    auditor, config, *paths = config_delta_fixture(tmp_path, monkeypatch)
    config["optimizer_policy"] = {**config["optimizer_policy"], "foreach": 0}
    with pytest.raises(ValueError, match="config value"):
        auditor._check_config_delta(tmp_path, config, *paths)
    prior_path = tmp_path / "record-order-v1/config.json"
    prior_path.write_text(prior_path.read_text() + "\n")
    with pytest.raises(ValueError, match="predecessor config hash"):
        auditor._check_config_delta(tmp_path, config, *paths)
