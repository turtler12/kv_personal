from __future__ import annotations

import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
GH_RUN = (HERE.parent.parent / "natural-training-fit-diagnostic-v1/retrieved-v1/gh200/run-v1"
          / "recipient")


def test_verifier_preserves_dict_contract_and_uses_list_reader_for_evaluation_manifests() -> None:
    training = json.loads((GH_RUN / "training/ce_kl_cache/adapter-before.json").read_text())
    evaluation = json.loads((GH_RUN / "evaluation/ce_kl_cache/adapter-before.json").read_text())
    recipient = json.loads((GH_RUN / "result.json").read_text())
    assert isinstance(training, dict)
    assert isinstance(recipient, dict)
    assert isinstance(evaluation, list) and len(evaluation) == 2

    source = (HERE / "verify_remote_completion.py").read_text()
    assert "value=json.loads(path.read_text());assert isinstance(value,dict)" in source
    assert "value=json.loads(path.read_text());assert isinstance(value,list)" in source
    assert "before=array(evaluation/'adapter-before.json')" in source
    assert "before=obj(training/'adapter-before.json')" in source
    assert "'schema':'phi-granite-training-fit-diagnostic-retry-v2-result/v1'" in source
