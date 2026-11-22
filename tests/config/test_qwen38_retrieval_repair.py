from __future__ import annotations

import dataclasses
from pathlib import Path

from kvt.config.load import load_evals, load_pair, load_pipeline


ROOT = Path(__file__).resolve().parents[2]
PIPELINE = ROOT / "configs/pipelines/qwen3.5-4b-q38-retrieval-repair-dev39-20261122.toml"


def test_retrieval_map_changes_only_stage2_prompts() -> None:
    pair = load_pair(
        "qwen3.5-4b__qwen3.8-27b",
        maps=("sup1k_s2_tok", "sup1k_s2_tok_retr"),
    )
    base = pair.maps["sup1k_s2_tok"].method
    retrieval = pair.maps["sup1k_s2_tok_retr"].method

    assert retrieval.stage1.nu == 2
    assert retrieval.stage1.token_features == "embed_t_tm1"
    assert retrieval.stage2.data.prompts == "generic-selfstudy-retr-qwen3-v1"
    restored = dataclasses.replace(
        retrieval,
        stage2=dataclasses.replace(
            retrieval.stage2,
            data=dataclasses.replace(retrieval.stage2.data, prompts=base.stage2.data.prompts),
        ),
    )
    assert restored == base


def test_retrieval_repair_pipeline_is_locked_local_and_focused() -> None:
    pipe = load_pipeline(PIPELINE)
    evals = load_evals()

    assert pipe.allow_paid is False
    assert pipe.pass_ == "screen"
    assert pipe.screen_n == 39
    assert pipe.think == ("off",)
    assert pipe.evals == ("parity_ruler200", "parity_mrcr200", "parity_locomo200")
    assert len(pipe.jobs) == 1
    job = pipe.jobs[0]
    assert job.maps == ("sup1k_s2_tok", "sup1k_s2_tok_retr")
    assert job.arms == ("map:sup1k_s2_tok", "map:sup1k_s2_tok_retr")
    assert job.n_all == 39
    assert job.eval_ids(evals) == (
        "parity_ruler200@off",
        "parity_mrcr200@off",
        "parity_locomo200@off",
    )
