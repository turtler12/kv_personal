from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from mapper_builder import cli
from test_core import checkpoint


def args(tmp_path: Path, target: Path):
    repo = tmp_path / "repo"; (repo / "tools").mkdir(parents=True)
    (repo / "tools" / "fit_qwen35_stage1.py").write_text("")
    (repo / "tools" / "refine_qwen35_stage2.py").write_text("")
    return argparse.Namespace(repo_root=repo, target_checkpoint=target, adapter=None,
        base_mapper=None, canonical_tokenizer_dir=None, output_dir=tmp_path / "out", offline=True)


def test_preflight_writes_manifest_without_loading_weights(tmp_path):
    target = checkpoint(tmp_path); ns = args(tmp_path, target); ns.output_dir.mkdir()
    with patch.object(cli, "_source_preflight"), patch.object(cli, "register") as register:
        result = cli.preflight(ns)
    register.assert_called_once()
    written = json.loads((ns.output_dir / "preflight.json").read_text())
    assert written["target"]["revision"] == result["target"]["revision"]
    assert written["source"]["revision"] == cli.SOURCE_REVISION


def test_fit_invokes_canonical_tool(tmp_path):
    target = checkpoint(tmp_path); ns = args(tmp_path, target)
    ns.output_dir.mkdir(); ns.device="cuda:0"; ns.stats_device=None; ns.dtype="bfloat16"
    ns.documents=16; ns.sequence_length=32; ns.chunk=32; ns.snapshot_stride=0
    ns.band_width=2; ns.ridge_alpha=1e-4; ns.tokens_json=None; ns.overwrite=False
    ns.profile="smoke"; ns.stage2=False
    (ns.output_dir / "mapper.safetensors").write_bytes(b"map")
    pre = {"target": {"revision": "a" * 64}}
    with patch.object(cli, "_run_script") as run:
        output = cli.fit(ns, pre)
    assert output.name == "mapper.safetensors"
    argv = run.call_args.args[1]
    assert argv[:4] == ["--source", cli.SOURCE_NAME, "--target", cli.TARGET_NAME]
    assert (ns.output_dir / "manifest.json").is_file()


def test_fit_stage2_invokes_receiver_policy_refiner(tmp_path):
    target = checkpoint(tmp_path); ns = args(tmp_path, target)
    ns.output_dir.mkdir(); ns.device="cuda:0"; ns.stats_device=None; ns.dtype="bfloat16"
    ns.documents=None; ns.sequence_length=None; ns.chunk=None; ns.snapshot_stride=None
    ns.band_width=2; ns.ridge_alpha=None; ns.tokens_json=None; ns.overwrite=False
    ns.profile="smoke"; ns.stage2=True; ns.policy_store=None
    ns.stage2_source_device="cuda:0"; ns.stage2_target_device="cuda:1"
    ns.stage2_steps=None; ns.stage2_train_documents=None; ns.stage2_heldout_documents=None
    ns.stage2_continuation_cap=None; ns.stage2_context_length=None; ns.stage2_rank=16
    ns.stage2_effective_batch=8; ns.stage2_eval_every=5; ns.stage2_patience=4
    ns.stage2_corpus="generic-selfstudy"
    (ns.output_dir / "stage1.safetensors").write_bytes(b"stage1")
    (ns.output_dir / "mapper.safetensors").write_bytes(b"map")
    pre = {"target": {"revision": "a" * 64}}
    with patch.object(cli, "_run_script") as run:
        output = cli.fit(ns, pre)
    assert output.name == "mapper.safetensors"
    assert run.call_count == 2
    refine_argv = run.call_args_list[1].args[1]
    assert "--policy-store" in refine_argv
    assert refine_argv[refine_argv.index("--steps") + 1] == "10"
    manifest = json.loads((ns.output_dir / "manifest.json").read_text())
    assert manifest["stage2_enabled"] is True


def test_fit_stage2_warm_starts_without_stage1(tmp_path):
    target = checkpoint(tmp_path); ns = args(tmp_path, target)
    ns.output_dir.mkdir(); ns.device="cuda:0"; ns.stats_device=None; ns.dtype="bfloat16"
    ns.documents=None; ns.sequence_length=None; ns.chunk=None; ns.snapshot_stride=None
    ns.band_width=2; ns.ridge_alpha=None; ns.tokens_json=None; ns.overwrite=False
    ns.profile="smoke"; ns.stage2=True; ns.policy_store=None
    ns.stage2_source_device="cuda:0"; ns.stage2_target_device="cuda:1"
    ns.stage2_steps=None; ns.stage2_train_documents=None; ns.stage2_heldout_documents=None
    ns.stage2_continuation_cap=None; ns.stage2_context_length=None; ns.stage2_rank=16
    ns.stage2_effective_batch=8; ns.stage2_eval_every=5; ns.stage2_patience=4
    ns.stage2_corpus="generic-selfstudy"
    ns.base_mapper = tmp_path / "general-map.safetensors"; ns.base_mapper.write_bytes(b"general")
    (ns.output_dir / "mapper.safetensors").write_bytes(b"refined")
    pre = {"target": {"revision": "a" * 64}, "base_mapper": {"sha256": "b" * 64}}
    with patch.object(cli, "_run_script") as run:
        output = cli.fit(ns, pre)
    assert output.name == "mapper.safetensors"
    assert run.call_count == 1
    refine_argv = run.call_args.args[1]
    assert refine_argv[refine_argv.index("--base") + 1] == str(ns.base_mapper)
    manifest = json.loads((ns.output_dir / "manifest.json").read_text())
    assert manifest["initialization"]["method"] == "validated_general_mapper_warm_start"


def test_fit_rejects_base_mapper_without_stage2(tmp_path):
    target = checkpoint(tmp_path); ns = args(tmp_path, target); ns.output_dir.mkdir()
    ns.base_mapper = tmp_path / "general-map.safetensors"; ns.base_mapper.write_bytes(b"general")
    ns.stage2 = False
    try:
        cli.fit(ns, {"target": {"revision": "a" * 64}})
    except ValueError as exc:
        assert "requires stage 2" in str(exc)
    else:
        raise AssertionError("expected fit to reject --base-mapper with --no-stage2")


def test_validate_invokes_canonical_smoke(tmp_path):
    target = checkpoint(tmp_path); ns = args(tmp_path, target)
    ns.output_dir.mkdir(); (ns.output_dir / "mapper.safetensors").write_bytes(b"map")
    ns.source_device="cuda:0"; ns.target_device="cuda:1"; ns.validation_dtype="bfloat16"
    ns.prompt="hello"; ns.native_tail=2; ns.max_new_tokens=1
    def fake_run(path, argv, log): log.write_text('{"arms": {}}\n')
    with patch.object(cli, "_run_script", side_effect=fake_run) as run:
        report = cli.validate(ns, {"target": {"revision": "b" * 64}})
    assert report["smoke"] == {"arms": {}}
    assert "qwen35_smoke.py" in str(run.call_args.args[0])
