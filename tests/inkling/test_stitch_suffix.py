from types import SimpleNamespace

import pytest

from kvt_vllm.inkling_layer_stitch import transfer_parameters
from kvt_vllm.inkling_transfer import load_prefix_length


@pytest.mark.parametrize("prefix,tail", [(1024, 1), (1024, 16), (2048, 16), (2048, 64)])
def test_stitch_scheduler_loads_exact_saved_prefix_and_recomputes_entire_tail(prefix, tail):
    params = transfer_parameters("load", "saved", prefix, prefix + tail)
    request = SimpleNamespace(kv_transfer_params=params, num_prompt_tokens=prefix + tail)
    assert load_prefix_length(request) == prefix
    assert request.num_prompt_tokens - load_prefix_length(request) == tail
    # The real failed oracle omitted the explicit boundary and silently choseN-1.
    if tail > 1:
        request.kv_transfer_params.pop("inkling_prefix_length")
        assert load_prefix_length(request) != prefix


def test_stitch_capture_and_load_cannot_exchange_boundaries():
    assert transfer_parameters("capture", "saved", 1024, 1024) == dict(
        inkling_action="capture", inkling_artifact="saved"
    )
    with pytest.raises(ValueError):
        transfer_parameters("capture", "saved", 1024, 1040)
    with pytest.raises(ValueError):
        transfer_parameters("load", "saved", 1024, 1024)


def test_recovery_reuses_verified_completed_prefixes_and_rejects_changed_tensor(tmp_path):
    import torch

    from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest, save_rank
    from kvt_vllm.inkling_worker import VERSION
    from scripts.inkling_layer_stitch_screen import reuse_verified_prefixes

    source = tmp_path / "source"
    source.mkdir()
    output = tmp_path / "recovery"
    output.mkdir()
    identity = dict(world=8, revision="fixture")
    prefix = digest(list(range(1024)))
    names = ("cached_k", "cached_v", "conv_k", "conv_v", "conv_attn", "conv_mlp")
    for rank in range(8):
        snapshot = dict(
            format="fixture",
            runtime=VERSION,
            rank=rank,
            world=8,
            prefix_length=1024,
            signature=list(range(48)),
            states=[
                dict(kv_start=0, conv_start=0, groups={k: torch.tensor([i, rank], dtype=torch.float32) for k in names})
                for i in range(48)
            ],
        )
        for artifact in ("native", "replayed", "stitched"):
            save_rank(source, artifact, snapshot, identity, prefix)
    requests = []
    for label in ("native-prefix", "upper-replay-prefix"):
        file = source / (label + "-logprobs.pt")
        atomic_write(file, {0: -1.0, 1: -2.0}, tensor=True)
        requests.append(dict(label=label, completed=True, raw_logprobs_sha256=file_digest(file)))
    requests.append(dict(label="native-continuation"))
    report = dict(
        document_id="fixture",
        documents_sha256="docs",
        document_input_ids_sha256="ids",
        prefix_input_ids_sha256=prefix,
        continuation_positions=[1024, 1040],
        gold_position=1040,
        gold_token_id=1,
        cut=36,
        requests=requests,
        prefix_logits=dict(pass_=True),
        boundary_capture=[],
    )
    report["prefix_logits"] = {"pass": True, "max_abs_logprob_error": 0.0}
    atomic_write(source / "screen.json", report)
    log = tmp_path / "prior.log"
    log.write_text('self.plans.matched "expected_prefix_length": "1039" "observed_prefix_length": "1024"')
    args = (source, output, report, file_digest(source / "screen.json"), log, file_digest(log))
    recovered = reuse_verified_prefixes(*args)
    assert recovered["recovery"]["remaining_requests"] == 2 and recovered["recovery"]["prior_completed"] == 2
    assert len(recovered["requests"]) == 3
    assert (output / "native.rank7.pt").exists() and (output / "stitched.rank7.pt").exists()
    with (source / "native.rank1.pt").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="digest|truncated"):
        reuse_verified_prefixes(*args)
