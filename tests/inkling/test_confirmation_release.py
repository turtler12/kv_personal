import copy

import pytest

from scripts.inkling_confirmation_release import CHECKPOINT_SHA256, MINI_REVISION, SMALL_REVISION, verify_timing
from scripts.inkling_quality import digest


def timing():
    policy = dict(donor_total_budget=2048, slots=32, full_donor_used=False, source_attention_used=False)
    mini = dict(identity=dict(model_revision=MINI_REVISION, world=1), implementation_sha256="a" * 64)
    small = dict(identity=dict(model_revision=SMALL_REVISION, world=8), implementation_sha256="a" * 64)
    deployment = dict(
        policy=policy,
        checkpoint_sha256=CHECKPOINT_SHA256,
        batch_size=1,
        mini=mini,
        small=small,
        implementation_sha256="a" * 64,
    )
    quality = dict(donor_policy=policy, mapper_sha256=digest([policy, CHECKPOINT_SHA256]))
    attempts = []
    donor = list(range(80))
    target = list(range(100, 200))
    for i in range(3):
        common = dict(
            uid=str(i),
            status="ok",
            policy=policy,
            deployment_sha256=digest([mini, small, CHECKPOINT_SHA256, policy]),
            original_input_ids_sha256=str(i) * 64,
            prompt_tokens=32768,
            token_ids=[3],
        )
        native = dict(
            common,
            arm="native-small",
            client_ttft_ms=100,
            terminal=dict(token_ids=[3], injected_tokens=0, native_prompt_tokens=32768),
        )

        def sample(p):
            return dict(position=p, **{k: dict(shape=[1], dtype="bf16", sha256="b" * 64) for k in ("q", "k", "v")})

        proof = dict(
            rank=0,
            length=len(donor),
            input_ids_sha256=digest(donor),
            selection_used_attention=False,
            visits=[5],
            sample_positions=[0, 40, 79],
            ranges={"5": [[0, 80]]},
            samples={"5": [sample(p) for p in (0, 40, 79)]},
        )
        loaded = [
            dict(
                rank=r,
                identity=small["identity"],
                prefix_length=44,
                prefix_sha256=digest(target[:44]),
                prompt_length=100,
                prefill_complete=True,
                native_tokens_expected=56,
                native_tokens_scheduled=56,
                native_tokens_observed=56,
                native_prefill_chunks=[dict(start=44, stop=100, scheduled=56, observed=56, restored_prefix=True)],
            )
            for r in range(8)
        ]
        mapped = dict(
            common,
            arm="selective-transfer",
            client_ttft_ms=50,
            selective=dict(
                policy=policy, original_input_ids_sha256=common["original_input_ids_sha256"], donor_input_ids=donor
            ),
            capture=dict(source_prompt_tokens=80, original_full_prompt_forwarded=False, actual_qkv_proofs=[proof]),
            actual_target_input_ids=target,
            compact_input_ids_sha256=digest(target),
            native_head_amortized=False,
            translation=dict(mapper_sha256=quality["mapper_sha256"], source_total_forward_tokens=80),
            terminal=dict(token_ids=[3], load_receipts=loaded),
        )
        attempts.extend([native, mapped])
    summary = dict(
        context_tokens=32768,
        arms={
            arm: dict(attempts=3, successful=3, median_client_ttft_ms=value)
            for arm, value in (("native-small", 100), ("selective-transfer", 50))
        },
    )
    return deployment, summary, attempts, quality


def test_gate_recomputes_matched_client_clock_and_checks_physical_proofs():
    result = verify_timing(*timing())
    assert result["median_speedup"] == 2 and result["paired_speedups"] == [2, 2, 2]
    assert result["benefit_measured"]


@pytest.mark.parametrize(
    "damage",
    [
        "missing_pair",
        "failed",
        "other_prompt",
        "other_mapper",
        "full_donor",
        "missing_rank",
        "suffix_gap",
        "source_gap",
        "false_summary",
        "no_speedup",
    ],
)
def test_gate_rejects_nonqualifying_timing(damage):
    deployment, summary, attempts, quality = copy.deepcopy(timing())
    mapped = attempts[1]
    if damage == "missing_pair":
        attempts.pop()
    elif damage == "failed":
        mapped["status"] = "error"
    elif damage == "other_prompt":
        mapped["original_input_ids_sha256"] = "f" * 64
    elif damage == "other_mapper":
        mapped["translation"]["mapper_sha256"] = "f" * 64
    elif damage == "full_donor":
        mapped["capture"]["original_full_prompt_forwarded"] = True
    elif damage == "missing_rank":
        mapped["terminal"]["load_receipts"].pop()
    elif damage == "suffix_gap":
        mapped["terminal"]["load_receipts"][0]["native_prefill_chunks"][0]["start"] = 45
    elif damage == "source_gap":
        mapped["capture"]["actual_qkv_proofs"][0]["ranges"]["5"] = [[1, 80]]
    elif damage == "false_summary":
        summary["arms"]["selective-transfer"]["median_client_ttft_ms"] = 1
    else:
        for r in attempts:
            if r["arm"] == "selective-transfer":
                r["client_ttft_ms"] = 150
        summary["arms"]["selective-transfer"]["median_client_ttft_ms"] = 150
    with pytest.raises(ValueError):
        verify_timing(deployment, summary, attempts, quality)


def quality_fixture():
    from test_bounded_service import inputs

    from scripts.inkling_bounded_service import combine_bounded
    from scripts.inkling_confirmation_release import DISPATCH_SHA256

    args = inputs()
    row = next(iter(args[2].values()))
    attempt = row["runtime_attempt"]
    attempt["load_receipts"] = [{"rank": i, "prefill_complete": True} for i in range(8)]
    attempt["identity"]["world"] = 8
    trans = attempt["mapping_receipt"]["translation"]
    trans.update(
        source_identity={"model_revision": MINI_REVISION},
        target_identity={"model_revision": SMALL_REVISION},
        mapper_sha256="a" * 64,
    )
    _, paired = combine_bounded(*args, "hybrid_native_short", DISPATCH_SHA256)
    return args[0], paired


def test_quality_gate_recomputes_retention_and_requires_real_bounded_branch():
    from scripts.inkling_confirmation_release import verify_quality

    manifest, paired = quality_fixture()
    assert verify_quality(manifest, paired, expected_manifest=manifest["manifest_sha256"])["genuine_transfer_n"] == 1
    paired[0]["answers"]["mapped"]["score"] = 0
    with pytest.raises(ValueError, match="quality fails"):
        verify_quality(manifest, paired, expected_manifest=manifest["manifest_sha256"])


def test_short_fallback_cannot_hide_donor_work():
    from scripts.inkling_confirmation_release import verify_quality

    manifest, paired = quality_fixture()
    paired[1]["answers"]["mapped"]["policy_work"]["mini_selected_capture_input_tokens"] = 1
    with pytest.raises(ValueError, match="short fallback"):
        verify_quality(manifest, paired, expected_manifest=manifest["manifest_sha256"])


def test_native_fallback_timing_never_qualifies_as_transfer_speed():
    deployment, summary, attempts, quality = copy.deepcopy(timing())
    for row in attempts:
        if row["arm"] == "selective-transfer":
            row["arm"] = "native-fallback"
    with pytest.raises(ValueError, match="three unique"):
        verify_timing(deployment, summary, attempts, quality)
