import json
from types import SimpleNamespace

import torch

from kvt_vllm.inkling_transfer import file_digest
from scripts.inkling_v4_dev_overlay import protected_hashes


def targets():
    return [
        dict(
            snapshot=dict(
                states=[
                    dict(
                        groups={
                            name: torch.zeros(5, 3, dtype=torch.bfloat16)
                            for name in ("cached_k", "cached_v", "conv_attn")
                        }
                    )
                    for _ in range(48)
                ]
            )
        )
    ]


def test_protected_hashes_allow_only_late_global_rows_after_native_head():
    envelopes = targets()
    expected = protected_hashes(envelopes, 2)
    states = envelopes[0]["snapshot"]["states"]
    for visit in range(11, 48, 6):
        for name in ("cached_k", "cached_v"):
            states[visit]["groups"][name][2:] = 7
    assert protected_hashes(envelopes, 2) == expected
    for visit, name, position in ((11, "cached_k", 0), (5, "cached_v", 3), (12, "cached_k", 3), (11, "conv_attn", 3)):
        states[visit]["groups"][name][position] = 9
        assert protected_hashes(envelopes, 2) != expected
        states[visit]["groups"][name][position] = 0
        assert protected_hashes(envelopes, 2) == expected


def test_hidden_packaging_selects_rank_only_within_held_calibration_family(tmp_path, monkeypatch):
    from scripts import inkling_package_hidden5 as package

    source, base, output = [tmp_path / n for n in ("source", "base", "output")]
    source.mkdir()
    base.mkdir()
    (base / "index.json").write_text('{"complete":true}')
    variants = []
    for name, kind, error in (
        ("affine", "affine", 0.01),
        ("rank1", "reduced_rank", 0.2),
        ("rank2", "reduced_rank", 0.1),
    ):
        path = source / (name + ".pt")
        path.write_bytes(name.encode())
        variants.append(dict(kind=kind, path=path.name, sha256=file_digest(path), calibration=dict(mean=error)))
    (source / "index.json").write_text(
        json.dumps(
            dict(
                complete=True,
                recipe=dict(feature_source="qkv"),
                variants=variants,
            )
        )
    )
    monkeypatch.setattr(
        package,
        "AuxWeights",
        lambda path, device: SimpleNamespace(
            hidden_kind="reduced_rank",
            hidden_sha256=file_digest(path / "index.json"),
        ),
    )
    package.package(source, base, output, "reduced_rank")
    selected = json.loads((output / "index.json").read_text())["selected"]
    assert selected["path"] == "rank2.pt"
    assert (output / "rank2.pt").read_bytes() == b"rank2"
    assert not (output / "affine.pt").exists()
