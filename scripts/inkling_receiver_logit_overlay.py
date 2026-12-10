"""Publish dev caches only after independent held-out actual-logit validation."""

import argparse
import json
from pathlib import Path

import torch

from kvt_vllm.inkling_grid_memory import apply_weights, group_indices, token_features
from kvt_vllm.inkling_map import _tensor_digest, save_translated
from kvt_vllm.inkling_receiver_logit_map import apply_gains, load_gains
from kvt_vllm.inkling_transfer import atomic_write, digest, file_digest, load_rank
from scripts.inkling_dev_grid_memory import full_mini_projection
from scripts.inkling_official_dev_screen import checked_load


def read(path):
    return json.loads(path.read_text())


def nomination(audit, protocol="receiver-v2"):
    assert audit["verified"] and audit["all_eight_load_receipts_verified"]
    assert audit["all_original_and_physical_histories_verified"] and audit["calibration_untouched_during_fitting"]
    assert protocol in ("receiver-v2", "content-v3b")
    if protocol == "content-v3b":
        assert audit["protocol"] == "fixed-native-content-v3b"
        assert audit["native_content_positions_reconstructed_from_actual_generated_ids"]
        assert audit["structural_marker_targets"] == 0
    expected = 16 if protocol == "content-v3b" else 32
    scores = audit["calibration"]
    assert all(scores[k]["documents"] == expected for k in ("compressed-control", "frozen-map", "calibrated"))
    return scores["calibrated"]["document_mean_kl"] < 0.99 * min(
        scores[k]["document_mean_kl"] for k in ("compressed-control", "frozen-map")
    )


def protected(snapshot, head):
    return {
        f"{visit}/{name}": _tensor_digest(
            value[:head] if visit % 6 == 5 and name in ("cached_k", "cached_v") else value
        )
        for visit, state in enumerate(snapshot["states"])
        for name, value in state["groups"].items()
    }


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    audit = read(a.audit)
    assert audit["summary_sha256"] == file_digest(a.fit / "summary.json")
    base_meta = read(a.weights / "index.json")
    gain = load_gains(a.fit, file_digest(a.weights / "index.json"))
    assert audit["gains_sha256"] == file_digest(a.fit / "gains.json")
    protocol = a.protocol
    selected = nomination(audit, protocol)
    a.output.mkdir(parents=True, exist_ok=False)
    atomic_write(
        a.output / "nomination.json",
        dict(
            nominated=selected,
            audit_sha256=file_digest(a.audit),
            criterion=f"held{16 if protocol == 'content-v3b' else 32} actual top128+other document-mean KL at least1% below both frozen and compressed-native controls",
            protocol=protocol,
            calibration=audit["calibration"],
        ),
    )
    if not selected:
        print("No actual-logit nomination; no dev cache produced", flush=True)
        return
    assert file_digest(a.weights / "weights.pt") == base_meta["weights_sha256"]
    w = torch.load(a.weights / "weights.pt", weights_only=True, map_location="cpu", mmap=True)
    plan = read(a.base / "plan.json")
    prior = read(a.base / "grid-learned-memory/mapping.json")
    exports = read(a.exports)
    assert exports["complete"] and exports["plan_sha256"] == plan["parent_plan_sha256"]
    assert prior["plan_sha256"] == plan["plan_sha256"]
    records = {r["uid"]: r for r in exports["records"]}
    label = "grid-content-logit-v3b" if protocol == "content-v3b" else "grid-receiver-logit"
    (a.output / label).mkdir()
    (a.output / "proofs").mkdir()
    atomic_write(a.output / "plan.json", plan)
    atomic_write(a.output / label / "plan.json", plan)
    recipe = dict(
        protocol=protocol,
        base_mapping_sha256=file_digest(a.base / "grid-learned-memory/mapping.json"),
        base_index_sha256=file_digest(a.weights / "index.json"),
        gains_sha256=file_digest(a.fit / "gains.json"),
        audit_sha256=file_digest(a.audit),
        plan_sha256=plan["plan_sha256"],
        selector=False,
        fixed_membership="same native head + last8of64, unchanged original suffix",
        learned_gains=gain.tolist(),
        source_sha256=file_digest(Path(__file__)),
        runtime_sha256=file_digest(Path(__file__).parents[1] / "kvt_vllm/inkling_receiver_logit_map.py"),
    )
    key = digest(recipe)
    out = dict(plan_sha256=plan["plan_sha256"], mapper_digest=key, recipe=recipe, items={})
    atomic_write(a.output / label / "variant.json", dict(recipe=recipe))
    for job in plan["items"]:
        uid = job["uid"]
        row = records[uid]
        old = prior["items"][uid]
        assert row["input_ids_sha256"] == job["original_input_ids_sha256"]
        assert old["recipe"]["train_weights_sha256"] == file_digest(a.weights / "index.json")
        aux = row["periodic_auxiliary"]
        root = Path(row["state_snapshots"]["embeddings"]["path"]).parent
        coarse = checked_load(dict(path=str(root / aux["file"]), sha256=aux["sha256"]), Path("/"), Path("/"))
        n, h = job["original_prefix_length"], job["boundary"]["native_head_tokens"]
        pos = coarse["positions"]
        assert pos.tolist() == job["original_positions"] and coarse["uid"] == uid
        assert coarse["compressed_input_ids"] == job["boundary"]["input_ids"][: job["prefix_length"]]
        emb = checked_load(row["state_snapshots"]["embeddings"], Path("/"), Path("/"))
        assert emb["prefix_sha256"] == coarse["original_prefix_sha256"]
        mini = full_mini_projection(row, emb, w["projection"], n)
        tokens = token_features(mini, pos, group_indices(n, h, pos))
        envelopes = []
        proofs = []
        for rank, receipt in enumerate(old["rank_receipts"]):
            assert receipt["rank"] == rank
            snapshot = load_rank(a.base / "small", old["artifact"], receipt)
            before = protected(snapshot, h)
            for bank in range(8):
                cell = bank * 8 + rank
                native = coarse["y"][:, 2 * bank : 2 * bank + 2, rank * 128 : (rank + 1) * 128]
                expected = apply_weights(tokens, native, h, w["key"][cell], w["value"][cell])
                groups = snapshot["states"][6 * bank + 5]["groups"]
                assert torch.equal(groups["cached_k"].flatten(1), expected[:, 0])
                assert torch.equal(groups["cached_v"].flatten(1), expected[:, 1])
                value = apply_gains(tokens, native, h, w["key"][cell], w["value"][cell], gain[bank])
                for kv, name in enumerate(("cached_k", "cached_v")):
                    groups[name].flatten(1).copy_(value[:, kv])
            assert before == protected(snapshot, h)
            proofs.append(dict(rank=rank, protected_hashes=before))
            envelopes.append(
                dict(snapshot=snapshot, identity=receipt["identity"], prefix_sha256=receipt["prefix_sha256"])
            )
        artifact = "logitdev-" + digest([uid, key])
        proof = dict(
            uid=uid,
            physical_input_ids_sha256=job["boundary"]["input_ids_sha256"],
            original_input_ids_sha256=job["original_input_ids_sha256"],
            ranks=proofs,
            unchanged_local_conv_head=True,
        )
        atomic_write(a.output / "proofs" / (digest(uid) + ".json"), proof)
        out["items"][uid] = dict(
            artifact=artifact,
            recipe=recipe,
            translation=dict(old["translation"], logit_gain_proof_sha256=digest(proof)),
            **save_translated(a.output / "small", artifact, envelopes),
        )
        atomic_write(a.output / label / "mapping.json", out)
        print(uid, flush=True)
    atomic_write(a.output / "mapping-complete.json", dict(n=len(out["items"]), variants=[label]))
    atomic_write(
        a.output / label / "complete.json",
        dict(complete=True, n=len(out["items"]), plan_sha256=plan["plan_sha256"], mapper_digest=key),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("fit", "audit", "weights", "base", "exports", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--protocol", choices=("receiver-v2", "content-v3b"), default="receiver-v2")
    run(p.parse_args())
