"""Offline global-only base for fixed blocks; native terminal completion is mandatory."""

import copy
from pathlib import Path

import torch

from kvt_vllm import inkling_map as mapping
from kvt_vllm.inkling_training import STATES
from kvt_vllm.inkling_transfer import digest, file_digest
from kvt_vllm.inkling_worker import FORMAT, VERSION
from scripts.inkling_ridge_apply import _check_index, _load_map


class GlobalBase:
    def __init__(self, directory):
        from scripts.inkling_official_inventory import read

        self.directory = Path(directory)
        raw = read(self.directory / "index.json")
        self.index = _check_index(self.directory, raw["run"]["provenance"])
        assert self.index["source_visit_limit"] == 6
        self.entries = []
        for visit in range(5, 48, 6):
            for state in STATES[:2]:
                key = f"{visit}.{state}"
                obj = _load_map(self.directory, self.index, key, self.index["maps"][key])
                self.entries.append((obj["metadata"]["map"], obj["W"].to(torch.bfloat16)))
        self.bytes = sum(w.numel() * w.element_size() for _, w in self.entries)

    @torch.inference_mode()
    def translate(self, sources, heads, bundle, ids, h):
        source_id, source_sig, sources = mapping._checked(sources, ids)
        target_id, target_sig, heads = mapping._checked(heads, ids[:h])
        source_layout, target_layout = mapping._layout(source_sig), mapping._layout(target_sig)
        mapping._provenance(self.index["run"]["provenance"], source_id, target_id, source_layout, target_layout)
        n, world = len(ids), target_id["world"]
        assert world == 8 and source_id["world"] == 8 and len(target_sig) == 48
        emb, info = bundle["embeddings"], bundle["info"]
        assert bundle["identity"] == source_id and info["token_hash"] == digest(ids) and info["stride"] == 1
        assert tuple(emb.shape) == (n, 2, source_sig[0]["hidden_size"]) and info["shape"] == list(emb.shape)
        assert mapping._tensor_digest(emb) == info["sha256"] and bool((emb[0, 1] == 0).all())
        assert torch.equal(emb[1:, 1], emb[:-1, 0]) and 0 < h < n
        targets = []
        for rank in range(8):
            states = []
            for spec in target_sig:
                ks, cs = mapping._start(spec, "cached_k", n), mapping._start(spec, "conv_k", n)
                groups = {}
                for state in STATES:
                    shape = (
                        (n - ks, spec["heads"], spec["head_dim"])
                        if state in STATES[:2]
                        else (n - cs, mapping._width(spec, state))
                    )
                    groups[state] = torch.zeros(shape, dtype=torch.bfloat16)
                states.append(dict(kv_start=ks, conv_start=cs, groups=groups))
            targets.append(
                dict(
                    identity=copy.deepcopy(target_id),
                    prefix_sha256=digest(ids),
                    snapshot=dict(
                        format=FORMAT,
                        runtime=VERSION,
                        rank=rank,
                        world=8,
                        request_id="global-only-preterminal",
                        prefix_length=n,
                        signature=copy.deepcopy(target_sig),
                        states=states,
                    ),
                )
            )
        for spec, weight in self.entries:
            visit, state, neighbors = spec["target_visit"], spec["state"], spec["source_visits"]
            assert neighbors == mapping.fitted_source_visits(self.index, source_layout, target_layout, visit)
            width = mapping._width(target_sig[visit], state)
            assert tuple(weight.shape) == (2 * 1024 + 2 * emb.shape[-1], world * width)
            for rank in range(8):
                targets[rank]["snapshot"]["states"][visit]["groups"][state][:h].copy_(
                    heads[rank]["snapshot"]["states"][visit]["groups"][state]
                )
            for begin in range(h, n, 8192):
                stop = min(n, begin + 8192)
                features = [mapping._slice(sources, v, state, begin, stop, "cpu") for v in neighbors]
                features.append(emb[begin:stop].flatten(1).float())
                x = torch.cat(features, -1).to(torch.bfloat16)
                y = (x @ weight).to(torch.bfloat16)
                assert torch.isfinite(x).all() and torch.isfinite(y).all()
                for rank in range(8):
                    dest = targets[rank]["snapshot"]["states"][visit]["groups"][state]
                    dest[begin:stop].copy_(y[:, rank * width : (rank + 1) * width].reshape_as(dest[begin:stop]))
        return targets, dict(
            source_identity=source_id,
            target_identity=target_id,
            source_visit_limit=6,
            source_input_ids_sha256=digest(ids),
            target_input_ids_sha256=digest(ids),
            native_head_input_ids_sha256=digest(ids[:h]),
            global_maps=16,
            weight_dtype="torch.bfloat16",
            batch_rows=8192,
            resident_weight_bytes=self.bytes,
            native_terminal_required=True,
            scratch_states="all40localKV and all48x4shortconv; must overwrite",
            preterminal_not_decodable=True,
            mapper_source_sha256=file_digest(Path(__file__)),
            checkpoint_index_sha256=file_digest(self.directory / "index.json"),
        )
