"""A learned donor-token weighting per global visit, shared across the two cache streams."""

import torch


def token_scores(first_donor_key, selector):
    x = first_donor_key.float()
    # Per-token normalization avoids changing attention temperature between prompts.
    return (torch.nn.functional.normalize(x, dim=-1) @ selector).clamp(-12, 12)


def pool_rows(rows, bins, scores):
    return torch.stack([scores[a:b].softmax(0) @ rows[a:b].float() for a, b in bins])


def correct(rows, params, state):
    key = "k" if state == "cached_k" else "v"
    return rows * params[key + "_gain"].exp() + params[key + "_bias"]


class DistilledPool:
    def __init__(self, directory, base_index, visits, *, expected_format="inkling-query-distilled-pooling-v1"):
        import json

        from kvt_vllm.inkling_worker import _require
        from scripts.inkling_ridge_fit import file_digest

        path = directory / "index.json"
        idx = json.loads(path.read_text())
        _require(
            idx["complete"]
            and idx["format"] == expected_format
            and idx["base_index_sha256"] == file_digest(base_index),
            "wrong distilled pooling checkpoint",
        )
        _require(set(map(int, idx["weights"])) == set(visits), "incomplete distilled pooling visits")
        self.weights = {}
        for visit, ref in idx["weights"].items():
            file = directory / ref["path"]
            _require(file_digest(file) == ref["sha256"], "distilled pooling weight digest differs")
            self.weights[int(visit)] = torch.load(file, weights_only=True, map_location="cpu")
        self.digest = file_digest(path)

    def scores(self, source, first_neighbor, visit):
        # Training aligned_rows gathers all TP heads for the first donor neighbor in rank order.
        features = torch.cat(
            [env["snapshot"]["states"][first_neighbor]["groups"]["cached_k"].flatten(1) for env in source], dim=1
        )
        return token_scores(features, self.weights[visit]["selector"])

    def calibrate(self, projected, state, visit):
        params = {k: v.to(projected.device) for k, v in self.weights[visit].items() if k != "selector"}
        return correct(projected.unflatten(-1, (8, 128)), params, state).flatten(1)
