"""Load a verified frozen-token lexical K/V adapter and assemble causal lookup features."""

from pathlib import Path

import torch

from scripts.inkling_lexical_adapter import gather_features, read
from scripts.inkling_ridge_fit import digest, file_digest


class ResidentLexical:
    def __init__(self, directory, baseline, provenance, device):
        root = Path(directory)
        index = read(root / "index.json")
        check = dict(index)
        assert check.pop("adapter_sha256") == digest(check) and index["complete"]
        self.adapter_sha256 = file_digest(root / "index.json")
        design = index["design"]
        assert design["source_checkpoint"] == file_digest(Path(baseline) / "index.json")
        assert design["target"] == provenance["small"]
        self.format = design["format"]
        assert self.format in ("inkling-lexical-kv-v1", "inkling-joint-lexical-kv-v1")
        assert file_digest(root / "token-table.pt") == design["table_sha256"]
        self.table = torch.load(root / "token-table.pt", weights_only=True, mmap=True).to(device)
        self.width = design["width"]
        self.weights = {}
        for key, record in index["maps"].items():
            path = root / (key + ".weights.pt")
            assert file_digest(path) == record["sha256"]
            self.weights[key] = torch.load(path, mmap=True, weights_only=True).to(device)

    def bind(self, ids):
        self.ids = torch.tensor(ids, device=self.table.device, dtype=torch.long)

    def apply(self, key, x, base, start, stop):
        if key not in self.weights:
            return base
        pos = torch.arange(start, stop, device=self.ids.device)
        lex = gather_features(self.table, self.ids, pos, self.width)
        if self.format == "inkling-joint-lexical-kv-v1":
            return torch.cat((x, lex), dim=1) @ self.weights[key]
        return base + lex @ self.weights[key]

    def close(self):
        self.weights.clear()
        self.table = self.ids = None
