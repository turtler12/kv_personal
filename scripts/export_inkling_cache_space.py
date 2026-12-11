"""Export the rotatable plot and tidy token measurements from the saved ridge archive."""
import csv
import gzip
import io
import json
from pathlib import Path

import numpy as np

FIGURES = Path(__file__).resolve().parents[1] / "docs/inkling/figures"
STEP = 0.025


def main():
    with gzip.open(FIGURES / "token-probe-captures.json.gz", "rt") as stream:
        archive = json.load(stream)
    visits = sorted(map(int, archive["layers"]))
    fields = archive["metric_fields"]
    plot = {"visits": visits, "step": STEP, "keys": [], "values": []}
    filename = FIGURES / "cache-token-measurements.csv.gz"
    with gzip.GzipFile(str(filename), "wb", mtime=0) as compressed, io.TextIOWrapper(
        compressed, encoding="utf8", newline=""
    ) as output:
        writer = csv.writer(output)
        writer.writerow(["visit", "state", "document", "position", "token_id", *fields])
        for visit in visits:
            for state, label in [("cached_v", "values"), ("cached_k", "keys")]:
                rows = archive["layers"][str(visit)][state]["rows"]
                tokens = np.asarray(rows).reshape(-1, len(fields))
                cosine = tokens[:, fields.index("cosine")].clip(-1, 1)
                ratio = tokens[:, fields.index("norm_ratio")]
                along = ratio * cosine
                across = ratio * np.sqrt(1 - cosine * cosine)
                # Each token has its own native axis. The perpendicular component
                # retains its length but deliberately discards its orientation.
                if not np.allclose((1-along)**2 + across**2, tokens[:, fields.index("relative_mse")], atol=3e-5):
                    raise ValueError("Full-vector distances disagree with the archived measurements")
                xy = np.column_stack([along, across])
                bins, counts = np.unique(np.floor(xy / STEP).astype(int), axis=0, return_counts=True)
                plot[label].append(np.column_stack([bins, counts]).tolist())
                for doc, document_rows in zip(archive["documents"], rows, strict=True):
                    writer.writerows([visit, label, doc["id"], pos, doc["input_ids"][pos], *row]
                                     for pos, row in zip(doc["positions"], document_rows, strict=True))
    (FIGURES / "cache-space-data.js").write_text(
        "window.CACHE_SPACE=" + json.dumps(plot, separators=(",", ":")) + ";\n"
    )


if __name__ == "__main__":
    main()
