"""Pure-Python composite identity for host dispatch and pinned GPU execution.

Keep canonical JSON identical to inkling_transfer.digest. Host orchestration
runs Python 3.10 without the model stack; computing an identity needs no torch.
"""

import hashlib
import json
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def file_digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(8 << 20), b""):
            result.update(chunk)
    return result.hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def recipe(base, auxiliary, *, capture_early, document_tail, base_map_batch_rows=8192):
    """Canonical composition identity shared by quality and speed implementations."""
    _require(type(capture_early) is bool and document_tail in (0, 64, 1024), "invalid fixed auxiliary policy")
    _require(base_map_batch_rows in (4096, 8192), "unsupported fixed base-map row chunk")
    base, auxiliary = Path(base), Path(auxiliary)
    index, aux = [json.loads((p / "index.json").read_text()) for p in [base, auxiliary]]
    _require(index["complete"] and aux["complete"], "incomplete recipe checkpoint")
    _require(
        index.get("source_visit_limit", index["run"].get("source_visit_limit", 48)) == 6,
        "Small auxiliary requires trained Mini6 baseline",
    )
    _require(aux["source_visit_limit"] == 6 and aux["exact_global_visit"] in (5, 11, 17), "auxiliary contract differs")
    ref = aux["selected"]
    _require(file_digest(auxiliary / ref["path"]) == ref["sha256"], "auxiliary selected weight changed")
    body = dict(
        format="inkling-official-composite-recipe-v1",
        base_index_sha256=file_digest(base / "index.json"),
        base_mapper_digest=digest(index),
        auxiliary_index_sha256=file_digest(auxiliary / "index.json"),
        auxiliary_weight_sha256=ref["sha256"],
        source_visit_limit=6,
        auxiliary_anchor_visit=aux["exact_global_visit"],
        auxiliary_capture_early=bool(capture_early),
        auxiliary_truncate=True,
        auxiliary_global_conv_policy="mapped",
        document_tail=document_tail,
        maximum_document_fraction=0.5,
        selector=False,
        native_head_chat=12,
        native_head_choice=1,
        base_weight_dtype="torch.bfloat16",
        base_map_batch_rows=base_map_batch_rows,
        auxiliary_weight_dtype="torch.bfloat16",
        auxiliary_map_batch_rows=512,
        auxiliary_implementation_sha256=file_digest(Path(__file__).with_name("inkling_small_aux_map.py")),
        auxiliary_capture_implementation_sha256=file_digest(Path(__file__).with_name("inkling_small_aux.py")),
    )
    return {**body, "recipe_digest": digest(body)}

