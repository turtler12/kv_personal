"""Build the reviewed128-capture closure without uploading or launching it."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
REMOTE = Path("/home/ubuntu/model-mesh-20260926/learned-source-layer-routing-v1")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(data_review: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    spec = importlib.util.spec_from_file_location("routing_capture_driver_build", HERE / "capture_driver.py")
    assert spec is not None and spec.loader is not None
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    prior_path = HERE.parent / "paired-source-coverage-v1/capture-protocol-v1.json"
    prior = json.loads(prior_path.read_text())
    payload: list[dict[str, Any]] = []

    def add(local: Path, remote: Path) -> dict[str, Any]:
        record = {"path": str(remote), "bytes": local.stat().st_size, "sha256": sha(local)}
        payload.append({"local": str(local.resolve()), **record})
        return record

    code = {name:add(HERE / f"{name}.py", REMOTE / "capture-code-v1" / f"{name}.py")
            for name in ("capture_driver", "routing_capture")}
    for new, old in (("coverage_capture", "pair_capture"), ("base_capture_driver", "capture_driver"), ("launch", "launch")):
        record = prior["code"][old]
        local = HERE.parent / "paired-source-coverage-v1" / f"{old}.py"
        if sha(local) != record["sha256"] or local.stat().st_size != record["bytes"]:
            raise ValueError(f"reused helper changed: {old}")
        code[new] = record
    inputs = {name:add(HERE / filename, REMOTE / "capture-inputs-v1" / filename)
        for name, filename in (("prepared", "prepared-v4.json"), ("corpus", "corpus-v4.json"),
                               ("audit", "corpus-audit-v4.json"), ("capture_plan", "CAPTURE-PLAN.md"))}
    inputs["corpus_review"] = add(data_review, REMOTE / "capture-inputs-v1" / data_review.name)
    p = {"schema":driver.SCHEMA, "output":str(REMOTE / "capture-v1"),
         "case_count":64,"capture_count":128,"raw_source_bytes":driver.RAW_BYTES,
         "storage":driver.STORAGE,"timeout_seconds":1800,"seed":2026093001,
         "quality_certified":False,"training_allowed":False,"recipient_model_allowed":False,
         "code":code,"inputs":inputs,"base":driver.BASE}
    prepared = json.loads((HERE / "prepared-v4.json").read_text())
    review = json.loads(data_review.read_text())
    if (review.get("verdict") != "APPROVE_DATA_AND_CAPTURE"
            or review.get("prepared_sha256") != prepared["prepared_sha256"]
            or review.get("prepared_file_sha256") != inputs["prepared"]["sha256"]
            or review.get("quality_certified") is not False):
        raise ValueError("data review does not bind this prepared cohort")
    return p, payload
