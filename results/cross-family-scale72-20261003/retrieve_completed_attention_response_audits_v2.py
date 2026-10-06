"""Read status and retrieve only completed CPU audit receipts, never input data."""
from __future__ import annotations

import inspect
import json
from pathlib import Path
import time
from typing import Any

import retrieve_attention_response_training_v1 as transfer

HERE = Path(__file__).resolve().parent
RUN = "completed-attention-response-cpu-audit-run-v1"
AUDITS = "attention-response-evaluation-v1/audits-v1"
ALLOWED = {
    "completed-attention-response-audit-src-v1/deployment-manifest.json",
    "completed-attention-response-audit-src-v1-deployment.json",
    *(f"{RUN}/{name}" for name in ("RESERVED.json", "launch.json", "DONE.json",
      "tokenizer-checkpoints-launch.json", "tokenizer-checkpoints-exit.json",
      "decode-launch.json", "decode-exit.json")),
    *(f"{AUDITS}/{name}" for name in ("development-tokenizer-audit.json",
      "checkpoint-hash-validation.json", "completed-cpu-audits.json",
      "generated-token-decode-audit.json", "completed-cpu-audits-RESERVED.json",
      "generated-token-decode-audit-RESERVED.json")),
}


def collect(root: Path) -> dict[str, Any]:
    result: dict[str, Any] = {"remote_root": str(root), "complete": False, "kind": "completed_cpu_audits",
                              "time": time.time(), "files": {}, "receipts": {}, "logs": {}}
    for name in ("launch.json", "tokenizer-checkpoints-exit.json", "decode-exit.json", "DONE.json"):
        if transfer.safe_path(root, f"{RUN}/{name}").is_file():
            result["receipts"][name] = transfer.read_json(root, f"{RUN}/{name}")
    for name in ("runner.log", "tokenizer-checkpoints.log", "decode.log"):
        path = transfer.safe_path(root, f"{RUN}/{name}")
        if path.is_file():
            result["logs"][name] = path.read_text()[-4000:]
    if "DONE.json" not in result["receipts"]:
        return result
    receipts = result["receipts"]
    if (receipts["DONE.json"].get("tasks") != ["tokenizer-checkpoints", "decode"]
            or any(type(receipts[name].get("exit_code")) is not int or receipts[name]["exit_code"] != 0
                   for name in ("DONE.json", "tokenizer-checkpoints-exit.json", "decode-exit.json"))):
        raise ValueError("CPU audit runner completion differs")
    if any(transfer.safe_path(root, f"{AUDITS}/{name}-FAILED.json").exists()
           for name in ("completed-cpu-audits", "generated-token-decode-audit")):
        raise ValueError("CPU audit failure evidence present")
    for name in ("development-tokenizer-audit.json", "checkpoint-hash-validation.json",
                 "completed-cpu-audits.json", "generated-token-decode-audit.json"):
        proof = transfer.read_json(root, f"{AUDITS}/{name}")
        if proof.get("validation_passed") is not True or proof.get("cpu_only") is not True:
            raise ValueError("CPU audit proof did not pass")
    result["files"] = transfer.bundle_files(root, ALLOWED)
    result["complete"] = True
    return result


def main() -> None:
    extra = ("import sys\ntransfer=sys.modules[__name__]\n"
             + f"RUN={RUN!r}\nAUDITS={AUDITS!r}\nALLOWED={ALLOWED!r}\n"
             + inspect.getsource(collect))
    result = transfer.run_remote(transfer.remote_script("collect", extra))
    if result["complete"]:
        transfer.install_bundle(result, HERE / "remote-evidence", ALLOWED,
                                "attention-response-evaluation-v1-cpu-audits-transfer.json", Path(__file__))
    result["retrieved_files"] = sorted(result.pop("files"))
    output = HERE / "remote-evidence/snapshots" / f"attention-response-cpu-audits-{time.time_ns()}.json"
    with output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
