"""Run fixed operational-QA smoke cases through the complete split-service API."""

import argparse
import json
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8781")
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text())
    rows = []
    for index, case in enumerate(cases):
        modes = (
            ("normal", "onetriangle") if index % 2 == 0 else ("onetriangle", "normal")
        )
        for mode in modes:
            payload = {
                "model": "qwen3-32b",
                "mode": mode,
                "context": case["context"],
                "messages": [{"role": "user", "content": case["query"]}],
                "temperature": 0,
                "max_tokens": 32,
            }
            wire = Request(
                args.base_url + "/v1/chat/completions",
                json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
            )
            start = time.perf_counter()
            try:
                with urlopen(wire, timeout=300) as response:
                    status, body = response.status, json.load(response)
            except HTTPError as error:
                status, body = error.code, error.read().decode()
            row = {
                "case": index,
                "document_id": case["document_id"],
                "mode": mode,
                "expected": case["answer"],
                "status": status,
                "http_ms": (time.perf_counter() - start) * 1000,
                "response": body,
            }
            row["correct"] = (
                status == 200
                and body["choices"][0]["message"]["content"].strip() == case["answer"]
            )
            rows.append(row)
            args.output.write_text(json.dumps({"requests": rows}, indent=2) + "\n")
            print(
                json.dumps({k: v for k, v in row.items() if k != "response"}),
                flush=True,
            )
            if status != 200:
                raise SystemExit("service request failed")
    counts = {
        mode: sum(row["correct"] for row in rows if row["mode"] == mode)
        for mode in ("normal", "onetriangle")
    }
    report = {
        "cases_per_mode": len(cases),
        "correct": counts,
        "quality_smoke_pass": counts["onetriangle"] / len(cases) >= 0.95,
        "requests": rows,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "requests"}))
    if not report["quality_smoke_pass"]:
        raise SystemExit("mapped quality smoke is below 95%; do not claim accepted")


if __name__ == "__main__":
    main()
