"""Alternating complete HTTP comparisons at longer contexts and two output caps."""

import argparse
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen

from cache_exchange import SOURCE_MODEL, SOURCE_REVISION


def main():
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8781")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--documents", type=int, default=4)
    args = parser.parse_args()
    source = snapshot_download(
        SOURCE_MODEL, revision=SOURCE_REVISION, local_files_only=True
    )
    tokenizer = AutoTokenizer.from_pretrained(
        source, local_files_only=True, fix_mistral_regex=False
    )
    cases = json.loads(args.cases.read_text())
    documents = list({case["document_id"]: case for case in reversed(cases)}.values())[
        : args.documents
    ]
    filler = tokenizer.encode(
        "\nBackground archive note: this entry contains no new release, owner, deadline, or account information.\n",
        add_special_tokens=False,
    )
    rows = []
    for document in documents:
        base = tokenizer.encode(document["context"], add_special_tokens=False)
        for length in (4096, 8192, 15360):
            extra = max(0, length - len(base))
            context = document["context"] + tokenizer.decode(
                (filler * (extra // len(filler) + 1))[:extra]
            )
            for cap in (1, 32):
                for repetition in range(args.repetitions):
                    modes = (
                        ("normal", "onetriangle")
                        if len(rows) // 2 % 2 == 0
                        else ("onetriangle", "normal")
                    )
                    for mode in modes:
                        payload = {
                            "model": "qwen3-32b",
                            "context": context,
                            "messages": [
                                {"role": "user", "content": document["query"]}
                            ],
                            "mode": mode,
                            "max_tokens": cap,
                            "temperature": 0,
                        }
                        request = Request(
                            args.base_url + "/v1/chat/completions",
                            json.dumps(payload).encode(),
                            headers={"Content-Type": "application/json"},
                        )
                        start = time.perf_counter()
                        with urlopen(request, timeout=300) as response:
                            body = json.load(response)
                            status = response.status
                        row = {
                            "document_id": document["document_id"],
                            "requested_context_tokens": length,
                            "max_tokens": cap,
                            "repetition": repetition,
                            "mode": mode,
                            "http_ms": (time.perf_counter() - start) * 1000,
                            "status": status,
                            "expected": document["answer"],
                            "response": body,
                        }
                        if cap == 32:
                            row["correct"] = (
                                body["choices"][0]["message"]["content"].strip()
                                == document["answer"]
                            )
                        rows.append(row)
                        args.output.write_text(
                            json.dumps({"requests": rows}, indent=2) + "\n"
                        )
                        print(
                            json.dumps(
                                {k: v for k, v in row.items() if k != "response"}
                            ),
                            flush=True,
                        )


if __name__ == "__main__":
    main()
