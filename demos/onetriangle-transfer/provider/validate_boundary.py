"""Check near-limit inference and reject over-budget context before GPU export."""

import argparse
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from cache_exchange import SOURCE_MODEL, SOURCE_REVISION


def main():
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    case = json.loads(args.cases.read_text())[0]
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot_download(
            SOURCE_MODEL, revision=SOURCE_REVISION, local_files_only=True
        ),
        local_files_only=True,
        fix_mistral_regex=False,
    )
    text = (
        case["context"]
        + "\nBackground archive note without new operational information.\n" * 2500
    )
    tokens = tokenizer.encode(text, add_special_tokens=False)
    rows = []
    for length, mode in (
        (16240, "normal"),
        (16240, "onetriangle"),
        (16400, "onetriangle"),
    ):
        payload = {
            "model": "qwen3-32b",
            "mode": mode,
            "context": tokenizer.decode(tokens[:length]),
            "messages": [{"role": "user", "content": case["query"]}],
            "max_tokens": 32,
            "temperature": 0,
        }
        wire = Request(
            "http://127.0.0.1:8781/v1/chat/completions",
            json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urlopen(wire, timeout=300) as response:
                status, body = response.status, json.load(response)
        except HTTPError as error:
            status, body = error.code, json.load(error)
        rows.append(
            {
                "requested_context_tokens": length,
                "mode": mode,
                "status": status,
                "response": body,
            }
        )
        args.output.write_text(json.dumps({"requests": rows}, indent=2) + "\n")
        if length == 16240:
            assert (
                status == 200
                and body["choices"][0]["message"]["content"].strip() == case["answer"]
            )
            assert body["onetriangle"]["context_tokens"] >= 16200
        else:
            assert status == 400 and "budget" in body["error"]
    with urlopen("http://127.0.0.1:8781/health", timeout=5) as response:
        assert json.load(response)["ready"]
    args.output.write_text(
        json.dumps({"passed": True, "requests": rows}, indent=2) + "\n"
    )
    print("Near-limit quality and over-budget rejection passed", flush=True)


if __name__ == "__main__":
    main()
