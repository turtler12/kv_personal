#!/usr/bin/env python3
"""Call the local service with the OpenAI Python client."""

from __future__ import annotations

import os

from openai import OpenAI


def main() -> None:
    api_key = os.environ["API_KEY"]
    base_url = os.environ.get("API_BASE_URL", "http://localhost:8000/v1")
    client = OpenAI(api_key=api_key, base_url=base_url)
    response = client.chat.completions.create(
        model="kvt-qwen3-1.7b-to-8b",
        messages=[{"role": "user", "content": "Explain mapped KV prefill in one sentence."}],
        max_tokens=64,
        temperature=0,
    )
    print(response.choices[0].message.content)


if __name__ == "__main__":
    main()
