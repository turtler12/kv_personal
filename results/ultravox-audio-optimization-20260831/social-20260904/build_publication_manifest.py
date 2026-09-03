#!/usr/bin/env python3
"""Build a deterministic, non-publishing X thread payload manifest."""

from __future__ import annotations

import json
from pathlib import Path

from validate_publication import PreviewParser, markdown_posts, x_weighted_length


HERE = Path(__file__).resolve().parent
LABELS = [
    "Hook: the promising historical result",
    "Reality check: the prospective result",
    "Interpretation: what the failure means",
    "Systems lesson: optimize the real bottleneck",
    "Engineering lesson and next step",
]


def main() -> None:
    posts = markdown_posts((HERE / "THREAD.md").read_text(encoding="utf-8"))
    preview = PreviewParser()
    preview.feed((HERE / "preview.html").read_text(encoding="utf-8"))
    assert preview.posts == posts
    image_by_post = [preview.images[0], preview.images[1], None, preview.images[2], preview.images[3]]

    payload_posts = []
    for index, (label, text, image) in enumerate(zip(LABELS, posts, image_by_post), start=1):
        media = []
        if image:
            media.append({"path": image["src"], "alt_text": image["alt"]})
        payload_posts.append(
            {
                "index": index,
                "reply_to_previous": index > 1,
                "label": label,
                "text": text,
                "x_weighted_length": x_weighted_length(text),
                "media": media,
            }
        )

    manifest = {
        "schema_version": 1,
        "platform": "X",
        "public_title": "The benchmark win that did not generalize",
        "source_scope": "Ultravox audio KV-cache campaign; inferred from the pre-existing social draft",
        "publish_action": "requires explicit user confirmation",
        "posts": payload_posts,
    }
    output = HERE / "publication_manifest.json"
    output.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote non-publishing payload manifest: {output}")


if __name__ == "__main__":
    main()
