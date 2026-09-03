#!/usr/bin/env python3
"""Validate the X-ready copy, preview integration, and PNG upload boundary."""

from __future__ import annotations

import json
from html.parser import HTMLParser
from pathlib import Path

from PIL import Image


HERE = Path(__file__).resolve().parent

# Canonical twitter-text v3 weight-one ranges. Characters outside these ranges
# count as two. The package has no URLs or emoji sequences, so transformed-URL
# and emoji-cluster handling are intentionally unnecessary here.
# https://github.com/twitter/twitter-text/blob/master/config/v3.json
WEIGHT_ONE_RANGES = ((0, 4351), (8192, 8205), (8208, 8223), (8242, 8247))


def x_weighted_length(text: str) -> int:
    return sum(
        1 if any(start <= ord(character) <= end for start, end in WEIGHT_ONE_RANGES) else 2
        for character in text
    )


def relative_luminance(hex_color: str) -> float:
    channels = [int(hex_color[index : index + 2], 16) / 255 for index in (1, 3, 5)]
    linear = [value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4 for value in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def contrast_ratio(first: str, second: str) -> float:
    light, dark = sorted((relative_luminance(first), relative_luminance(second)), reverse=True)
    return (light + 0.05) / (dark + 0.05)


def markdown_posts(markdown: str) -> list[str]:
    posts: list[str] = []
    for section in markdown.split("### ")[1:6]:
        lines: list[str] = []
        for line in section.splitlines()[1:]:
            if line.startswith("> "):
                lines.append(line[2:])
            elif line == ">":
                lines.append("")
            elif lines:
                break
        posts.append("\n".join(lines).strip())
    return posts


class PreviewParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.in_copy = False
        self.buffer: list[str] = []
        self.posts: list[str] = []
        self.images: list[dict[str, str | None]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if tag == "p" and values.get("class") == "copy":
            self.in_copy = True
            self.buffer = []
        if tag == "img":
            self.images.append(values)

    def handle_data(self, data: str) -> None:
        if self.in_copy:
            self.buffer.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "p" and self.in_copy:
            self.posts.append("".join(self.buffer).strip())
            self.in_copy = False


def main() -> None:
    canonical_posts = markdown_posts((HERE / "THREAD.md").read_text(encoding="utf-8"))
    assert len(canonical_posts) == 5
    assert all("http://" not in post and "https://" not in post for post in canonical_posts)
    weighted_lengths = [x_weighted_length(post) for post in canonical_posts]
    assert all(length <= 280 for length in weighted_lengths)

    preview = PreviewParser()
    preview.feed((HERE / "preview.html").read_text(encoding="utf-8"))
    assert preview.posts == canonical_posts, "preview copy has drifted from THREAD.md"
    assert len(preview.images) == 4

    manifest = json.loads((HERE / "publication_manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 1
    assert manifest["platform"] == "X"
    assert manifest["publish_action"] == "requires explicit user confirmation"
    assert [post["text"] for post in manifest["posts"]] == canonical_posts
    assert [post["x_weighted_length"] for post in manifest["posts"]] == weighted_lengths
    assert [post["index"] for post in manifest["posts"]] == [1, 2, 3, 4, 5]
    assert [post["reply_to_previous"] for post in manifest["posts"]] == [False, True, True, True, True]
    assert [len(post["media"]) for post in manifest["posts"]] == [1, 1, 0, 1, 1]
    manifest_media = [media for post in manifest["posts"] for media in post["media"]]
    assert [media["path"] for media in manifest_media] == [image["src"] for image in preview.images]
    assert [media["alt_text"] for media in manifest_media] == [image["alt"] for image in preview.images]

    for attachment in preview.images:
        assert attachment.get("alt"), "every attachment needs alt text"
        assert len(attachment["alt"] or "") <= 1_000, "X image descriptions allow 1,000 characters"
        source = attachment.get("src")
        assert source
        path = HERE / source
        assert path.suffix.lower() == ".png"
        assert path.stat().st_size < 5_000_000, f"{path.name} exceeds 5 MB"
        with Image.open(path) as image:
            assert image.size == (1600, 900), f"unexpected dimensions for {path.name}"
            assert image.mode in {"RGB", "RGBA"}, f"unexpected color mode for {path.name}"
            assert image.info.get("Description"), f"missing description metadata for {path.name}"
            assert image.info.get("Scope"), f"missing scope metadata for {path.name}"

    paper = "#FBFAF7"
    text_colors = ["#171717", "#656565", "#087E78", "#B7463B", "#304D6D"]
    assert all(contrast_ratio(color, paper) >= 4.5 for color in text_colors)

    raw_counts = ", ".join(str(len(post)) for post in canonical_posts)
    weighted_counts = ", ".join(str(length) for length in weighted_lengths)
    print(f"PASS: 5 synchronized posts ({raw_counts} Unicode code points)")
    print(f"PASS: twitter-text v3 weighted lengths are {weighted_counts}")
    print("PASS: upload manifest preserves thread order, reply chaining, media placement, and non-publishing gate")
    print("PASS: 4 accessible, scoped, upload-safe 1600×900 PNG attachments")
    print("PASS: every image description is within X's 1,000-character limit")
    print("PASS: graph text palette meets a 4.5:1 contrast threshold on the paper background")


if __name__ == "__main__":
    main()
