#!/usr/bin/env python3
"""Render BLOG.md into a self-contained localhost preview page."""

from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent
source = (HERE / "BLOG.md").read_text()
if source.startswith("---\n"):
    _, _, source = source.split("---\n", 2)
body = markdown.markdown(source, extensions=["extra", "sane_lists"])
html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>KV Cache Transfer Results</title>
<style>
:root {{ color-scheme: light; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: #fff; color: #171717; font-family: Inter, ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; line-height: 1.65; }}
main {{ width: min(940px, calc(100% - 40px)); margin: 64px auto 96px; }}
h1 {{ max-width: 850px; margin: 0 0 24px; font-family: Georgia, "Times New Roman", serif; font-size: clamp(38px, 6vw, 64px); line-height: 1.05; letter-spacing: -0.025em; }}
h2 {{ margin-top: 64px; font-family: Georgia, "Times New Roman", serif; font-size: 31px; line-height: 1.2; }}
p, li {{ font-size: 18px; }}
ul:first-of-type {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 1px; padding: 1px; background: #d8d8d8; list-style: none; margin: 34px 0 48px; }}
ul:first-of-type li {{ margin: 0; padding: 20px 22px; background: #fff; }}
img {{ display: block; width: 100%; height: auto; margin: 36px 0 12px; border: 1px solid #e2e2e2; }}
strong {{ font-weight: 650; }}
hr {{ border: 0; border-top: 1px solid #ddd; margin: 48px 0; }}
@media (max-width: 680px) {{ ul:first-of-type {{ grid-template-columns: 1fr; }} p, li {{ font-size: 17px; }} main {{ margin-top: 36px; }} }}
</style>
</head>
<body><main>{body}</main></body>
</html>
"""
(HERE / "index.html").write_text(html)
print(HERE / "index.html")
