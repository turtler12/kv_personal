"""Fetch every model's tokenizer + config files (no weights) at the pinned revisions into /root/hf-hub, the
HF_HUB_CACHE podtest.sh sets: the tokenizer / config / RoPE tests skip without them. Run on the pod after a restart."""
import tomllib
from pathlib import Path

from huggingface_hub import snapshot_download

PATTERNS = ["*.json", "*.jinja", "*.model", "*.txt", "*.tiktoken", "*.py"]
done = set()
for toml in sorted(Path("configs/models").glob("*.toml")):
    m = tomllib.loads(toml.read_text())
    for repo, rev in {(m["hf_id"], m["revision"]), (m["tokenizer_id"], m["tokenizer_revision"])}:
        if (repo, rev) in done:
            continue
        done.add((repo, rev))
        try:
            snapshot_download(repo, revision=rev, cache_dir="/root/hf-hub", allow_patterns=PATTERNS)
            print("ok  ", toml.stem, repo, rev[:8], flush=True)
        except Exception as e:  # gated repos without a token, etc.
            print("FAIL", toml.stem, repo, rev[:8], type(e).__name__, str(e)[:120], flush=True)
