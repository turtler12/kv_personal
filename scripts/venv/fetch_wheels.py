"""Download pinned wheels over many ranged HTTP connections, sha256-checked (stdlib only); exit 1 on any mismatch.

    python3 -I fetch_wheels.py LIST DIR [--conns 48] [--chunk-mb 4]     # LIST lines: <sha256> <size or 0> <url>
Ranged because one TCP stream from RunPod to files.pythonhosted.org runs at ~0.15 MB/s, 16 ranged ones at ~2.2 MB/s.
"""

import argparse
import concurrent.futures as cf
import hashlib
import os
import sys
import time
import urllib.parse
import urllib.request

UA = {"User-Agent": "kvt-fetch-wheels/1"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def head_size(url):
    req = urllib.request.Request(url, method="HEAD", headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        n = int(r.headers.get("Content-Length") or 0)
        ranged = r.headers.get("Accept-Ranges", "").lower() == "bytes"
    return n, ranged


def get_range(url, path, lo, hi, tries=6):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={lo}-{hi}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            if len(data) != hi - lo + 1:
                raise IOError(f"short read {len(data)} of {hi - lo + 1}")
            with open(path, "r+b") as f:
                f.seek(lo)
                f.write(data)
            return
        except Exception as e:  # noqa: BLE001 -- retried, then raised
            if i == tries - 1:
                raise
            print(f"fetch_wheels: retry {i + 1} {os.path.basename(path)} [{lo}-{hi}]: {e}", file=sys.stderr)
            time.sleep(2 * (i + 1))


def get_whole(url, path):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=600) as r, open(path, "wb") as f:
        while b := r.read(1 << 22):
            f.write(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("list")
    ap.add_argument("dir")
    ap.add_argument("--conns", type=int, default=48)
    ap.add_argument("--chunk-mb", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(a.dir, exist_ok=True)
    todo = []
    for line in open(a.list):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        sha, size, url = line.split()
        dst = os.path.join(a.dir, urllib.parse.unquote(url.rsplit("/", 1)[1]))
        if os.path.exists(dst) and sha256(dst) == sha:
            continue
        todo.append((sha, int(size), url, dst))
    print(f"fetch_wheels: {len(todo)} wheels to download", flush=True)
    if not todo:
        return 0
    t0 = time.time()
    chunk = a.chunk_mb << 20
    with cf.ThreadPoolExecutor(a.conns) as pool:
        jobs, wholes = [], []
        for sha, size, url, dst in todo:
            n, ranged = head_size(url)
            n = n or size
            part = dst + ".part"
            if not ranged or n == 0:
                wholes.append(pool.submit(get_whole, url, part))
                continue
            with open(part, "wb") as f:
                f.truncate(n)
            for lo in range(0, n, chunk):
                jobs.append(pool.submit(get_range, url, part, lo, min(lo + chunk, n) - 1))
        for j in cf.as_completed(jobs + wholes):
            j.result()
    bad = 0
    total = 0
    for sha, _, url, dst in todo:
        part = dst + ".part"
        got = sha256(part)
        if got != sha:
            print(f"fetch_wheels: sha256 mismatch {os.path.basename(dst)}: {got} != {sha}", file=sys.stderr)
            bad += 1
            continue
        total += os.path.getsize(part)
        os.replace(part, dst)
    dt = time.time() - t0
    print(f"fetch_wheels: {total / 2**20:.0f} MB in {dt:.0f} s ({total / 2**20 / max(dt, 1e-9):.1f} MB/s), {bad} bad",
          flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
