#!/usr/bin/env python3
"""Local browser UI for comparing native 8B with mapped 32B-prefill -> 8B."""

from __future__ import annotations

import argparse
import json
import subprocess
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

try:
    from .compare_qwen32_to_8b import DEFAULT_HOST
except ImportError:  # Direct script execution.
    from compare_qwen32_to_8b import DEFAULT_HOST

MAX_BODY_BYTES = 64 * 1024
REMOTE_ROOT = "/home/ubuntu/kv_cache"

HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="dark">
<title>Qwen 8B / 32B KV-transfer comparison</title>
<style>
:root{--bg:#090a0c;--panel:#111318;--line:#262a33;--text:#f5f7fa;--muted:#9ba3b4;--blue:#7aa2ff;--violet:#c29aff;--amber:#ffc56d;--good:#59d499;--bad:#ff7b8b}*{box-sizing:border-box}body{margin:0;background:radial-gradient(circle at 50% -20%,#1c2231 0,var(--bg) 42%);color:var(--text);font:15px/1.5 ui-sans-serif,system-ui,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;min-height:100vh}.wrap{width:min(1400px,calc(100% - 32px));margin:0 auto;padding:48px 0 80px}header{display:flex;align-items:flex-start;justify-content:space-between;gap:24px;margin-bottom:28px}h1{font-size:clamp(28px,4vw,44px);line-height:1.05;letter-spacing:-.04em;margin:0 0 10px}.sub{color:var(--muted);margin:0}.badge{border:1px solid var(--line);border-radius:999px;padding:7px 11px;color:var(--good);white-space:nowrap;background:#101713}.composer{background:rgba(17,19,24,.9);border:1px solid var(--line);border-radius:18px;padding:18px;box-shadow:0 20px 60px #0008}textarea{display:block;width:100%;min-height:132px;resize:vertical;border:0;outline:0;background:transparent;color:var(--text);font:inherit;font-size:17px;line-height:1.55}textarea::placeholder{color:#686f7d}.controls{display:flex;align-items:end;gap:14px;flex-wrap:wrap;border-top:1px solid var(--line);padding-top:14px}.field{display:grid;gap:5px;color:var(--muted);font-size:12px}.field input{width:92px;background:#0b0d11;border:1px solid var(--line);border-radius:9px;color:var(--text);padding:9px}.spacer{flex:1}button{border:0;border-radius:10px;background:var(--text);color:#08090b;font-weight:750;padding:11px 20px;cursor:pointer}button:disabled{opacity:.45;cursor:not-allowed}.status{min-height:25px;margin:16px 2px;color:var(--muted)}.status.running:before{content:"";display:inline-block;width:12px;height:12px;border:2px solid #555;border-top-color:var(--blue);border-radius:50%;margin-right:9px;vertical-align:-2px;animation:spin .8s linear infinite}@keyframes spin{to{transform:rotate(360deg)}}.error{color:var(--bad);white-space:pre-wrap}.speedup{display:grid;grid-template-columns:repeat(4,1fr);gap:1px;background:var(--line);border:1px solid var(--line);border-radius:14px;overflow:hidden;margin:0 0 16px}.speedMetric{background:#111318;padding:14px 16px}.speedMetric .value{color:var(--good);font-size:22px}.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:16px}.card{background:rgba(17,19,24,.92);border:1px solid var(--line);border-radius:18px;overflow:hidden;min-height:280px}.cardHead{display:flex;justify-content:space-between;gap:12px;padding:17px 18px;border-bottom:1px solid var(--line)}.model{font-weight:800;font-size:17px}.native .model{color:var(--blue)}.mapped .model{color:var(--violet)}.large .model{color:var(--amber)}.desc{font-size:12px;color:var(--muted)}.output{padding:20px 18px;white-space:pre-wrap;min-height:175px;font-size:16px}.empty{color:#626977}.stats{display:grid;grid-template-columns:repeat(3,1fr);border-top:1px solid var(--line)}.stat{padding:13px 15px;border-right:1px solid var(--line)}.stat:last-child{border:0}.value{font-size:18px;font-weight:800;font-variant-numeric:tabular-nums}.label{font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:.06em}.meta{display:flex;gap:20px;flex-wrap:wrap;color:var(--muted);font-size:12px;margin-top:13px;padding:0 2px}@media(max-width:1100px){.grid{grid-template-columns:1fr 1fr}.speedup{grid-template-columns:1fr 1fr}}@media(max-width:760px){.grid,.speedup{grid-template-columns:1fr}header{display:block}.badge{display:inline-block;margin-top:14px}.stats{grid-template-columns:1fr}.stat{border-right:0;border-bottom:1px solid var(--line)}}
</style>
</head>
<body><main class="wrap">
<header><div><h1>Qwen inference comparison</h1><p class="sub">Ask once. Compare both native models and both KV-transfer directions.</p></div><div class="badge">● 2× H100 connected</div></header>
<section class="composer"><textarea id="prompt" autofocus placeholder="Ask a question or paste a long prompt…"></textarea><div class="controls"><label class="field">Max output tokens<input id="tokens" type="number" min="1" max="1024" value="128"></label><label class="field">Warmups<input id="warmups" type="number" min="0" max="5" value="1"></label><label class="field">Repetitions<input id="repetitions" type="number" min="1" max="10" value="1"></label><div class="spacer"></div><button id="run">Compare models</button></div></section>
<div id="status" class="status">Ready. The first run loads the checkpoints; later runs reuse them.</div>
<section class="speedup"><div class="speedMetric"><div id="decodeSpeedup" class="value">—</div><div class="label">32B → 8B decode speedup vs native 32B</div></div><div class="speedMetric"><div id="reverseTtftRatio" class="value">—</div><div class="label">8B → 32B / native 32B TTFT</div></div><div class="speedMetric"><div id="mappedTpsTop" class="value">—</div><div class="label">32B → 8B decode TPS</div></div><div class="speedMetric"><div id="reverseTpsTop" class="value">—</div><div class="label">8B → 32B decode TPS</div></div></section>
<section class="grid">
<article class="card native"><div class="cardHead"><div><div class="model">Native Qwen3-8B</div><div class="desc">8B prefill + 8B decode</div></div></div><div id="nativeOutput" class="output empty">Output will appear here.</div><div class="stats"><div class="stat"><div id="nativeTtft" class="value">—</div><div class="label">TTFT</div></div><div class="stat"><div id="nativeTps" class="value">—</div><div class="label">Decode</div></div><div class="stat"><div id="nativeTotal" class="value">—</div><div class="label">Total</div></div></div></article>
<article class="card mapped"><div class="cardHead"><div><div class="model">32B prefill → 8B decode</div><div class="desc">Qwen3-32B read + k=2 mapped cache + Qwen3-8B generation</div></div></div><div id="mappedOutput" class="output empty">Output will appear here.</div><div class="stats"><div class="stat"><div id="mappedTtft" class="value">—</div><div class="label">TTFT</div></div><div class="stat"><div id="mappedTps" class="value">—</div><div class="label">Decode</div></div><div class="stat"><div id="mappedTotal" class="value">—</div><div class="label">Total</div></div></div></article>
<article class="card reverse"><div class="cardHead"><div><div class="model">8B prefill → 32B decode</div><div class="desc">Experimental k=1 mapped cache. Prior held-out quality gates failed.</div></div></div><div id="reverseOutput" class="output empty">Output will appear here.</div><div class="stats"><div class="stat"><div id="reverseTtft" class="value">—</div><div class="label">TTFT</div></div><div class="stat"><div id="reverseTps" class="value">—</div><div class="label">Decode</div></div><div class="stat"><div id="reverseTotal" class="value">—</div><div class="label">Total</div></div></div></article>
<article class="card large"><div class="cardHead"><div><div class="model">Native Qwen3-32B</div><div class="desc">32B prefill + 32B decode</div></div></div><div id="largeOutput" class="output empty">Output will appear here.</div><div class="stats"><div class="stat"><div id="largeTtft" class="value">—</div><div class="label">TTFT</div></div><div class="stat"><div id="largeTps" class="value">—</div><div class="label">Decode</div></div><div class="stat"><div id="largeTotal" class="value">—</div><div class="label">Total</div></div></div></article>
</section><div class="meta"><span id="tokensMeta"></span><span id="wallMeta"></span><span id="resultMeta"></span></div>
</main>
<script>
const $=id=>document.getElementById(id), run=$('run'), status=$('status');
const fmt=(n,unit)=>n==null?'n/a':Number(n).toFixed(2)+' '+unit;
function show(prefix,row){const out=$(prefix+'Output');out.textContent=(row.output||'').trim()||'(empty response)';out.classList.remove('empty');$(prefix+'Ttft').textContent=fmt(row.mean_ttft_ms,'ms');$(prefix+'Tps').textContent=fmt(row.mean_decode_tokens_per_sec,'tok/s');$(prefix+'Total').textContent=fmt(row.mean_total_latency_ms,'ms')}
async function compare(){const prompt=$('prompt').value.trim();if(!prompt){status.textContent='Enter a question first.';status.className='status error';return}run.disabled=true;status.textContent='Running all four inference paths…';status.className='status running';try{const res=await fetch('/api/compare',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({prompt,max_new_tokens:Number($('tokens').value),warmups:Number($('warmups').value),repetitions:Number($('repetitions').value)})});const data=await res.json();if(!res.ok)throw new Error(data.error||'Request failed');const by=Object.fromEntries(data.results.map(x=>[x.arm,x])),native=by['8b_native'],mapped=by['32b_to_8b_mapped'],reverse=by['8b_to_32b_mapped'],large=by['32b_native'];show('native',native);show('mapped',mapped);show('reverse',reverse);show('large',large);const speed=mapped.mean_decode_tokens_per_sec/large.mean_decode_tokens_per_sec,reverseRatio=reverse.mean_ttft_ms/large.mean_ttft_ms;$('decodeSpeedup').textContent=speed.toFixed(2)+'×';$('reverseTtftRatio').textContent=reverseRatio.toFixed(2)+'×';$('mappedTpsTop').textContent=fmt(mapped.mean_decode_tokens_per_sec,'tok/s');$('reverseTpsTop').textContent=fmt(reverse.mean_decode_tokens_per_sec,'tok/s');$('tokensMeta').textContent=`Tokens: ${native.prompt_tokens} input · ${native.generated_tokens}/${mapped.generated_tokens}/${reverse.generated_tokens}/${large.generated_tokens} output`;$('wallMeta').textContent=`Worker time: ${data.wall_seconds.toFixed(2)} s`;$('resultMeta').textContent=`Saved: ${data.remote_output}`;status.textContent='Four-arm comparison complete.';status.className='status'}catch(e){status.textContent=e.message;status.className='status error'}finally{run.disabled=false}}
run.addEventListener('click',compare);$('prompt').addEventListener('keydown',e=>{if((e.metaKey||e.ctrlKey)&&e.key==='Enter')compare()});
</script></body></html>"""


def validate_request(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("request body must be a JSON object")
    prompt = payload.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    if len(prompt) > 50_000:
        raise ValueError("prompt must be at most 50,000 characters")

    def integer(name: str, default: int, minimum: int, maximum: int) -> int:
        value = payload.get(name, default)
        if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
            raise ValueError(f"{name} must be an integer from {minimum} to {maximum}")
        return value

    return {
        "prompt": prompt.strip(),
        "max_new_tokens": integer("max_new_tokens", 128, 1, 1024),
        "warmups": integer("warmups", 1, 0, 5),
        "repetitions": integer("repetitions", 1, 1, 10),
    }


class RemoteWorker:
    """One persistent SSH process that retains both model checkpoints in GPU memory."""

    def __init__(self, host: str) -> None:
        self.host = host
        self.lock = threading.Lock()
        self.process: subprocess.Popen[str] | None = None

    def _start(self) -> None:
        command = (
            f"cd {REMOTE_ROOT} && mkdir -p interactive_runs && "
            "PYTHONPATH=research research/kv-transfer/.venv/bin/python -u "
            "tools/qwen_compare_worker.py 2>>interactive_runs/persistent-worker.log"
        )
        self.process = subprocess.Popen(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ServerAliveInterval=30",
                "-o",
                "ServerAliveCountMax=3",
                self.host,
                command,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        ready = self.process.stdout.readline() if self.process.stdout else ""
        if not ready:
            self.close()
            raise RuntimeError("persistent model worker failed to start")
        payload = json.loads(ready)
        if payload.get("status") != "ready":
            self.close()
            raise RuntimeError("persistent model worker returned an invalid greeting")

    def compare(self, request: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            for attempt in range(2):
                if self.process is None or self.process.poll() is not None:
                    self._start()
                assert self.process is not None
                if self.process.stdin is None or self.process.stdout is None:
                    raise RuntimeError("persistent model worker pipes are unavailable")
                try:
                    self.process.stdin.write(json.dumps(request) + "\n")
                    self.process.stdin.flush()
                    line = self.process.stdout.readline()
                except BrokenPipeError:
                    line = ""
                if line:
                    payload = json.loads(line)
                    if payload.get("error"):
                        raise RuntimeError(str(payload["error"]))
                    return payload
                self.close()
                if attempt == 1:
                    raise RuntimeError("persistent model worker disconnected twice")
            raise RuntimeError("persistent model worker disconnected")

    def close(self) -> None:
        process, self.process = self.process, None
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()


class ComparisonHandler(BaseHTTPRequestHandler):
    server_version = "QwenComparison/1.0"

    def _send(self, status: HTTPStatus, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path not in {"/", "/index.html"}:
            self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain; charset=utf-8")
            return
        self._send(HTTPStatus.OK, HTML.encode(), "text/html; charset=utf-8")

    def do_POST(self) -> None:
        if self.path != "/api/compare":
            self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > MAX_BODY_BYTES:
                raise ValueError("request body is empty or too large")
            request = validate_request(json.loads(self.rfile.read(length)))
            result = self.server.worker.compare(request)  # type: ignore[attr-defined]
            self._json(HTTPStatus.OK, result)
        except (ValueError, json.JSONDecodeError) as exc:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except Exception as exc:
            self._json(HTTPStatus.BAD_GATEWAY, {"error": str(exc)})

    def _json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        self._send(status, json.dumps(payload).encode(), "application/json; charset=utf-8")

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"{self.address_string()} - {fmt % args}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", default=DEFAULT_HOST, help="SSH experiment host")
    parser.add_argument("--no-open", action="store_true", help="Do not open the browser automatically")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), ComparisonHandler)
    server.experiment_host = args.host  # type: ignore[attr-defined]
    server.worker = RemoteWorker(args.host)  # type: ignore[attr-defined]
    url = f"http://127.0.0.1:{args.port}"
    print(f"Qwen comparison UI: {url}")
    print("Press Ctrl-C to stop.")
    stop_heartbeat = threading.Event()

    def heartbeat() -> None:
        while not stop_heartbeat.wait(240):
            print("Qwen comparison UI: healthy", flush=True)

    threading.Thread(target=heartbeat, daemon=True).start()
    if not args.no_open:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_heartbeat.set()
        server.worker.close()  # type: ignore[attr-defined]
        server.server_close()


if __name__ == "__main__":
    main()
