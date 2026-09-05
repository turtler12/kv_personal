# DeepSeek context comparison demo

A dependency-free local web demo that sends two concurrent streaming requests to the same OpenAI-compatible endpoint:

- **Normal:** the complete context.
- **Optimized:** query-aware BM25 selection of approximately 25% of exact source chunks.

The optimized path is used only when the context exceeds 4,000 approximate tokens. Since this demo intentionally has no tokenizer dependency, it uses the documented conservative estimate `ceil(UTF-8 byte count / 4)`. Shorter contexts are sent unchanged in both arms. Selection imports `chunk_text`, `select_chunks`, and `prompt` from `research/kv-transfer/prepare_deepseek_longbench_compression.py`; selected chunks remain byte-for-byte source text and retain source order.

## Run

```bash
cd /path/to/kv_cache
export DEEPSEEK_API_KEY='...'
python3 demos/deepseek-compare/server.py
# open http://127.0.0.1:8000
```

Credentials stay in the server environment and are never returned or sent to the browser.

| Variable | Default |
| --- | --- |
| `DEEPSEEK_BASE_URL` | `https://onetriangle.ai/v1` |
| `DEEPSEEK_API_KEY` | required |
| `DEEPSEEK_MODEL` | `deepseek-v4-flash-0731` |
| `HOST` / `PORT` | `127.0.0.1` / `8000` |
| `COMPRESSION_TOKEN_THRESHOLD` | `4000` approximate tokens |
| `COMPRESSION_BUDGET_FRACTION` | `0.25` |
| `COMPRESSION_CHUNK_CHARS` | `1600` |
| `MAX_REQUEST_BYTES` | `2097152` (2 MiB) |
| `DEEPSEEK_TIMEOUT_SECONDS` | `180` |
| `DEEPSEEK_MAX_TOKENS` | `128` |

`POST /api/compare` accepts `{"context":"...","question":"..."}`. Each arm reports answer, actual streaming time-to-first-content, total wall latency, input characters, retained percentage, and an error if applicable. Optimized latency includes BM25 selection time, which is also returned in the compression metadata. Both arms use temperature zero. `GET /health` returns readiness. Only `/`, `/index.html`, `/health`, and `/api/compare` are routed, so arbitrary filesystem paths are never resolved.

## Test

```bash
python3 -m unittest discover -s demos/deepseek-compare/tests -v
python3 -m py_compile demos/deepseek-compare/server.py demos/deepseek-compare/tests/test_server.py
```

Tests use a CPU-only local mock streaming upstream and no real credentials or network service.
