# One Triangle Prefill SDK

A standalone, dependency-free Python SDK and lightweight gateway for One Triangle mapped prefill plus target decode. The two production phases are exposed as one synchronous request.

## Install

Python 3.9 or newer is required.

```bash
python -m pip install .
```

## Customer quickstart

Configure the SDK:

```bash
export ONE_TRIANGLE_API_KEY="customer-key"
export ONE_TRIANGLE_BASE_URL="https://gateway.example"
```

Call either supported customer model alias:

```python
import one_triangle

result = one_triangle.prefill(model="qwen3-8b", context="Long source context...")
print(result.decode())
print(result.usage)
print(result.prefill)
```

Stream decoded text as it arrives:

```python
for delta in one_triangle.prefill_stream(model="qwen3-8b", context="Long source context..."):
    print(delta, end="", flush=True)
```

For the larger target:

```python
result = one_triangle.prefill(
    model="qwen3.8-27b",
    context="Long source context...",
    max_tokens=512,
)
```

`api_key`, `base_url`, and `timeout` may also be passed directly. Direct arguments override environment variables. HTTP and gateway failures raise `one_triangle.PrefillError`, with `status_code` and `body` available when supplied by the gateway.

## Result

`PrefillResult.decode()` returns the decoded text. The object also exposes:

- `text`: decoded text
- `usage`: upstream token/accounting metadata
- `prefill`: upstream mapped-prefill metadata
- `model` and `request_id`, when available
- `raw`: the complete gateway response

The SDK accepts common response text shapes: `text`, `output`, `choices[0].text`, or `choices[0].message.content`.

## Run the gateway

Copy `.env.example` into your secret-management system and set the values in the process environment. Do not commit real keys.

Each customer alias has an independent upstream URL, API key, and optional upstream model name:

| Customer alias | Route prefix |
| --- | --- |
| `qwen3-8b` | `ONE_TRIANGLE_UPSTREAM_QWEN3_8B_*` |
| `qwen3.8-27b` | `ONE_TRIANGLE_UPSTREAM_QWEN3_8_27B_*` |

Required gateway authentication is configured with `ONE_TRIANGLE_GATEWAY_API_KEY`. Start the server with:

```bash
one-triangle-gateway
```

Endpoints:

- `GET /health` returns `{"status":"ok"}` and does not require authentication.
- `POST /v1/prefill` requires `Authorization: Bearer <ONE_TRIANGLE_GATEWAY_API_KEY>` and `Content-Type: application/json`.

The request body is strict and contains exactly:

```json
{"model":"qwen3-8b","context":"...","max_tokens":256}
```

Unknown or missing fields are rejected. The gateway converts the customer request into an OpenAI-compatible chat-completions body using `messages`, the configured upstream model, the requested `max_tokens`, and `temperature: 0`. It sends that fused request to the configured backend and relays the complete upstream JSON object without stripping `choices`, `usage`, `prefill`, or vendor metadata. No secrets are embedded in the package.

## Test

```bash
python -m pip install pytest
python -m pytest
```
