# Durable Qwen safety API host

This directory contains the host-side services for the two one-token safety
classifiers used by the OneTriangle API gateway.

The services keep both vLLM processes loopback-only and expose them through a
single authenticated Lambda Spaces tunnel hostname:

- `/qwen-8b/v1` routes to `qwen3-8b-safety-fast` on `127.0.0.1:8020`.
- `/qwen-32b/v1` routes to `qwen3-32b-awq-safety-smart` on `127.0.0.1:8021`.

The vLLM bearer credential is read from `/etc/qwen-safety-api.env`. It must be
the same value stored in the production gateway's encrypted
`QWEN_SAFETY_UPSTREAM_API_KEY` deployment secret. Never commit that value.

Install on the GPU host with:

```bash
sudo ./install.sh
```

The installer preserves the existing Jupyter route at `/`, enables restart on
failure for all services, and verifies the nginx and cloudflared configuration
before switching traffic.
