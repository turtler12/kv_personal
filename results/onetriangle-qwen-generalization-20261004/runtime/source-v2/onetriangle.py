"""Small dependency-free client for the local OneTriangle Cache Studio API."""

from __future__ import annotations
import json
import os
from urllib.request import Request, urlopen
from urllib.error import HTTPError


class Client:
    def __init__(self, base_url="http://127.0.0.1:8765", timeout=600):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _call(self, action, payload):
        request = Request(
            self.base_url + "/api/" + action,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                return json.load(response)
        except HTTPError as exc:
            detail = json.loads(exc.read()).get("error", str(exc))
            raise RuntimeError(f"OneTriangle ({exc.code}): {detail}") from exc

    @staticmethod
    def _id(value):
        return value["id"] if isinstance(value, dict) else value

    def prefill(self, model, context):
        return self._call("prefill", {"model": model, "context": context})

    def transfer(self, source, target, *, mode="mapped", refresh_tokens=0):
        return self._call(
            "transfer",
            {
                "source": self._id(source),
                "target": target,
                "mode": mode,
                "refresh_tokens": refresh_tokens,
            },
        )

    def decode(self, cache, query, *, max_new_tokens=128, thinking=False):
        payload = {
            "cache": self._id(cache),
            "query": query,
            "max_new_tokens": max_new_tokens,
        }
        # Preserve the legacy payload exactly when thinking is not requested.
        if thinking:
            payload["thinking"] = True
        return self._call(
            "decode",
            payload,
        )

    def delete(self, cache):
        return self._call("delete", {"cache": self._id(cache)})


_default = Client(os.environ.get("ONETRIANGLE_URL", "http://127.0.0.1:8765"))
prefill = _default.prefill
transfer = _default.transfer
decode = _default.decode
delete = _default.delete
