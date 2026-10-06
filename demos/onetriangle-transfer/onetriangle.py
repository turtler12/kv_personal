"""Small dependency-free client for the local OneTriangle Cache Studio API."""

from __future__ import annotations
import json
import math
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

    def decode(
        self,
        cache,
        query,
        *,
        max_new_tokens=128,
        thinking=False,
        temperature=None,
        top_p=None,
        top_k=None,
        seed=None,
    ):
        payload = {
            "cache": self._id(cache),
            "query": query,
            "max_new_tokens": max_new_tokens,
        }
        # Preserve the legacy payload exactly when thinking is not requested.
        if thinking:
            payload["thinking"] = True
        sampling = _sampling_options(
            temperature=temperature, top_p=top_p, top_k=top_k, seed=seed
        )
        payload.update(sampling)
        return self._call(
            "decode",
            payload,
        )

    def delete(self, cache):
        return self._call("delete", {"cache": self._id(cache)})


def _sampling_options(*, temperature, top_p, top_k, seed):
    values = {
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "seed": seed,
    }
    for name in ("temperature", "top_p"):
        value = values[name]
        if value is None:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a finite number")
        if not math.isfinite(float(value)):
            raise ValueError(f"{name} must be a finite number")
    if temperature is not None and not 0 <= float(temperature) <= 100:
        raise ValueError("temperature must be between 0 and 100")
    if top_p is not None and not 0 < float(top_p) <= 1:
        raise ValueError("top_p must be greater than 0 and at most 1")
    if top_k is not None and (
        isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0
    ):
        raise ValueError("top_k must be a non-negative integer")
    if seed is not None and (
        isinstance(seed, bool)
        or not isinstance(seed, int)
        or not 0 <= seed <= 2**63 - 1
    ):
        raise ValueError("seed must be an integer between 0 and 2^63 - 1")
    return {name: value for name, value in values.items() if value is not None}


_default = Client(os.environ.get("ONETRIANGLE_URL", "http://127.0.0.1:8765"))
prefill = _default.prefill
transfer = _default.transfer
decode = _default.decode
delete = _default.delete
