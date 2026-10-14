from __future__ import annotations

from pathlib import Path
import sys
import unittest

TRANSFER_ROOT = Path(__file__).resolve().parents[1]
if str(TRANSFER_ROOT) not in sys.path:
    sys.path.insert(0, str(TRANSFER_ROOT))

from sparse_context.service import (  # noqa: E402
    SparseContextService,
    _is_loopback,
    _validate_listener_auth,
    make_handler,
)


class FakeRuntime:
    def identity(self):
        return {"runtime": "fake", "provider_managed_decoder": False}

    def complete(self, request):
        return {
            "answer": "October 31, 2031",
            "finish_reason": "stop",
            "usage": {"context_tokens": 12, "query_tokens": 4, "completion_tokens": 5},
            "onetriangle": {
                "mode": request.mode,
                "selected_positions": [0, 2],
                "selected_positions_sha256": "hash",
                "selected_token_count": 2,
                "truncated": False,
                "phase_timings_ms": {},
            },
        }


class ServiceTests(unittest.TestCase):
    def test_completion_preserves_provenance(self):
        service = SparseContextService(FakeRuntime())
        payload = {
            "context": "document",
            "messages": [{"role": "user", "content": "deadline?"}],
            "mode": "optimized",
        }
        result = service.complete(payload)
        self.assertEqual(result["choices"][0]["message"]["content"], "October 31, 2031")
        self.assertEqual(result["onetriangle"]["selected_positions"], [0, 2])

    def test_listener_policy_and_handler_configuration(self):
        self.assertTrue(_is_loopback("127.0.0.1"))
        self.assertFalse(_is_loopback("0.0.0.0"))
        with self.assertRaisesRegex(ValueError, "API_KEY"):
            _validate_listener_auth("0.0.0.0", None, False)
        _validate_listener_auth("0.0.0.0", None, True)
        _validate_listener_auth("0.0.0.0", "secret", False)
        handler = make_handler(SparseContextService(FakeRuntime()), "secret")
        self.assertTrue(callable(handler))


if __name__ == "__main__":
    unittest.main()
