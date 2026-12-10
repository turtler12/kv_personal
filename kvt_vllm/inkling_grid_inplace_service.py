"""Keep compact Small state resident across the mapper and the original native suffix."""

import json
from pathlib import Path

from kvt_vllm import inkling_fixed_tail_fast as fast
from kvt_vllm import inkling_pilot as pilot
from kvt_vllm.inkling_grid_reference_service import Service as ReferenceService
from kvt_vllm.inkling_transfer import artifact_name, digest, file_digest


class Service(ReferenceService):
    scope = "single-request-compact-global-patch-v1"

    def configure_settings(self, settings, role):
        super().configure_settings(settings, role)
        if role == "small":
            settings["scheduler_cls"] = "kvt_vllm.inkling_grid_inplace_connector.InplaceScheduler"
            settings["kv_transfer_config"].update(
                kv_connector="InplaceConnector", kv_connector_module_path="kvt_vllm.inkling_grid_inplace_connector"
            )

    def implementation_digest(self):
        return digest(
            [
                super().implementation_digest(),
                *[
                    file_digest(Path(__file__).with_name(n))
                    for n in (
                        "inkling_grid_inplace_service.py",
                        "inkling_grid_inplace.py",
                        "inkling_grid_inplace_connector.py",
                    )
                ],
            ]
        )

    def request(self, route, body, emit):
        if route != "/generate" or not body.get("inplace"):
            return super().request(route, body, emit)
        assert self.role == "small" and self.metadata["deployment_sha256"] == body["deployment_sha256"]
        ids = body["input_ids"]
        p = body["inplace"]
        nonce = artifact_name({"inkling_artifact": body["nonce"]})
        assert p["nonce"] == nonce and p["math"] in ("cpu", "gpu", "identity")
        assert 0 < p["head"] < p["prefix"] < len(ids) < self.maximum and p["prefix_sha256"] == digest(
            ids[: p["prefix"]]
        )
        folder = self.root / nonce
        assert folder.is_dir() and not list(folder.glob("rank-*.json"))
        out = pilot.native_generate(
            self.llm, ids, dict(temperature=0, seed=42, max_tokens=1), transfer=dict(inkling_action="inplace", **p)
        )
        tokens = list(out.outputs[0].token_ids)
        assert out.finished and len(tokens) == 1
        emit(dict(event="token", nonce=nonce, token_ids=tokens))
        ranks = [json.loads((folder / f"rank-{r}.json").read_text()) for r in range(8)]
        assert [s["rank"] for s in ranks] == list(range(8)) and len({r["request_id"] for r in ranks}) == 1
        assert all(r["nonce"] == nonce and r["prefix"] == p["prefix"] and r["math"] == p["math"] for r in ranks)
        return dict(
            role="small",
            nonce=nonce,
            ranks=ranks,
            first_token=tokens,
            actual_input_ids_sha256=digest(ids),
            physical_prompt_tokens=len(ids),
            prefix_sha256=p["prefix_sha256"],
            suffix_tokens=len(ids) - p["prefix"],
            full_request_native_forward=True,
        )


if __name__ == "__main__":
    fast.main(service=Service)
