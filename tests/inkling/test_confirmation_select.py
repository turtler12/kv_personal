import json
import sys

import pytest

from scripts import inkling_confirmation_select as selector
from scripts.inkling_quality import digest


@pytest.mark.parametrize("panel_passes", [True, False])
def test_selector_uses_frozen_priority_and_only_writes_one_verified_request(tmp_path, monkeypatch, panel_passes):
    root = tmp_path / "release"
    root.mkdir()
    policy = dict(
        priority=["matched_development_panel", 65536, 131072, 262144],
        development_receipt_sha256="dev",
        long_context_plan_sha256="plan",
        long_context_route_sha256="route",
    )
    (root / "selection-policy.json").write_text(json.dumps(policy))
    monkeypatch.setattr(selector, "POLICY_SHA", selector.sha(root / "selection-policy.json"))
    (root / "runtime-config.json").write_text("{}")
    bindings = dict(runtime_config_sha256=digest({}), development_directory="publicdev")
    for name in ["panel_timing_directory", "standalone_directory", "long_timing_directory", "long_quality_directory"]:
        p = tmp_path / name
        p.mkdir()
        (p / "verified.json").write_text("{}")
        bindings[name] = str(p)
    path = tmp_path / "bindings.json"
    path.write_text(json.dumps(bindings))
    monkeypatch.setattr(selector, "GLOBAL_RELEASE", tmp_path / "global-intent.json")
    monkeypatch.setattr(selector, "publish_file", lambda *_: None)
    requests = []

    def qualify(request, config):
        requests.append(request)
        if not panel_passes and request["timing_claim_scope"] == "frozen_development_panel":
            raise ValueError("slow panel")
        return dict(freeze_sha256="qualified", request=request)

    monkeypatch.setattr(selector, "qualify", qualify)
    monkeypatch.setattr(sys, "argv", ["select", "--root", str(root), "--bindings", str(path)])
    selector.main()
    actual = json.loads((root / "release-request.json").read_text())
    assert actual["timing_claim_scope"] == (
        "frozen_development_panel" if panel_passes else "frozen_question_bearing_length"
    )
    assert len(requests) == (1 if panel_passes else 2)
    if not panel_passes:
        assert actual["timing_window"] == 65536
    assert not selector.GLOBAL_RELEASE.exists()
