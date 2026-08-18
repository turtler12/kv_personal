from pathlib import Path


CAMPAIGN = (
    Path(__file__).resolve().parents[2]
    / "kv-transfer"
    / "run_llama31_minitron_campaign.sh"
)


def test_final_evaluates_packaged_selected_checkpoint_without_retraining() -> None:
    script = CAMPAIGN.read_text()
    run_final = script.split("run_final() {", 1)[1].split("\n}\n", 1)[0]

    assert "checkpoint_with_residual_scale" in run_final
    assert 'packaged="$out/selected-checkpoint.pt"' in run_final
    assert '--checkpoint "$packaged"' in run_final
    # Resume is enabled by default. Loading the selected step-N checkpoint with
    # --steps N makes the optimization range empty before held-out evaluation.
    assert "--no-resume" not in run_final
