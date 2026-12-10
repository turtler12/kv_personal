import pytest

from scripts.inkling_grid_inplace_timing import candidate_recipe, projection_kind


def test_provenance_distinguishes_donor_projection_and_receiver_math():
    recipes = {candidate_recipe("same-weights", "mini6", math, projection, "same-code")
               for math in ("cpu", "gpu") for projection in ("gpu", "cpu-streamed")}
    assert len(recipes) == 4
    assert candidate_recipe("same-weights", "distilled", "cpu", "gpu", "same-code") not in recipes
    assert candidate_recipe("new-weights", "mini6", "cpu", "cpu-streamed", "same-code") not in recipes
    assert candidate_recipe("same-weights", "mini6", "cpu", "cpu-streamed", "new-code") not in recipes


def test_cpu_streamed_requires_true_mini_and_distilled_label_is_explicit():
    assert projection_kind("distilled", "gpu") == "distilled-vocabulary"
    assert projection_kind("mini6", "cpu-streamed") == "cpu-streamed"
    with pytest.raises(ValueError, match="actual Mini"):
        projection_kind("distilled", "cpu-streamed")
