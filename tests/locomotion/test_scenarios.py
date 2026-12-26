"""Check the scenario patch exactly as it will be merged by the native evaluator."""

import pytest

from wheelleg.config import deep_merge, specification
from wheelleg.curriculum.mixed import quota_counts
from wheelleg.eval.scenarios import scenario_grid, scenario_override


@pytest.mark.parametrize("profile", ["v35", "v36", "v37"])
def test_mainline_scenario_grids(profile):
    spec = specification(profile)
    for suite in (
        "motion",
        "bump",
        "step_down",
        "low_standup",
        "jump_retention",
        "arc",
        "flat_jump",
        "height_jump",
        "fast_jump",
        "retention",
        "regression",
    ):
        grid = scenario_grid(
            suite,
            update=spec["total_updates"],
            tasks=spec["tasks"],
            step_down_cfg=spec["step_down"],
            bump_mastery="mastery" in spec["bump"],
            high_apex=spec["high_jump"]["apex_m"][1] if "high_jump" in spec else None,
        )
        assert grid, suite
        for cell in grid:
            patch, count = scenario_override(spec, cell, 128)
            course = deep_merge(spec, patch)
            assert quota_counts(count, course)[cell["task"]] == 128
            if cell["task"] == "step_down":
                down = course["step_down"]
                assert down["speed_min_m_s"] == down["speed_max_final_m_s"] == cell["speed"]
                assert down.get("low_speed_fraction") is None
    assert spec["step_down"]["low_speed_fraction"] > 0
