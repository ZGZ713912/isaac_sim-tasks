"""Signed chassis lean, grounded CAD stance and high-speed curve regressions."""
from copy import deepcopy
import json
import math
from types import SimpleNamespace

import pytest
import torch

from helpers import fake_cfg
from wheeled_tasks.wheelbipe_port.cornering import (
    ARC_TASKS, GRAVITY, REWARD_NAMES, STAT_NAMES, CorneringObjectives,
    cornering_statistics, replace_level_terms,
)
from wheeled_tasks.wheelbipe_port.mixed_curriculum import TaskSchedule
from wheeled_tasks.wheelbipe_port.model import BUNDLE, TABLE, CollisionSupport, ResetLookup
from wheeled_tasks.wheelbipe_port.scenario_evaluation import ScenarioRecorder, scenario_grid, scenario_override
from wheeled_tasks.wheelbipe_port.training_profile import configure_profile, phase_for_update, specification


def geometry():
    spec = json.loads((BUNDLE/"model_spec.json").read_text())
    names = json.loads(TABLE.read_text())["joint_names"]
    lookup = ResetLookup(names, "cpu")
    rotations, origins = CollisionSupport(names, "cpu").body_frames(lookup.rows[140:141])
    wheel_y = []
    for side in ("L", "R"):
        wheel = side+"_link3"
        body = next(b for b in spec["bodies"] if b["name"] == wheel)
        offset = torch.tensor(body["collisions"][0]["origin"])[:3,3]
        wheel_y.append((origins[wheel][0]+rotations[wheel][0]@offset)[1])
    hip_z = torch.tensor([next(j["origin"][2][3] for j in spec["joints"] if j["name"] == side+"_joint1")
                          for side in ("L", "R")])
    lower, upper = (torch.stack([lengths[i] for lengths in lookup.lengths])-hip_z for i in (0, -1))
    return torch.stack(wheel_y), torch.full((2,), .06), torch.full((2,), .0125), lower, upper


def make_corner(spec, lanes):
    return CorneringObjectives(spec, torch.tensor(lanes), torch.full((len(lanes),), 19.),
        *geometry(), .02)


def flat_curve_commands():
    return torch.tensor([[2.7,0.,2.5/2.7], [2.7,0.,-2.5/2.7],
                         [-2.7,0.,2.5/2.7], [-2.7,0.,-2.5/2.7]])


def test_signed_lean_and_ground_height_are_consistent_with_cad_reach():
    spec = deepcopy(specification("v37_baseline"))
    spec["cornering"].pop("full_bank_m_s2", None)
    corner = make_corner(spec, [True]*4)
    command = flat_curve_commands()
    height = torch.tensor([.305, .305, .42, .23])
    for _ in range(120):
        corner.begin_interval(command, height, torch.full((4,), 2.))
    assert corner.lean.sign().tolist() == [1., -1., -1., 1.]
    delta = corner.reach[:, 0]-corner.reach[:, 1]
    assert delta.sign().tolist() == [-1., 1., 1., -1.]
    torch.testing.assert_close(corner.lean.abs(), torch.full((4,), math.atan(2.5/GRAVITY)))
    y, radius, half_width, lower, upper = corner.geometry
    assert float(y[0]-y[1]) == pytest.approx(.4373, abs=.002)
    torch.testing.assert_close(delta.abs(), torch.full((4,), .1114), atol=.001, rtol=0.)
    assert (corner.reach >= lower-1.e-6).all() and (corner.reach <= upper+1.e-6).all()
    torch.testing.assert_close(corner.height[:2], height[:2])
    assert corner.height[2] < height[2] and corner.height[3] > height[3]
    sine, cosine = corner.lean[:, None].sin(), corner.lean[:, None].cos()
    ground_error = corner.height[:, None]-y*sine-corner.reach*cosine-radius*cosine-half_width*sine.abs()
    torch.testing.assert_close(ground_error, torch.zeros_like(ground_error), atol=1.e-6, rtol=0.)


def test_roll_penalties_bilateral_support_and_reversal():
    spec = deepcopy(specification("v37_baseline"))
    spec["cornering"].pop("full_bank_m_s2", None)
    corner = make_corner(spec, [True, True, False, True])
    command = flat_curve_commands()
    command[3, 0] = 0.  # stationary spin
    age, height = torch.full((4,), 3.), torch.full((4,), .305)
    for _ in range(50):
        corner.begin_interval(command, height, age)
    assert corner.active.tolist() == [True, True, False, False]
    gravity = torch.stack((torch.zeros(4), corner.lean.sin(), -corner.lean.cos()), -1)
    reach = corner.reach.clone()
    corner.observe_pose(gravity, reach, command, height, command[:, 0], command[:, 2])
    cfg = SimpleNamespace(orientation_x_A=2., orientation_x_bias=2., orientation_x_sigma=3.,
        orientation_x_square_sigma=4., orientation_x_exp_sigma=.01)
    terms = {key:torch.full((4,), .5) for key in
             ("level_roll", "flat_orientation_x", "flat_orientation_x_v", "flat_orientation_x_exp")}
    replace_level_terms(terms, corner, gravity, command, cfg, spec["level"])
    assert terms["level_roll"].tolist() == [0., 0., .5, .5]
    assert terms["flat_orientation_x_exp"].tolist() == [1., 1., .5, .5]
    wrong_gravity = gravity.clone()
    wrong_gravity[1, 1] *= -1.
    reach[1] = reach[1].flip(0)
    corner.observe_pose(wrong_gravity, reach, command, height, command[:, 0], command[:, 2])
    replace_level_terms(terms, corner, wrong_gravity, command, cfg, spec["level"])
    assert terms["level_roll"][1] > 1. and terms["flat_orientation_x_v"][1] > .5
    for _ in range(4):
        corner.observe_support(torch.tensor([[90.,90.], [0.,180.], [0.,0.], [0.,0.]]),
                               torch.ones(4, dtype=torch.bool))
    costs = corner.reward_terms(4)
    assert costs["cornering_low_wheel_load"].tolist() == [0., 1., 0., 0.]
    assert costs["cornering_leg_reach"][1] > .8 and costs["cornering_leg_reach"][0] == 0.
    assert cornering_statistics(corner.interval_sums)["wheel_force_low_fraction"].tolist() == [0., 1., 0., 0.]
    command[:, 2] *= -1.
    corner.begin_interval(command, height, age)
    assert corner.lean[0] > 0.  # No instantaneous reversal.
    for _ in range(40):
        corner.begin_interval(command, height, age)
    assert corner.lean[0] < 0.
    command[:, 2] = 0.
    corner.begin_interval(command, height, age)
    assert corner.active[0]
    for _ in range(50):
        corner.begin_interval(command, height, age)
    assert not corner.active.any()
    corner.reset(torch.tensor([0]))
    corner.begin_interval(flat_curve_commands(), height, torch.zeros(4))
    assert not corner.active.any()


def test_high_speed_sampler_retains_low_speed_and_exposes_all_signed_pairs():
    name = "v37_baseline"
    spec = specification(name)
    cfg = fake_cfg()
    configure_profile(cfg, name)
    assert {k:cfg.rewards[k] for k in REWARD_NAMES} == spec["cornering"]["reward_weights"]
    assert cfg.rewards["step_down_body_height"] == spec["terrain_reward_weights"]["step_down_body_height"]
    baseline = deepcopy(spec)
    baseline.pop("cornering")
    baseline["arc_commands"].pop("fast")
    early = phase_for_update(2000, spec)
    slow = TaskSchedule(2048, "cpu", 809, baseline)
    fast = TaskSchedule(2048, "cpu", 809, spec)
    t = torch.zeros(2048)
    torch.testing.assert_close(fast.update_commands(t, early)[0], slow.update_commands(t, early)[0])
    fast.reset(torch.arange(2048), 20000)
    covered = set()
    for k in range(5):
        fast.update_commands(t + 5.*k, phase_for_update(20000, spec))
        command, _ = fast.update_commands(t + 5.*k + 1.5, phase_for_update(20000, spec))
        lane = fast.mask("forward") | fast.mask("reverse") | fast.mask("dash")
        vx, yaw = command[lane, 0], command[lane, 2]
        assert ((vx*yaw).abs() <= 2.5+1.e-6).all()
        assert (vx.abs() <= 2.7+1.e-6).all()
        assert (vx.abs() < .2).any() and ((vx.abs() > 2.16) & (yaw == 0.)).any()
        strong = (vx.abs() > 2.16) & ((vx*yaw).abs() >= 1.75)
        covered.update(zip(vx[strong].sign().tolist(), yaw[strong].sign().tolist()))
    assert covered == {(1.,1.), (1.,-1.), (-1.,1.), (-1.,-1.)}


def test_arc_evaluation_turns_in_and_requires_motion_not_just_balance():
    spec = specification("v37_baseline")
    cells = scenario_grid("arc", tasks=spec["tasks"])
    assert len(cells) == 16
    cell = next(c for c in cells if c["command"][0] == -2.7 and c["height"] == .305)
    patch, count = scenario_override(spec, cell, 16)
    spec.update(patch)
    schedule = TaskSchedule(count, "cpu", 809, spec)
    lane = schedule.mask("reverse")
    phase = phase_for_update(20000, spec)
    for time, wanted in ((1.9, 0.), (2.1, cell["command"][2]), (8.1, 0.)):
        command, _ = schedule.update_commands(torch.full((count,), time), phase)
        torch.testing.assert_close(command[lane, 0], torch.full((16,), -2.7))
        torch.testing.assert_close(command[lane, 2], torch.full((16,), wanted))
    assert task_scope_ok(schedule)

    values = dict.fromkeys(STAT_NAMES, 0.)
    values.update(policy_samples=50., physics_samples=200.,
                  reach_delta_m=5., reach_target_delta_m=5., reach_error_m=.2)
    row = dict(terminated=False, base_contact=0., completed_window=True, samples=50.,
               max_roll_deg=14., max_pitch_deg=2.)
    cell = patch["evaluation"]["cell"]
    def passes():
        row["cornering_sums"] = list(values.values())
        return ScenarioRecorder.passed_episode(cell, row)
    assert passes()  # Intentional inward lean does not use the level-stance 5 deg gate.
    values["vx_error_m_s"] = 50.*.4
    assert not passes()
    values.update(vx_error_m_s=0., yaw_error_rad_s=50.*.4)
    assert not passes()
    values.update(yaw_error_rad_s=0., reach_delta_m=-5.)
    assert not passes()


def task_scope_ok(schedule):
    turning = torch.stack([schedule.mask(task) for task in ARC_TASKS]).any(0)
    special = schedule.mask("step_down") | schedule.mask("slope") | schedule.mask("jump")
    return special.any() and not (turning & special).any()
