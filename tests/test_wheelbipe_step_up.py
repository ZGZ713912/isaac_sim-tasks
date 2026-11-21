"""CPU contracts for chassis-first ascent and actor-only initialization."""
import math

import pytest
import torch

from wheeled_algo.learning_transfer import initialize_actor
from wheeled_algo.trainctl_shared.training_control import file_pin
from wheeled_tasks.wheelbipe_port.mixed_curriculum import OVER, TaskSchedule, reward_names
from wheeled_tasks.wheelbipe_port.motion import observation_contract
from wheeled_tasks.wheelbipe_port.scenario_evaluation import scenario_grid, scenario_override
from wheeled_tasks.wheelbipe_port.step_up import (
    APPROACH, FOLD, LIFT, PREPARE, RETURN_HIP, SETTLE, StepUpObserver, StepUpPhysics,
)
from wheeled_tasks.wheelbipe_port.training_profile import STEP_UP_PROFILE, specification


def test_v15_is_an_opt_in_course_with_v12_io_and_no_step_command():
    base = specification("foundation-jump-v12")
    spec = specification(STEP_UP_PROFILE, 360)
    assert observation_contract(spec) == observation_contract(base)
    assert spec["control"] == base["control"]
    schedule = TaskSchedule(104, "cpu", 17, spec)
    lane = schedule.mask("platform")
    ages = torch.full((104,), 3.)
    phase = spec["phases"][-1]
    cmd, height = schedule.update_commands(torch.zeros_like(ages), phase)
    assert (cmd[lane, :] == 0.).all()
    assert torch.allclose(height[lane], torch.full_like(height[lane], .42))
    cmd, height = schedule.update_commands(torch.full_like(ages, 1.40), phase)
    assert torch.allclose(cmd[lane, 0], .5*schedule.platform_speed[lane])
    cmd, height = schedule.update_commands(ages, phase)
    assert cmd[lane, 0].min() >= .65 and cmd[lane, 0].max() <= .95
    assert (cmd[lane, 1:] == 0.).all()
    assert torch.allclose(height[lane], torch.full_like(height[lane], .42))
    aux = torch.zeros(104, 7)
    assert not schedule.reference(ages)["requested"][lane].any()
    assert torch.equal(schedule.context(aux, ages)[lane], aux[lane])
    first = lane & (schedule.mode == OVER)
    assert schedule.rise[first].unique().tolist() == pytest.approx([.15])
    schedule.reset(torch.arange(104), 360)
    assert (schedule.mode[lane] == OVER).all()
    assert schedule.rise[lane].unique().tolist() == pytest.approx([.15,.17,.19,.21,.23,.25,.27])
    assert "platform_progress" in reward_names(spec)
    assert "platform_progress" not in reward_names(base)


class Trial:
    def __init__(self):
        spec = specification(STEP_UP_PROFILE)
        self.schedule = TaskSchedule(104, "cpu", 17, spec)
        self.lane = int((self.schedule.mask("platform") & (self.schedule.mode == OVER)).nonzero()[0])
        self.schedule.update_commands(torch.full((104,),2.), spec["phases"][-1])
        self.dt = .0025
        self.time = 0.
        self.observer = StepUpObserver(self.schedule, self.dt, torch.full((104,), 20.))
        self.edge = spec["platform"]["near_edge_x_m"]
        self.start = float(self.schedule.start_x[self.lane])-self.edge
        self.rise = float(self.schedule.rise[self.lane])

    @property
    def stage(self):
        return int(self.observer.stage[self.lane])

    def observe(self, *, depth=.06, gap=.018, wheel_x=-.08, bottom=0., rel_x=-.14,
                knee=1.06, hip=0., fz=100., fx=0., base=(0., 0., 0.), leg=(0., 0., 0.),
                root_z=None, vx=None, standing=False, ticks=1):
        size = self.schedule.height.numel()
        def rows(values):
            return torch.tensor(values, dtype=torch.float32).expand(size, -1)
        self.observer.begin_interval()
        if root_z is None:
            root_z = self.rise+(.42 if standing else gap+.181)
        velocity = self.schedule.commands[:, 0] if vx is None else torch.full((size,), vx)
        sample = StepUpPhysics(
            chassis=rows([self.edge+depth, 0., root_z]),
            belly_z=torch.full((size,), root_z-.181),
            wheel_xy=rows([self.edge+wheel_x, 0.])[:, None, :].expand(-1,2,-1),
            wheel_bottom=rows([bottom,bottom]), wheel_extent_x=rows([.06,.06]),
            wheel_body_x=rows([rel_x,rel_x]),
            wheel_force=rows([fx,0.,fz])[:,None,:].expand(-1,2,-1), base_force=rows(base),
            leg_force=rows(leg)[:, None, :], knee=rows([knee,knee]), hip=rows([hip,hip]),
            velocity=torch.column_stack((velocity,torch.zeros((size,2)))),
            gravity=rows([0.,0.,-1.]))
        for _ in range(ticks):
            self.time += self.dt
            self.observer.observe(torch.full((size,), self.time), sample)
        return {name: float(term[self.lane]*.02) for name,term in self.observer.reward_terms(.02).items()}

    def prepare(self, **settings):
        stance = dict(depth=self.start, wheel_x=self.start+.02, root_z=.42, vx=0., ticks=48)
        return self.observe(**(stance | settings))


def test_high_stance_requires_quiet_bilateral_support_before_approach():
    t = Trial()
    assert t.observe(root_z=.43)["platform_progress"] == 0.
    assert t.stage == PREPARE
    partial = t.prepare(root_z=.38)["platform_progress"]
    assert 0. < partial < .65 and t.stage == PREPARE
    assert t.prepare(vx=.32)["platform_progress"] == 0.
    assert t.prepare(fz=0.)["platform_progress"] == 0.
    assert t.prepare(ticks=24)["platform_progress"] > 0.
    t.prepare(fz=0.,ticks=1)
    t.prepare(ticks=47)
    assert t.stage == PREPARE
    assert t.prepare(ticks=1)["platform_events"] == pytest.approx(.30)
    assert t.stage == APPROACH
    advancing = dict(depth=-.36, wheel_x=-.36, root_z=.42)
    assert t.observe(**advancing)["platform_progress"] > 0.
    assert t.observe(**advancing)["platform_progress"] == 0.
    assert t.observer.body_push_depth_m[t.lane] == 0.


def test_positive_body_depth_increments_and_early_lift_is_diagnostic():
    t = Trial()
    reward_early = t.observe(depth=-.1, wheel_x=-.3, bottom=.10, fz=0., rel_x=-.23)
    assert t.stage == PREPARE and t.observer.early_lift[t.lane]
    assert all(value == 0. for value in reward_early.values())
    t.prepare()
    t.observe(depth=-.02, wheel_x=-.2, root_z=.42)
    first = t.observe(depth=.03)["platform_progress"]
    delta = t.observe(depth=.15, wheel_x=-.064, fx=-10.)["platform_progress"]
    assert delta > first > 0. and t.stage == LIFT
    expected = .95*(1.-math.exp(-.15/.12))
    assert first+delta == pytest.approx(expected, abs=1e-6)
    assert t.observe(depth=.12)["platform_progress"] == 0.
    assert t.observe(depth=.15)["platform_progress"] == 0.
    assert t.observer.body_push_depth_m[t.lane] == pytest.approx(.15)
    t.observe(depth=.16,wheel_x=-.09,bottom=t.rise+.12,fz=0.,rel_x=-.22)
    assert t.stage == FOLD
    t.observe(depth=.25)
    assert t.observer.body_push_depth_m[t.lane] == pytest.approx(.15)


def test_rim_gate_and_knee_then_hip_sequence_cannot_be_skipped():
    t = Trial()
    t.prepare()
    t.observe(depth=.12, wheel_x=-.20)
    assert t.stage == APPROACH
    t.observe(wheel_x=-.08, fz=0., bottom=.08)
    assert t.stage == APPROACH
    t.observe()
    assert t.stage == LIFT
    airborne = dict(wheel_x=-.09,bottom=t.rise+.12,fz=0.,rel_x=-.22)
    t.observe(**airborne)
    assert t.stage == LIFT and not t.observer.riser_touched[t.lane]
    t.observe(wheel_x=-.064, fx=-10.)
    t.observe(**airborne, knee=.50, hip=.7)
    assert t.stage == FOLD
    # The already folded knee and turned hip are the new baselines, so only
    # observed motions after each milestone can count.
    t.observe(**airborne,knee=.50,hip=.7)
    assert t.stage == FOLD
    t.observe(**airborne,knee=.18,hip=.7)
    assert t.stage == RETURN_HIP
    t.observe(**dict(airborne, rel_x=0.), knee=.18, hip=1.16)
    assert t.stage == RETURN_HIP  # Fore-aft alignment above the chassis is insufficient.
    upper = dict(depth=.38,wheel_x=.36,bottom=t.rise,rel_x=-.02,standing=True)
    t.observe(**upper,knee=.18,hip=.7,ticks=130)
    assert t.stage == RETURN_HIP
    t.observe(**upper,knee=.18,hip=1.16)
    assert t.stage == SETTLE
    t.observe(**upper,knee=1.06,hip=1.16,base=(0.,0.,120.),ticks=121)
    assert t.stage == SETTLE
    t.observe(**upper,knee=1.06,hip=1.16,ticks=121)
    assert bool(t.observer.success[t.lane])
    t.observe(**upper,knee=1.06,hip=1.16,leg=(0.,0.,120.))
    done = torch.zeros_like(t.observer.finished)
    done[t.lane] = True
    t.observer.finish(done, torch.zeros_like(done))
    assert not t.observer.success[t.lane]


def test_belly_and_leg_support_work_before_the_chassis_reaches_the_upper_deck():
    t = Trial()
    t.prepare()
    t.observe(depth=-.05, fz=0., base=(0.,0.,120.), wheel_x=-.062, fx=-80.)
    assert t.stage == APPROACH and t.observer.base_touch[t.lane] and t.observer.struck[t.lane]
    result = t.observe(fz=0., leg=(0.,0.,120.))
    assert t.stage == LIFT and t.observer.leg_touch[t.lane]
    assert t.observer.body_push_depth_m[t.lane] == pytest.approx(.06)
    assert result["platform_events"] == pytest.approx(.25)
    assert t.observe(depth=.14, fz=0., leg=(-120.,0.,15.))["platform_progress"] == 0.


def test_retreat_from_riser_does_not_authorize_lifting_at_a_distance():
    t = Trial()
    t.prepare()
    t.observe(wheel_x=-.064,fx=-10.)
    t.observe(depth=.06,wheel_x=-.23,ticks=60)
    raised = dict(wheel_x=-.26,bottom=t.rise+.12,fz=0.,rel_x=-.28)
    assert t.observe(**raised)["platform_progress"] == 0.
    assert t.stage == LIFT and t.observer.early_lift[t.lane]
    t.observe()
    t.observe(**raised)
    assert t.stage == FOLD


def test_wheel_swing_uses_the_last_supported_pose_after_sending_body():
    t = Trial()
    t.prepare()
    t.observe(rel_x=-.14)
    t.observe(depth=.16, rel_x=-.24, wheel_x=-.064, fx=-10.)
    lift = dict(depth=.16, bottom=t.rise+.12, fz=0.)
    assert t.observe(**lift, rel_x=-.25)["platform_progress"] < .15
    assert t.stage == LIFT
    t.observe(**lift, rel_x=-.30)
    assert t.stage == FOLD


def test_contact_or_tilt_done_is_masked_only_for_active_ascent_lanes():
    t = Trial()
    mask = t.observer.lanes()
    candidate = torch.ones_like(mask)
    assert torch.equal(t.observer.mask_physical_termination(candidate), ~mask)
    assert torch.equal(t.observer.events["physical_done_candidate"], mask)
    t.observer.begin_interval()
    t.observer.mask_physical_termination(candidate)
    assert not t.observer.events["physical_done_candidate"].any()
    # The caller still delivers any immediate numerical early termination.
    terminated = torch.zeros_like(mask)
    terminated[t.lane] = True
    t.observer.finish(terminated, terminated)
    assert t.observer.events["early_termination"][t.lane]


def test_step_up_read_only_cells_fix_geometry_and_speed():
    spec = specification(STEP_UP_PROFILE)
    cells = scenario_grid("step_up", tasks=spec["tasks"])
    assert len(cells) == 14
    patch, count = scenario_override(spec, cells[-1], 16)
    assert count == 16+len(spec["tasks"])-1
    assert patch["platform"]["lane_heights_m"] == [.27]
    assert patch["platform"]["speed_range_m_s"] == [.95,.95]
    assert patch["evaluation"]["cell"]["height"] == .42
    assert patch["evaluation"]["duration_s"] == spec["platform"]["episode_seconds"]


def test_actor_only_initialization_keeps_the_critic_and_rejects_extra_state(tmp_path):
    from torch import nn

    elu = nn.ELU()
    actor = nn.Sequential(nn.Linear(175,256),elu,nn.Linear(256,128),elu,nn.Linear(128,64),elu,nn.Linear(64,6))
    policy = nn.Module()
    policy.actor = actor
    policy.critic = nn.Linear(78,1)
    critic = policy.critic.weight.detach().clone()
    state = {"actor."+key: torch.full_like(value,.125) for key,value in actor.state_dict().items()}
    path = tmp_path/"actor.pt"
    torch.save(state,path)
    pin = file_pin(path)
    proof = initialize_actor(pin,policy)
    assert proof["identical"] and len(proof["loaded_actor_tensors"]) == 8
    assert torch.equal(policy.critic.weight, critic)
    torch.save({**state, "critic.weight": critic},path)
    with pytest.raises(ValueError, match="artifact changed"):
        initialize_actor(pin,policy)
    with pytest.raises(ValueError, match="actor-only"):
        initialize_actor(file_pin(path),policy)
