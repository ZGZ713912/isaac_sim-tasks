"""CPU contracts for chassis-first ascent and actor-only initialization."""
import math

import pytest
import torch

from wheeled_algo.learning_transfer import initialize_actor
from wheeled_algo.trainctl_shared.training_control import file_pin
from wheeled_tasks.wheelbipe_port.mixed_curriculum import OVER, TaskSchedule, reward_names
from wheeled_tasks.wheelbipe_port.motion import observation_contract
from wheeled_tasks.wheelbipe_port.scenario_evaluation import scenario_grid, scenario_override
from wheeled_tasks.wheelbipe_port.step_up import StepUpObserver, StepUpPhysics
from wheeled_tasks.wheelbipe_port.training_profile import STEP_UP_PROFILE, specification


def test_v15_is_an_opt_in_course_with_v12_io_and_no_step_command():
    base = specification("foundation-jump-v12")
    spec = specification(STEP_UP_PROFILE, 360)
    assert observation_contract(spec) == observation_contract(base)
    assert spec["control"] == base["control"]
    schedule = TaskSchedule(104, "cpu", 17, spec)
    lane = schedule.mask("platform")
    ages = torch.full((104,), 3.)
    cmd, height = schedule.update_commands(ages, spec["phases"][-1])
    assert cmd[lane, 0].min() >= .65 and cmd[lane, 0].max() <= .95
    assert (cmd[lane, 1:] == 0.).all()
    assert torch.allclose(height[lane], torch.full_like(height[lane], .305))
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
        self.schedule.update_commands(torch.zeros(104), spec["phases"][-1])
        self.dt = .0025
        self.time = 0.
        self.observer = StepUpObserver(self.schedule, self.dt, torch.full((104,), 20.))
        self.edge = spec["platform"]["near_edge_x_m"]
        self.rise = float(self.schedule.rise[self.lane])

    @property
    def stage(self):
        return int(self.observer.stage[self.lane])

    def observe(self, *, depth=.06, gap=.018, wheel_x=-.08, bottom=0., rel_x=-.14,
                knee=1.06, hip=0., fz=100., fx=0., base=(0., 0., 0.), standing=False, ticks=1):
        size = self.schedule.height.numel()
        def rows(values):
            return torch.tensor(values, dtype=torch.float32).expand(size, -1)
        self.observer.begin_interval()
        belly = self.rise+gap
        sample = StepUpPhysics(
            chassis=rows([self.edge+depth, 0., self.rise+.305 if standing else belly+.181]),
            belly_z=torch.full((size,), belly),
            wheel_xy=rows([self.edge+wheel_x, 0.])[:, None, :].expand(-1,2,-1),
            wheel_bottom=rows([bottom,bottom]), wheel_extent_x=rows([.06,.06]),
            wheel_body_x=rows([rel_x,rel_x]),
            wheel_force=rows([fx,0.,fz])[:,None,:].expand(-1,2,-1), base_force=rows(base),
            other_force=torch.zeros(size), knee=rows([knee,knee]), hip=rows([hip,hip]),
            velocity=torch.column_stack((self.schedule.commands[:,0],torch.zeros((size,2)))),
            gravity=rows([0.,0.,-1.]))
        for _ in range(ticks):
            self.time += self.dt
            self.observer.observe(torch.full((size,), self.time), sample)
        return {name: float(term[self.lane]*.02) for name,term in self.observer.reward_terms(.02).items()}


def test_positive_body_depth_increments_and_early_lift_is_diagnostic():
    t = Trial()
    reward_early = t.observe(depth=-.1, wheel_x=-.3, bottom=.10, fz=0., rel_x=-.23)
    assert t.stage == 0 and t.observer.early_lift[t.lane]
    assert all(value == 0. for value in reward_early.values())
    first = t.observe(depth=.03)["platform_progress"]
    delta = t.observe(depth=.15)["platform_progress"]
    assert delta > first > 0. and t.stage == 1
    expected = .95*(1.-math.exp(-.15/.12))
    assert first+delta == pytest.approx(expected, abs=1e-6)
    assert t.observe(depth=.12)["platform_progress"] == 0.
    assert t.observe(depth=.15)["platform_progress"] == 0.
    assert t.observer.body_push_depth_m[t.lane] == pytest.approx(.15)
    t.observe(depth=.16,wheel_x=-.09,bottom=t.rise+.12,fz=0.,rel_x=-.22)
    assert t.stage == 2
    t.observe(depth=.25)
    assert t.observer.body_push_depth_m[t.lane] == pytest.approx(.15)


def test_rim_gate_and_knee_then_hip_sequence_cannot_be_skipped():
    t = Trial()
    t.observe(depth=.12, wheel_x=-.20)
    assert t.stage == 0
    t.observe(wheel_x=-.08, fz=0., bottom=.08)
    assert t.stage == 0
    t.observe()
    assert t.stage == 1
    airborne = dict(wheel_x=-.09,bottom=t.rise+.12,fz=0.,rel_x=-.22)
    t.observe(**airborne, knee=.50, hip=.7)
    assert t.stage == 2
    # The already folded knee and turned hip are the new baselines, so only
    # observed motions after each milestone can count.
    t.observe(**airborne,knee=.50,hip=.7)
    assert t.stage == 2
    t.observe(**airborne,knee=.18,hip=.7)
    assert t.stage == 3
    t.observe(**dict(airborne, rel_x=0.), knee=.18, hip=1.16)
    assert t.stage == 3  # Fore-aft alignment above the chassis is insufficient.
    upper = dict(depth=.38,wheel_x=.36,bottom=t.rise,rel_x=-.02,standing=True)
    t.observe(**upper,knee=.18,hip=.7,ticks=130)
    assert t.stage == 3
    t.observe(**upper,knee=.18,hip=1.16)
    assert t.stage == 4
    t.observe(**upper,knee=1.06,hip=1.16,ticks=121)
    assert t.stage == 5 and bool(t.observer.success[t.lane])
    done = torch.zeros_like(t.observer.finished)
    done[t.lane] = True
    t.observer.finish(done, done)
    assert not t.observer.success[t.lane]


def test_base_support_on_upper_surface_and_impacts_are_distinct():
    t = Trial()
    t.observe(base=(0.,0.,120.))
    assert t.stage == 1 and not t.observer.struck[t.lane]
    t = Trial()
    t.observe(base=(-80.,0.,5.))
    assert t.stage == 0 and t.observer.struck[t.lane]


def test_retreat_from_riser_does_not_authorize_lifting_at_a_distance():
    t = Trial()
    t.observe()
    t.observe(depth=.06,wheel_x=-.23,ticks=60)
    raised = dict(wheel_x=-.26,bottom=t.rise+.12,fz=0.,rel_x=-.28)
    assert t.observe(**raised)["platform_progress"] == 0.
    assert t.stage == 1 and t.observer.early_lift[t.lane]
    t.observe()
    t.observe(**raised)
    assert t.stage == 2


def test_step_up_read_only_cells_fix_geometry_and_speed():
    spec = specification(STEP_UP_PROFILE)
    cells = scenario_grid("step_up", tasks=spec["tasks"])
    assert len(cells) == 14
    patch, count = scenario_override(spec, cells[-1], 16)
    assert count == 16+len(spec["tasks"])-1
    assert patch["platform"]["lane_heights_m"] == [.27]
    assert patch["platform"]["speed_range_m_s"] == [.95,.95]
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
