"""CPU contracts for chassis-first ascent and actor-only initialization."""
import json
import math

import pytest
import torch

from wheeled_algo.learning_transfer import initialize_actor
from wheeled_algo.trainctl_shared.training_control import file_pin
from wheeled_tasks.wheelbipe_port.mixed_curriculum import OVER, TaskSchedule, quota_counts, reward_names
from wheeled_tasks.wheelbipe_port.motion import motion_terms, observation_contract
from wheeled_tasks.wheelbipe_port.scenario_evaluation import scenario_grid, scenario_override
from wheeled_tasks.wheelbipe_port.step_up import (
    FULL_ASCENT, GROUND_RECOVERY, HIP_RECOVERY, KNEE_RECOVERY, PROGRESS_TERMS, StepUpObserver, StepUpPhysics,
    ground_recovery_wheel_friction, recovery_reset_pose, virtual_leg_pose,
)
from wheeled_tasks.wheelbipe_port.training_profile import STEP_UP_PROFILE, profile_sha256, specification


def test_v15_is_an_opt_in_course_with_v12_io_and_no_step_command():
    base = specification("foundation-jump-v12")
    spec = specification(STEP_UP_PROFILE, 360)
    assert observation_contract(spec) == observation_contract(base)
    assert spec["control"] == base["control"]
    schedule = TaskSchedule(104, "cpu", 17, spec)
    lane = schedule.mask("platform")
    assert (schedule.step_up_practice[lane] == FULL_ASCENT).all()
    assert not (schedule.mode[lane] == OVER).any()
    schedule.reset(torch.arange(104), 360)
    full = lane & (schedule.step_up_practice == FULL_ASCENT)
    ground = schedule.step_up_practice == GROUND_RECOVERY
    recovery = lane & ~full & ~ground
    assert full.any() and recovery.any()
    ages = torch.full((104,), 3.)
    phase = spec["phases"][-1]
    cmd, height = schedule.update_commands(torch.zeros_like(ages), phase)
    assert (cmd[full, :] == 0.).all()
    assert (cmd[ground, :] == 0.).all()
    assert torch.equal(cmd[recovery, 0], schedule.platform_speed[recovery])
    assert (cmd[lane, 1:] == 0.).all()
    assert torch.allclose(height[lane & ~ground], torch.full_like(height[lane & ~ground], .42))
    assert torch.allclose(height[ground], torch.full_like(height[ground], .305))
    cmd, height = schedule.update_commands(torch.full_like(ages, 1.40), phase)
    assert torch.allclose(cmd[full, 0], .5*schedule.platform_speed[full])
    assert torch.equal(cmd[recovery, 0], schedule.platform_speed[recovery])
    cmd, height = schedule.update_commands(ages, phase)
    assert cmd[lane & ~ground, 0].min() >= .65 and cmd[lane & ~ground, 0].max() <= .95
    assert (cmd[ground] == 0.).all()
    assert (cmd[lane, 1:] == 0.).all()
    aux = torch.zeros(104, 7)
    assert not schedule.reference(ages)["requested"][lane].any()
    assert torch.equal(schedule.context(aux, ages)[lane], aux[lane])
    assert (schedule.mode[lane] == OVER).all()
    assert schedule.rise[lane].unique().tolist() == pytest.approx([.15,.17,.19,.21,.23,.25,.27])
    assert "platform_progress" in reward_names(spec)
    assert "platform_progress" not in reward_names(base)
    assert "platform_ground_fold_tracking" in reward_names(spec)
    assert "platform_ground_fold_tracking" not in reward_names(base)


def test_floor_recovery_precedes_deck_practice_and_transfers_to_full_episodes():
    spec = specification(STEP_UP_PROFILE,128,step_up_fraction=.8)
    schedule = TaskSchedule(256,"cpu",17,spec)
    platform = spec["platform"]
    schedule.reset(torch.arange(256), platform["recovery_practice"]["enable_update"])
    ground = schedule.step_up_practice == GROUND_RECOVERY
    assert ground.any() and (schedule.mode[ground] == OVER).all()
    assert (schedule.start_x[ground] < 0.).all()
    assert set(schedule.step_up_practice.unique().tolist()) == {FULL_ASCENT, GROUND_RECOVERY}
    initial_count = int(ground.sum())
    schedule.reset(torch.arange(256), platform["unlock"]["start_update"])
    full = schedule.mask("platform") & (schedule.mode == OVER) & (schedule.step_up_practice == FULL_ASCENT)
    assert schedule.rise[full].unique().tolist() == pytest.approx([.15,.17,.19])
    schedule.reset(torch.arange(256),128)
    practice = schedule.step_up_practice >= KNEE_RECOVERY
    deck = practice & (schedule.step_up_practice != GROUND_RECOVERY)
    assert set(schedule.step_up_practice[deck].tolist()) == {KNEE_RECOVERY, HIP_RECOVERY}
    assert (schedule.start_x[deck] > platform["near_edge_x_m"]).all()
    assert schedule.rise[deck].unique().tolist() == pytest.approx([.15,.17,.19,.21,.23,.25,.27])
    assert 0 < int((schedule.step_up_practice != FULL_ASCENT).sum()) < initial_count
    full = schedule.mask("platform") & ~practice
    distance = platform["near_edge_x_m"]-schedule.start_x[full]
    assert (distance <= platform["near_start_distance_m"][1]).any()
    assert (distance >= platform["start_distance_m"][0]).any()
    hip = schedule.step_up_practice == HIP_RECOVERY
    lo, hi = platform["recovery_practice"]["hip_chassis_past_edge_m"]
    hip_depth = schedule.start_x[hip]-platform["near_edge_x_m"]
    assert ((hip_depth >= lo-1.e-6) & (hip_depth <= hi+1.e-6)).all()


def test_recovery_start_poses_use_the_closed_chain_geometry_and_clear_the_deck():
    from wheeled_tasks.wheelbipe_port.model import BUNDLE, TABLE, CollisionSupport, ResetLookup

    names = json.loads(TABLE.read_text())["joint_names"]
    plant = json.loads((BUNDLE/"model_spec.json").read_text())
    lookup = ResetLookup(names,"cpu")
    geometry = CollisionSupport(names,"cpu")
    hip_z = torch.tensor([next(j["origin"][2][3] for j in plant["joints"] if j["name"] == name)
                          for name in ("L_joint1","R_joint1")])
    platform = specification(STEP_UP_PROFILE)["platform"]
    practice = platform["recovery_practice"]
    extents = [practice["chassis_past_edge_m"], platform["lane_heights_m"],
               practice["swept_leg_reach_m"]+practice["folded_leg_reach_m"], practice["wheel_above_belly_m"]]
    depth, rise, reach, gap = torch.cartesian_prod(*[torch.tensor(values) for values in extents]).T
    radius = torch.full((2,),.06)
    q,root_z = recovery_reset_pose(lookup,geometry,platform,depth,rise,reach,gap,hip_z,radius)
    rotations, origins = geometry.body_frames(q)
    belly = geometry.bounds["base_link"][0][2]
    for name in ("L_link3","R_link3"):
        cylinder = next(body["collisions"][0] for body in plant["bodies"] if body["name"] == name)
        local = torch.tensor(cylinder["origin"])
        center = origins[name]+(rotations[name]@local[:3,3,None]).squeeze(-1)
        axis_z = (rotations[name]@local[:3,2,None]).squeeze(-1)[:,2]
        vertical_extent = cylinder["radius"]*(1.-axis_z.square()).sqrt()+.5*cylinder["length"]*axis_z.abs()
        assert torch.allclose(center[:,2]-vertical_extent-belly,gap,atol=.00025)
        assert (center[:,0] < -.12).all()
    assert ((root_z+belly-rise) >= .0029).all()
    assert ((root_z+belly-rise) < .015).all()
    upright = root_z.new_tensor([1.,0.,0.,0.]).expand(len(q),-1)
    assert (root_z+geometry.minimum_z(q,upright) >= 0.).all()


def test_prefolded_hip_placement_allows_the_tire_to_clear_the_rim_without_moving_the_chassis():
    from wheeled_tasks.wheelbipe_port.model import BUNDLE, TABLE, CollisionSupport, ResetLookup

    names = json.loads(TABLE.read_text())["joint_names"]
    plant = json.loads((BUNDLE/"model_spec.json").read_text())
    lookup = ResetLookup(names,"cpu")
    geometry = CollisionSupport(names,"cpu")
    platform = specification(STEP_UP_PROFILE)["platform"]
    practice = platform["recovery_practice"]
    depth, reach, gap = torch.cartesian_prod(*(torch.tensor(practice[k]) for k in
                          ("hip_chassis_past_edge_m", "folded_leg_reach_m", "wheel_above_belly_m"))).T
    hip_z = torch.tensor([next(j["origin"][2][3] for j in plant["joints"] if j["name"] == name)
                          for name in ("L_joint1","R_joint1")])
    radius = torch.full((2,),.06)
    rise = torch.full_like(gap,.21)
    _, height = recovery_reset_pose(lookup,geometry,platform,depth,rise,reach,gap,hip_z,radius)
    start = torch.acos(-(geometry.bounds["base_link"][0][2]+gap[:,None]+radius-hip_z)/reach[:,None])
    fraction = torch.linspace(0.,1.,81)
    angles = start[:,None,:]*fraction[None,:,None]
    lengths = reach[:,None,None].expand_as(angles)
    q = lookup.sample(lengths.flatten(0,1),angles.flatten(0,1))
    rotations, origins = geometry.body_frames(q)
    for name in ("L_link3","R_link3"):
        wheel = next(body["collisions"][0] for body in plant["bodies"] if body["name"] == name)
        offset = q.new_tensor(wheel["origin"])[:3,3]
        center = (origins[name]+(rotations[name]@offset)).unflatten(0,(len(depth),len(fraction)))
        x = center[:,:,0]+depth[:,None]
        z = center[:,:,2]+(height-rise)[:,None]
        assert ((torch.hypot(x,z) >= wheel["radius"]) | (x >= 0.)).all()
        # Sample the first axle crossing as the leg swings forward.
        crossing = (x[:,:-1] >= 0.) & (x[:,1:] < 0.)
        assert (z[:,:-1][crossing] >= wheel["radius"]+.005).all()


def test_step_up_sampling_can_focus_on_ascent_while_retaining_other_tasks():
    options = dict(step_up_fraction=.8, step_up_noise_std=.2)
    standard = specification(STEP_UP_PROFILE,128)
    focused = specification(STEP_UP_PROFILE,128,**options)
    lanes = quota_counts(256,focused)
    assert lanes["platform"] == 205
    assert sum(lanes.values()) == 256 and all(lanes.values())
    assert focused["ppo_overrides"]["init_noise_std"] == .2
    assert focused["platform"] == standard["platform"]
    assert observation_contract(focused) == observation_contract(standard)
    assert profile_sha256(STEP_UP_PROFILE,128,**options) != profile_sha256(STEP_UP_PROFILE,128)
    with pytest.raises(ValueError,match="V15"):
        specification("foundation-jump-v12",128,**options)
    with pytest.raises(ValueError,match="exploration standard deviation"):
        specification(STEP_UP_PROFILE,128,step_up_noise_std=0.)


class Trial:
    def __init__(self, time=2.):
        spec = specification(STEP_UP_PROFILE)
        spec["platform"]["recovery_practice"].update(start_fraction=0., final_fraction=0.)
        self.schedule = TaskSchedule(104, "cpu", 17, spec)
        self.schedule.reset(torch.arange(104), spec["platform"]["unlock"]["start_update"])
        self.lane = int((self.schedule.mask("platform") & (self.schedule.mode == OVER)).nonzero()[0])
        self.phase = spec["phases"][-1]
        self.dt = .0025
        self.time = time
        self.observer = StepUpObserver(self.schedule, self.dt, torch.full((104,), 20.))
        self.edge = spec["platform"]["near_edge_x_m"]
        self.start = float(self.schedule.start_x[self.lane])-self.edge
        self.rise = float(self.schedule.rise[self.lane])

    def reached(self, milestone):
        return bool(self.observer.milestones[milestone][self.lane])

    def best(self, objective):
        return float(self.observer.best_progress[self.lane, PROGRESS_TERMS.index(objective)])

    def observe(self, *, depth=.06, gap=.018, wheel_x=-.08, bottom=0., rel_x=-.14,
                knee=1.06, hip=0., fz=100., fx=0., base=(0., 0., 0.), leg=(0., 0., 0.),
                root_z=None, vx=None, ticks=1, rod_pose=None):
        size = self.schedule.height.numel()

        def rows(values):
            return torch.tensor(values, dtype=torch.float32).expand(size, -1)

        def bilateral(value):
            return [value, value] if isinstance(value, (int, float)) else value

        self.observer.begin_interval()
        self.schedule.update_commands(torch.full((size,), self.time), self.phase)
        if root_z is None:
            root_z = self.rise+gap+.181
        velocity = self.schedule.commands[:, 0] if vx is None else torch.full((size,), vx)
        wheel_centers = rows(bilateral(wheel_x))+self.edge
        wheel_force = torch.stack((rows(bilateral(fx)), torch.zeros((size,2)), rows(bilateral(fz))), dim=-1)
        wheel_body_x = rows(bilateral(rel_x))
        rod = torch.stack((wheel_body_x, torch.full_like(wheel_body_x, -.162)), dim=-1)
        if rod_pose is not None:
            degrees, meters = rod_pose
            angle, length = rows(bilateral(degrees)).deg2rad(), rows(bilateral(meters))
            rod = -length[..., None]*torch.stack((angle.sin(), angle.cos()), dim=-1)
            wheel_body_x = rod[..., 0]
        sample = StepUpPhysics(
            chassis=rows([self.edge+depth, 0., root_z]),
            belly_z=torch.full((size,), root_z-.181),
            wheel_xy=torch.stack((wheel_centers, torch.zeros_like(wheel_centers)), dim=-1),
            wheel_bottom=rows(bilateral(bottom)), wheel_extent_x=rows([.06,.06]),
            wheel_body_x=wheel_body_x, virtual_leg_xz=rod,
            wheel_force=wheel_force, base_force=rows(base),
            leg_force=rows(leg)[:, None, :], knee=rows(bilateral(knee)), hip=rows(bilateral(hip)),
            velocity=torch.column_stack((velocity,torch.zeros((size,2)))),
            gravity=rows([0.,0.,-1.]), pitch_rate=torch.zeros(size))
        for _ in range(ticks):
            self.time += self.dt
            self.observer.observe(torch.full((size,), self.time), sample)
        return {name: float(term[self.lane]*.02) for name,term in self.observer.reward_terms(.02).items()}

    def prepare(self, **settings):
        stance = dict(depth=self.start, wheel_x=self.start+.02, root_z=.42, vx=0., ticks=48)
        return self.observe(**(stance | settings))

    def finish(self):
        done = torch.zeros_like(self.observer.finished)
        done[self.lane] = True
        self.observer.finish(done, torch.zeros_like(done))
        return bool(self.observer.success[self.lane])


def test_forward_progress_pays_without_a_qualified_high_stance():
    t = Trial(time=0.)
    partial = t.prepare(root_z=.38, vx=.24, fz=(100.,0.))["platform_progress"]
    assert partial == 0. and not t.reached("high_stance")
    t.time = 2.
    advancing = dict(depth=t.start*.6, wheel_x=t.start*.6+.03)
    reward = t.observe(**advancing, root_z=.34)["platform_progress"]
    assert reward > 0.
    assert t.observe(**advancing, root_z=.42)["platform_progress"] == 0.
    assert not t.observer.transitioning[t.lane] and not t.reached("high_stance")


def test_ascent_forward_reward_uses_the_deck_direction_and_ground_keeps_body_speed():
    t = Trial()
    schedule = t.schedule
    floor_lane = int(schedule.mask("platform").nonzero().flatten()[1])
    assert floor_lane != t.lane
    schedule.step_up_practice[floor_lane] = GROUND_RECOVERY
    n = len(schedule.height)
    velocity = torch.tensor([-.8, 0., 0.]).expand(n, -1)
    heading = torch.tensor([-1., 0.]).expand(n, -1)
    body_speed = torch.full_like(schedule.height, .8)
    speed,facing = t.observer.forward_motion(velocity, heading, body_speed)
    assert speed[t.lane] == -body_speed[t.lane] and facing[t.lane] == 0.
    assert speed[floor_lane] == body_speed[floor_lane] and facing[floor_lane] == 1.
    terms = motion_terms(body_speed, speed, torch.ones_like(speed), schedule.spec["motion"])
    assert terms["motion_error"][t.lane] > 0. and terms["motion_error"][floor_lane] == 0.
    speed,facing = t.observer.forward_motion(-velocity, -heading, body_speed)
    assert speed[t.lane] == body_speed[t.lane] and facing[t.lane] == 1.


def test_high_stance_measurement_still_checks_continuous_support():
    t = Trial(time=0.)
    t.prepare(ticks=24)
    t.prepare(fz=0.,ticks=1)
    t.prepare(ticks=47)
    assert not t.reached("high_stance")
    assert t.prepare(ticks=1)["platform_events"] == 0.
    assert t.reached("high_stance")


def test_deeper_chassis_push_earns_increasing_nonrepeatable_reward():
    t = Trial()
    t.observe(depth=.01, wheel_x=-.30, root_z=.42)
    first = t.observe(depth=.03)["platform_progress"]
    delta = t.observe(depth=.15, wheel_x=-.064, fx=-10.)["platform_progress"]
    assert delta > first > 0. and t.reached("body_up") and not t.reached("high_stance")
    expected = .95*(1.-math.exp(-.15/.12))
    assert first+delta == pytest.approx(expected, abs=1e-6)
    assert t.observe(depth=.12)["platform_progress"] == 0.
    assert t.observe(depth=.15)["platform_progress"] == 0.
    assert t.observer.body_push_depth_m[t.lane] == pytest.approx(.15)


def test_one_wheel_lifting_near_the_riser_gets_credit_without_a_contact_event():
    t = Trial()
    t.observe(depth=.04, wheel_x=(-.07,-.28), rel_x=(-.11,-.32))
    airborne = dict(depth=.04,wheel_x=(-.26,-.28),bottom=(.12,0.),fz=(0.,100.),rel_x=(-.30,-.32))
    assert t.observe(**airborne)["platform_progress"] > 0.
    assert t.best("wheel_lift") > 0. and not t.observer.early_lift[t.lane]
    assert not t.reached("body_up") and not t.observer.riser_touched[t.lane]
    assert t.observe(**airborne)["platform_progress"] == 0.


def test_observing_wheel_at_the_riser_does_not_count_as_rearward_motion():
    t = Trial()
    t.observe(depth=.04,wheel_x=-.064,bottom=.04,fz=0.,fx=-40.,rel_x=-.11)
    assert t.best("wheel_lift") == 0.
    t.observe(depth=.04,wheel_x=-.09,bottom=.08,fz=0.,rel_x=-.14)
    assert t.best("wheel_lift") > 0.


def test_lifting_far_from_the_riser_is_only_a_diagnostic():
    t = Trial()
    t.observe(depth=-.40,wheel_x=-.38)
    assert t.observer.transition_weight[t.lane] == 0.
    t.observe(depth=-.10,wheel_x=-.16,bottom=.12,fz=0.)
    assert t.best("wheel_lift") == 0. and t.observer.early_lift[t.lane]


def test_belly_and_leg_contacts_can_support_one_wheel_during_the_push():
    t = Trial()
    t.observe(depth=-.05, fz=0., base=(0.,0.,120.), wheel_x=-.062, fx=-80.)
    assert t.observer.base_touch[t.lane] and t.observer.struck[t.lane]
    result = t.observe(fz=0., wheel_x=(-.075,-.30), bottom=(0.,.03), leg=(0.,0.,120.))
    assert not t.reached("body_up") and t.observer.leg_touch[t.lane]
    assert t.best("body_push") > 0. and result["platform_events"] == 0.
    assert t.observer.body_push_depth_m[t.lane] == pytest.approx(.06)


def test_deeper_push_is_paid_when_the_wheels_leave_the_lower_floor():
    t = Trial()
    t.observe(depth=.03, wheel_x=-.064)
    previous = t.best("body_push")
    face = dict(depth=.09,wheel_x=-.064,bottom=.032,fz=0.,fx=-38.,base=(0.,0.,120.))
    assert t.observe(**face)["platform_progress"] > 0.
    assert t.best("body_push") > previous
    previous = t.best("body_push")
    t.observe(**(face|dict(depth=.13,wheel_x=-.18,fx=0.)))
    assert t.best("body_push") > previous


def test_forward_progress_is_paid_from_actual_front_contact_before_wheels_reach_the_rim():
    t = Trial()
    t.observe(depth=-.24,wheel_x=-.24,base=(-40.,0.,0.))
    assert t.observer.events["front_riser_contact"][t.lane]
    assert t.best("body_push") == 0.
    t.observe(depth=-.15,wheel_x=-.29,base=(-40.,0.,0.))
    assert t.best("body_push") > 0. and t.best("wheel_lift") == 0.
    assert t.observer.posture_transition_weight[t.lane] > 0.
    assert t.observer.height_transition_weight[t.lane] == 0.


def test_knee_and_hip_measurements_keep_the_reference_order():
    t = Trial()
    t.observe(depth=.02, wheel_x=-.067, rel_x=-.087)
    air = dict(depth=.04,wheel_x=-.20,bottom=t.rise+.12,fz=0.,rel_x=-.22)
    t.observe(**air,knee=.80,hip=.40)
    assert t.reached("wheels_up") and not t.reached("knees_folded")
    t.observe(**air,knee=.80,hip=.90)
    assert not t.reached("knees_folded") and not t.reached("hips_under")
    t.observe(**air,knee=.47,hip=.90)
    assert t.reached("knees_folded") and not t.reached("hips_under")
    t.observe(depth=.22,wheel_x=.15,bottom=t.rise,rel_x=0.,root_z=.50,knee=.47,hip=.50)
    assert t.reached("hips_under") and not t.reached("body_up")


def test_suffix_rewards_only_improvements_over_the_reset_pose_and_folds_above_the_belly():
    t = Trial(time=0.)
    t.schedule.step_up_practice[t.lane] = KNEE_RECOVERY
    swept = dict(depth=.14,wheel_x=-.14,bottom=t.rise+.027,root_z=t.rise+.184,rel_x=-.28,fz=0.,vx=0.)
    reward = t.observe(**swept,knee=.75)
    assert reward["platform_progress"] == 0.
    assert t.observer.passive(torch.full_like(t.schedule.height, t.time))[t.lane]
    assert not t.observer.practice_started[t.lane]
    t.time = float(t.observer.passive_duration()[t.lane])
    assert t.observe(**swept,knee=.75)["platform_progress"] == 0.
    assert t.observer.events["practice_handoff"][t.lane]
    assert t.observer.events["deck_clear_at_handoff"][t.lane]
    assert t.best("knee_flex") == 0.
    assert t.best("wheel_lift") == 1.
    t.observe(**(swept|dict(bottom=t.rise-.02)),knee=.30)
    assert t.observe(**swept,knee=.30)["platform_progress"] == 0.
    assert t.best("knee_flex") == 0.
    t.observe(**swept,knee=.75)
    assert t.observe(**swept,knee=.30)["platform_progress"] > 0.
    assert t.best("approach") == 0. and t.best("body_push") == 0.
    upper = t.observe(depth=.14,wheel_x=.12,bottom=t.rise,root_z=t.rise+.30,rel_x=-.02,knee=.30,hip=-.5,vx=0.)
    assert t.best("hip_return") > 0. and upper["platform_recovery"] > 0.


def test_deck_handoff_uses_one_policy_tick_and_floor_keeps_the_passive_settle():
    t = Trial(time=0.)
    ids = torch.arange(4)
    t.schedule.step_up_practice[ids] = torch.tensor([FULL_ASCENT, KNEE_RECOVERY, HIP_RECOVERY, GROUND_RECOVERY])
    assert t.observer.passive_duration(ids).tolist() == pytest.approx([0.,.02,.02,.16])
    t.observer.reset(ids)
    for age, expected in ((0.,[False,True,True,True]), (.02,[False,False,False,True]),
                          (.14,[False,False,False,True]), (.16,[False,False,False,False])):
        assert t.observer.passive(torch.full_like(t.schedule.height,age))[ids].tolist() == expected


def test_deck_practice_can_earn_credit_for_restoring_lost_wheel_clearance():
    t = Trial()
    t.schedule.step_up_practice[t.lane] = KNEE_RECOVERY
    slipped = dict(depth=.14, wheel_x=-.18, bottom=t.rise-.025, root_z=t.rise+.181, rel_x=-.32, fz=0.)
    assert t.observe(**slipped)["platform_progress"] == 0.
    assert not t.observer.events["deck_clear_at_handoff"][t.lane]
    partly_lifted = slipped|dict(bottom=t.rise+.005)
    assert t.observe(**partly_lifted)["platform_progress"] > 0.
    assert 0. < t.best("wheel_lift") < 1.
    t.observe(**(slipped|dict(bottom=t.rise+.022)))
    assert t.best("wheel_lift") == pytest.approx(1.)


@pytest.mark.parametrize("mode", [KNEE_RECOVERY, HIP_RECOVERY])
def test_forward_hip_return_is_rewarded_while_the_folded_wheels_are_still_behind(mode):
    t = Trial()
    t.schedule.step_up_practice[t.lane] = mode
    surface = 0. if mode == GROUND_RECOVERY else t.rise
    rear = dict(depth=.14,wheel_x=-.16,bottom=surface+.024,root_z=surface+.184,rel_x=-.30,fz=0.)
    t.observe(**rear,knee=.44 if mode == HIP_RECOVERY else .80,hip=.60)
    t.observe(**rear,knee=.44,hip=.60)
    t.observe(**(rear|dict(rel_x=-.34)),knee=.44,hip=.32)
    assert t.best("hip_return") == 0.
    t.observe(**(rear|dict(rel_x=-.24)),knee=.44,hip=.60)
    assert t.best("hip_return") == 0.
    assert t.observe(**(rear|dict(rel_x=-.24)),knee=.44,hip=.32)["platform_progress"] > 0.
    partial = t.best("hip_return")
    assert 0. < partial < .65 and not t.reached("hips_under")
    t.observe(**(rear|dict(rel_x=-.19)),knee=.80,hip=.22)
    assert t.best("hip_return") == partial
    t.observe(**(rear|dict(rel_x=-.19)),knee=.44,hip=.22)
    assert t.best("hip_return") > partial


def test_unfolded_knee_cannot_earn_hip_return_and_floor_has_its_own_support_plane():
    t = Trial()
    t.schedule.step_up_practice[t.lane] = GROUND_RECOVERY
    rear = dict(depth=-40., wheel_x=-40.3, bottom=.02, root_z=.181, rel_x=-.30, fz=0.)
    t.observe(**rear, knee=.80, hip=.50)
    floor = dict(depth=-40., wheel_x=-40., bottom=0., root_z=.305, rel_x=0., vx=0.)
    t.observe(**floor, knee=.80, hip=0.)
    assert t.best("hip_return") == 0.
    assert t.observer.dual_support_seen[t.lane]
    assert t.observer.events["ground_wheel_support"][t.lane]
    assert t.observer.events["both_wheels_under_on_ground"][t.lane]
    assert not t.observer.events["upper_wheel_support"][t.lane]
    assert not t.observer.events["both_wheels_on_deck"][t.lane]
    metrics = t.observer.metrics()
    assert metrics["StepUp/ground_dual_support_env_count"] == 1.
    assert metrics["StepUp/deck_dual_support_env_count"] == 0.
    assert not t.reached("wheels_up") and not t.reached("hips_under")
    t.observe(**floor, knee=.80, hip=0., ticks=121)
    assert not t.finish()


def test_ground_height_tracking_waits_for_the_ordered_balance_phase():
    t = Trial()
    t.schedule.step_up_practice[t.lane] = GROUND_RECOVERY
    floor = dict(depth=-40.,wheel_x=-40.,bottom=0.,root_z=.26,fz=(100.,0.),vx=0.)
    t.observe(**floor,rel_x=(-.24,-.25))
    assert t.observer.height_transition_weight[t.lane] == 1.
    t.observe(**floor,rel_x=(-.11,-.25))
    assert not t.observer.touch_seen[t.lane]
    assert t.observer.transition_weight[t.lane] == 1.
    assert t.observer.height_transition_weight[t.lane] == 1.
    t.observe(**floor,rel_x=(0.,-.25))
    assert t.observer.touch_seen[t.lane] and not t.observer.dual_support_seen[t.lane]
    assert t.observer.height_transition_weight[t.lane] == 1.


@pytest.mark.parametrize("mode", [KNEE_RECOVERY, HIP_RECOVERY])
def test_pitch_only_returns_after_both_wheels_are_underneath_and_start_supporting(mode):
    t = Trial()
    t.schedule.step_up_practice[t.lane] = mode
    surface = 0. if mode == GROUND_RECOVERY else t.rise
    remapped = dict(bottom=surface, wheel_x=.10, root_z=surface+.30)

    def pitch_terms():
        raw = {key:torch.ones_like(t.schedule.height) for key in
               ("level_pitch", "flat_orientation_y_v", "flat_orientation_y_exp", "level_roll")}
        raw["ang_vel_xy"] = torch.full_like(t.schedule.height,10.)
        t.observer.adjust_posture_terms(raw,torch.full_like(t.schedule.height,3.))
        return {k:float(v[t.lane]) for k,v in raw.items()}

    t.observe(**remapped,rel_x=(-.23, 0.),fz=160.)
    assert pitch_terms() == dict(level_pitch=0.,flat_orientation_y_v=0.,flat_orientation_y_exp=0.,
                                 level_roll=.5,ang_vel_xy=1.)
    t.observe(**remapped,rel_x=0.,fz=0.)
    assert pitch_terms()["level_pitch"] == 0.
    t.observe(**remapped,rel_x=0.,fz=(80.,0.))
    assert 0. < pitch_terms()["level_pitch"] < 1.
    t.observe(**remapped,rel_x=0.,fz=110.)
    assert pitch_terms() == dict(level_pitch=1.,flat_orientation_y_v=1.,flat_orientation_y_exp=1.,
                                 level_roll=1.,ang_vel_xy=10.)


def test_ground_recovery_requires_bilateral_fold_then_retained_hip_return_before_balance():
    t = Trial()
    t.schedule.step_up_practice[t.lane] = GROUND_RECOVERY
    rear = dict(depth=-40., wheel_x=-40.3, bottom=.02, root_z=.181, fz=0.)
    floor = dict(depth=-40., wheel_x=-40., bottom=0., root_z=.305, vx=0.)
    rad = math.radians
    t.observe(**rear, knee=rad(50), hip=.6, rod_pose=(110., .32))
    t.observe(**rear, knee=(0., rad(50)), hip=.3, rod_pose=(110., (.162, .32)))
    assert t.best("knee_flex") == 0.
    t.observe(**rear, knee=rad(10), hip=.3, rod_pose=(110., .20))
    partial = t.best("knee_flex")
    assert 0. < partial < 1. and t.best("hip_return") == 0.
    assert t.observer.events["ground_fold_ready"][t.lane] and not t.observer.ground_returning[t.lane]
    assert t.best("deck_support") == 0. and t.observer.posture_transition_weight[t.lane] == 1.
    terms = {"level_pitch": torch.ones_like(t.schedule.height),
             "ang_vel_xy": torch.full_like(t.schedule.height, 10.)}
    t.observer.adjust_posture_terms(terms, torch.full_like(t.schedule.height, 3.))
    assert terms["level_pitch"][t.lane] == 0. and terms["ang_vel_xy"][t.lane] == 1.
    t.observe(**rear, knee=0., hip=.2, rod_pose=(110., .162))
    assert t.best("knee_flex") == pytest.approx(1.)
    t.observe(**rear, knee=0., hip=0., rod_pose=(110., .162))
    assert t.best("hip_return") == 0.
    # Moving from 110 to 95 degrees initially increases |wheel x|, but is the correct turn.
    t.observe(**rear, knee=0., hip=.5, rod_pose=(95., .162))
    assert t.best("hip_return") == pytest.approx(15./110.)
    t.observe(**(floor | dict(fz=(100.,0.))), knee=0., hip=0., rod_pose=(0., .162))
    assert t.best("hip_return") > 0. and t.observer.posture_transition_weight[t.lane] == 1.
    t.observe(**floor, knee=0., hip=0., rod_pose=(0., .162))
    assert t.observer.events["ground_balance_started"][t.lane]
    assert t.observer.posture_transition_weight[t.lane] == t.observer.height_transition_weight[t.lane] == 0.
    t.observe(**floor, knee=.5, hip=0., rod_pose=(0., .27), ticks=121)
    assert t.finish()


def test_ground_can_turn_with_a_partial_fold_and_rewards_a_deeper_one_more():
    def turn_with_fold(knee_deg, length):
        t = Trial()
        t.schedule.step_up_practice[t.lane] = GROUND_RECOVERY
        rear = dict(depth=-40., wheel_x=-40.3, bottom=.02, root_z=.181, fz=0.)
        term = "platform_ground_fold_tracking"
        t.observe(**rear, knee=math.radians(70.), rod_pose=(110., .37), ticks=8)
        knee = math.radians(knee_deg-40.)
        before_turn = t.observe(**rear, knee=knee, rod_pose=(110., length), ticks=8)[term]
        assert t.observer.ground_folded[t.lane] and not t.observer.ground_returning[t.lane]
        assert t.best("hip_return") == 0.
        turned = t.observe(**rear, knee=knee, rod_pose=(95., length), ticks=8)[term]
        assert t.observer.ground_returning[t.lane] and t.best("hip_return") > 0.
        assert turned == pytest.approx(before_turn)  # Turning does not erase the shortfall.
        floor = dict(depth=-40., wheel_x=-40., bottom=0., root_z=.305, vx=0.)
        t.observe(**floor, knee=knee, rod_pose=(0., length))
        assert t.observer.ground_balancing[t.lane]
        t.observe(**floor, knee=.8, rod_pose=(0., .28), ticks=121)
        assert t.finish()
        return t.best("knee_flex"), t.best("hip_return"), turned

    shallow = turn_with_fold(76., .29)
    deep = turn_with_fold(50., .20)
    assert all(a < b for a, b in zip(shallow, deep))


@pytest.mark.parametrize("knee, length", [(math.radians(9.), .25), (math.radians(27.), .25),
                                         (math.radians(20.), .265)])
def test_ground_cannot_start_turn_while_changing_the_recorded_fold_shape(knee, length):
    t = Trial()
    t.schedule.step_up_practice[t.lane] = GROUND_RECOVERY
    rear = dict(depth=-40., wheel_x=-40.3, bottom=.02, root_z=.181, fz=0.)
    t.observe(**rear, knee=1., rod_pose=(110., .32))
    t.observe(**rear, knee=math.radians(20.), rod_pose=(110., .25))
    t.observe(**rear, knee=knee, rod_pose=(90., length))
    assert not t.observer.ground_returning[t.lane] and t.best("hip_return") == 0.
    assert t.observer.ground_retry_fold[t.lane]


def test_ground_shrinking_for_the_first_time_while_turning_is_not_a_valid_fold():
    t = Trial()
    t.schedule.step_up_practice[t.lane] = GROUND_RECOVERY
    rear = dict(depth=-40., wheel_x=-40.3, bottom=.02, root_z=.181, fz=0.)
    t.observe(**rear, knee=1., rod_pose=(110., .32))
    t.observe(**rear, knee=(.5, 1.), rod_pose=(110., (.24, .32)))
    t.observe(**rear, knee=.5, rod_pose=(94., .24))
    assert t.best("knee_flex") == t.best("hip_return") == 0.
    assert not t.observer.ground_folded[t.lane] and not t.observer.ground_returning[t.lane]


def test_ground_fold_does_not_count_a_swing_then_a_shortening_at_the_wrong_angle():
    t = Trial()
    t.schedule.step_up_practice[t.lane] = GROUND_RECOVERY
    rear = dict(depth=-40., wheel_x=-40.3, bottom=.02, root_z=.181, fz=0.)
    rad = math.radians
    t.observe(**rear, knee=rad(50), rod_pose=((108., 111.), .32))
    t.observe(**rear, knee=0., rod_pose=((108., 96.), .162))
    assert t.best("knee_flex") == 0.
    assert not t.observer.ground_folded[t.lane]
    assert t.observer.metrics()["StepUp/ground_fold/rod_error_deg_mean"] == pytest.approx(15.)
    t.observe(**rear, knee=0., rod_pose=((108., 111.), .162))
    assert t.best("knee_flex") == 0. and not t.observer.ground_folded[t.lane]
    t.observe(**rear, knee=rad(50), rod_pose=((108., 111.), .32))
    t.observe(**rear, knee=0., rod_pose=((108., 111.), .162))
    assert t.observer.ground_folded[t.lane]


def test_ground_fold_tracking_rewards_each_shortening_without_unlocking_on_one_leg():
    t = Trial()
    t.schedule.step_up_practice[t.lane] = GROUND_RECOVERY
    rear = dict(depth=-40., wheel_x=-40.3, bottom=.02, root_z=.181, fz=0.)
    term = "platform_ground_fold_tracking"
    start = t.observe(**rear, knee=1., rod_pose=(110., .32), ticks=8)[term]
    assert start == pytest.approx(-6.*.02)
    # Folding the measured knee but not shortening the rod earns nothing.
    assert t.observe(**rear, knee=.5, rod_pose=(110., .32), ticks=8)[term] == pytest.approx(start)
    one = t.observe(**rear, knee=(.5, 1.), rod_pose=(110., (.24, .32)), ticks=8)[term]
    assert start < one < 0. and t.best("knee_flex") == 0.
    both = t.observe(**rear, knee=.5, rod_pose=(110., .24), ticks=8)[term]
    assert one < both < 0. and not t.observer.ground_returning[t.lane]
    assert t.observe(**rear, knee=.5, rod_pose=(110., .24), ticks=8)[term] == pytest.approx(both)
    done = t.observe(**rear, knee=0., rod_pose=(110., .162), ticks=8)[term]
    assert done == pytest.approx(0.) and t.observer.ground_folded[t.lane]
    assert t.observe(**rear, knee=0., rod_pose=(85., .162), ticks=8)[term] == pytest.approx(0.)


def test_ground_retry_tracks_direction_and_return_to_start_without_certifying_a_bad_fold():
    t = Trial()
    t.schedule.step_up_practice[t.lane] = GROUND_RECOVERY
    rear = dict(depth=-40., wheel_x=-40.3, bottom=.02, root_z=.181, fz=0.)
    term = "platform_ground_fold_tracking"
    t.observe(**rear, knee=1., rod_pose=(110., .32))
    far = t.observe(**rear, knee=.5, rod_pose=((110., 35.), .24))[term]
    closer = t.observe(**rear, knee=.5, rod_pose=((110., 75.), .24))[term]
    aligned = t.observe(**rear, knee=.5, rod_pose=(110., .24))[term]
    assert far < closer < aligned < 0.
    assert t.observer.metrics()["StepUp/ground_fold/retry_env_count"] == 1.
    assert t.best("knee_flex") == t.best("hip_return") == 0.
    assert t.observe(**rear, knee=0., rod_pose=(110., .162))[term] < aligned
    assert not t.observer.ground_folded[t.lane]
    assert t.observe(**rear, knee=1., rod_pose=(110., .32))[term] > aligned
    assert t.observer.metrics()["StepUp/ground_fold/retry_env_count"] == 0.
    assert t.observe(**rear, knee=0., rod_pose=(110., .162))[term] == pytest.approx(0.)
    assert t.observer.ground_folded[t.lane]


def test_ground_fold_tracking_is_zero_during_passive_handoff_and_deck_work():
    term = "platform_ground_fold_tracking"
    t = Trial(time=0.)
    t.schedule.step_up_practice[t.lane] = GROUND_RECOVERY
    assert t.observe(knee=1., rod_pose=(110., .32), ticks=63)[term] == 0.
    assert t.observe(knee=1., rod_pose=(110., .32))[term] < 0.
    t = Trial()
    t.schedule.step_up_practice[t.lane] = KNEE_RECOVERY
    assert t.observe(knee=1., rod_pose=(110., .32), ticks=8)[term] == 0.
    assert t.observe(knee=.5, rod_pose=(90., .24), ticks=8)[term] == 0.


def test_ground_fold_uses_the_handoff_direction_after_passive_settling():
    t = Trial(time=0.)
    t.schedule.step_up_practice[t.lane] = GROUND_RECOVERY
    rear = dict(depth=-40., wheel_x=-40.3, bottom=.02, root_z=.181, fz=0.)
    t.observe(**rear, knee=.82, rod_pose=(125., .33), ticks=50)
    assert t.observer.metrics()["StepUp/ground_fold/env_count"] == 0.
    t.observe(**rear, knee=.80, rod_pose=(109., .32), ticks=14)
    assert t.observer.events["practice_handoff"][t.lane]
    assert t.best("knee_flex") == 0.
    t.observe(**rear, knee=0., rod_pose=(109., .162))
    assert t.observer.events["ground_fold_ready"][t.lane]
    assert t.best("knee_flex") == pytest.approx(1.)


@pytest.mark.parametrize("knee, length", [(math.radians(10.), .162), (0., .185)])
def test_ground_swing_cannot_unlock_balance_if_it_loses_the_folded_pose(knee, length):
    t = Trial()
    t.schedule.step_up_practice[t.lane] = GROUND_RECOVERY
    rear = dict(depth=-40., wheel_x=-40.3, bottom=.02, root_z=.181, fz=0.)
    floor = dict(depth=-40., wheel_x=-40., bottom=0., root_z=.305, vx=0.)
    t.observe(**rear, knee=.80, rod_pose=(110., .32))
    t.observe(**rear, knee=0., rod_pose=(110., .162))
    t.observe(**rear, knee=0., rod_pose=(75., .162))
    partial = t.best("hip_return")
    assert partial > 0.
    t.observe(**floor, knee=knee, rod_pose=(0., length))
    t.observe(**floor, knee=0., rod_pose=(0., .162), ticks=121)
    assert t.best("hip_return") == partial
    assert not t.observer.ground_balancing[t.lane] and not t.finish()


def test_ground_fold_wraps_angle_error_and_requires_actual_rod_shortening():
    t = Trial()
    t.schedule.step_up_practice[t.lane] = GROUND_RECOVERY
    rear = dict(depth=-40., wheel_x=-40.3, bottom=.02, root_z=.181, fz=0.)
    t.observe(**rear, knee=.80, rod_pose=(179., .32))
    t.observe(**rear, knee=0., rod_pose=(-179., .32))
    assert t.best("knee_flex") == 0. and not t.observer.ground_folded[t.lane]
    t.observe(**rear, knee=0., rod_pose=(-179., .162))
    assert t.best("knee_flex") == pytest.approx(.84, abs=1.e-5)
    assert t.observer.ground_folded[t.lane]


def test_virtual_rod_direction_is_not_the_hip_motor_angle_on_the_cad_branch():
    from wheeled_tasks.wheelbipe_port.model import BUNDLE, TABLE, CollisionSupport, ResetLookup

    names = json.loads(TABLE.read_text())["joint_names"]
    plant = json.loads((BUNDLE/"model_spec.json").read_text())
    lookup, geometry = ResetLookup(names, "cpu"), CollisionSupport(names, "cpu")
    hip_names, wheel_names = ("L_joint1", "R_joint1"), ("L_link3", "R_link3")
    joints, bodies = ({row["name"]: row for row in plant[key]} for key in ("joints", "bodies"))
    hips = torch.tensor([joints[name]["origin"] for name in hip_names])[:, :3, 3]
    length = torch.stack((torch.full((2,), .32), torch.stack([knots[0] for knots in lookup.lengths])))
    target = torch.full((2, 2), math.radians(108.))
    q = lookup.sample(length, target)
    rotations, origins = geometry.body_frames(q)
    centers = torch.stack([origins[name]+rotations[name]@torch.tensor(bodies[name]["collisions"][0]["origin"])[:3, 3]
                           for name in wheel_names], dim=1)
    angle, radius = virtual_leg_pose((centers-hips)[..., (0, 2)])
    assert (angle-target).abs().rad2deg().max() < .2
    assert ((radius[0]-radius[1]) > .15).all()
    hip_change = q[1, [names.index(name) for name in hip_names]]-q[0, [names.index(name) for name in hip_names]]
    assert (hip_change.abs().rad2deg() > 10.).all()


def test_ground_recovery_doubles_both_contact_coefficients_without_accumulating():
    baseline = torch.tensor([[[.30, .31], [.45, .42]], [[.50, .40], [.40, .30]]])
    ground = torch.tensor([True, False])
    applied = ground_recovery_wheel_friction(baseline, ground, 2.)
    assert torch.equal(applied[0], 2.*baseline[0])
    assert torch.equal(applied[1], baseline[1])
    assert torch.equal(ground_recovery_wheel_friction(baseline, ~ground, 2.)[0], baseline[0])


def test_wheelbipe_native_ppo_excludes_passive_samples_from_actor_and_critic():
    from importlib.metadata import version
    if version("rsl-rl-lib") != "3.0.1":
        pytest.skip("Wheelbipe PPO uses its pinned 3.0.1 runtime")
    from rsl_rl.algorithms import PPO
    from rsl_rl.modules import ActorCritic
    from tensordict import TensorDict
    from wheeled_algo.recovery_rollout import attach_recovery_rollout_mask

    torch.manual_seed(84)
    obs = TensorDict({"x": torch.rand(2, 4)}, batch_size=[2])
    model = ActorCritic(obs, {"policy": ["x"], "critic": ["x"]}, 2, actor_hidden_dims=[8], critic_hidden_dims=[8])
    alg = PPO(model, num_learning_epochs=1, num_mini_batches=1)
    alg.init_storage("rl", 2, 4, obs, [2])
    adapter = attach_recovery_rollout_mask(alg, num_envs=2, wheelbipe=True)
    learning = torch.tensor([[0, 1], [0, 1], [1, 1], [1, 1]], dtype=torch.bool)
    with torch.no_grad():
        for i in range(4):
            alg.act(obs)
            bootstrap = learning[min(i+1, 3)]
            alg.process_env_step(obs, torch.ones(2), torch.zeros(2), dict(
                policy_learning_mask=learning[i], policy_bootstrap_mask=bootstrap))
        for name in ("actions", "mu", "sigma", "values", "rewards"):
            getattr(alg.storage, name)[~learning] = torch.nan
        alg.storage.observations["x"][~learning] = torch.nan
        alg.compute_returns(obs)
    before = next(model.actor.parameters()).detach().clone()
    loss = alg.update()
    assert all(math.isfinite(value) for value in loss.values())
    assert adapter.metrics["valid_transitions"] == 6
    assert adapter.metrics["script_or_blend_transitions"] == 2
    assert not torch.equal(before, next(model.actor.parameters()))


def test_actual_deck_support_and_success_do_not_require_the_reference_sequence():
    t = Trial()
    first = t.observe(depth=.12, wheel_x=(.12,-.08), bottom=(t.rise,0.), root_z=t.rise+.33)
    assert t.best("deck_support") > 0. and first["platform_recovery"] > 0.
    assert t.observer.touch_seen[t.lane] and not t.observer.dual_support_seen[t.lane]
    t.observe(depth=.12, wheel_x=.12, bottom=t.rise, root_z=t.rise+.33, vx=0., ticks=121)
    assert t.observer.dual_support_seen[t.lane]
    assert not any(t.reached(name) for name in t.observer.milestones)
    assert t.finish()


def test_losing_support_at_the_end_does_not_count_as_standing_on_top():
    t = Trial()
    upper = dict(depth=.16,wheel_x=.15,bottom=t.rise,root_z=t.rise+.33,vx=0.)
    t.observe(**upper,ticks=121)
    t.observe(**upper,base=(0.,0.,120.))
    assert t.observer.dual_support_seen[t.lane] and not t.finish()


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
    assert patch["platform"]["recovery_practice"]["start_fraction"] == 0.
    assert patch["platform"]["near_start_fraction"] == [0.,0.]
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
