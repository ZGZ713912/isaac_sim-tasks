"""V37 fixed colliders, mastery, transient damping and reward-only contact tests."""
import torch
import pytest

from wheeled_tasks.wheelbipe_port.bump_observer import MasteryObserver, relax_wheel_costs
from wheeled_tasks.wheelbipe_port.mixed_curriculum import JumpObserver, TaskSchedule, validate
from wheeled_tasks.wheelbipe_port.scenario_evaluation import scenario_grid, scenario_override
from wheeled_tasks.wheelbipe_port.training_profile import specification


def schedule(n=4096):
    spec = specification("foundation-jump-v37", 25000)
    validate(spec)
    return TaskSchedule(n, "cpu", 107, spec)


def test_layout_and_mastery():
    s = schedule()
    for key in ("task_fractions", "jump", "control", "real2sim", "step_down", "spin_course"):
        assert s.spec[key] == specification("foundation-jump-v36", 25000)[key]
    t = s.terrain
    c = t.bump_course
    ids = torch.arange(len(s.role))
    s.reset(ids, 3999)
    assert not (t.active & s.mask("bump")).any()
    s.reset(ids, 4000)
    assert not (t.active & c.series & s.mask("bump")).any()
    for k in range(9):
        for group in range(3):
            mask = s.mask("bump") & (c.level_id == k) & (c.group == group)
            assert (mask & c.series).any() and (mask & c.platform).any() and (mask & ~c.series & ~c.platform).any()
            assert torch.allclose(t.terrain_height[mask], torch.full_like(t.terrain_height[mask], .01+.005*k))
    for i in range(21):
        mask = s.mask("bump") & (c.level_id <= c.level) & ~c.series
        c.counts[mask, 0] += 200
        c.counts[mask & (~c.dual if i < 2 else mask), 1] += 190
        c.review(4250+i*250)
        if i == 1:
            assert c.level == 0
    assert c.level == 8 and c.mastered_at is not None
    c.review(c.mastered_at+2000)
    s.reset(ids, c.mastered_at+2000)
    assert c.quality == 1. and (c.series & t.active & s.mask("bump")).any()
    restored = schedule().terrain.bump_course
    restored.load_state_dict(c.state_dict())
    assert restored.level == 8 and torch.equal(restored.counts, c.counts)
    logs = {}
    restored.logs(logs)
    assert logs["BumpCourse/50mm/dual/episodes_total"] > 0


@pytest.mark.parametrize("contact", ["left", "right", "dual"])
def test_crossing(contact):
    spec = specification("foundation-jump-v37")
    cell = next(x for x in scenario_grid("bump", bump_mastery=True) if x["contact"] == contact)
    patch, n = scenario_override(spec, cell, 256)
    spec.update(patch)
    validate(spec)
    s = TaskSchedule(n, "cpu", 107, spec)
    ids = torch.arange(n)
    s.reset(ids, 0)
    t = s.terrain
    lane = s.mask("bump")
    assert t.active[lane].all() and (t.speed[lane] == 1.).all()
    assert (t.bump_course.required.sum(1)[lane] == 1).all()
    b = MasteryObserver(s, .005)
    b.reset(ids)
    xy = torch.zeros(n, 2, 2)
    xy[:, :, 1] = torch.tensor([.22, -.22])
    pair = torch.ones(n, 2)
    z = torch.zeros(n)

    def sample(x, age, tilt=0., missing=False):
        xy[:, :, 0] = x
        bottom = t.support_height(xy)
        if missing:
            bottom[:, 1] = 0.
        b.observe(z+age, xy, z, z+tilt, z+1., z+1., bottom.amin(1), z,
                  leg_reach=.25-bottom, force_z=pair*100., leg_power=pair*10.,
                  wheel_bottom=bottom, wheel_body_x=pair*0., pitch_rate=z, force_along=-pair*20.)

    for i in range(3):
        b.reset(ids)
        b.begin_interval()
        sample(.69, .7)
        sample(.75, .75, tilt=10. if i == 1 else 0.)
        sample(.85, .85, missing=i == 2)
        assert (b.relief[lane] > 0.).all()
        b.begin_interval()
        for j in range(32):
            sample(1.45, 1.45+j*.005)
        assert (b.physical[lane, 0] == (i != 2 or contact == "left")).all()
        assert (b.strip_succeeded[lane, 0] == (i == 0 or (i == 2 and contact == "left"))).all()
        assert b.success_count.max() <= 1.
        assert b.relief.max() == 0.
        assert all(torch.isfinite(x).all() for x in b.reward_terms(z, z, z+1., z+1., z, .02).values())
        t.bump_course.finish(b, lane, lane)
        assert not t.bump_course.counts[:, 1].any()
    terms = {key: z+1. for key in ("action_smoothness_wheel", "wheel_target_saturation")}
    relax_wheel_costs(terms, b, lane)
    assert (terms["action_smoothness_wheel"][lane] == .25).all()
    assert (terms["action_smoothness_wheel"][~lane] == 1.).all()
    assert (terms["wheel_target_saturation"] == 1.).all()


def test_compiled_terrain_and_refusal():
    from wheeled_tasks.wheelbipe_port.terrain_objectives import TerrainObjectives

    s = schedule(512)
    s.reset(torch.arange(512), 4000)
    z = torch.zeros_like(s.height)
    pair = z[:, None].expand(-1, 2).clone()
    xy = torch.stack((pair, pair), 2)
    gravity = torch.stack((z, z, z-1.), 1)
    terrain = TerrainObjectives(s, .005, z+23., max_leg_reach=[.4, .4])
    jump = JumpObserver(s, .005, z+23.)
    observer = torch.compile(terrain.observe, backend="eager", fullgraph=True)
    b = terrain.bump
    b.reset(torch.arange(512))
    mask = s.mask("bump") & s.terrain.active
    for _ in range(2):
        observer(z+5., pair, xy, pair, pair, pair+100., s.height, z, gravity,
                 z, z+1., z, z, None, jump, leg_reach=pair+.25, leg_power=pair,
                 wheel_body_x=pair, pitch_rate=z, force_along=pair)
    assert mask.any() and torch.equal(b.pre_stall_count, mask.float())
    assert (b.refusal[mask] > 0).all()
    assert "BumpCourse/50mm/dual/strict_total" in terrain.metrics()


def test_only_command_changes_relax_damping():
    from types import SimpleNamespace
    from wheeled_tasks.wheelbipe_port.bump_observer import command_relief

    osc = SimpleNamespace(flat_lanes=torch.tensor([True, True, True, False]),
                          command_ticks=torch.tensor([5, 10, -1, 10]), previous_command=torch.zeros(4, 4))
    cmd = torch.tensor([[1., 0., 0.], [0., 0., -4.], [1., 0., 0.], [2., 0., 0.]])
    remaining = command_relief(osc, cmd, torch.zeros(4), .02)
    assert torch.equal(remaining > 0., torch.tensor([True, True, False, False]))
    osc.previous_command[:, :3] = cmd
    for _ in range(8):
        remaining = command_relief(osc, cmd, remaining, .02)
    assert remaining.max() < 1.e-6


def test_series_requires_all_four_and_clean_finish():
    spec = specification("foundation-jump-v37")
    cell = next(x for x in scenario_grid("bump", bump_mastery=True)
                if x["layout"] == "series" and x["contact"] == "dual")
    patch, n = scenario_override(spec, cell, 128)
    spec.update(patch)
    s = TaskSchedule(n, "cpu", 107, spec)
    s.reset(torch.arange(n), 0)
    lane = s.mask("bump")
    b = MasteryObserver(s, .005)
    c = b.course
    assert (c.required[lane].sum(1) == 4).all()
    b.physical[:, :3] = True
    c.finish(b, lane, ~lane)
    assert c.counts[:, 1].sum() == 0
    b.physical[:, 3] = True
    c.finish(b, lane, ~lane)
    assert c.counts[:, 1].sum() == 128
    assert c.counts[:, 2].sum() == 0


def test_v37_world_randomized_gimbal_spin_decoupling_and_limits():
    import math
    from types import SimpleNamespace
    from wheeled_tasks.wheelbipe_port.spin_course import (
        GimbalScan, MODE_WORLD_LOCK, MODE_WORLD_SLEW, MODE_WORLD_SCAN,
        MODE_TORQUE_BURST, MODE_PASSIVE_DRAG, MODE_CHASSIS_FOLLOW,
    )

    spec_v36 = specification("foundation-jump-v36", 25000)
    spec_v37 = specification("foundation-jump-v37", 25000)
    assert spec_v36["gimbal_scan"].get("mode", "chassis_sine") == "chassis_sine"
    assert spec_v37["gimbal_scan"]["mode"] == "world_randomized"
    assert spec_v37["gimbal_scan"]["motor_model"] == "LK_MG4010E_i10"
    assert spec_v37["gimbal_scan"]["hardware_max_torque_nm"] == [4.5, 4.5]
    assert specification("foundation-jump-v37", 12500)["gimbal_scan"]["ramp"] == [1000, 6000]

    n = 512
    s = TaskSchedule(n, "cpu", 107, spec_v37)
    ids = torch.arange(n)
    s.reset(ids, 24999)

    q = torch.zeros(n, 2)
    dq = torch.zeros(n, 2)
    quat = torch.zeros(n, 4)
    quat[:, 0] = 1.
    ang_vel_b = torch.zeros(n, 3)
    grav_b = torch.zeros(n, 3)
    grav_b[:, 2] = -1.
    applied = {}

    def write_joint_state(pos, vel, joint_ids, env_ids):
        q[env_ids] = pos
        dq[env_ids] = vel

    def set_effort(torque, joint_ids):
        applied["torque"] = torque.clone()
        applied["ids"] = list(joint_ids)

    robot = SimpleNamespace(
        cad_joint_names=["M_joint1", "M_joint2"],
        data=SimpleNamespace(
            joint_pos=q, joint_vel=dq,
            root_quat_w=quat, root_ang_vel_b=ang_vel_b, projected_gravity_b=grav_b,
        ),
        write_joint_state_to_sim=write_joint_state,
        set_joint_effort_target=set_effort,
    )

    scan = GimbalScan(robot, s)
    scan.reset(ids)
    # Full-circle yaw and safe pitch reset poses written to sim.
    assert q[:, 0].min() < -2.5 and q[:, 0].max() > 2.5
    assert q[:, 1].min() >= -0.3001 and q[:, 1].max() <= 0.3501

    # Update 0 (pre-ramp): pure world_lock active from step 0 so spin is decoupled immediately.
    # Rotate chassis by +1.2 rad at +15 rad/s while turret holds world heading (dq_yaw = -15 rad/s).
    chassis_yaw = 1.2
    quat[:, 0] = math.cos(chassis_yaw / 2.)
    quat[:, 3] = math.sin(chassis_yaw / 2.)
    ang_vel_b[:, 2] = 15.0
    q[:, 0] = torch.remainder(scan.init_world_yaw - chassis_yaw + math.pi, 2. * math.pi) - math.pi
    dq[:, 0] = -15.0
    scan.apply(torch.full((n,), 3.0), 0)
    assert (scan.last_mode == MODE_WORLD_LOCK).all()
    assert scan.error[:, 0].abs().max() < 1e-5
    assert scan.last_world_yaw_vel.abs().max() < 1e-5

    # If turret mistakenly co-rotates with chassis (dq_yaw = 0, world_yaw_vel = +15 rad/s),
    # world-frame servo must apply strong negative torque to oppose co-rotation (capped <= 4.5 Nm).
    dq[:, 0] = 0.0
    scan.apply(torch.full((n,), 3.0), 0)
    assert (applied["torque"][:, 0] < -2.5).all()
    assert applied["torque"].abs().max() <= 6.0

    # Pitch tilt stabilization sign check: chassis nose up +0.2 rad at q_yaw=0 requires q_pitch = -0.2.
    q[:, 0] = 0.0
    q[:, 1] = 0.0
    dq.zero_()
    ang_vel_b.zero_()
    quat[:, 0] = 1.0
    quat[:, 3] = 0.0
    scan.init_pitch.zero_()
    grav_b[:, 0] = -math.sin(0.2)
    grav_b[:, 1] = 0.0
    grav_b[:, 2] = -math.cos(0.2)
    scan.apply(torch.full((n,), 0.1), 0)
    assert torch.allclose(scan.error[:, 1], torch.full((n,), -0.2), atol=1e-4)

    # Full disturbance at update 24999 exercises all 6 modes and stays finite & bounded.
    seen_modes = set()
    for t in (1.5, 2.5, 4.0, 6.0):
        scan.apply(torch.full((n,), t), 24999)
        assert torch.isfinite(applied["torque"]).all()
        assert applied["torque"].abs().max() <= 6.0
        seen_modes.update(scan.last_mode.tolist())
    assert {MODE_WORLD_LOCK, MODE_WORLD_SLEW, MODE_WORLD_SCAN,
            MODE_TORQUE_BURST, MODE_PASSIVE_DRAG, MODE_CHASSIS_FOLLOW}.issubset(seen_modes)

    # High-speed motoring droop above 36 rad/s cuts motoring torque cleanly.
    drooped = scan._speed_droop(torch.tensor([[4.5, -4.5]]), torch.tensor([[38.0, 38.0]]))
    assert drooped[0, 0] == pytest.approx(0.0)
    assert drooped[0, 1] == pytest.approx(-4.5)

    # TensorBoard logging exposes all V37 gimbal telemetry tags.
    logs = {}
    scan.log(logs)
    for tag in ("Gimbal/yaw_mae_rad", "Gimbal/pitch_mae_rad",
                "Gimbal/yaw_torque_abs_nm", "Gimbal/pitch_torque_abs_nm",
                "Gimbal/yaw_torque_peak_nm", "Gimbal/pitch_torque_peak_nm",
                "Gimbal/spin_world_yaw_vel_abs_rad_s", "Gimbal/spin_rel_yaw_vel_abs_rad_s",
                "Gimbal/disturbance_scale"):
        assert tag in logs and torch.isfinite(logs[tag])
