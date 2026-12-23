"""Fast-forward jump curriculum and measured speed at takeoff and touchdown."""
import pytest
import torch

from wheeled_tasks.wheelbipe_port.jump_objectives import JumpPhysics
from wheeled_tasks.wheelbipe_port.mixed_curriculum import JumpObserver, TaskSchedule, validate
from wheeled_tasks.wheelbipe_port.scenario_evaluation import scenario_grid, scenario_override
from wheeled_tasks.wheelbipe_port.training_profile import (
    REAL2SIM_V33_PROFILE, REAL2SIM_V34_PROFILE, phase_for_update, specification,
)


def test_speed_curriculum_and_retained_tasks():
    spec = specification(REAL2SIM_V34_PROFILE)
    validate(spec)
    previous = specification(REAL2SIM_V33_PROFILE)
    for key in ("task_fractions", "control", "high_jump", "gimbal_scan", "spin_course"):
        assert spec[key] == previous[key]
    assert spec["real2sim"] == "contracts/wheelbipe_real2sim_v34.json"
    assert previous["real2sim"] == "contracts/wheelbipe_real2sim_v32.json"
    assert spec["jump"]["active_sequence"]["air_course"]["strict_push_ramp"] == [8000, 14000]
    assert spec["jump"]["active_sequence"]["air_course"]["extension_lead_s"] == pytest.approx(.18)
    assert spec["jump"]["active_sequence"]["air_course"]["post_apex_s"] == pytest.approx(.02)
    assert spec["jump"]["apex_tuck_hold_seconds"] == pytest.approx(.04)
    assert spec["jump"]["sequence_objective"]["tuck_hold_s"] == pytest.approx(.04)
    assert spec["jump"]["sequence_objective"]["extension_lead_s"] == pytest.approx(.12)
    assert spec["jump"]["sequence_objective"]["minimum_reextension_m"] == pytest.approx(.025)
    assert "strict_push_ramp" not in previous["jump"]["active_sequence"]["air_course"]
    assert previous["jump"]["active_sequence"]["air_course"]["extension_lead_s"] == pytest.approx(.22)
    assert previous["jump"]["active_sequence"]["air_course"]["post_apex_s"] == pytest.approx(.03)
    assert spec["bump"]["lane_heights_m"][0] == pytest.approx(.02)
    assert spec["bump"]["reflex_reward"]["mount_bonus"] == pytest.approx(.45)
    assert "reflex_reward" not in previous["bump"]
    half = specification(REAL2SIM_V34_PROFILE, 12500)
    assert half["fast_forward_jump"]["ramp"] == [6000, 9500]
    assert half["jump"]["active_sequence"]["air_course"]["strict_push_ramp"] == [4000, 7000]
    assert half["bump"]["unlock"]["start_update"] == 2000
    assert half["bump"]["unlock"]["full_update"] == 8500
    s = TaskSchedule(1536, "cpu", 107, spec)
    ids = torch.arange(len(s.role))
    for update, ceiling in ((11999, 0.), (12000, 2.), (17000, 2.5), (19000, 2.7)):
        s.reset(ids, update)
        fast = s.fast_jump_vx > 0.
        phase = phase_for_update(update, spec)
        cmd, _ = s.update_commands(torch.zeros_like(s.height), phase)
        if ceiling == 0.:
            assert not fast.any()
            continue
        assert not fast[~s.mask("jump")].any()
        assert .25 < fast.sum()/s.mask("jump").sum() < .45
        assert cmd[fast, 0].max() == pytest.approx(ceiling)
        assert (cmd[fast, 0] >= 2.).all()
        assert not s.handover_active[fast].any()
        assert s.delay[fast].min() >= 1.8 and s.delay[fast].max() <= 2.2
        target = cmd[fast, 0].clone()
        cmd, _ = s.update_commands(torch.full_like(s.height, 5.5), phase)
        assert torch.equal(cmd[fast, 0], target)
    assert (target == 2.5).any()
    assert (target == 2.7).any()


def test_fast_jump_capture_and_evaluation():
    spec = specification(REAL2SIM_V34_PROFILE)
    grid = scenario_grid("fast_jump", tasks=spec["tasks"])
    cell = next(c for c in grid if c["command"][0] == 2.5 and c["apex"] == .55)
    patch, count = scenario_override(spec, cell, 12)
    spec.update({key: value for key, value in patch.items() if key != "jump"})
    spec["jump"].update(patch["jump"])
    s = TaskSchedule(count, "cpu", 107, spec)
    ids = torch.arange(count)
    s.reset(ids, 24999)
    o = JumpObserver(s, .005, torch.full_like(s.height, 23.))
    fast = s.mask("jump")
    assert (s.fast_jump_vx[fast] == 2.5).all()
    v = o.sequence.values
    z = torch.zeros_like(s.height)
    clear = torch.ones(count, 2)*.02
    gravity = torch.stack((z, z, z-1.), 1)
    physics = JumpPhysics(z+.4, z+1., clear*0., torch.zeros(count, 4),
                          torch.zeros(count, 4), z+.2, pitch_rate=z, pitch_momentum=z,
                          forward_speed=z+2.5)
    empty = fast & False
    o.sequence.measure(o, s.delay-.005, empty, empty, empty, fast, clear*0, z, gravity, physics)
    assert (v["fast_runup_vx"][fast] == 2.5).all()
    physics.forward_speed = z+1.7
    o.sequence.measure(o, s.delay+.4, fast, empty, fast, empty, clear, z, gravity, physics)
    assert (v["fast_release_vx"][fast] == 1.7).all()
    physics.forward_speed = z+2.5
    o.sequence.measure(o, s.delay+.45, fast, empty, empty, empty, clear, z, gravity, physics)
    assert (v["fast_release_vx"][fast] == 1.7).all()
    o.flown[fast] = True
    o.landed[fast] = True
    o.sequence.after_observe(o, empty, fast, clear+.2, clear, physics)
    assert (v["fast_touch_vx"][fast] == 2.5).all()
    o.sequence.record_outcomes(o, fast, empty)
    logs = o.sequence.metrics()
    prefix = "JumpSequence/jump/"
    assert logs[prefix+"over_2_5_requested_episodes_total"] == 12
    assert logs[prefix+"over_2_5_speed_launch_fraction"] == 0.
    assert logs[prefix+"over_2_5_release_vx_mean_m_s"] == pytest.approx(1.7)
    assert logs[prefix+"strict_push_mean"] == pytest.approx(1.0)


def test_jump_cold_start_ramp_restores_early_gradient_and_tightens_late():
    spec = specification(REAL2SIM_V34_PROFILE)
    s = TaskSchedule(32, "cpu", 107, spec)
    ids = torch.arange(len(s.role))
    jump = s.mask("jump")
    assert jump.any()
    mass = torch.full_like(s.height, 23.)
    o = JumpObserver(s, .005, mass)
    z = torch.zeros_like(s.height)
    gravity = torch.stack((z, z, z-1.), 1)
    legs = torch.full((len(z), 2), .25)

    # Early cold-start (update=0): strict_push == 0 -> V31-like O(v^2) push gradient & basic support liftoff.
    s.reset(ids, 0)
    o.reset(ids)
    assert (o.sequence.course.strict_push[jump] == 0.).all()
    o.begin_interval()
    for step in range(8):
        age = s.delay + .30 + step * .005
        vz = z + .25
        fz = torch.full((len(z), 2), 140.)
        physics = JumpPhysics(z+.30, vz, fz, torch.zeros(len(z), 4), torch.zeros(len(z), 4),
                              z+.15, pitch_rate=z, wheel_body_x=torch.zeros(len(z), 2),
                              pitch_momentum=z, forward_speed=z)
        o.observe(age, z+.30, torch.stack((z, z, vz), 1), gravity, torch.zeros(len(z), 2),
                  fz, z, leg_lengths=legs, physics=physics)
    early_push = o.sequence.values["interval_push_payment"][jump].mean().item()
    assert early_push > .05  # V31 O(v^2) signal (~0.093 at 0.25 m/s), vs 0.0 under strict earned_push.
    # Liftoff after 40 ms of air with valid basic bilateral push confirms flown=True during cold start.
    for step in range(10):
        age = s.delay + .34 + step * .005
        vz = z + .80
        physics = JumpPhysics(z+.35, vz, torch.zeros(len(z), 2), torch.zeros(len(z), 4), torch.zeros(len(z), 4),
                              z+.20, pitch_rate=z, wheel_body_x=torch.zeros(len(z), 2),
                              pitch_momentum=z, forward_speed=z)
        o.observe(age, z+.35, torch.stack((z, z, vz), 1), gravity, torch.full((len(z), 2), .05),
                  torch.zeros(len(z), 2), z, leg_lengths=legs, physics=physics)
    assert o.sequence.values["supported_launch"][jump].all()
    assert o.flown[jump].all()

    # Mid-ramp before strict >= 0.8 (update=12000, strict=2/3): support_valid still uses basic bilateral push.
    s.reset(ids, 12000)
    o.reset(ids)
    assert torch.allclose(o.sequence.course.strict_push[jump], torch.full_like(o.sequence.course.strict_push[jump], 2. / 3.))
    o.begin_interval()
    for step in range(8):
        age = s.delay + .30 + step * .005
        vz = z + .25
        fz = torch.full((len(z), 2), 140.)
        physics = JumpPhysics(z+.30, vz, fz, torch.zeros(len(z), 4), torch.zeros(len(z), 4),
                              z+.15, pitch_rate=z, wheel_body_x=torch.zeros(len(z), 2),
                              pitch_momentum=z, forward_speed=z)
        o.observe(age, z+.30, torch.stack((z, z, vz), 1), gravity, torch.zeros(len(z), 2),
                  fz, z, leg_lengths=legs, physics=physics)
    for step in range(10):
        age = s.delay + .34 + step * .005
        vz = z + .80
        physics = JumpPhysics(z+.35, vz, torch.zeros(len(z), 2), torch.zeros(len(z), 4), torch.zeros(len(z), 4),
                              z+.20, pitch_rate=z, wheel_body_x=torch.zeros(len(z), 2),
                              pitch_momentum=z, forward_speed=z)
        o.observe(age, z+.35, torch.stack((z, z, vz), 1), gravity, torch.full((len(z), 2), .05),
                  torch.zeros(len(z), 2), z, leg_lengths=legs, physics=physics)
    assert o.sequence.values["supported_launch"][jump].all()
    assert o.flown[jump].all()

    # Late stage (update=14000): strict_push == 1 -> zero-work passive bounce earns 0 and cannot confirm launch.
    s.reset(ids, 14000)
    o.reset(ids)
    assert (o.sequence.course.strict_push[jump] == 1.).all()
    o.begin_interval()
    for step in range(8):
        age = s.delay + .30 + step * .005
        vz = z + .25
        fz = torch.full((len(z), 2), 140.)
        physics = JumpPhysics(z+.30, vz, fz, torch.zeros(len(z), 4), torch.zeros(len(z), 4),
                              z+.15, pitch_rate=z, wheel_body_x=torch.zeros(len(z), 2),
                              pitch_momentum=z, forward_speed=z)
        o.observe(age, z+.30, torch.stack((z, z, vz), 1), gravity, torch.zeros(len(z), 2),
                  fz, z, leg_lengths=legs, physics=physics)
    late_push = o.sequence.values["interval_push_payment"][jump].mean().item()
    assert late_push == 0.
    for step in range(10):
        age = s.delay + .34 + step * .005
        vz = z + .80
        physics = JumpPhysics(z+.35, vz, torch.zeros(len(z), 2), torch.zeros(len(z), 4), torch.zeros(len(z), 4),
                              z+.20, pitch_rate=z, wheel_body_x=torch.zeros(len(z), 2),
                              pitch_momentum=z, forward_speed=z)
        o.observe(age, z+.35, torch.stack((z, z, vz), 1), gravity, torch.full((len(z), 2), .05),
                  torch.zeros(len(z), 2), z, leg_lengths=legs, physics=physics)
    assert not o.sequence.values["supported_launch"][jump].any()
    assert not o.flown[jump].any()


def test_jump_tuck_progressive_strictness_and_relaxed_post_apex_window():
    spec = specification(REAL2SIM_V34_PROFILE)
    s = TaskSchedule(32, "cpu", 107, spec)
    ids = torch.arange(len(s.role))
    jump = s.mask("jump")
    mass = torch.full_like(s.height, 23.)
    o = JumpObserver(s, .005, mass)
    z = torch.zeros_like(s.height)
    gravity = torch.stack((z, z, z - 1.), 1)
    release_legs = torch.full((len(z), 2), .36)

    def launch_at(update):
        s.reset(ids, update)
        o.reset(ids)
        o.begin_interval()
        for step in range(14):
            age = s.delay + .18 + step * .005
            vz = z + .1 * step
            fz = torch.full((len(z), 2), 350.)
            physics = JumpPhysics(z + .32, vz, fz, torch.full((len(z), 4), 30.),
                                  torch.full((len(z), 4), 6.), z + .16, pitch_rate=z,
                                  wheel_body_x=torch.zeros(len(z), 2), pitch_momentum=z, forward_speed=z)
            o.observe(age, z + .32, torch.stack((z, z, vz), 1), gravity, torch.zeros(len(z), 2),
                      fz, z, leg_lengths=release_legs, physics=physics)
        o.begin_interval()
        for step in range(8):
            age = s.delay + .26 + step * .005
            vz = z + 1.2
            physics = JumpPhysics(z + .44, vz, torch.zeros(len(z), 2), torch.zeros(len(z), 4),
                                  torch.zeros(len(z), 4), z + .24, pitch_rate=z,
                                  wheel_body_x=torch.zeros(len(z), 2), pitch_momentum=z, forward_speed=z)
            o.observe(age, z + .44, torch.stack((z, z, vz), 1), gravity, torch.full((len(z), 2), .22),
                      torch.zeros(len(z), 2), z, leg_lengths=release_legs, physics=physics)
        assert o.flown[jump].all()

    # 1) hold_share & apex_deficit_cost gated by strict_push: at u=7500 (stage hold_share=0.4, strict=0),
    #    no release bonus is withheld and straight-legged apex gets zero deficit penalty.
    launch_at(7500)
    v = o.sequence.values
    assert (o.sequence.course.hold_share[jump] == 0.).all()
    assert (v["held_release"][jump] == 0.).all()
    assert (v["interval_release_bonus"][jump] > 0.).all()
    o.begin_interval()
    for step in range(2):
        age = s.delay + .32 + step * .005
        vz = z + (.2 if step == 0 else -.1)
        physics = JumpPhysics(z + .52, vz, torch.zeros(len(z), 2), torch.zeros(len(z), 4),
                              torch.zeros(len(z), 4), z + .30, pitch_rate=z,
                              wheel_body_x=torch.zeros(len(z), 2), pitch_momentum=z, forward_speed=z)
        o.observe(age, z + .52, torch.stack((z, z, vz), 1), gravity, torch.full((len(z), 2), .25),
                  torch.zeros(len(z), 2), z, leg_lengths=release_legs, physics=physics)
    assert (v["interval_milestones"][jump] == 0.).all()

    # 2) Post-apex tuck_peak_bonus & unilateral air_shapes ladder:
    #    At u=7500 (strict=0), folding one leg earns unilateral shape > 0, and folding after apex earns full peak bonus.
    one_leg = torch.stack((z + .24, z + .36), -1)
    _, tuck_early, _ = o.sequence.course.air_shapes(o, one_leg, release_legs, torch.ones_like(z))
    assert (tuck_early[jump] > 0.).all()
    o.begin_interval()
    tucked = torch.full((len(z), 2), .24)
    physics = JumpPhysics(z + .50, z - .2, torch.zeros(len(z), 2), torch.zeros(len(z), 4),
                          torch.zeros(len(z), 4), z + .28, pitch_rate=z,
                          wheel_body_x=torch.zeros(len(z), 2), pitch_momentum=z, forward_speed=z)
    o.observe(s.delay + .335, z + .50, torch.stack((z, z, z - .2), 1), gravity, torch.full((len(z), 2), .25),
              torch.zeros(len(z), 2), z, leg_lengths=tucked, physics=physics)
    assert torch.allclose(v["interval_milestones"][jump], torch.full_like(v["interval_milestones"][jump], .8))

    # 3) At u=14000 (strict=1), V32 strict behavior is fully restored:
    #    hold_share=0.6 withheld, straight apex penalized, unilateral shape=0, post-apex fold earns 0 peak bonus.
    launch_at(14000)
    assert torch.allclose(o.sequence.course.hold_share[jump], torch.full_like(o.sequence.course.hold_share[jump], .6))
    assert torch.allclose(v["interval_release_bonus"][jump] * .6, v["held_release"][jump] * .4)
    o.begin_interval()
    for step in range(2):
        age = s.delay + .32 + step * .005
        vz = z + (.2 if step == 0 else -.1)
        physics = JumpPhysics(z + .52, vz, torch.zeros(len(z), 2), torch.zeros(len(z), 4),
                              torch.zeros(len(z), 4), z + .30, pitch_rate=z,
                              wheel_body_x=torch.zeros(len(z), 2), pitch_momentum=z, forward_speed=z)
        o.observe(age, z + .52, torch.stack((z, z, vz), 1), gravity, torch.full((len(z), 2), .25),
                  torch.zeros(len(z), 2), z, leg_lengths=release_legs, physics=physics)
    assert (v["interval_milestones"][jump] < -.7).all()
    _, tuck_late, _ = o.sequence.course.air_shapes(o, one_leg, release_legs, torch.ones_like(z))
    assert (tuck_late[jump] == 0.).all()
    o.begin_interval()
    physics = JumpPhysics(z + .50, z - .2, torch.zeros(len(z), 2), torch.zeros(len(z), 4),
                          torch.zeros(len(z), 4), z + .28, pitch_rate=z,
                          wheel_body_x=torch.zeros(len(z), 2), pitch_momentum=z, forward_speed=z)
    o.observe(s.delay + .335, z + .50, torch.stack((z, z, z - .2), 1), gravity, torch.full((len(z), 2), .25),
              torch.zeros(len(z), 2), z, leg_lengths=tucked, physics=physics)
    assert (v["interval_milestones"][jump] == 0.).all()

    # 4) Relaxed shaping window (post_apex_s=0.02, extension_lead_s=0.18) clears a modest 0.25 m clearance jump
    #    without premature deploy collision, while formal extension_started stays gated at 0.12 s.
    launch_at(14000)
    o.begin_interval()
    for step in range(14):
        age = s.delay + .30 + step * .005
        vz = z + (.3 if step < 8 else -.05 * (step - 7))
        physics = JumpPhysics(z + .54, vz, torch.zeros(len(z), 2), torch.zeros(len(z), 4),
                              torch.zeros(len(z), 4), z + .28, pitch_rate=z,
                              wheel_body_x=torch.zeros(len(z), 2), pitch_momentum=z, forward_speed=z)
        o.observe(age, z + .54, torch.stack((z, z, vz), 1), gravity, torch.full((len(z), 2), .25),
                  torch.zeros(len(z), 2), z, leg_lengths=tucked, physics=physics)
    assert v["hold_ready"][jump].all()
    assert not v["deploy"][jump].any()
    assert not o.extension_started[jump].any()


def test_bump_reflex_forward_swing_and_antistall():
    from wheeled_tasks.wheelbipe_port.terrain_objectives import BumpObserver

    spec = specification(REAL2SIM_V34_PROFILE)
    s = TaskSchedule(64, "cpu", 107, spec)
    ids = torch.arange(len(s.role))
    s.reset(ids, 24999)
    t = s.terrain
    b_ids = t.ids["bump"]
    assert len(b_ids) > 0
    assert t.limits(3999)["bump"] == 0.
    assert t.limits(4000)["bump"] == pytest.approx(.02)
    assert t.limits(17000)["bump"] == pytest.approx(.07)
    assert (t.start_x[b_ids] >= -.30).all() and (t.start_x[b_ids] <= .20).all()

    def run_strip(wheel_bx_mount, motor_work=True, stall_before=False):
        b = BumpObserver(s, .005)
        b.reset(ids)
        z = torch.zeros_like(s.height)
        xy = z.new_zeros(len(z), 2, 2)
        xy[:, :, 1] = torch.tensor([.22, -.22])
        left = t.strip_offsets[:, 0] > 0
        side = torch.stack((left, ~left), 1)
        h = t.terrain_height[:, None]
        power = torch.ones_like(xy[..., 0]) * (120. if motor_work else 0.)
        tuck_total = torch.zeros_like(s.height)
        prog_total = torch.zeros_like(s.height)
        events_total = torch.zeros_like(s.height)
        if stall_before:
            xy[:, :, 0] = t.start_x[:, None]
            b.begin_interval()
            b.observe(z + 5.0, xy, z, z, z + .05, z + .85, z, z,
                      leg_reach=torch.full((len(z), 2), .27),
                      force_z=torch.full((len(z), 2), 110.), leg_power=power * 0.,
                      wheel_bottom=torch.zeros(len(z), 2), wheel_body_x=torch.zeros(len(z), 2),
                      pitch_rate=z, force_along=torch.zeros(len(z), 2))
            terms = b.reward_terms(z, z, z + .05, z + .85, z, .02)
            return b, terms["bump_tuck"] * .02, terms["bump_progress"] * .02, terms["bump_events"] * .02

        # Trajectory: entry -> impact -> active retract -> forward wheel swing onto top -> top load -> cross & restore.
        steps = [
            (.68, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            (.74, 0.0, 0.0, -50.0, -0.05, -6.0, 1.2),   # curb impact, wheel dragged back, nose-down pitch
            (.76, 0.6, 0.5, -20.0, -0.02, -6.0, 0.8),   # active unilateral retract
            (.82, 0.9, 1.0, 0.0, wheel_bx_mount, -4.0, 0.3),  # wheel swings forward onto curb lip
            (.95, 0.9, 1.0, 0.0, 0.02, -1.0, 0.0),      # loaded on top of curb, pitch arrested
            (1.60, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),       # crossed & leg restored
        ]
        for k, (x_val, tuck_f, bot_f, fx_val, wbx_val, pitch_val, wy_val) in enumerate(steps):
            b.begin_interval()
            xy[:, :, 0] = x_val
            reach = .27 - side * h * tuck_f
            wb = side * h * bot_f
            wbx = side * wbx_val
            fa = side * fx_val
            fz = torch.where(side & (k == 2), torch.full_like(h, 0.), torch.full_like(h, 90.))
            b.observe(z + .8 + k * .06, xy, z, z + pitch_val, z + .85, z + .85, z, z,
                      leg_reach=reach, force_z=fz, leg_power=power,
                      wheel_bottom=wb, wheel_body_x=wbx, pitch_rate=z + wy_val, force_along=fa)
            terms = b.reward_terms(z, z + pitch_val, z + .85, z + .85, z, .02)
            tuck_total += terms["bump_tuck"] * .02
            prog_total += terms["bump_progress"] * .02
            events_total += terms["bump_events"] * .02
        return b, tuck_total, prog_total, events_total

    b_stall, _, prog_stall, ev_stall = run_strip(0.05, stall_before=True)
    assert (prog_stall[b_ids] == 0.).all()
    assert b_stall.pre_stalled[b_ids].all()
    assert (ev_stall[b_ids] < -.5).all()

    b_fwd, tuck_fwd, prog_fwd, ev_fwd = run_strip(wheel_bx_mount=0.05, motor_work=True)
    b_back, tuck_back, _, _ = run_strip(wheel_bx_mount=-0.06, motor_work=True)
    b_passive, _, _, _ = run_strip(wheel_bx_mount=0.05, motor_work=False)

    assert b_fwd.impacted[b_ids, 0].all()
    assert b_fwd.strip_succeeded[b_ids, 0].all()
    assert not b_passive.strip_succeeded[b_ids, 0].any()
    assert (b_fwd.best_mount[b_ids, 0] > b_back.best_mount[b_ids, 0] + .2).all()
    assert (tuck_fwd[b_ids] > tuck_back[b_ids]).all()
    assert (prog_fwd[b_ids] > 1.0).all()
    assert (ev_fwd[b_ids] == 1.0).all()


def test_v34_real2sim_imu_lever_arm_and_ekf_noise_contract():
    from wheeled_tasks.wheelbipe_port import real2sim
    from wheeled_tasks.wheelbipe_port.ekf_observation import EkfImuObservation

    spec = specification(REAL2SIM_V34_PROFILE)
    r2s = real2sim.load(spec["real2sim"])
    imu = r2s["imu_ekf"]
    assert imu["sensor_position_body_m"] == pytest.approx([0.02744, -0.0089, -0.124])
    assert imu["ekf_measurement_noise"] == {"nominal": 20.0, "range": [5.0, 50.0]}
    assert imu["ekf_process_noise"]["nominal"] == pytest.approx(2.0e-4)

    obs_nom = EkfImuObservation(r2s, count=8, device="cpu", dt=0.005, amplitude=0.0)
    torch.testing.assert_close(obs_nom.r_nom[0], torch.tensor([0.02744, -0.0089, -0.124]))
    torch.testing.assert_close(obs_nom.r_meas, torch.full((8,), 20.0))

    obs_dr = EkfImuObservation(r2s, count=64, device="cpu", dt=0.005, amplitude=1.0)
    assert float(obs_dr.r_meas.min()) >= 5.0 - 1e-5
    assert float(obs_dr.r_meas.max()) <= 50.0 + 1e-5


def test_v34_real2sim_wheel_and_leg_delay_robustness_contract():
    from wheeled_tasks.wheelbipe_port import real2sim

    v34_spec = specification(REAL2SIM_V34_PROFILE)
    v33_spec = specification(REAL2SIM_V33_PROFILE)
    r34 = real2sim.load(v34_spec["real2sim"])
    r33 = real2sim.load(v33_spec["real2sim"])

    wg34 = r34["wheel_ground_dynamics"]
    wg33 = r33["wheel_ground_dynamics"]
    assert wg33["extra_actuation_delay_ms"] == {"nominal": 0.9, "range": [0.5, 2.5]}
    assert "shared_bus_delay" not in wg33
    assert wg34["extra_actuation_delay_ms"] == {"nominal": 0.9, "range": [0.5, 7.5]}
    assert wg34["torque_time_constant_ms"] == {"nominal": 1.45, "range": [1.0, 4.0]}
    assert wg34["feedback_age_ms"] == {"nominal": 2.1, "range": [1.0, 4.5]}
    assert wg34["shared_bus_delay"] is True
    assert wg34["per_wheel_delay_jitter_ms"] == pytest.approx(0.5)

    leg34 = r34["leg_feedback"]["real_parameters"]
    assert leg34["actuation_delay_ms"]["nominal"] == [3.16, 4.66, 4.66, 4.91]
    assert leg34["actuation_delay_ms"]["range"] == [3.0, 9.5]
    assert leg34["feedback_age_ms"] == {"nominal": 1.59, "range": [1.0, 4.5]}
    assert leg34["policy_action_delay_ms"] == {"nominal": 5.06, "range": [4.0, 9.0]}

    nom = real2sim.WheelGroundDynamics(r34, 8, "cpu", 0.005, 0.0)
    torch.testing.assert_close(nom.delay_ms, torch.full((8, 2), 0.9))
    torch.testing.assert_close(nom.age_ms, torch.full((8, 2), 2.1))
    assert nom.summary()["shared_bus_delay"] is True

    torch.manual_seed(42)
    dr = real2sim.WheelGroundDynamics(r34, 1024, "cpu", 0.005, 1.0)
    assert float(dr.delay_ms.min()) >= 0.5 - 1e-6 and float(dr.delay_ms.max()) <= 7.5 + 1e-6
    assert float(dr.age_ms.min()) >= 1.0 - 1e-6 and float(dr.age_ms.max()) <= 4.5 + 1e-6
    assert float(dr.tau_ms.min()) >= 1.0 - 1e-6 and float(dr.tau_ms.max()) <= 4.0 + 1e-6
    # Shared CAN0 bus keeps L/R wheel delay tightly coupled (<= 2 * 0.5 ms jitter, high symmetric coverage).
    assert float((dr.delay_ms[:, 0] - dr.delay_ms[:, 1]).abs().max()) <= 1.0 + 1e-5
    assert float((dr.delay_ms.amin(dim=1) >= 5.5).float().mean()) > 0.20

    # Mixed nominal/DR tensor amplitude broadcasts cleanly (matching WheelbipePortEnv lane masking).
    amp = torch.tensor([[0.0], [1.0], [0.0], [1.0]])
    mixed = real2sim.WheelGroundDynamics(r34, 4, "cpu", 0.005, amp)
    torch.testing.assert_close(mixed.delay_ms[[0, 2]], torch.full((2, 2), 0.9))
    assert float((mixed.delay_ms[[1, 3], 0] - mixed.delay_ms[[1, 3], 1]).abs().max()) <= 1.0 + 1e-5


def test_v34_body_ringing_band_and_pitch_wheel_gain_regularization():
    from copy import deepcopy
    from importlib.metadata import PackageNotFoundError, version
    from wheeled_tasks.wheelbipe_port.body_ringing import BodyRingingObjectives
    from wheeled_tasks.wheelbipe_port.roll_gain_regularization import (
        attach_roll_gain_regularization,
        validate_pitch_wheel_gain_regularization,
    )

    v33 = specification(REAL2SIM_V33_PROFILE)
    v34 = specification(REAL2SIM_V34_PROFILE)
    assert v33["body_ringing"]["bands_hz"] == [[1.0, 5.5], [5.5, 14.0]]
    assert v33["body_ringing"]["reward_weights"]["wheel_common_ringing"] == pytest.approx(-0.5)
    assert "pitch_wheel_gain_regularization" not in v33

    assert v34["body_ringing"]["bands_hz"] == [[1.0, 5.5], [5.5, 18.0]]
    assert v34["body_ringing"]["reward_weights"]["wheel_common_ringing"] == pytest.approx(-0.85)
    assert v34["body_ringing"]["reward_weights"]["chassis_pitch_ringing"] == pytest.approx(-0.85)
    ringing = BodyRingingObjectives(v34["body_ringing"], 4, 0.005, 0.02, "cpu")
    assert "BodyRinging/5.5-18Hz/wheel_common_nm_rms" in ringing.take_metrics()

    pw_cfg = deepcopy(v34["pitch_wheel_gain_regularization"])
    validate_pitch_wheel_gain_regularization(pw_cfg, valid_tasks=v34["tasks"])
    bad = deepcopy(pw_cfg)
    bad["freq_hz_range"] = [9.0, 26.0]
    with pytest.raises(ValueError):
        validate_pitch_wheel_gain_regularization(bad, valid_tasks=v34["tasks"])

    try:
        installed = version("rsl-rl-lib")
    except PackageNotFoundError:
        installed = None
    if installed != "2.3.3":
        pytest.skip("Native V34 PPO runs with pinned RSL-RL 2.3.3")

    from rsl_rl.algorithms import PPO
    from rsl_rl.modules import ActorCritic
    import torch.nn as nn
    from wheeled_tasks.wheelbipe_port.advantage import attach_task_advantage_normalization

    tasks = ("stand", "jump")
    roles = torch.tensor([0, 0, 0, 1], dtype=torch.long)

    def make_linear_ppo(wy_w: float, paw_w: float, dqh_w: float, dqk_w: float):
        policy = ActorCritic(175, 10, 6, actor_hidden_dims=[8], critic_hidden_dims=[8])
        lin = nn.Linear(175, 6, bias=False)
        with torch.no_grad():
            lin.weight.zero_()
            lin.weight[4, 5] = wy_w
            lin.weight[5, 5] = -wy_w
            lin.weight[4, 26] = paw_w
            lin.weight[5, 27] = paw_w
            lin.weight[4, 16] = dqh_w
            lin.weight[5, 17] = dqh_w
            lin.weight[4, 18] = dqk_w
            lin.weight[5, 19] = dqk_w
        policy.actor = nn.Sequential(lin)
        ppo = PPO(
            policy, num_learning_epochs=1, num_mini_batches=1, gamma=0.99, lam=0.95,
            learning_rate=1e-2, value_loss_coef=0.0, entropy_coef=0.0,
        )
        ppo.init_storage("rl", 4, 4, [175], [10], [6])
        return ppo

    # Case 1: gains above V34 targets -> exact analytic RMS & loss, actor weights shrink, critic/std untouched.
    # wy_gain = 6.0 * 0.5 = 3.0 > 1.6; paw_gain = 1.2 > 0.75; dqh_gain = 5.0 * 0.1 = 0.5 > 0.28; dqk_gain = 4.0 * 0.1 = 0.4 > 0.22.
    torch.manual_seed(0)
    ppo = make_linear_ppo(wy_w=6.0, paw_w=1.2, dqh_w=5.0, dqk_w=4.0)
    attach_task_advantage_normalization(ppo, roles, tasks, v34["advantage_normalization"])
    roll_cfg = deepcopy(v34["roll_gain_regularization"])
    roll_cfg["ordinary_tasks"] = ["stand"]
    roll_cfg["batch_size"] = 16
    pw_cfg["ordinary_tasks"] = ["stand"]
    pw_cfg["batch_size"] = 16
    native_step = ppo.optimizer.step
    metrics = attach_roll_gain_regularization(ppo, roles, tasks, roll_cfg, pitch_wheel_settings=pw_cfg)
    assert type(ppo) is PPO

    st = ppo.storage
    with torch.inference_mode():
        st.observations.zero_()
        st.observations[:, :, 9] = -1.0
        st.observations[:, :, 28] = 1.0
        st.observations[0, 0, 28] = 0.0  # excluded: jump mode
        st.observations[1, 0, 9] = -0.5  # excluded: tilted > 20 deg
        st.dones.fill_(1)
        st.step = 4
        ppo.compute_returns(torch.zeros(4, 10))
        st.advantages.zero_()
        ppo.policy.update_distribution(st.observations)
        st.actions_log_prob.copy_(ppo.policy.get_actions_log_prob(st.actions).unsqueeze(-1))
        st.mu.copy_(ppo.policy.action_mean)
        st.sigma.copy_(ppo.policy.action_std)

    w_before = ppo.policy.actor[0].weight.detach().clone()
    critic_before = [p.detach().clone() for p in ppo.policy.critic.parameters()]
    std_before = ppo.policy.std.detach().clone()
    ppo.update()
    assert ppo.optimizer.step == native_step
    assert metrics["RollGainReg/eligible_samples"] == pytest.approx(10.0)
    assert metrics["PitchWheelGainReg/eligible_samples"] == pytest.approx(10.0)
    assert metrics["PitchWheelGainReg/wy_wheel_gain_rms"] == pytest.approx(3.0, abs=1e-4)
    assert metrics["PitchWheelGainReg/wy_leg_gain_rms"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["PitchWheelGainReg/prev_wheel_gain_rms"] == pytest.approx(1.2, abs=1e-4)
    assert metrics["PitchWheelGainReg/hip_vel_wheel_gain_rms"] == pytest.approx(0.5, abs=1e-4)
    assert metrics["PitchWheelGainReg/knee_vel_wheel_gain_rms"] == pytest.approx(0.4, abs=1e-4)
    expected_pw_loss = 0.005 * (
        1.0 * ((3.0 / 1.6) ** 2 - 1.0)
        + 1.5 * ((1.2 / 0.75) ** 2 - 1.0)
        + 1.0 * ((0.5 / 0.28) ** 2 - 1.0)
        + 1.0 * ((0.4 / 0.22) ** 2 - 1.0)
    )
    assert metrics["PitchWheelGainReg/loss"] == pytest.approx(expected_pw_loss, abs=1e-5)

    w_after = ppo.policy.actor[0].weight.detach()
    assert torch.isfinite(w_after).all()
    assert abs(float(w_after[4, 5])) < abs(float(w_before[4, 5]))
    assert abs(float(w_after[4, 26])) < abs(float(w_before[4, 26]))
    assert abs(float(w_after[4, 16])) < abs(float(w_before[4, 16]))
    assert abs(float(w_after[4, 18])) < abs(float(w_before[4, 18]))
    for p_before, p_after in zip(critic_before, ppo.policy.critic.parameters(), strict=True):
        torch.testing.assert_close(p_after.detach(), p_before)
    torch.testing.assert_close(ppo.policy.std.detach(), std_before)

    # Case 2: gains below targets -> exact zero loss and finite weights.
    ppo_safe = make_linear_ppo(wy_w=2.0, paw_w=0.5, dqh_w=2.0, dqk_w=1.5)
    m_safe = attach_roll_gain_regularization(ppo_safe, roles, tasks, roll_cfg, pitch_wheel_settings=pw_cfg)
    sts = ppo_safe.storage
    with torch.inference_mode():
        sts.observations.zero_()
        sts.observations[:, :, 9] = -1.0
        sts.observations[:, :, 28] = 1.0
        sts.dones.fill_(1)
        sts.step = 4
        ppo_safe.compute_returns(torch.zeros(4, 10))
        sts.advantages.zero_()
        ppo_safe.policy.update_distribution(sts.observations)
        sts.actions_log_prob.copy_(ppo_safe.policy.get_actions_log_prob(sts.actions).unsqueeze(-1))
        sts.mu.copy_(ppo_safe.policy.action_mean)
        sts.sigma.copy_(ppo_safe.policy.action_std)
    ppo_safe.update()
    assert m_safe["PitchWheelGainReg/loss"] == pytest.approx(0.0, abs=1e-7)
    assert torch.isfinite(ppo_safe.policy.actor[0].weight).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU fusion requires CUDA")
def test_compiled_jump_and_terrain_observers_match_eager_across_resets():
    from wheeled_tasks.wheelbipe_port.terrain_objectives import TerrainObjectives

    count, device = 64, "cuda:0"
    spec = specification(REAL2SIM_V34_PROFILE)
    schedules = [TaskSchedule(count, device, 107, spec) for _ in range(2)]
    ids = torch.arange(count, device=device)
    mass = torch.full((count,), 23., device=device)
    for schedule in schedules:
        schedule.reset(ids, 11000)
    eager, fused = [JumpObserver(schedule, .005, mass) for schedule in schedules]
    terrain_eager, terrain_fused = [TerrainObjectives(schedule, .005, mass, max_leg_reach=[.4, .4])
                                    for schedule in schedules]
    fused.observe = torch.compile(fused.observe, fullgraph=True, dynamic=False)
    terrain_fused.observe = torch.compile(terrain_fused.observe, fullgraph=True, dynamic=False)
    zero = torch.zeros_like(mass)
    xy = torch.zeros(count, 2, device=device)
    wheel_xy = torch.zeros(count, 2, 2, device=device)
    gravity = torch.zeros(count, 3, device=device)
    gravity[:, 2] = -1.
    velocity = torch.zeros_like(gravity)

    for tick in range(16):
        if tick == 8:
            for schedule, observer, terrain in zip(schedules, (eager, fused), (terrain_eager, terrain_fused)):
                selected = ids[::2]
                schedule.reset(selected, 24000)
                observer.reset(selected)
                terrain.reset(selected)
        if tick % 4 == 0:
            eager.begin_interval()
            fused.begin_interval()
        grounded = tick % 8 < 4
        force = torch.full_like(xy, 120. if grounded else 0.)
        clearance = torch.full_like(xy, 0. if grounded else .20)
        velocity[:, 2] = .5 if tick % 8 < 6 else -.5
        height = zero+.3+clearance[:, 0]
        leg_lengths = torch.full_like(xy, .25 if grounded else .20)
        physics = JumpPhysics(height, velocity[:, 2], force, torch.full((count, 4), 10., device=device),
            torch.ones(count, 4, device=device), height-.1, pitch_rate=zero, wheel_body_x=xy,
            pitch_momentum=zero, forward_speed=zero+2.)
        age = schedules[0].delay+.4+tick*.005
        args = (age, height, velocity, gravity, clearance, force, zero, zero, leg_lengths, None, physics)
        eager.observe(*args)
        fused.observe(*args)
        terrain_args = (age, xy, wheel_xy, clearance, xy, force, height, velocity[:, 2],
                        gravity, zero, zero, zero, velocity[:, 2], None)
        terrain_kwargs = dict(leg_reach=leg_lengths, leg_power=xy, wheel_body_x=xy,
                              pitch_rate=zero, force_along=xy - 20.)
        terrain_eager.observe(*terrain_args, eager, **terrain_kwargs)
        terrain_fused.observe(*terrain_args, fused, **terrain_kwargs)
        for left, right in ((eager, fused), (terrain_eager, terrain_fused),
                            (terrain_eager.step_down, terrain_fused.step_down), (terrain_eager.bump, terrain_fused.bump)):
            for key, value in vars(left).items():
                if isinstance(value, torch.Tensor):
                    torch.testing.assert_close(getattr(right, key), value, atol=1e-5, rtol=1e-5)
        for key, value in eager.sequence.values.items():
            torch.testing.assert_close(fused.sequence.values[key], value, atol=1e-5, rtol=1e-5)
