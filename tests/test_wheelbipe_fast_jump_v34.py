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
    for key in ("task_fractions", "real2sim", "control", "high_jump", "gimbal_scan", "spin_course", "bump"):
        assert spec[key] == previous[key]
    assert spec["jump"]["active_sequence"] == previous["jump"]["active_sequence"]
    assert specification(REAL2SIM_V34_PROFILE, 12500)["fast_forward_jump"]["ramp"] == [6000, 9500]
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU fusion requires CUDA")
def test_compiled_jump_and_terrain_observers_match_eager_across_resets():
    from wheeled_tasks.wheelbipe_port.terrain_objectives import TerrainObjectives

    count, device = 64, "cuda:0"
    spec = specification(REAL2SIM_V34_PROFILE)
    schedules = [TaskSchedule(count, device, 107, spec) for _ in range(2)]
    ids = torch.arange(count, device=device)
    mass = torch.full((count,), 23., device=device)
    for schedule in schedules:
        schedule.reset(ids, 20000)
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
        terrain_eager.observe(*terrain_args, eager, leg_reach=leg_lengths, leg_power=xy)
        terrain_fused.observe(*terrain_args, fused, leg_reach=leg_lengths, leg_power=xy)
        for left, right in ((eager, fused), (terrain_eager, terrain_fused),
                            (terrain_eager.step_down, terrain_fused.step_down), (terrain_eager.bump, terrain_fused.bump)):
            for key, value in vars(left).items():
                if isinstance(value, torch.Tensor):
                    torch.testing.assert_close(getattr(right, key), value, atol=1e-5, rtol=1e-5)
        for key, value in eager.sequence.values.items():
            torch.testing.assert_close(fused.sequence.values[key], value, atol=1e-5, rtol=1e-5)
