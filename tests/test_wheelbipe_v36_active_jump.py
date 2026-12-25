"""CPU unit tests for V36 active-jump push shaping, mastery curriculum, exploration, and RMCS header."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wheeled_tasks.wheelbipe_port import mixed_curriculum, training_profile as tp
from wheeled_tasks.wheelbipe_port.jump_exploration import (
    attach_jump_exploration,
    compute_leg_std_floor,
    validate_jump_exploration,
)
from wheeled_tasks.wheelbipe_port.jump_objectives import JumpPhysics
from wheeled_tasks.wheelbipe_port.mixed_curriculum import JumpMasteryState, JumpObserver, TaskSchedule


class ActiveJumpV36Test(unittest.TestCase):
    def test_v36_jump_contract_inheritance_scaling_and_header(self):
        v35 = tp.specification("foundation-jump-v35")
        v36 = tp.specification("foundation-jump-v36")
        mixed_curriculum.validate(v35)
        mixed_curriculum.validate(v36)

        # V35 stays completely unchanged.
        self.assertAlmostEqual(v35["control"]["virtual_pair_overtravel_rad"], 0.2)
        self.assertNotIn("push_height_target_m", v35["jump"])
        self.assertNotIn("mastery_curriculum", v35["jump"])
        self.assertNotIn("push_course", v35["jump"]["active_sequence"])
        self.assertNotIn("jump_push_force", mixed_curriculum.reward_names(v35))
        self.assertNotIn("jump_level_suppression", v35["reward_policy"])
        self.assertNotIn("jump_exploration", v35)

        # V36 enables barrier fixes, RMCS-synced control/command, push_course, mastery_curriculum, exploration.
        self.assertAlmostEqual(v36["control"]["virtual_pair_overtravel_rad"], 0.35)
        self.assertEqual(v36["control"]["jump_pd_schedule"]["leg_kp_nm_per_rad"], {"hip": 75.0, "knee": 70.0})
        self.assertEqual(v36["control"]["jump_pd_schedule"]["leg_kd_nm_s_per_rad"], {"hip": 1.6, "knee": 1.4})
        self.assertAlmostEqual(v36["jump"]["push_height_target_m"], 0.42)
        self.assertEqual(v36["jump"]["apex_start_m"], [0.43, 0.45])
        self.assertAlmostEqual(v36["jump"]["active_sequence"]["stages"][0]["intent_cost_per_s"], 0.0)
        self.assertIn("jump_push_force", mixed_curriculum.reward_names(v36))
        self.assertIn("jump_level_suppression", v36["reward_policy"])

        scaled = tp.specification("foundation-jump-v36", course_updates=5000)
        mixed_curriculum.validate(scaled)
        self.assertLess(scaled["jump"]["mastery_curriculum"]["stage1_ramp_updates"],
                        v36["jump"]["mastery_curriculum"]["stage1_ramp_updates"])

        # Header generator emits kOvertravel=0.35 and kPushHeightTarget=0.42 cleanly.
        gas_bytes = (ROOT / "model/wheel_leg_v2.0.2/friction_v1/isaac/gas_spring_model.json").read_bytes()
        gas = json.loads(gas_bytes)
        mod_spec = importlib.util.spec_from_file_location("gen_hdr", ROOT / "scripts/generate_jump_policy_header.py")
        gen_hdr = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(gen_hdr)
        contract = dict(
            training_source_commit="0" * 40,
            deployment_contract_sha256="a" * 64,
            gas_model_sha256=hashlib.sha256(gas_bytes).hexdigest(),
            winding_bounds_rad=[
                [gas["sides"]["left"]["delta_rad"][0], gas["sides"]["left"]["delta_rad"][-1]],
                [gas["sides"]["right"]["delta_rad"][0], gas["sides"]["right"]["delta_rad"][-1]],
            ],
            real_state_soft_limits_rad=[-0.14, 1.42],
            command=dict(forward_limit_m_s=2.7, yaw_limit_rad_s=10.47, height_min_m=0.23, height_max_m=0.42, height_rate_m_s=0.66),
            control=dict(leg_kp_nm_per_rad=40.0, leg_kd_nm_s_per_rad=1.8, virtual_pair_overtravel_rad=0.35,
                         virtual_pair_overtravel_scope="jump-request",
                         tuck_spring_compensation=dict(mode="model", gain=0.9, cap_nm=18.0, error_on_rad=0.02, error_full_rad=0.1, inward_pd_full_nm=2.0)),
            request=dict(standing_height_m=0.305, crouch_height_m=0.25, release_height_m=0.39,
                         crouch_seconds=0.35, crouch_extra_seconds_per_m=1.75, push_height_target_m=0.42,
                         outcome_seconds=4.7, nominal_request_delay_s=0.9, apex_range_m=[0.42, 0.705], moving_vx_max_m_s=2.7),
        )
        header = gen_hdr.generate(contract, gas_bytes)
        self.assertIn(f"kOvertravel = {format(0.35, '.17g')};", header)
        self.assertIn(f"kPushHeightTarget = {format(0.42, '.17g')};", header)

    def test_v36_push_height_step_force_leadin_linear_slope_and_fullgraph_compile(self):
        v36 = tp.specification("foundation-jump-v36")
        s = TaskSchedule(32, "cpu", 107, v36)
        ids = torch.arange(32)
        jump = s.mask("jump")
        self.assertTrue(jump.any())
        s.reset(ids, 0)
        s.delay[jump] = 1.0
        s.apex[jump] = 0.44
        s.handover_active[:] = False

        # Push height immediately steps to 0.42 m at t = crouch_s, then 0.39 m in flight.
        ref_crouch_end = s.reference(s.delay + 0.349)
        ref_push_start = s.reference(s.delay + 0.351)
        ref_flight = s.reference(s.delay + 0.75)
        self.assertTrue(torch.allclose(ref_crouch_end["height"][jump], torch.full((int(jump.sum()),), 0.25), atol=1e-3))
        self.assertTrue(torch.allclose(ref_push_start["height"][jump], torch.full((int(jump.sum()),), 0.42), atol=1e-5))
        self.assertTrue(ref_push_start["push"][jump].all())
        self.assertTrue(torch.allclose(ref_flight["height"][jump], torch.full((int(jump.sum()),), 0.39), atol=1e-5))

        mass = torch.full((32,), 23.0)
        o = JumpObserver(s, 0.005, mass)
        z = torch.zeros(32)
        gravity = torch.stack((z, z, z - 1.), 1)
        legs = torch.full((32, 2), 0.28)

        # Crouch down -> immediate milestone is 0.3 * 1.0 = 0.30 (not 1.0!).
        mile_crouch = torch.zeros(32)
        for k in range(70):
            o.begin_interval()
            age = s.delay + k * 0.005
            h_now = 0.305 - 0.055 * (k / 69.0)
            fz = torch.full((32, 2), 115.0)
            phys = JumpPhysics(z + h_now, z - 0.15, fz, torch.full((32, 4), 10.),
                               torch.zeros(32, 4), z + h_now - 0.12, pitch_rate=z,
                               wheel_body_x=torch.zeros(32, 2), pitch_momentum=z, forward_speed=z)
            o.observe(age, z + h_now, torch.stack((z, z, z - 0.15), 1), gravity,
                      torch.zeros(32, 2), fz, z, leg_lengths=legs, physics=phys)
            mile_crouch += o.sequence.values["interval_milestones"]
        self.assertAlmostEqual(mile_crouch[jump].mean().item(), 0.30, places=3)

        # At bottom of crouch (vz = 0.0), loaded push with positive motor work earns immediate jump_push_force > 0!
        o.begin_interval()
        fz_push = torch.full((32, 2), 200.0)  # ~1.77 BW per wheel
        phys_zero_vz = JumpPhysics(z + 0.25, z, fz_push, torch.full((32, 4), 25.),
                                   torch.full((32, 4), 3.0), z + 0.13, pitch_rate=z,
                                   wheel_body_x=torch.zeros(32, 2), pitch_momentum=z, forward_speed=z)
        o.observe(s.delay + 0.36, z + 0.25, torch.zeros(32, 3), gravity,
                  torch.zeros(32, 2), fz_push, z, leg_lengths=legs, physics=phys_zero_vz)
        self.assertGreater(o.sequence.values["interval_push_force"][jump].mean().item(), 0.5)

        # Small upward velocity (vz = 0.2 m/s) earns linear slope (~0.60 vs old quadratic ~0.06!) AND unlocks deferred crouch milestone.
        o.begin_interval()
        phys_vz = JumpPhysics(z + 0.26, z + 0.20, fz_push, torch.full((32, 4), 25.),
                              torch.full((32, 4), 4.0), z + 0.14, pitch_rate=z,
                              wheel_body_x=torch.zeros(32, 2), pitch_momentum=z, forward_speed=z)
        o.observe(s.delay + 0.38, z + 0.26, torch.stack((z, z, z + 0.20), 1), gravity,
                  torch.zeros(32, 2), fz_push, z, leg_lengths=legs, physics=phys_vz)
        self.assertAlmostEqual(o.sequence.values["interval_push_payment"][jump].mean().item(), 0.60, places=3)
        self.assertGreater(o.sequence.values["interval_milestones"][jump].mean().item(), 0.05)

        # Fullgraph torch.compile check (mandatory for gpu-compiled mode).
        o_comp = JumpObserver(s, 0.005, mass)
        compiled = torch.compile(o_comp.observe, fullgraph=True, dynamic=False)
        for k in range(3):
            o_comp.begin_interval()
            compiled(s.delay + 0.36 + 0.005 * k, z + 0.26, torch.stack((z, z, z + 0.20), 1), gravity,
                     torch.zeros(32, 2), fz_push, z, leg_lengths=legs, physics=phys_vz)
        self.assertGreater(o_comp.sequence.values["best_push_force"][jump].mean().item(), 0.2)

    def test_v36_mastery_curriculum_gating_and_state_roundtrip(self):
        v36 = tp.specification("foundation-jump-v36")
        mc = dict(v36["jump"]["mastery_curriculum"], min_update=10, min_episodes=50.0, hold_updates=5,
                  stage1_ramp_updates=100, stage2_ramp_updates=100)
        v36["jump"]["mastery_curriculum"] = mc
        s = TaskSchedule(64, "cpu", 107, v36)
        m = s.mastery
        self.assertEqual(m.stage, 0)
        self.assertEqual(s.moving_ramp(), 0.0)

        # Poor liftoff stays stuck in Stage 0 even at update=5000!
        totals = dict(completed=100.0, flown=5.0, release_vz=2.0, tuck_held=0.0, succeeded=0.0)
        for u in range(1, 30):
            totals["completed"] += 20.0
            m.observe_totals(u, totals)
        self.assertEqual(m.stage, 0)
        self.assertEqual(m.strict_push(), 0.0)

        # Strong liftoff unlocks Stage 1 after hold_updates.
        for u in range(30, 80):
            totals["completed"] += 40.0
            totals["flown"] += 36.0
            totals["release_vz"] += 36.0 * 1.25
            m.observe_totals(u, totals)
        self.assertEqual(m.stage, 1)
        self.assertGreater(m.stage1_progress, 0.0)
        self.assertGreater(m.strict_push(), 0.0)
        self.assertLessEqual(m.strict_push(), 0.5)

        # Strong tuck + success unlocks Stage 2 after stage1_progress >= 0.5.
        for u in range(80, 220):
            totals["completed"] += 40.0
            totals["flown"] += 38.0
            totals["release_vz"] += 38.0 * 1.45
            totals["tuck_held"] += 32.0
            totals["succeeded"] += 28.0
            m.observe_totals(u, totals)
        self.assertEqual(m.stage, 2)
        self.assertGreater(m.stage2_progress, 0.0)
        self.assertGreater(s.moving_ramp(), 0.0)

        # Lossless checkpoint state_dict round-trip.
        snap = m.state_dict()
        m2 = JumpMasteryState(mc, evaluation=False)
        m2.load_state_dict(snap)
        self.assertEqual(m2.stage, m.stage)
        self.assertAlmostEqual(m2.flown_ema, m.flown_ema)
        self.assertAlmostEqual(m2.stage2_progress, m.stage2_progress)

    def test_v36_jump_exploration_exact_on_policy_std_floor(self):
        v36 = tp.specification("foundation-jump-v36")
        je = dict(v36["jump_exploration"])
        validate_jump_exploration(je)
        self.assertAlmostEqual(compute_leg_std_floor(je, 0.0), 0.22)
        self.assertAlmostEqual(compute_leg_std_floor(je, 0.6), 0.0)

        class _DummyPolicy:
            is_recurrent = False
            def __init__(self):
                self.std = torch.nn.Parameter(torch.full((6,), 0.08))
                self.mean_layer = torch.nn.Linear(175, 6, bias=False)
                torch.nn.init.zeros_(self.mean_layer.weight)
                self.distribution = None
            def update_distribution(self, obs):
                mean = self.mean_layer(obs)
                self.distribution = torch.distributions.Normal(mean, self.std.expand_as(mean))
            def act(self, obs):
                self.update_distribution(obs)
                return self.distribution.sample()
            def get_actions_log_prob(self, actions):
                return self.distribution.log_prob(actions).sum(dim=-1)

        class _DummyAlg:
            def __init__(self):
                self.policy = _DummyPolicy()
            def act(self, obs):
                return self.policy.act(obs)
            def update(self):
                return {}

        class _DummyEnv:
            class _Sched:
                class _M:
                    stage1_progress = 0.0
                mastery = _M()
            task_schedule = _Sched()

        alg = _DummyAlg()
        env = _DummyEnv()
        metrics = attach_jump_exploration(alg, env, je)

        # Row 0: ordinary stand; Row 1: active jump t=0.4s; Row 2: airborne drop (apex=0); Row 3: late jump t=2.0s.
        obs = torch.zeros(4, 175)
        obs[1, 32] = 1.0; obs[1, 33] = 2.2; obs[1, 34] = 0.4
        obs[2, 32] = 1.0; obs[2, 33] = 0.0; obs[2, 34] = 0.2
        obs[3, 32] = 1.0; obs[3, 33] = 2.2; obs[3, 34] = 2.0

        actions = alg.act(obs)
        std = alg.policy.distribution.stddev
        lp_act = alg.policy.get_actions_log_prob(actions)
        # Only Row 1 leg axes [:4] get the 0.22 floor; wheels [4:] and all other rows stay at 0.08!
        self.assertTrue(torch.allclose(std[0], torch.full((6,), 0.08)))
        self.assertTrue(torch.allclose(std[1, :4], torch.full((4,), 0.22)))
        self.assertTrue(torch.allclose(std[1, 4:], torch.full((2,), 0.08)))
        self.assertTrue(torch.allclose(std[2], torch.full((6,), 0.08)))
        self.assertTrue(torch.allclose(std[3], torch.full((6,), 0.08)))

        # Re-evaluating during PPO update produces identical log_prob (exact on-policy ratio = 1.0)
        # AND backpropagates through std and mean with zero in-place autograd errors.
        alg.policy.update_distribution(obs)
        lp_upd = alg.policy.get_actions_log_prob(actions)
        self.assertTrue(torch.allclose(lp_act, lp_upd, atol=1e-6))
        loss = -lp_upd.mean() - 0.01 * alg.policy.distribution.entropy().mean()
        loss.backward()
        self.assertIsNotNone(alg.policy.std.grad)
        self.assertTrue(torch.isfinite(alg.policy.std.grad).all())

        # After update, floor refreshes smoothly as stage1_progress advances.
        env.task_schedule.mastery.stage1_progress = 0.6
        alg.update()
        self.assertAlmostEqual(metrics["JumpExploration/active_fraction"], 0.25)
        alg.policy.update_distribution(obs)
        self.assertTrue(torch.allclose(alg.policy.distribution.stddev[1, :4], torch.full((4,), 0.08)))


if __name__ == "__main__":
    unittest.main()
