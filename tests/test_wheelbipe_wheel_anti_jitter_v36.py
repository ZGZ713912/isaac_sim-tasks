"""CPU unit tests for V36 wheel anti-jitter contracts, Nyquist reg, and stillness objectives."""
from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wheeled_tasks.wheelbipe_port import mixed_curriculum, real2sim, training_profile as tp
from wheeled_tasks.wheelbipe_port.roll_gain_regularization import (
    attach_roll_gain_regularization,
    validate_pitch_wheel_gain_regularization,
)
from wheeled_tasks.wheelbipe_port.wheel_stillness import (
    REWARD_NAMES as WHEEL_STILLNESS_REWARD_NAMES,
    WheelStillnessObjectives,
    validate_wheel_stillness,
)


class WheelAntiJitterV36Test(unittest.TestCase):
    def test_v36_contract_and_real2sim_delay_dr(self):
        v35 = tp.specification("foundation-jump-v35")
        v36 = tp.specification("foundation-jump-v36")
        mixed_curriculum.validate(v36)

        # V35 historical contracts stay untouched.
        self.assertEqual(v35["real2sim"], "contracts/wheelbipe_real2sim_v34.json")
        self.assertEqual(v35["body_ringing"]["bands_hz"], [[1.0, 5.5], [5.5, 18.0]])
        self.assertEqual(v35["oscillation"]["band_hz"], [6, 14])
        self.assertEqual(v35["pitch_wheel_gain_regularization"]["freq_hz_range"], [9.0, 18.0])
        self.assertNotIn("wheel_stillness", v35)
        self.assertNotIn("target_wheel_vel_wheel_gain", v35["pitch_wheel_gain_regularization"])

        # V36 loads independent real2sim v36 contract aligned to V34 grounded wheel lag DR.
        self.assertEqual(v36["schema"], "wheelbipe-coupled-real2sim-v36")
        self.assertEqual(v36["base_profile"], "foundation-jump-v35")
        self.assertEqual(v36["real2sim"], "contracts/wheelbipe_real2sim_v36.json")
        r2s = real2sim.load(v36["real2sim"])
        wg = r2s["wheel_ground_dynamics"]
        self.assertTrue(wg["shared_bus_delay"])
        self.assertEqual(wg["extra_actuation_delay_ms"]["range"], [0.5, 7.5])
        self.assertEqual(wg["torque_time_constant_ms"]["range"], [1.0, 4.0])
        self.assertEqual(wg["feedback_age_ms"]["range"], [1.0, 4.5])
        dyn = real2sim.WheelGroundDynamics(r2s, 256, torch.device("cpu"), 0.005, 1.0)
        summary = dyn.summary()
        self.assertGreater(summary["extra_actuation_delay_ms"][2], 6.0)
        self.assertGreater(summary["torque_time_constant_ms"][2], 3.5)

        # V36 closes the 18-26 Hz Nyquist blind spot across all three layers.
        self.assertEqual(v36["body_ringing"]["bands_hz"], [[1.0, 5.5], [5.5, 28.0]])
        self.assertAlmostEqual(v36["body_ringing"]["reward_weights"]["wheel_common_ringing"], -1.1)
        self.assertEqual(v36["oscillation"]["band_hz"], [6, 28])
        pw = v36["pitch_wheel_gain_regularization"]
        self.assertEqual(pw["freq_hz_range"], [9.0, 24.5])
        self.assertAlmostEqual(pw["target_prev_wheel_gain"], 0.55)
        self.assertAlmostEqual(pw["target_wheel_vel_wheel_gain"], 0.05)
        self.assertAlmostEqual(pw["wheel_vel_wheel_loss_scale"], 1.5)
        self.assertAlmostEqual(v36["reward_overrides"]["action_smoothness_wheel"], -0.04)

        names = mixed_curriculum.reward_names(v36)
        for reward_name in WHEEL_STILLNESS_REWARD_NAMES:
            self.assertIn(reward_name, names)
        scaled = tp.specification("foundation-jump-v36", course_updates=5000)
        mixed_curriculum.validate(scaled)

    def test_wheel_stillness_targets_standstill_nyquist_and_ignores_fast_motion(self):
        cfg = tp.specification("foundation-jump-v36")["wheel_stillness"]
        validate_wheel_stillness(cfg)
        obj = WheelStillnessObjectives(cfg, count=4, feedback_dt=0.005, policy_dt=0.02, device=torch.device("cpu"))

        # Env 0: standstill smooth; Env 1: standstill Nyquist chatter; Env 2: walking 1.0 m/s; Env 3: spinning 10 rad/s.
        cmd = torch.tensor([
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 10.0],
        ])
        height = torch.full((4,), 0.305)
        force_z = torch.full((4, 2), 110.0)
        ready = torch.ones(4, dtype=torch.bool)

        # Warm up past command_grace (0.24s = 12 steps) and support_grace (0.10s = 20 ticks).
        last_terms = None
        for step in range(22):
            sgn = 1.0 if step % 2 == 0 else -1.0
            raw_wheel = torch.tensor([
                [0.01 * math.sin(2.0 * math.pi * 1.0 * step * 0.02), -0.01 * math.sin(2.0 * math.pi * 1.0 * step * 0.02)],
                [0.35 * sgn, -0.35 * sgn],
                [0.5 * sgn, -0.5 * sgn],
                [0.5 * sgn, 0.5 * sgn],
            ])
            obj.begin_interval(cmd, height, raw_wheel)
            # Delivered electrical wheel torque over 4 feedback substeps.
            torque = torch.tensor([
                [0.2 * math.sin(2.0 * math.pi * 1.0 * step * 0.02), -0.2 * math.sin(2.0 * math.pi * 1.0 * step * 0.02)],
                [1.8 * sgn, -1.8 * sgn],
                [2.0 * sgn, -2.0 * sgn],
                [2.0 * sgn, 2.0 * sgn],
            ])
            for _ in range(4):
                obj.observe(torque, force_z, ready)
            last_terms = obj.reward_terms()
            obj.record(torch.ones(4, dtype=torch.bool))

        act_cost = last_terms["still_wheel_action_rate"]
        tau_cost = last_terms["still_wheel_torque_smoothness"]
        # Standstill smooth 1 Hz should be zero (inside deadband).
        self.assertAlmostEqual(float(act_cost[0]), 0.0, places=6)
        self.assertAlmostEqual(float(tau_cost[0]), 0.0, places=6)
        # Standstill Nyquist chatter must be strongly penalized.
        self.assertGreater(float(act_cost[1]), 4.0)
        self.assertGreater(float(tau_cost[1]), 4.0)
        # Walking and spinning commands get zero stillness penalty.
        self.assertAlmostEqual(float(act_cost[2]), 0.0, places=6)
        self.assertAlmostEqual(float(tau_cost[2]), 0.0, places=6)
        self.assertAlmostEqual(float(act_cost[3]), 0.0, places=6)
        self.assertAlmostEqual(float(tau_cost[3]), 0.0, places=6)

        metrics = obj.take_metrics()
        self.assertGreater(float(metrics["WheelStillness/eligible_steps"]), 0.0)
        self.assertGreater(float(metrics["WheelStillness/wheel_action_delta_rms"]), 0.1)
        self.assertGreater(float(metrics["WheelStillness/wheel_torque_d2_rms_nm"]), 1.0)

        # Reset clears history cleanly.
        obj.reset(torch.tensor([1]))
        self.assertEqual(int(obj.torque_history_depth[1]), 0)
        self.assertFalse(bool(obj.prev_action_ready[1]))

    def test_pitch_wheel_gain_reg_wheel_vel_channel(self):
        v36 = tp.specification("foundation-jump-v36")
        pw_cfg = dict(v36["pitch_wheel_gain_regularization"])
        validate_pitch_wheel_gain_regularization(pw_cfg, valid_tasks=v36["tasks"])

        # Reject invalid wheel_vel config when scale > 0.
        bad = dict(pw_cfg, target_wheel_vel_wheel_gain=0.0)
        with self.assertRaises(ValueError):
            validate_pitch_wheel_gain_regularization(bad, valid_tasks=v36["tasks"])

        # Fake native PPO instance to exercise forward + backward gradient on wheel_vel -> wheel.
        from rsl_rl.algorithms import PPO

        class _DummyActor(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lin = torch.nn.Linear(175, 6, bias=False)
                torch.nn.init.zeros_(self.lin.weight)
                # Inject strong sensitivity from obs[20] (LW vel, scale 0.1) and obs[21] (RW vel, scale 0.1) to wheel actions 4,5.
                with torch.no_grad():
                    self.lin.weight[4, 20] = 2.0   # effective gain = 2.0 * 0.1 = 0.20 > 0.05
                    self.lin.weight[5, 21] = 2.0

            def forward(self, x):
                return self.lin(x)

        class _DummyPolicy:
            is_recurrent = False
            def __init__(self):
                self.actor = _DummyActor()

        class _DummyStorage:
            def __init__(self, n_steps=8, n_envs=32):
                self.num_envs = n_envs
                self.step = n_steps
                self.observations = torch.zeros(n_steps, n_envs, 175)
                self.observations[..., 9] = -1.0   # upright gravity_z
                self.observations[..., 28] = 1.0   # ordinary mode

        alg = object.__new__(PPO)
        alg.is_multi_gpu = False
        alg.policy = _DummyPolicy()
        alg.storage = _DummyStorage()
        alg.max_grad_norm = 1.0
        alg.optimizer = torch.optim.SGD(alg.policy.actor.parameters(), lr=0.01)

        def _fake_update(self):
            self.optimizer.zero_grad()
            self.optimizer.step()
            return {}

        roles = torch.zeros(32, dtype=torch.long)  # all "stand"
        pw_cfg["batch_size"] = 32
        from unittest.mock import patch
        with patch.object(PPO, "update", _fake_update):
            metrics = attach_roll_gain_regularization(alg, roles, v36["tasks"], None, pitch_wheel_settings=pw_cfg)
            w_before = alg.policy.actor.lin.weight[4, 20].item()
            alg.update()
            w_after = alg.policy.actor.lin.weight[4, 20].item()

        self.assertIn("PitchWheelGainReg/wheel_vel_wheel_gain_rms", metrics)
        self.assertGreater(metrics["PitchWheelGainReg/wheel_vel_wheel_gain_rms"], 0.10)
        self.assertGreater(metrics["PitchWheelGainReg/loss"], 0.0)
        # Gradient descent must shrink the excessive wheel_vel -> wheel gain.
        self.assertLess(abs(w_after), abs(w_before))


if __name__ == "__main__":
    unittest.main()
