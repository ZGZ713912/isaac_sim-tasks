"""Keyboard requests must preserve V8's time-only jump/control protocol."""
import unittest

import torch

from wheeled_tasks.wheelbipe_port.keyboard import JumpRequest, KeyboardCommand
from wheeled_tasks.wheelbipe_port.mixed_curriculum import TaskSchedule
from wheeled_tasks.wheelbipe_port.training_profile import specification


class KeyboardTests(unittest.TestCase):
    def test_held_keys_release_and_repeat(self):
        c = KeyboardCommand()
        c.event("W", "KEY_PRESS")
        c.event("Q", "KEY_PRESS")
        vx, yaw, _ = c.advance(.02)
        self.assertGreater(vx, 0.)
        self.assertGreater(yaw, 0.)
        c.event("W", "KEY_RELEASE")
        c.event("Q", "KEY_RELEASE")
        self.assertEqual(c.advance(.02)[:2], (.4, 0.))
        c.event("SPACE", "KEY_PRESS")
        self.assertTrue(c.jump_requested)
        c.jump_requested = False
        c.event("SPACE", "KEY_REPEAT")
        self.assertFalse(c.jump_requested)

    def test_idle_forward_bias_only_without_wasd(self):
        c = KeyboardCommand()
        self.assertEqual(c.advance(.02)[0], .4)
        c.event("A", "KEY_PRESS")
        self.assertEqual(c.advance(.02)[0], 0.)
        c.event("A", "KEY_RELEASE")
        self.assertEqual(c.advance(.02)[0], .4)
        c.event("Q", "KEY_PRESS")
        self.assertEqual(c.advance(.02)[0], .4)
        c.event("S", "KEY_PRESS")
        for _ in range(100):
            c.advance(.02)
        self.assertAlmostEqual(c.vx, -c.speed)
        c.event("S", "KEY_RELEASE")
        self.assertEqual(c.advance(.02)[0], .4)
        c.event("J", "KEY_PRESS")
        self.assertTrue(c.step_jump)
        c.event("P", "KEY_PRESS")
        self.assertTrue(c.paused)
        self.assertFalse(c.jump_requested)

    def test_flat_reference_matches_training_schedule(self):
        spec = specification("foundation-jump-v8")
        schedule = TaskSchedule(100, "cpu", 211, spec)
        ids = schedule.mask("jump").nonzero().flatten()
        schedule.delay[ids] = 0.
        schedule.apex[ids] = .5
        request = JumpRequest(spec, "cpu")
        self.assertTrue(request.trigger(3., apex=.5))
        for age in (0., .2, .35, .5, .8, 1.2, 3., 4.4):
            expected = schedule.reference(torch.full((100,), age))
            actual = request.reference(3.+age)
            for key in ("height", "flight", "push", "active"):
                self.assertTrue(torch.allclose(actual[key].float(), expected[key][ids].float(), atol=1e-6), key)

    def test_step_context_lifetime_and_retrigger(self):
        r = JumpRequest(specification("foundation-jump-v8"), "cpu")
        self.assertTrue(r.trigger(10., .2))
        self.assertAlmostEqual(r.apex, .47, places=6)
        raw = torch.tensor([[1., 0., 0., 0., 0., 0., 0.]])
        context = r.context(raw, 10.2)
        self.assertTrue(torch.allclose(context, torch.tensor([[0., .2, 0., 0., 1., .47, .2]]), atol=1e-6))
        self.assertFalse(r.trigger(11.))
        self.assertIsNone(r.reference(14.5))
        self.assertTrue(torch.equal(r.context(raw, 14.5), raw))
        self.assertTrue(r.trigger(15.))
        r.clear()
        self.assertFalse(r.active(15.))


if __name__ == "__main__":
    unittest.main()
