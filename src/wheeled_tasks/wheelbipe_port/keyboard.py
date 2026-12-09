"""Operator commands and the training's time-only jump reference for playback."""
from __future__ import annotations

import math
from types import SimpleNamespace


class KeyboardCommand:
    MOTION_KEYS = {"W", "S", "A", "D", "Q", "E", "T", "G"}
    KEYS = MOTION_KEYS | {"SPACE", "X", "P", "R", "J", "ESCAPE"}

    def __init__(self, speed=.75, yaw_rate=1.5, spin_rpm=80., step_height=.2):
        if not all(math.isfinite(v) and v > 0. for v in (speed, yaw_rate, spin_rpm, step_height)):
            raise ValueError("Keyboard speeds and step height must be positive and finite")
        if speed > 2.7 or yaw_rate > 2*math.pi or spin_rpm > 135 or step_height > .21:
            raise ValueError("Keyboard targets exceed the V8 training envelope")
        self.speed, self.yaw_rate = speed, yaw_rate
        self.spin_rate = spin_rpm*2*math.pi/60.
        self.step_height = step_height
        self.keys = set()
        self.height = .305
        self.vx = self.yaw = 0.
        self.paused = self.reset_requested = self.close_requested = False
        self.jump_requested = False
        self.step_jump = False

    def event(self, key, kind):
        if kind == "KEY_RELEASE":
            self.keys.discard(key)
        elif kind == "KEY_PRESS":
            if key in self.MOTION_KEYS:
                self.keys.add(key)
            elif key == "SPACE":
                self.jump_requested = True
            elif key == "J":
                self.step_jump = not self.step_jump
            elif key == "X":
                self.stop()
            elif key == "P":
                self.paused = not self.paused
                self.stop()
            elif key == "R":
                self.reset_requested = True
                self.stop()
            elif key == "ESCAPE":
                self.close_requested = True

    def stop(self):
        self.keys.clear()
        self.vx = self.yaw = 0.
        self.jump_requested = False

    def advance(self, dt):
        if not math.isfinite(dt) or dt <= 0.:
            raise ValueError("Keyboard duration must be positive and finite")
        vx = self.speed*(int("W" in self.keys)-int("S" in self.keys))
        spin = int("Q" in self.keys)-int("E" in self.keys)
        yaw = (self.spin_rate*spin if spin else
               self.yaw_rate*(int("A" in self.keys)-int("D" in self.keys)))
        # Playback-only compensation requested for the policy's idle backward drift.
        # Apply immediately on release; explicit WASD commands keep their old ramp.
        idle = not self.keys.intersection({"W", "A", "S", "D"})
        self.vx = (.4 if idle else
                   0. if vx == 0. else self.vx+max(-dt, min(dt, vx-self.vx)))
        self.yaw = 0. if yaw == 0. else self.yaw+max(-8*dt, min(8*dt, yaw-self.yaw))
        self.height = max(.23, min(.42, self.height+.04*dt*(int("T" in self.keys)-int("G" in self.keys))))
        return self.vx, self.yaw, self.height


class JumpRequest:
    """Reuse the exact staged training reference; never query physical state."""
    def __init__(self, spec, device):
        self.spec, self.device = spec, device
        self.started = None
        self.rise = 0.
        self.apex = .5
        self.reference_state = None

    def clear(self):
        self.started = None

    def trigger(self, now, rise=0., apex=.5):
        import torch
        from .mixed_curriculum import step_profile
        if self.active(now):
            return False
        if not math.isfinite(now) or not 0. <= rise <= .21 or not .46 <= apex <= .54:
            raise ValueError("Invalid V8 jump request")
        self.started, self.rise = now, rise
        tensor = lambda value: torch.tensor([value], device=self.device)
        j = self.spec["jump"]
        profile = step_profile(tensor(rise), self.spec)
        self.apex = float(profile["apex"][0]) if rise else apex
        self.reference_state = SimpleNamespace(spec=self.spec, delay=tensor(0.), apex=tensor(self.apex),
            ref_stance=profile["stance"] if rise else tensor(j["standing_height_m"]),
            ref_crouch=profile["crouch"] if rise else tensor(j["crouch_height_m"]),
            ref_release=profile["release"] if rise else tensor(j["release_height_m"]),
            ref_raise_s=profile["raise_s"] if rise else tensor(0.),
            ref_hold_s=profile["hold_s"] if rise else tensor(0.),
            ref_crouch_s=profile["crouch_s"] if rise else tensor(j["crouch_seconds"]),
            requesters=lambda: torch.ones(1, dtype=torch.bool, device=self.device),
            mask=lambda name: torch.zeros(1, dtype=torch.bool, device=self.device))
        return True

    def active(self, now):
        return self.started is not None and 0. <= now-self.started < self.spec["jump"]["outcome_seconds"]

    def reference(self, now):
        import torch
        from .mixed_curriculum import TaskSchedule
        if not self.active(now):
            return None
        age = torch.tensor([now-self.started], device=self.device)
        return TaskSchedule._staged_reference(self.reference_state, age)

    def context(self, raw, now):
        if not self.active(now):
            return raw
        raw = raw.clone()
        raw[:] = 0.
        raw[:, 1], raw[:, 4], raw[:, 5] = self.rise, 1., self.apex
        raw[:, 6] = now-self.started
        return raw
