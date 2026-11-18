"""Candidate passive 1:1 leg transmission with an explicit motor-side inertia."""
from __future__ import annotations

import math

import torch


class LegTransmission:
    """Move part of the rigid armature into a rotor coupled to the native joint.

    The applied effort is the midpoint spring/damper reaction. During this
    split step the link's sampled velocity is held constant. The same reaction
    is subtracted from the rotor momentum and applied to the native joint.
    """

    def __init__(self, armature, rotor_fraction, stiffness, damping, dt):
        if not math.isfinite(dt) or dt <= 0.:
            raise ValueError("The transmission requires a positive finite physics step")
        armature, rotor_fraction, stiffness, damping = torch.broadcast_tensors(
            armature, rotor_fraction, stiffness, damping)
        if (not all(torch.isfinite(x).all() for x in (armature, rotor_fraction, stiffness, damping))
                or (armature <= 0.).any() or (rotor_fraction < 0.).any() or (rotor_fraction > 1.).any()
                or (stiffness < 0.).any() or (damping < 0.).any()):
            raise ValueError("Invalid transmission inertia, stiffness or damping")
        self.enabled = rotor_fraction > 0.
        if ((stiffness > 0.) != self.enabled).any() or ((damping > 0.) & ~self.enabled).any():
            raise ValueError("Each rotor must have a spring, and rigid joints must bypass both")
        self.dt = dt
        self.native_armature = armature*(1.-rotor_fraction)
        self.rotor_inertia = armature*rotor_fraction
        inertia = torch.where(self.enabled, self.rotor_inertia, armature)
        self.stiffness = stiffness
        self.midpoint_coefficient = damping+.5*dt*stiffness
        self.half_step_over_inertia = .5*dt/inertia
        self.midpoint_denominator = 1.+self.half_step_over_inertia*self.midpoint_coefficient
        self.position = torch.zeros_like(armature)
        self.velocity = torch.zeros_like(armature)
        self.pending = torch.ones_like(self.enabled)

    def reset(self, ids):
        self.pending[ids] = True

    def feedback(self, link_position, link_velocity):
        """Use the final native reset pose until the first post-reset step."""
        rigid_or_reset = ~self.enabled | self.pending
        return (torch.where(rigid_or_reset, link_position, self.position),
                torch.where(rigid_or_reset, link_velocity, self.velocity))

    def step(self, link_position, link_velocity, motor_effort):
        q, dq = self.feedback(link_position, link_velocity)
        spring = self.stiffness*(q-link_position)
        relative_midpoint = (dq-link_velocity+self.half_step_over_inertia*(motor_effort-spring))
        relative_midpoint = relative_midpoint/self.midpoint_denominator
        reaction = spring+self.midpoint_coefficient*relative_midpoint
        midpoint = relative_midpoint+link_velocity
        self.position.copy_(q+self.dt*midpoint)
        self.velocity.copy_(2.*midpoint-dq)
        self.pending.zero_()
        return torch.where(self.enabled, reaction, motor_effort)
