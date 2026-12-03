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

    def __init__(self, armature, rotor_fraction, stiffness, damping, dt, *, backlash_rad=None):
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
        if backlash_rad is None:
            backlash_rad = torch.zeros_like(armature)
        backlash_rad = torch.as_tensor(backlash_rad, device=armature.device, dtype=armature.dtype)
        backlash_rad = torch.broadcast_to(backlash_rad, armature.shape)
        if (not torch.isfinite(backlash_rad).all() or (backlash_rad < 0.).any()
                or ((backlash_rad > 0.) & ~self.enabled).any()):
            raise ValueError("Backlash needs a nonnegative finite total width on an elastic joint")
        self.dt = dt
        self.native_armature = armature*(1.-rotor_fraction)
        self.rotor_inertia = armature*rotor_fraction
        inertia = torch.where(self.enabled, self.rotor_inertia, armature)
        self.stiffness = stiffness
        self.damping = damping
        self.half_backlash = .5*backlash_rad
        self.has_backlash = bool((backlash_rad > 0.).any())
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
        twist = q-link_position
        spring = self.stiffness*twist
        relative_velocity = dq-link_velocity
        relative_midpoint = (relative_velocity+self.half_step_over_inertia*(motor_effort-spring))
        relative_midpoint = relative_midpoint/self.midpoint_denominator
        reaction = spring+self.midpoint_coefficient*relative_midpoint
        if self.has_backlash:
            free_velocity = relative_velocity+self.half_step_over_inertia*motor_effort
            relative_midpoint, reaction = self._with_backlash(twist, free_velocity, relative_midpoint, reaction)
        midpoint = relative_midpoint+link_velocity
        self.position.copy_(q+self.dt*midpoint)
        self.velocity.copy_(2.*midpoint-dq)
        self.pending.zero_()
        return torch.where(self.enabled, reaction, motor_effort)

    def _with_backlash(self, twist, free_velocity, continuous_velocity, continuous_reaction):
        # Use exact closed forms for a step entirely in the play or on a flank.
        offset = twist.clamp(-self.half_backlash, self.half_backlash)
        spring = self.stiffness*(twist-offset)
        engaged = twist.abs() > self.half_backlash
        flank_velocity = (free_velocity-self.half_step_over_inertia*spring)/self.midpoint_denominator
        velocity = torch.where(engaged, flank_velocity, free_velocity)
        endpoint = twist+self.dt*velocity
        on_same_flank = (twist.sign()*endpoint >= self.half_backlash)
        crosses = (torch.where(engaged, ~on_same_flank, endpoint.abs() > self.half_backlash)
                   & (self.half_backlash > 0.))
        reaction = torch.where(engaged, spring+self.midpoint_coefficient*velocity, 0.)
        if crosses.any():
            v, force = self._solve_flank_crossing(twist, free_velocity, spring)
            velocity = torch.where(crosses, v, velocity)
            reaction = torch.where(crosses, force, reaction)
        has_gap = self.half_backlash > 0.
        return (torch.where(has_gap, velocity, continuous_velocity),
                torch.where(has_gap, reaction, continuous_reaction))

    def _solve_flank_crossing(self, twist, free_velocity, initial_spring):
        # The discrete spring force is the mean potential gradient along the
        # step. Damping is weighted by time on either flank. Both are monotone
        # in the midpoint velocity, so 0 and the initial-force trial bracket it.
        trial = free_velocity-self.half_step_over_inertia*initial_spring
        lower, upper = trial.clamp_max(0.), trial.clamp_min(0.)
        for _ in range(16):
            velocity = .5*(lower+upper)
            force = self._mean_flank_reaction(twist, velocity)
            low = velocity+self.half_step_over_inertia*force < free_velocity
            lower = torch.where(low, velocity, lower)
            upper = torch.where(low, upper, velocity)
        velocity = .5*(lower+upper)
        return velocity, self._mean_flank_reaction(twist, velocity)

    def _mean_flank_reaction(self, twist, velocity):
        travel = self.dt*velocity
        distance = travel.abs().clamp_min(torch.finfo(travel.dtype).eps)
        start, end = twist-self.half_backlash, twist+travel-self.half_backlash
        pos = (torch.maximum(start, end).clamp_min(0.)/distance).clamp_max(1.)
        positive = .5*(start.clamp_min(0.)+end.clamp_min(0.))*pos
        start, end = -twist-self.half_backlash, -twist-travel-self.half_backlash
        neg = (torch.maximum(start, end).clamp_min(0.)/distance).clamp_max(1.)
        negative = .5*(start.clamp_min(0.)+end.clamp_min(0.))*neg
        return self.stiffness*(positive-negative)+self.damping*velocity*(pos+neg)
