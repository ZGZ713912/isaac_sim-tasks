"""CPU playback bridge. Inputs and outputs use LH,LK,RH,RK,LW,RW until the plant boundary."""
from __future__ import annotations

import numpy as np
import torch

from wheelleg.hardware.wheel_response_v210 import IdentifiedWheelResponseV210
from wheelleg.sim import real2sim
from wheelleg.sim.ekf_observation import EkfImuObservation
from wheelleg.hardware.model import ROOT
from wheelleg.config import DEFAULT_PROFILE, specification


def playback_spec(profile_name: str = DEFAULT_PROFILE):
    return real2sim.load(specification(profile_name)["real2sim"], root=ROOT)


def _t(x):
    return torch.as_tensor(np.asarray(x), dtype=torch.float32).reshape(1, -1)


def _array(x):
    return x[0].numpy().astype(np.float64)


class PlaybackTiming:
    """One feedback sample, target update and torque integration per PD tick."""

    def __init__(self, spec, dt, *, board_gyro_ms=None):
        if abs(dt - .005) > 1.e-9 or spec["wheel_response"]["apply_aggregate_delay"]:
            raise ValueError("V32 requires 200 Hz PD and segmented wheel timing only")
        self.board_gyro_ms = board_gyro_ms
        if board_gyro_ms is not None:
            if not np.isfinite(board_gyro_ms) or board_gyro_ms < 0:
                raise ValueError("Invalid board gyro time constant")
            imu = dict(spec["imu_ekf"], gyro_filter_stages=1)
            imu["gyro_filter_tau_ms"] = dict(imu["gyro_filter_tau_ms"], nominal=board_gyro_ms)
            spec = dict(spec, imu_ekf=imu)
        args = (spec, 1, "cpu", dt, 0.)
        self.legs = real2sim.LegFeedbackTiming(*args)
        self.wheels = real2sim.WheelGroundDynamics(*args)
        self.queue = real2sim.PolicyActionDelay(*args)
        self.imu = EkfImuObservation(*args)
        if board_gyro_ms is not None:
            self.imu.gyro_lpf_alpha.fill_(1. / (1. + board_gyro_ms))
        self.envelope = real2sim.LegHighSpeedEnvelope(spec, 1, "cpu", 0.)
        self.quantum = spec["wheel_speed_quantum_rad_s"]
        self.response = IdentifiedWheelResponseV210(1, "cpu", dt, spec["wheel_response"], root=ROOT)
        self.identity = _t([1., 0., 0., 0.])
        self.zero = torch.zeros(1, 3)

    def reset(self):
        ids = torch.arange(1)
        for component in (self.legs, self.wheels, self.queue, self.imu, self.response):
            component.reset(ids)

    def board_sample(self, gyro):
        """Optional RMCS probe at +1,2,3,4 ms. sense() handles +5 ms and the 200 Hz EKF."""
        if self.board_gyro_ms is None:
            raise ValueError("Board samples require the single-stage gyro probe")
        self.imu.gyro_stages_buf[0].lerp_(_t(gyro), self.imu.gyro_lpf_alpha)

    def sense(self, q, velocity, quat, world_velocity, gyro, gravity):
        """Peek policy feedback before committing the PD histories, as in Isaac."""
        pos, vel, wheel = _t(q[:4]), _t(velocity[:4]), _t(velocity[4:])
        self.imu.update(_t(quat), _t(world_velocity), _t(gyro), _t(gravity), self.identity, self.zero)
        gyro_obs, gravity_obs = self.imu.observe()
        q_obs = np.r_[_array(self.legs.observe_position(pos)), q[4:]]
        v_obs = np.r_[_array(self.legs.observe(vel)), self._wheel_velocity(wheel, False)]
        qp, vp = self.legs.update(pos, vel)
        q_pd = np.r_[_array(qp), q[4:]]
        v_pd = np.r_[_array(vp), self._wheel_velocity(wheel, True)]
        return q_obs, v_obs, q_pd, v_pd, _array(gyro_obs), _array(gravity_obs)

    def _wheel_velocity(self, speed, commit):
        delayed = self.wheels.feedback(speed, commit=commit)
        return _array(real2sim.quantize_uniform(delayed, self.quantum))

    def target(self, control):
        legs, wheels = self.queue.apply(_t(control[:4]), _t(control[4:]))
        return np.r_[_array(legs), _array(wheels)]

    def actuate(self, torque, velocity):
        """The plant applies self.response once, after conversion to active order."""
        legs = self.legs.actuate(_t(torque[:4]))
        legs = self.envelope.apply(legs, _t(velocity[:4]))
        wheels = self.wheels.apply(_t(torque[4:]))
        return np.r_[_array(legs), _array(wheels)]
