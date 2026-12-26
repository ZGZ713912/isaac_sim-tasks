"""200 Hz GPU-vectorized twin of RMCS chassis Bmi088Ekf + ImuEkf + ImuLeverArm.

Models the actual chassis IMU signal chain in RMCS (commit 52261536,
``wheel_leg.cpp:118-131``, ``bmi088_ekf.hpp``, ``imu_ekf.hpp``, ``imu_lever_arm.hpp``):
- 16-bit BMI088 quantization & clipping (+/-2000 deg/s, +/-6 g), gyro scale-factor
  error, zero-mean episode-reset gyro bias walk, and accel zero-g bias.
- Configurable backward-Euler gyro filter (``gyro_filter_tau_ms``),
  bypassed at zero tau for the V32 chassis and policy gyro.
- Sensor lever-arm specific force at ``z = -0.124 m`` plus per-env XY/Z offset
  mismatch, compensated by RMCS's 25 ms filtered angular-acceleration estimate
  (leaving realistic transient pitch-oscillation and spin centripetal residuals).
- Tangent-space quaternion EKF predicting with unfiltered gyro and fusing
  chi-square-gated (``chi2 < 3.0``) accelerometer gravity, reproducing linear
  acceleration pitch tilt, turning roll tilt, and freefall/impact gate rejection.
- Fractional 200 Hz pipeline observation delay (hardware LPF + EtherCAT pickup).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from wheelleg.sim.real2sim import sample

GRAVITY_MPS2 = 9.80665
MAX_IMU_DELAY_TICKS = 3


def _quat_rotate_inverse(q, v):
    """Rotate 3D vectors v by the inverse of scalar-first unit quaternions q (w, x, y, z)."""
    q_w = q[..., 0:1]
    q_vec = q[..., 1:4]
    t = 2.0 * torch.cross(q_vec, v, dim=-1)
    return v - q_w * t + torch.cross(q_vec, t, dim=-1)


def _rodrigues_rotate_neg(z, theta):
    """Apply R(-theta) to unit vectors z where theta = omega * dt."""
    ang_sq = theta.square().sum(dim=-1, keepdim=True)
    ang = ang_sq.clamp_min(1e-18).sqrt()
    axis = -theta / ang
    cos_a = torch.cos(ang)
    sin_a = torch.sin(ang)
    exact = (z * cos_a
             + torch.cross(axis, z, dim=-1) * sin_a
             + axis * (axis * z).sum(dim=-1, keepdim=True) * (1.0 - cos_a))
    small = z - torch.cross(theta, z, dim=-1)
    rotated = torch.where(ang_sq > 1e-12, exact, small)
    return F.normalize(rotated, dim=-1)


def _sample_log_uniform(shape, nominal, low, high, amplitude, device):
    """Log-space randomization that keeps exact nominal at amplitude=0."""
    log_nom = math.log(float(nominal))
    log_lo = math.log(float(low))
    log_hi = math.log(float(high))
    return torch.exp(sample(shape, log_nom, log_lo, log_hi, amplitude, device))


class EkfImuObservation:
    """200 Hz vectorized RMCS Bmi088Ekf + 2-stage gyro LPF + observation delay model."""

    def __init__(self, spec, count, device, dt, amplitude):
        cfg = spec["imu_ekf"]
        self.cfg = cfg
        self.dt = float(dt)
        self.count = int(count)
        self.device = device
        self.gyro_stages = int(cfg["gyro_filter_stages"])
        self.gyro_full_scale = float(cfg["gyro_full_scale_rad_s"])
        self.accel_full_scale_g = float(cfg["accel_full_scale_g"])
        half_counts = float((1 << (int(cfg["adc_bits"]) - 1)) - 1)
        self.gyro_quantum = self.gyro_full_scale / half_counts
        self.accel_quantum_g = self.accel_full_scale_g / half_counts
        self.r_gate = float(cfg["ekf_gate_noise"])
        self.chi2_thresh = float(cfg["chi_square_threshold"])
        self.accel_updates_per_tick = float(cfg["accel_sample_rate_hz"]) * self.dt

        amp = torch.as_tensor(amplitude, device=device, dtype=torch.float32)
        if amp.ndim == 0:
            amp_col = amp.expand(count, 1)
        elif amp.ndim == 1:
            amp_col = amp[:, None]
        else:
            amp_col = amp
        amp_1d = amp_col.squeeze(-1)

        draw = lambda row: sample((count, 1), row["nominal"], *row["range"], amp_col, device)
        self.gyro_tau_ms = draw(cfg["gyro_filter_tau_ms"])
        gyro_tau_s = (self.gyro_tau_ms * 1e-3).clamp_min(0.)
        self.gyro_lpf_alpha = torch.where(
            gyro_tau_s > 0., self.dt / (gyro_tau_s + self.dt), torch.ones_like(gyro_tau_s))

        self.alpha_tau_ms = draw(cfg["angular_acceleration_filter_tau_ms"])
        alpha_tau_s = self.alpha_tau_ms * 1e-3
        self.alpha_lpf_alpha = self.dt / (alpha_tau_s + self.dt)

        # RMCS differentiates successive gyro samples, then applies backward Euler.
        # Under linear interpolation the derivative is constant over the substeps.
        self.lever_substeps = 1
        if "lever_arm_sample_hz" in cfg:
            steps = self.dt * cfg["lever_arm_sample_hz"]
            if steps < 1 or not float(steps).is_integer():
                raise ValueError("Lever-arm sample rate must divide the physics interval")
            self.lever_substeps = int(steps)
            h = self.dt / self.lever_substeps
            self.alpha_lpf_alpha = 1. - (alpha_tau_s / (alpha_tau_s + h)) ** self.lever_substeps
        self.first_derivative = torch.ones(count, dtype=torch.bool, device=device)

        self.obs_delay_ms = draw(cfg["observation_delay_ms"])
        self.obs_delay_ticks = (self.obs_delay_ms * 1e-3 / self.dt).clamp(0., float(MAX_IMU_DELAY_TICKS))

        q_row = cfg["ekf_process_noise"]
        r_row = cfg["ekf_measurement_noise"]
        self.q_proc = _sample_log_uniform((count,), q_row["nominal"], *q_row["range"], amp_1d, device)
        self.r_meas = _sample_log_uniform((count,), r_row["nominal"], *r_row["range"], amp_1d, device)
        self.r_step = self.r_meas / self.accel_updates_per_tick
        # Exact steady-state solution of p_next = (1 - (p+qdt)/(p+qdt+r_step)) * (p+qdt).
        qdt = self.q_proc * self.dt
        self.p_ss = 0.5 * (-qdt + (qdt.square() + 4.0 * qdt * self.r_step).sqrt())

        self.r_nom = torch.tensor(cfg["sensor_position_body_m"], device=device, dtype=torch.float32).expand(count, 3).clone()
        r_err_bound = torch.tensor(cfg["lever_arm_offset_error_m"], device=device, dtype=torch.float32)
        self.r_err = torch.empty(count, 3, device=device).uniform_(-1., 1.) * r_err_bound * amp_col
        self.r_true = self.r_nom + self.r_err

        scale_bound = float(cfg["gyro_scale_error_fraction"])
        self.gyro_scale = 1.0 + torch.empty(count, 3, device=device).uniform_(-scale_bound, scale_bound) * amp_col
        self.bias_walk = sample((count, 3), 0., *cfg["gyro_bias_walk_rad_s_s"], amp_col, device)
        self._bias_drift_limit = max(0.03, 3.0 * float(cfg["gyro_bias_walk_rad_s_s"][1]))
        acc_bias_bound = torch.tensor(cfg["accel_bias_g"], device=device, dtype=torch.float32)
        self.accel_bias_g = torch.empty(count, 3, device=device).uniform_(-1., 1.) * acc_bias_bound * amp_col

        self.gyro_noise = draw(cfg["gyro_white_noise_rad_s"])
        self.accel_noise_g = draw(cfg["accel_white_noise_g"])

        # Dynamic state buffers (reset per episode via pending flag).
        self.pending = torch.ones(count, dtype=torch.bool, device=device)
        self.prev_lin_vel_w = torch.zeros(count, 3, device=device)
        self.prev_omega_true = torch.zeros(count, 3, device=device)
        self.gyro_stages_buf = torch.zeros(self.gyro_stages, count, 3, device=device)
        self.prev_gyro_filt = torch.zeros(count, 3, device=device)
        self.alpha_filt = torch.zeros(count, 3, device=device)
        self.bias_drift = torch.zeros(count, 3, device=device)
        self.z_hat = torch.zeros(count, 3, device=device)
        self.z_hat[:, 2] = 1.0
        self.p = self.p_ss.clone()

        self.history_gyro = torch.zeros(MAX_IMU_DELAY_TICKS + 2, count, 3, device=device)
        self.history_gravity = torch.zeros(MAX_IMU_DELAY_TICKS + 2, count, 3, device=device)
        self.history_gravity[:, :, 2] = -1.0
        self._env_ids = torch.arange(count, device=device, dtype=torch.long)

        # Live diagnostics for TensorBoard logging.
        self.last_lever_residual = torch.zeros(count, 3, device=device)
        self.last_gate_accept = torch.ones(count, dtype=torch.bool, device=device)
        self.last_gravity_error_deg = torch.zeros(count, device=device)

    def reset(self, env_ids):
        self.pending[env_ids] = True
        self.bias_drift[env_ids] = 0.
        self.alpha_filt[env_ids] = 0.
        self.last_lever_residual[env_ids] = 0.
        self.p[env_ids] = self.p_ss[env_ids]

    def _seed_mask(self, mask, root_lin_vel_w, omega_true, omega_meas, grav_true_m):
        """Seed reset lanes with fixed shapes and keep running lane state intact."""
        rows = mask[:, None]
        self.prev_lin_vel_w.copy_(torch.where(rows, root_lin_vel_w, self.prev_lin_vel_w))
        self.prev_omega_true.copy_(torch.where(rows, omega_true, self.prev_omega_true))
        self.gyro_stages_buf.copy_(torch.where(rows[None], omega_meas[None], self.gyro_stages_buf))
        self.prev_gyro_filt.copy_(torch.where(rows, omega_meas, self.prev_gyro_filt))
        self.first_derivative.logical_or_(mask)
        self.alpha_filt.masked_fill_(rows, 0.)
        self.bias_drift.masked_fill_(rows, 0.)
        z0 = F.normalize(-grav_true_m + self.accel_bias_g, dim=-1)
        self.z_hat.copy_(torch.where(rows, z0, self.z_hat))
        self.p.copy_(torch.where(mask, self.p_ss, self.p))
        self.history_gyro.copy_(torch.where(rows[None], omega_meas[None], self.history_gyro))
        self.history_gravity.copy_(torch.where(rows[None], -z0[None], self.history_gravity))
        self.pending.masked_fill_(mask, False)

    def seed_pending(self, root_quat_w, root_lin_vel_w, root_ang_vel_b, projected_gravity_b,
                     imu_mount_quat, gyro_bias):
        """Seed freshly reset environments without advancing running ones."""
        omega_true = _quat_rotate_inverse(imu_mount_quat, root_ang_vel_b)
        grav_true_m = _quat_rotate_inverse(imu_mount_quat, projected_gravity_b)
        omega_raw = omega_true * self.gyro_scale + gyro_bias
        omega_meas = torch.round(
            omega_raw.clamp(-self.gyro_full_scale, self.gyro_full_scale) / self.gyro_quantum
        ) * self.gyro_quantum
        self._seed_mask(self.pending.clone(), root_lin_vel_w, omega_true, omega_meas, grav_true_m)

    def enable_cuda_graph(self):
        """Capture the fixed-shape IMU step lazily on the first real sample."""
        if torch.device(self.device).type != "cuda":
            raise ValueError("The IMU CUDA graph requires a CUDA simulation device")
        self._cuda_graph_enabled = True

    def _capture_update(self, inputs):
        # Every dynamic sensor buffer is mutated in place. Restore the state and
        # RNG after warm-up so capture consumes no simulated sensor ticks.
        names = ("pending", "prev_lin_vel_w", "prev_omega_true", "gyro_stages_buf",
                 "prev_gyro_filt", "first_derivative", "alpha_filt", "bias_drift",
                 "z_hat", "p", "history_gyro", "history_gravity", "last_lever_residual",
                 "last_gate_accept", "last_gravity_error_deg")
        from wheelleg.sim.gpu_pipeline import StatefulCudaGraph
        self._cuda_graph = StatefulCudaGraph(self._update,
            tuple(getattr(self, name) for name in names), *inputs, random=True)

    @torch.inference_mode()
    def update(self, root_quat_w, root_lin_vel_w, root_ang_vel_b, projected_gravity_b,
               imu_mount_quat, gyro_bias):
        inputs = (root_quat_w, root_lin_vel_w, root_ang_vel_b, projected_gravity_b, imu_mount_quat, gyro_bias)
        if not getattr(self, "_cuda_graph_enabled", False):
            return self._update(*inputs)
        if not hasattr(self, "_cuda_graph"):
            self._capture_update(inputs)
        self._cuda_graph(*inputs)

    def _update(self, root_quat_w, root_lin_vel_w, root_ang_vel_b, projected_gravity_b,
               imu_mount_quat, gyro_bias):
        """Advance the 200 Hz IMU sensor, 2-stage gyro LPF, lever arm, and EKF by one tick."""
        omega_true = _quat_rotate_inverse(imu_mount_quat, root_ang_vel_b)
        grav_true_m = _quat_rotate_inverse(imu_mount_quat, projected_gravity_b)

        # Episode gyro bias random walk (zeroed on reset).
        self.bias_drift.add_(self.bias_walk * self.dt * torch.randn_like(self.bias_drift)).clamp_(
            -self._bias_drift_limit, self._bias_drift_limit)

        # Sensor gyro: scale error + fixed bias + thermal walk + white noise + 16-bit clipping/quantization.
        omega_raw = (omega_true * self.gyro_scale + gyro_bias + self.bias_drift
                     + self.gyro_noise * torch.randn_like(omega_true))
        saturated = omega_raw.abs().amax(dim=-1) >= 0.98 * self.gyro_full_scale
        omega_meas = torch.round(
            omega_raw.clamp(-self.gyro_full_scale, self.gyro_full_scale) / self.gyro_quantum
        ) * self.gyro_quantum

        pend_mask = self.pending.clone()
        self._seed_mask(pend_mask, root_lin_vel_w, omega_true, omega_meas, grav_true_m)
        running = ~pend_mask

        # True body linear & angular acceleration at 200 Hz.
        a_lin_w = (root_lin_vel_w - self.prev_lin_vel_w) / self.dt
        a_lin_b = _quat_rotate_inverse(root_quat_w, a_lin_w)
        f_origin_b = a_lin_b - GRAVITY_MPS2 * projected_gravity_b
        f_origin_m = _quat_rotate_inverse(imu_mount_quat, f_origin_b)
        alpha_true = (omega_true - self.prev_omega_true) / self.dt
        self.prev_lin_vel_w.copy_(root_lin_vel_w)
        self.prev_omega_true.copy_(omega_true)

        # Specific force at true sensor site (including lever-arm offset mismatch).
        f_sensor = (f_origin_m
                    + torch.cross(alpha_true, self.r_true, dim=-1)
                    + torch.cross(omega_true, torch.cross(omega_true, self.r_true, dim=-1), dim=-1))
        accel_raw_g = (f_sensor / GRAVITY_MPS2 + self.accel_bias_g
                       + self.accel_noise_g * torch.randn_like(f_sensor))
        accel_meas_g = torch.round(
            accel_raw_g.clamp(-self.accel_full_scale_g, self.accel_full_scale_g) / self.accel_quantum_g
        ) * self.accel_quantum_g

        # RMCS configurable backward-Euler gyro LPF.
        stage_in = omega_meas
        for idx in range(self.gyro_stages):
            updated = self.gyro_stages_buf[idx] + self.gyro_lpf_alpha * (stage_in - self.gyro_stages_buf[idx])
            self.gyro_stages_buf[idx] = torch.where(running[:, None], updated, self.gyro_stages_buf[idx])
            stage_in = self.gyro_stages_buf[idx]
        gyro_filt = self.gyro_stages_buf[-1]

        # RMCS ImuLeverArm 25 ms filtered angular-acceleration compensation.
        d_omega_filt = (gyro_filt - self.prev_gyro_filt) / self.dt
        self.prev_gyro_filt.copy_(gyro_filt)
        alpha_next = self.alpha_filt + self.alpha_lpf_alpha * (d_omega_filt - self.alpha_filt)
        if self.lever_substeps > 1:
            alpha_next = torch.where(self.first_derivative[:, None], d_omega_filt, alpha_next)
            self.first_derivative.copy_(torch.where(running, saturated, self.first_derivative))
        alpha_next = torch.where(saturated[:, None], torch.zeros_like(alpha_next), alpha_next)
        self.alpha_filt.copy_(torch.where(running[:, None], alpha_next, self.alpha_filt))
        f_corr = (accel_meas_g * GRAVITY_MPS2
                  - torch.cross(self.alpha_filt, self.r_nom, dim=-1)
                  - torch.cross(gyro_filt, torch.cross(gyro_filt, self.r_nom, dim=-1), dim=-1))
        if self.lever_substeps > 1:
            # Exclude accelerometer noise/bias from the modeled lever-arm error.
            residual = (f_sensor - f_origin_m) + (f_corr - accel_meas_g * GRAVITY_MPS2)
            self.last_lever_residual.copy_(torch.where(running[:, None], residual, self.last_lever_residual))
        a_corr_g = f_corr / GRAVITY_MPS2

        # RMCS ImuEkf: gyro predict (unfiltered omega_meas) + chi-square gated accel update.
        p_cur = torch.where(saturated, self.p.clamp_min(0.6), self.p)
        z_pred = _rodrigues_rotate_neg(self.z_hat, omega_meas * self.dt)
        p_pred = p_cur + self.q_proc * self.dt

        e = a_corr_g - z_pred
        e_rad_sq = (e * z_pred).sum(dim=-1).square()
        e_tan_sq = (e.square().sum(dim=-1) - e_rad_sq).clamp_min(0.)
        chi2 = e_tan_sq / (p_pred + self.r_gate) + e_rad_sq / self.r_gate
        a_norm = a_corr_g.norm(dim=-1)
        accept = running & (~saturated) & (a_norm > 0.1) & (chi2 < self.chi2_thresh)

        a_unit = a_corr_g / a_norm.clamp_min(1e-6).unsqueeze(-1)
        innov_tan = a_unit - (a_unit * z_pred).sum(dim=-1, keepdim=True) * z_pred
        k_gain = p_pred / (p_pred + self.r_step)
        z_corr = F.normalize(z_pred + k_gain.unsqueeze(-1) * innov_tan, dim=-1)
        p_corr = (1.0 - k_gain) * p_pred

        z_next = torch.where(accept.unsqueeze(-1), z_corr, z_pred)
        p_next = torch.where(accept, p_corr, p_pred)
        self.z_hat.copy_(torch.where(running[:, None], z_next, self.z_hat))
        self.p.copy_(torch.where(running, p_next, self.p))

        # Shift 200 Hz observation delay ring buffers for running envs (pending envs already seeded).
        new_gyro = torch.cat((gyro_filt[None], self.history_gyro[:-1]))
        new_grav = torch.cat(((-self.z_hat)[None], self.history_gravity[:-1]))
        self.history_gyro.copy_(torch.where(running[None, :, None], new_gyro, self.history_gyro))
        self.history_gravity.copy_(torch.where(running[None, :, None], new_grav, self.history_gravity))

        self.last_gate_accept.copy_(torch.where(running, accept, torch.ones_like(accept)))
        cos_err = (self.z_hat * (-grav_true_m)).sum(dim=-1).clamp(-1., 1.)
        self.last_gravity_error_deg.copy_(torch.rad2deg(torch.acos(cos_err)))

    def observe(self):
        """Return delayed (filtered_gyro_b, ekf_projected_gravity_b) at the policy boundary."""
        ticks = self.obs_delay_ticks.squeeze(-1)
        idx0 = ticks.floor().long().clamp(0, MAX_IMU_DELAY_TICKS)
        w = (ticks - idx0.to(ticks.dtype))[:, None]
        g0 = self.history_gyro[idx0, self._env_ids]
        g1 = self.history_gyro[idx0 + 1, self._env_ids]
        gyro = (1.0 - w) * g0 + w * g1
        a0 = self.history_gravity[idx0, self._env_ids]
        a1 = self.history_gravity[idx0 + 1, self._env_ids]
        gravity = F.normalize((1.0 - w) * a0 + w * a1, dim=-1)
        return gyro, gravity

    def summary(self):
        stats = lambda x: [float(x.min()), float(x.mean()), float(x.max())]
        return {
            "model": self.cfg["model"],
            "gyro_filter_stages": self.gyro_stages,
            "lever_substeps": self.lever_substeps,
            "gyro_filter_tau_ms": stats(self.gyro_tau_ms),
            "observation_delay_ms": stats(self.obs_delay_ms),
            "angular_acceleration_filter_tau_ms": stats(self.alpha_tau_ms),
            "ekf_process_noise": stats(self.q_proc),
            "ekf_measurement_noise": stats(self.r_meas),
            "ekf_steady_state_p_rad2": stats(self.p_ss),
            "gyro_scale": stats(self.gyro_scale),
            "accel_bias_g": stats(self.accel_bias_g),
            "lever_arm_offset_error_m": stats(self.r_err),
            "gyro_white_noise_rad_s": stats(self.gyro_noise),
            "accel_white_noise_g": stats(self.accel_noise_g),
        }
