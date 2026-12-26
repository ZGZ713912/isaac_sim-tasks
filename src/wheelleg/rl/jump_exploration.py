"""Training-only exact on-policy leg exploration floor during active jump requests.

Never modifies actor weights, observation ABI, or ONNX export. Wraps
ActorCritic.update_distribution so rollout sampling and PPO update evaluate
identical state-conditional Gaussian distributions (exact importance ratios).
"""
from __future__ import annotations

import math

import torch


def validate_jump_exploration(settings):
    if not isinstance(settings, dict):
        raise ValueError("jump_exploration must be a dict")
    floor = float(settings.get("leg_std_floor", -1.))
    final_floor = float(settings.get("final_leg_std_floor", 0.))
    max_elapsed = float(settings.get("max_elapsed_s", -1.))
    decay_end = float(settings.get("decay_stage1_end", 0.6))
    if (not math.isfinite(floor) or not 0. <= floor <= 0.5
            or not math.isfinite(final_floor) or not 0. <= final_floor <= floor
            or not math.isfinite(max_elapsed) or not 0.2 <= max_elapsed <= 5.0
            or not math.isfinite(decay_end) or not 0.05 <= decay_end <= 1.0):
        raise ValueError("Invalid jump_exploration bounds")
    for key, default_val in (("jump_mode_index", 32), ("jump_apex_index", 33), ("jump_elapsed_index", 34)):
        idx = settings.get(key, default_val)
        if type(idx) is not int or not 0 <= idx < 35:
            raise ValueError(f"Invalid jump_exploration.{key}")
    return settings


def compute_leg_std_floor(settings, stage1_progress: float) -> float:
    floor = float(settings["leg_std_floor"])
    final_floor = float(settings.get("final_leg_std_floor", 0.))
    decay_end = float(settings.get("decay_stage1_end", 0.6))
    p = min(max(float(stage1_progress) / decay_end, 0.), 1.)
    return floor + (final_floor - floor) * p


def attach_jump_exploration(algorithm, env, settings):
    """Wrap policy.update_distribution with a frozen-per-iteration jump-window leg std floor."""
    validate_jump_exploration(settings)
    policy = algorithm.policy
    if getattr(policy, "is_recurrent", False):
        raise ValueError("jump_exploration requires feed-forward ActorCritic")

    mode_idx = int(settings.get("jump_mode_index", 32))
    apex_idx = int(settings.get("jump_apex_index", 33))
    elapsed_idx = int(settings.get("jump_elapsed_index", 34))
    max_elapsed = float(settings["max_elapsed_s"])

    def _target_floor() -> float:
        schedule = getattr(env, "task_schedule", None)
        mastery = getattr(schedule, "mastery", None) if schedule is not None else None
        progress = mastery.stage1_progress if mastery is not None else 0.0
        return compute_leg_std_floor(settings, progress)

    # Freeze the floor across each rollout + PPO update cycle so act() and update()
    # always evaluate the exact same Gaussian distribution (zero off-policy bias).
    state = {"floor": _target_floor(), "active_sum": 0.0, "sample_count": 0}
    metrics = {
        "JumpExploration/leg_std_floor": state["floor"],
        "JumpExploration/active_fraction": 0.0,
    }

    orig_update_distribution = policy.update_distribution

    def _extract_policy_obs(observations):
        if isinstance(observations, dict):
            return observations["policy"]
        return observations

    def wrapped_update_distribution(observations):
        orig_update_distribution(observations)
        floor = state["floor"]
        if floor <= 0.0:
            return
        obs = _extract_policy_obs(observations)
        if obs.shape[-1] <= max(mode_idx, apex_idx, elapsed_idx):
            return
        # Newest 35D frame sits at indices [0:35]: mode_idx=ctrl_mode[4], apex_idx=5*apex, elapsed_idx=elapsed.
        active = (obs[..., mode_idx] > 0.5) & (obs[..., apex_idx] > 1.e-4) & (obs[..., elapsed_idx] <= max_elapsed)
        if not active.any():
            return
        dist = policy.distribution
        std = dist.stddev
        leg_std = torch.where(active[..., None], std[..., :4].clamp_min(floor), std[..., :4])
        std_eff = torch.cat((leg_std, std[..., 4:]), dim=-1)
        policy.distribution = torch.distributions.Normal(dist.mean, std_eff)

    policy.update_distribution = wrapped_update_distribution

    orig_act = algorithm.act
    orig_update = algorithm.update

    def wrapped_act(obs, *args, **kwargs):
        result = orig_act(obs, *args, **kwargs)
        p_obs = _extract_policy_obs(obs)
        if p_obs.shape[-1] > max(mode_idx, apex_idx, elapsed_idx):
            active = ((p_obs[..., mode_idx] > 0.5)
                      & (p_obs[..., apex_idx] > 1.e-4)
                      & (p_obs[..., elapsed_idx] <= max_elapsed))
            state["active_sum"] += float(active.sum().item())
            state["sample_count"] += int(active.numel())
        return result

    def wrapped_update(*args, **kwargs):
        out = orig_update(*args, **kwargs)
        denom = max(state["sample_count"], 1)
        metrics["JumpExploration/leg_std_floor"] = float(state["floor"])
        metrics["JumpExploration/active_fraction"] = float(state["active_sum"] / denom)
        state["active_sum"] = 0.0
        state["sample_count"] = 0
        # Refresh floor AFTER PPO update completes so the next rollout+update pair matches identically.
        state["floor"] = _target_floor()
        return out

    algorithm.act = wrapped_act
    algorithm.update = wrapped_update
    return metrics
