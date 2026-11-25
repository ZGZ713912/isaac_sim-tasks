# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# SPDX-License-Identifier: BSD-3-Clause
# PPO update adapted from RSL-RL v3.0.1. See docs/third_party/rsl_rl/LICENSE.
"""Add CAPS to the feed-forward Wheelbipe actor's native PPO objective."""
from __future__ import annotations

from functools import partial

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.modules import ActorCritic
from rsl_rl.runners import OnPolicyRunner

from .action_smoothness import (
    FLAT_TRANSLATION_TASKS, FRAME_SIZE, HISTORY_LENGTH, RECOVERY_BUCKETS, RECOVERY_TASKS, WHEEL_ACTIONS,
    GroundedRecoveryGate, ObservationPerturbation, SteadyMotionGate, temporal_indices,
)


class ActionSmoothnessPPO(PPO):
    def __init__(self, policy, *, settings, gate, sample_gate, policy_dt, wheel_forward_sign=None, **kwargs):
        super().__init__(policy, **kwargs)
        self.gate = gate
        self.sample_gate = sample_gate
        self.spatial_weight = settings["spatial_weight"]
        self.temporal_weight = settings["temporal_weight"]
        self.sample_limit = settings["max_samples_per_batch"]
        self.perturb = ObservationPerturbation(settings, policy_dt, self.device)
        self.wheel_forward_sign = wheel_forward_sign
        self.buckets = RECOVERY_BUCKETS if "recovery" in settings else ()
        self.smoothness_metrics = {}

    def init_storage(self, training_type, num_envs, num_transitions_per_env, obs, actions_shape):
        super().init_storage(training_type, num_envs, num_transitions_per_env, obs, actions_shape)
        self.eligibility = torch.zeros(
            (num_transitions_per_env, num_envs, 3+len(self.buckets)), dtype=torch.bool, device=self.device)

    def act(self, obs):
        self.eligibility[self.storage.step].copy_(self.sample_gate())
        return super().act(obs)

    def process_env_step(self, obs, rewards, dones, extras):
        finished = dones.reshape(-1).bool()
        self.eligibility[self.storage.step].masked_fill_(finished[:, None], False)
        self.gate.reset(finished)
        super().process_env_step(obs, rewards, dones, extras)

    def _draw(self, indices, limit):
        if len(indices) <= limit:
            return indices
        offsets = torch.randint(len(indices), (limit,), device=self.device)
        return indices[offsets]

    def _wheel_pair_loss(self, first, second):
        means = self.policy.act_inference({"policy": torch.cat((first, second))})
        first_wheels, second_wheels = means[:, WHEEL_ACTIONS].chunk(2)
        delta = first_wheels-second_wheels
        if self.wheel_forward_sign is not None:
            delta = (delta*self.wheel_forward_sign).mean(-1)
        return delta.square().mean()

    def _regularization(self, policy_obs, spatial_ids, temporal_ids, buckets):
        spatial = temporal = policy_obs.new_zeros(())
        if self.spatial_weight and len(spatial_ids):
            if buckets:
                quota = self.sample_limit//len(buckets)
                indices = torch.cat([self._draw(group, quota) for group in buckets])
            else:
                indices = self._draw(spatial_ids, self.sample_limit)
            obs = policy_obs[indices]
            spatial = self._wheel_pair_loss(obs, self.perturb(obs))
        if self.temporal_weight and len(temporal_ids):
            ids = self._draw(temporal_ids, self.sample_limit)
            temporal = self._wheel_pair_loss(policy_obs[ids], policy_obs[ids-self.storage.num_envs])
        return spatial, temporal, self.spatial_weight*spatial+self.temporal_weight*temporal

    def _adapt_learning_rate(self, mu, sigma, old_mu, old_sigma):
        if self.desired_kl is None or self.schedule != "adaptive":
            return
        with torch.inference_mode():
            kl = torch.sum(
                torch.log(sigma/old_sigma+1.e-5)
                + (torch.square(old_sigma)+torch.square(old_mu-mu))/(2.*torch.square(sigma))
                - .5, dim=-1).mean()
            if kl > self.desired_kl*2.:
                self.learning_rate = max(1.e-5, self.learning_rate/1.5)
            elif kl < self.desired_kl/2. and kl > 0.:
                self.learning_rate = min(1.e-2, self.learning_rate*1.5)
            for group in self.optimizer.param_groups:
                group["lr"] = self.learning_rate

    def update(self):
        # RSL-RL provides storage, sampling, GAE and the optimizer. The pinned
        # feed-forward update inserts the extra loss before the shared backward.
        policy_obs = self.storage.observations["policy"].flatten(0, 1)
        spatial_mask, temporal_mask, cruising_mask, *group_masks = self.eligibility.unbind(dim=-1)
        spatial_ids = spatial_mask.flatten().nonzero().flatten()
        temporal_ids = temporal_indices(temporal_mask, self.storage.dones)
        cruise_samples = int(cruising_mask.sum())
        total_samples = policy_obs.shape[0]
        buckets = [mask.flatten().nonzero().flatten() for mask in group_masks]
        self.smoothness_metrics = {
            "CAPS/spatial_samples": len(spatial_ids),
            "CAPS/spatial_standstill_samples": len(spatial_ids)-cruise_samples,
            "CAPS/spatial_cruise_samples": cruise_samples,
            "CAPS/spatial_sample_fraction": len(spatial_ids)/total_samples,
            "CAPS/temporal_pairs": len(temporal_ids),
            "CAPS/temporal_pair_fraction": len(temporal_ids)/total_samples,
        }
        self.smoothness_metrics.update({f"CAPS/spatial_samples_{name}": len(group)
                                        for name, group in zip(self.buckets, buckets)})
        metrics = policy_obs.new_zeros(6)
        batches = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        for obs, actions, old_values, advantages, returns, old_log_prob, old_mu, old_sigma, _, _ in batches:
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    advantages = (advantages-advantages.mean())/(advantages.std()+1.e-8)
            self.policy.act(obs)
            log_prob = self.policy.get_actions_log_prob(actions)
            value = self.policy.evaluate(obs)
            entropy = self.policy.entropy.mean()
            self._adapt_learning_rate(self.policy.action_mean, self.policy.action_std, old_mu, old_sigma)

            ratio = torch.exp(log_prob-old_log_prob.squeeze())
            advantage = advantages.squeeze()
            surrogate_loss = torch.maximum(
                -advantage*ratio, -advantage*ratio.clamp(1.-self.clip_param, 1.+self.clip_param)).mean()
            value_error = (value-returns).square()
            if self.use_clipped_value_loss:
                clipped = old_values+(value-old_values).clamp(-self.clip_param, self.clip_param)
                value_error = torch.maximum(value_error, (clipped-returns).square())
            value_loss = value_error.mean()
            spatial, temporal, smoothness = self._regularization(policy_obs, spatial_ids, temporal_ids, buckets)
            loss = surrogate_loss+self.value_loss_coef*value_loss-self.entropy_coef*entropy+smoothness
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()
            metrics += torch.stack((value_loss, surrogate_loss, entropy, spatial, temporal, smoothness)).detach()

        self.storage.clear()
        names = ("value_function", "surrogate", "entropy", "caps_spatial", "caps_temporal", "caps_weighted")
        return dict(zip(names, (metrics/(self.num_mini_batches*self.num_learning_epochs)).tolist(), strict=True))


class ActionSmoothnessRunner(OnPolicyRunner):
    """Keep the stock runner and select the CAPS objective for this profile."""

    def __init__(self, env, train_cfg, *, plant, settings, **kwargs):
        self.plant = plant
        self.smoothness_settings = settings
        super().__init__(env, train_cfg, **kwargs)

    def _construct_algorithm(self, obs):
        if (self.is_distributed or self.policy_cfg.pop("class_name") != "ActorCritic"
                or self.alg_cfg.pop("class_name") != "PPO" or self.alg_cfg.get("rnd_cfg") is not None
                or self.alg_cfg.get("symmetry_cfg") is not None or self.cfg["obs_groups"]["policy"] != ["policy"]
                or obs["policy"].shape[-1] != FRAME_SIZE*HISTORY_LENGTH or self.env.num_actions != 6):
            raise ValueError("CAPS requires the single-device Wheelbipe feed-forward PPO ABI")
        policy = ActorCritic(obs, self.cfg["obs_groups"], self.env.num_actions, **self.policy_cfg)
        schedule = self.plant.task_schedule
        recovery = "recovery" in self.smoothness_settings
        tasks = RECOVERY_TASKS if recovery else FLAT_TRANSLATION_TASKS
        flat_lanes = torch.stack([schedule.mask(task) for task in tasks]).any(0)
        if schedule.low_stance is not None:
            flat_lanes |= schedule.low_stance.lanes
        wheel_forward_sign = None
        if recovery:
            gate = GroundedRecoveryGate(self.smoothness_settings, flat_lanes, schedule.mask("height"), self.plant.step_dt)
            source_order = [self.plant.wheel_target_order.index(i) for i in range(2)]
            wheel_forward_sign = self.plant._wheel_forward_sign[source_order]
        else:
            gate = SteadyMotionGate(self.smoothness_settings, flat_lanes, self.plant.step_dt)
        alg = ActionSmoothnessPPO(policy, settings=self.smoothness_settings, gate=gate,
            sample_gate=partial(self.plant.sample_action_smoothness, gate), policy_dt=self.plant.step_dt,
            device=self.device, wheel_forward_sign=wheel_forward_sign, **self.alg_cfg)
        alg.init_storage("rl", self.env.num_envs, self.num_steps_per_env, obs, [self.env.num_actions])
        return alg
