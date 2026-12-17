"""Reusable DAgger distillation helper for privileged-teacher -> ToF-student experiments.

Default V102 training runs fresh end-to-end asymmetric-critic PPO without a teacher.
This module is provided strictly for an explicitly authorized same-experiment
privileged-teacher -> ToF-student distillation workflow (never with old donor policies).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .perceptive_networks import PerceptiveActorCritic


@dataclass(frozen=True)
class DaggerConfig:
    learning_rate: float = 3e-4
    max_grad_norm: float = 1.0
    aux_loss_coef: float = 0.5
    epochs: int = 4
    mini_batches: int = 4
    beta_start: float = 0.5
    beta_end: float = 0.0
    beta_decay_updates: int = 200


class DaggerDistiller:
    """Supervised action + auxiliary-reconstruction distillation from a frozen teacher policy."""

    def __init__(self, student: PerceptiveActorCritic, teacher: nn.Module, cfg: DaggerConfig | None = None):
        self.student = student
        self.teacher = teacher
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.cfg = cfg or DaggerConfig()
        self.optimizer = torch.optim.Adam(self.student.parameters(), lr=self.cfg.learning_rate)
        self.update_count = 0

    def teacher_mix_beta(self) -> float:
        """Probability of rolling out teacher action instead of student action (decays to 0)."""
        frac = min(1.0, self.update_count / float(max(self.cfg.beta_decay_updates, 1)))
        return self.cfg.beta_start + (self.cfg.beta_end - self.cfg.beta_start) * frac

    def rollout_action(self, student_obs: torch.Tensor, teacher_obs: torch.Tensor,
                       generator: torch.Generator | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (env_action, teacher_target_action) under the DAgger mixing schedule."""
        with torch.inference_mode():
            teacher_act = self.teacher.act_inference(teacher_obs)
            student_act = self.student.act_inference(student_obs)
        beta = self.teacher_mix_beta()
        if beta <= 0.0:
            return student_act, teacher_act
        use_teacher = torch.rand((len(student_obs), 1), device=student_obs.device, generator=generator) < beta
        return torch.where(use_teacher, teacher_act, student_act), teacher_act

    def update_batch(
        self,
        student_obs: torch.Tensor,
        teacher_actions: torch.Tensor,
        critic_obs: torch.Tensor | None = None,
        *,
        masks: torch.Tensor | None = None,
        hidden_states: torch.Tensor | None = None,
    ) -> dict[str, float]:
        """Run one gradient step on `[B, D]` or recurrent `[T, B, D]` trajectory batches."""
        self.student.train()
        if self.student.is_recurrent and student_obs.ndim == 3:
            self.student.act(student_obs, masks=masks, hidden_states=hidden_states)
            pred = self.student.action_mean
            if masks is not None:
                pred_flat = self.student._unpad(pred, masks)
                target_flat = self.student._unpad(teacher_actions, masks)
            else:
                pred_flat = pred.reshape(-1, pred.shape[-1])
                target_flat = teacher_actions.reshape(-1, teacher_actions.shape[-1])
        else:
            pred_flat = self.student.act_inference(student_obs)
            target_flat = teacher_actions

        action_loss = F.mse_loss(pred_flat, target_flat)
        loss = action_loss
        metrics: dict[str, float] = {"DAgger/action_mse": float(action_loss.item())}
        if critic_obs is not None and self.cfg.aux_loss_coef > 0.0 and self.student.use_aux_head:
            aux_loss, aux_metrics = self.student.compute_aux_loss(critic_obs, masks=masks)
            loss = loss + self.cfg.aux_loss_coef * aux_loss
            metrics.update({f"DAgger/{k}": float(v) for k, v in aux_metrics.items()})

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.student.parameters(), self.cfg.max_grad_norm)
        self.optimizer.step()
        self.student.clamp_std()
        self.update_count += 1
        metrics["DAgger/total_loss"] = float(loss.item())
        metrics["DAgger/beta"] = self.teacher_mix_beta()
        return metrics
