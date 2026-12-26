"""Performance-gated mastery curriculum for active jump progression."""
from __future__ import annotations

import math

import torch

from .validation import validate_mastery_curriculum

class JumpMasteryState:
    """Episode-count-weighted mastery gate for progressive active-jump curriculum."""

    def __init__(self, cfg, *, evaluation=False):
        self.cfg = validate_mastery_curriculum(cfg)
        self.evaluation = bool(evaluation)
        self.completed_total = 0.0
        self.flown_ema = 0.0
        self.release_vz_ema = 0.0
        self.tuck_held_ema = 0.0
        self.basic_success_ema = 0.0
        self.stage = 2 if self.evaluation else 0
        self.stage1_streak = 0
        self.stage2_streak = 0
        self.stage1_unlock_update = 0 if self.evaluation else None
        self.stage2_unlock_update = 0 if self.evaluation else None
        self.stage1_progress = 1.0 if self.evaluation else 0.0
        self.stage2_progress = 1.0 if self.evaluation else 0.0
        self._prev = dict(completed=0.0, flown=0.0, release_vz=0.0, tuck_held=0.0, succeeded=0.0)

    def observe_totals(self, update: int, totals_jump: dict | None):
        if self.evaluation or not totals_jump:
            return
        cur = {
            k: float(totals_jump[k].item() if isinstance(totals_jump[k], torch.Tensor) else totals_jump[k])
            for k in ("completed", "flown", "release_vz", "tuck_held", "succeeded")
            if k in totals_jump
        }
        if "completed" not in cur:
            return
        d_comp = max(0.0, cur["completed"] - self._prev["completed"])
        d_flown = max(0.0, cur.get("flown", 0.0) - self._prev["flown"])
        d_vz = max(0.0, cur.get("release_vz", 0.0) - self._prev["release_vz"])
        d_tuck = max(0.0, cur.get("tuck_held", 0.0) - self._prev["tuck_held"])
        d_succ = max(0.0, cur.get("succeeded", 0.0) - self._prev["succeeded"])
        for k, val in cur.items():
            self._prev[k] = val

        tau = float(self.cfg["tau_episodes"])
        if d_comp > 0.0:
            self.completed_total += d_comp
            w = 1.0 - math.exp(-d_comp / tau)
            self.flown_ema = (1.0 - w) * self.flown_ema + w * (d_flown / d_comp)
            self.tuck_held_ema = (1.0 - w) * self.tuck_held_ema + w * (d_tuck / d_comp)
            self.basic_success_ema = (1.0 - w) * self.basic_success_ema + w * (d_succ / d_comp)
        if d_flown > 0.0:
            wf = 1.0 - math.exp(-d_flown / max(0.5 * tau, 1.0))
            self.release_vz_ema = (1.0 - wf) * self.release_vz_ema + wf * (d_vz / d_flown)

        hold = int(self.cfg["hold_updates"])
        if self.stage == 0:
            ready1 = (
                update >= int(self.cfg["min_update"])
                and self.completed_total >= float(self.cfg["min_episodes"])
                and self.flown_ema >= float(self.cfg["stage1_flown_min"])
                and self.release_vz_ema >= float(self.cfg["stage1_release_vz_min"])
            )
            self.stage1_streak = (self.stage1_streak + 1) if ready1 else max(0, self.stage1_streak - 1)
            if self.stage1_streak >= hold:
                self.stage = 1
                self.stage1_unlock_update = int(update)
        if self.stage >= 1 and self.stage1_unlock_update is not None:
            self.stage1_progress = min(
                max((update - self.stage1_unlock_update) / float(self.cfg["stage1_ramp_updates"]), 0.0), 1.0)
        if self.stage == 1:
            ready2 = (
                self.stage1_progress >= float(self.cfg["stage2_min_stage1_progress"])
                and self.tuck_held_ema >= float(self.cfg["stage2_tuck_min"])
                and self.basic_success_ema >= float(self.cfg["stage2_basic_success_min"])
            )
            fb = self.cfg.get("stage2_fallback_updates")
            if (not ready2 and fb is not None and self.stage1_unlock_update is not None
                    and (update - self.stage1_unlock_update) >= int(fb)
                    and self.flown_ema >= 0.85 and self.tuck_held_ema >= 0.35):
                ready2 = True
            self.stage2_streak = (self.stage2_streak + 1) if ready2 else max(0, self.stage2_streak - 1)
            if self.stage2_streak >= hold:
                self.stage = 2
                self.stage2_unlock_update = int(update)
        if self.stage >= 2 and self.stage2_unlock_update is not None:
            self.stage2_progress = min(
                max((update - self.stage2_unlock_update) / float(self.cfg["stage2_ramp_updates"]), 0.0), 1.0)

    def stage_row_index(self, num_stages: int) -> int:
        if num_stages <= 1 or self.stage == 0:
            return 0
        if self.stage == 1:
            return 1 if self.stage1_progress < 0.5 else min(2, num_stages - 1)
        return min(3, num_stages - 1) if self.stage2_progress < 0.5 else (num_stages - 1)

    def strict_push(self) -> float:
        return 0.5 * self.stage1_progress + 0.5 * min(self.stage2_progress / 0.7, 1.0)

    def fast_jump_progress(self) -> float:
        if self.stage < 2 or self.stage2_progress < 0.25:
            return 0.0
        return min(max((self.stage2_progress - 0.25) / 0.75, 0.0), 1.0)

    def high_jump_progress(self) -> float:
        if self.stage < 2 or self.stage2_progress < 0.35:
            return 0.0
        return min(max((self.stage2_progress - 0.35) / 0.65, 0.0), 1.0)

    def state_dict(self) -> dict:
        return dict(
            completed_total=self.completed_total, flown_ema=self.flown_ema,
            release_vz_ema=self.release_vz_ema, tuck_held_ema=self.tuck_held_ema,
            basic_success_ema=self.basic_success_ema, stage=self.stage,
            stage1_streak=self.stage1_streak, stage2_streak=self.stage2_streak,
            stage1_unlock_update=self.stage1_unlock_update, stage2_unlock_update=self.stage2_unlock_update,
            stage1_progress=self.stage1_progress, stage2_progress=self.stage2_progress,
            prev=dict(self._prev),
        )

    def load_state_dict(self, state: dict):
        if self.evaluation:
            return
        for key in ("completed_total", "flown_ema", "release_vz_ema", "tuck_held_ema",
                    "basic_success_ema", "stage1_progress", "stage2_progress"):
            setattr(self, key, float(state[key]))
        for key in ("stage", "stage1_streak", "stage2_streak"):
            setattr(self, key, int(state[key]))
        self.stage1_unlock_update = None if state["stage1_unlock_update"] is None else int(state["stage1_unlock_update"])
        self.stage2_unlock_update = None if state["stage2_unlock_update"] is None else int(state["stage2_unlock_update"])
        self._prev = {k: float(v) for k, v in state["prev"].items()}

    def metrics(self) -> dict:
        return {
            "JumpCurriculum/stage": float(self.stage),
            "JumpCurriculum/stage1_progress": float(self.stage1_progress),
            "JumpCurriculum/stage2_progress": float(self.stage2_progress),
            "JumpCurriculum/flown_ema": float(self.flown_ema),
            "JumpCurriculum/release_vz_ema_m_s": float(self.release_vz_ema),
            "JumpCurriculum/tuck_held_ema": float(self.tuck_held_ema),
            "JumpCurriculum/basic_success_ema": float(self.basic_success_ema),
            "JumpCurriculum/stage1_streak": float(self.stage1_streak),
            "JumpCurriculum/stage2_streak": float(self.stage2_streak),
        }


