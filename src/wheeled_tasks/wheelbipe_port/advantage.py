"""Task-local advantage scaling for the native RSL-RL 2.3.3 flat-course PPO."""
from importlib.metadata import version
import math

import torch


def attach_task_advantage_normalization(algorithm, roles, tasks, settings):
    """Standardize actor advantages after native GAE over each fixed task quota."""
    from rsl_rl.algorithms import PPO
    from rsl_rl.storage import RolloutStorage

    if version("rsl-rl-lib") != "2.3.3" or type(algorithm) is not PPO:
        raise TypeError("Task advantage normalization requires native RSL-RL 2.3.3 PPO")
    storage = algorithm.storage
    if (type(storage) is not RolloutStorage or storage.training_type != "rl" or storage.step != 0
            or algorithm.normalize_advantage_per_mini_batch or algorithm.is_multi_gpu
            or algorithm.policy.is_recurrent or algorithm.rnd or algorithm.symmetry
            or hasattr(algorithm, "_recovery_rollout_mask") or "compute_returns" in vars(storage)):
        raise ValueError("Task advantage normalization requires an empty, unmasked feed-forward PPO rollout")
    min_std = settings["min_std"]
    if settings["mode"] != "per_task" or not math.isfinite(min_std) or min_std <= 0.:
        raise ValueError("Task advantage normalization requires a positive raw standard deviation floor")
    if (roles.shape != (storage.num_envs,) or roles.dtype != torch.long
            or roles.device != storage.advantages.device or len(tasks) != len(set(tasks))
            or not bool(((roles >= 0) & (roles < len(tasks))).all())):
        raise ValueError("Every environment needs one fixed, valid task ID on the PPO storage device")
    task_indices = {task: (roles == i).nonzero(as_tuple=True)[0] for i, task in enumerate(tasks)}
    if any(ids.numel() * storage.num_transitions_per_env < 2 for ids in task_indices.values()):
        raise ValueError("Each task needs at least two advantage samples per rollout")

    native_compute_returns = storage.compute_returns
    metrics = {}

    def compute_returns(last_values, gamma, lam, normalize_advantage=True):
        if not normalize_advantage or storage.step != storage.num_transitions_per_env:
            raise ValueError("Task advantage normalization requires a full rollout and one normalization pass")
        native_compute_returns(last_values, gamma, lam, normalize_advantage=False)
        for task, ids in task_indices.items():
            advantages = storage.advantages.index_select(1, ids)
            std, mean = torch.std_mean(advantages)
            storage.advantages.index_copy_(1, ids, (advantages-mean)/std.clamp_min(min_std))
            metrics[f"TaskAdvantage/{task}/raw_mean"] = mean.detach()
            metrics[f"TaskAdvantage/{task}/raw_std"] = std.detach()

    storage.compute_returns = compute_returns
    return metrics
