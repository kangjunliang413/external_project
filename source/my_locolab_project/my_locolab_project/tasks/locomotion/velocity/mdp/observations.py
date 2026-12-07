from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def applied_external_force_b(
    env: ManagerBasedRLEnv,
    force_event_name: str = "horizontal_force_pulse",
) -> torch.Tensor:
    """Return the applied external force on the robot base in the base frame (num_envs, 3)."""

    term_cfg = env.event_manager.get_term_cfg(force_event_name)

    return term_cfg.func.applied_external_force_b