"""Run a different action than the one the recorder stores.

Isaac Lab's recorder stores ``env.action_manager.action`` (the action passed to ``env.step``), while the action terms
act on what ``ActionManager.process_action`` splits out of its argument. ``install`` wraps ``process_action``: when
``env.exec_action_override`` holds a tensor, the terms get that tensor, and the stored action is put back to the one
the caller passed. The dataset then holds the expert's label while the simulation runs the disturbed command.
"""

from __future__ import annotations

import torch


def install(env) -> None:
    manager = env.action_manager
    original = manager.process_action
    env.exec_action_override = None

    def process_action(action: torch.Tensor) -> None:
        override = env.exec_action_override
        if override is None:
            original(action)
            return
        original(override)
        manager._action[:] = action.to(manager._action.device)  # what the recorder (and last_action) will see
        env.exec_action_override = None

    manager.process_action = process_action
