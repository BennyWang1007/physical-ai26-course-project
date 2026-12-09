"""Evaluation task for the Advanced Level cup pyramid (HCIS-CupPyramid-SingleArm-v0).

Same scene, start spots, light range and success check (``pyramid_built``) as the recording task in
``packages/simulator/src/simulator/tasks/cup_pyramid/cup_pyramid_env_cfg.py``. The only difference:
the task text uses the name form ("red cup") and the colour form ("red object") equally often.

    python scripts/rollout.py --task=eval/cup_pyramid_eval.py ...
"""

import gymnasium as gym
from isaaclab.utils import configclass
from isaaclab.utils.seed import configure_seed

from simulator.tasks.cup_pyramid.cup_pyramid_env_cfg import CupPyramidEnvCfg

configure_seed(42)


@configclass
class CupPyramidEvalEnvCfg(CupPyramidEnvCfg):
    reference_weights: dict[str, float] = {"name": 0.5, "color": 0.5}

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 130  # six pick-and-place cycles (the code policy needs about 75 s)


TASK_ID = "HCIS-CupPyramid-Eval-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:CupPyramidEvalEnvCfg"},
)
