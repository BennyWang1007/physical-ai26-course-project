"""Evaluation of the last-cup curriculum task (HCIS-CupPyramid-LastCup-SingleArm-v0).

Slots 1-5 already hold the red, orange, yellow, green and blue cup (small offsets); the purple cup starts
anywhere in the training region, and the policy has to put it on top. Same scene, light (uniform over the
whole 2500-8000 x 3000-6500 K grid), task text ("put the purple cup / object on top of the pyramid.",
name and colour phrases 50/50) and success term (all six slots, released, for 1 s) as the recording task.

    python scripts/rollout.py --task=eval/cup_pyramid_lastcup_eval.py ...
"""

import gymnasium as gym
from isaaclab.utils import configclass
from isaaclab.utils.seed import configure_seed

from simulator.tasks.cup_pyramid.cup_pyramid_env_cfg import CupPyramidLastCupEnvCfg
from simulator.tasks.cup_pyramid.geometry import (
    EVAL_SEED_OFFSET,
    LIGHT_GRID_INTENSITY,
    LIGHT_GRID_TEMPERATURE,
    TRAIN_REGIONS,
)

configure_seed(42)


@configclass
class CupPyramidLastCupEvalEnvCfg(CupPyramidLastCupEnvCfg):
    scatter_regions: tuple[tuple[float, float, float, float], ...] = TRAIN_REGIONS
    # Evaluation starts never coincide with recorded training starts (see geometry.EVAL_SEED_OFFSET).
    episode_seed_offset: int = EVAL_SEED_OFFSET
    light_intensity_range: tuple[float, float] = LIGHT_GRID_INTENSITY
    light_color_temperature_range: tuple[float, float] = LIGHT_GRID_TEMPERATURE
    reference_weights: dict[str, float] = {"name": 0.5, "color": 0.5}

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 30  # one pick-and-place cycle (the code policy needs about 15 s)


TASK_ID = "HCIS-CupPyramid-Eval-LastCup-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:CupPyramidLastCupEvalEnvCfg"},
)
