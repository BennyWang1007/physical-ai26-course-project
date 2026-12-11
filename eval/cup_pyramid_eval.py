"""In-coverage evaluation of the six-cup pyramid (HCIS-CupPyramid-SingleArm-v0).

Same scene, start region (the training region), task text (name and colour phrases 50/50) and success
term (pyramid stands, released, for 1 s) as the recording task in
``packages/simulator/src/simulator/tasks/cup_pyramid/cup_pyramid_env_cfg.py``. The light is uniform over the
whole 3 x 3 light grid of the Base 200 dataset: intensity 2500-8000, colour temperature 3000-6500 K
(``geometry.LIGHT_GRID_*``).

    python scripts/rollout.py --task=eval/cup_pyramid_eval.py ...
"""

import gymnasium as gym
from isaaclab.utils import configclass
from isaaclab.utils.seed import configure_seed

from simulator.tasks.cup_pyramid.cup_pyramid_env_cfg import CupPyramidEnvCfg
from simulator.tasks.cup_pyramid.geometry import (
    EVAL_SEED_OFFSET,
    LIGHT_GRID_INTENSITY,
    LIGHT_GRID_TEMPERATURE,
    TRAIN_REGIONS,
)

configure_seed(42)


@configclass
class CupPyramidEvalInCovEnvCfg(CupPyramidEnvCfg):
    scatter_regions: tuple[tuple[float, float, float, float], ...] = TRAIN_REGIONS
    # Evaluation starts never coincide with recorded training starts (see geometry.EVAL_SEED_OFFSET).
    episode_seed_offset: int = EVAL_SEED_OFFSET
    # The full light grid that Base 200 covers (Base 100: cells (1, 1) and (1, 2); episodes 101-200: the rest).
    light_intensity_range: tuple[float, float] = LIGHT_GRID_INTENSITY
    light_color_temperature_range: tuple[float, float] = LIGHT_GRID_TEMPERATURE
    reference_weights: dict[str, float] = {"name": 0.5, "color": 0.5}

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 130  # six pick-and-place cycles (the code policy needs about 75 s)


TASK_ID = "HCIS-CupPyramid-Eval-InCov-v0"

gym.register(
    id=TASK_ID,
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}:CupPyramidEvalInCovEnvCfg"},
)
